import wandb
import time 
import numpy as np
import torch
import collections
import tqdm
from flow_policy_3d.env import MetaWorldEnv
from flow_policy_3d.gym_util.multistep_wrapper import MultiStepWrapper
from flow_policy_3d.gym_util.video_recording_wrapper import SimpleVideoRecordingWrapper

from flow_policy_3d.policy.base_policy import BasePolicy
from flow_policy_3d.common.pytorch_util import dict_apply
from flow_policy_3d.env_runner.base_runner import BaseRunner
import flow_policy_3d.common.logger_util as logger_util
from termcolor import cprint

class MetaworldRunner(BaseRunner):
    def __init__(self,
                 output_dir,
                 eval_episodes=20,
                 max_steps=500,  # MetaWorld hard limit: max_path_length=500
                 n_obs_steps=8,
                 n_action_steps=8,
                 fps=10,
                 crf=22,
                 render_size=84,
                 video_size=480,
                 tqdm_interval_sec=5.0,
                 n_envs=None,
                 task_name=None,
                 n_train=None,
                 n_test=None,
                 device="cuda",
                 use_point_crop=True,
                 num_points=512,
                 dual_view=False,
                 gripper_threshold=None,
                 seed=42,
                 variation_scale=1.0,
                 ):
        super().__init__(output_dir)
        self.task_name = task_name


        def env_fn(task_name):
            return MultiStepWrapper(
                SimpleVideoRecordingWrapper(
                    MetaWorldEnv(task_name=task_name, device=device,
                                 use_point_crop=use_point_crop, num_points=num_points,
                                 max_episode_steps=max_steps, image_size=render_size,
                                 video_size=video_size, dual_view=dual_view,
                                 variation_scale=variation_scale)),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
                reward_agg_method='sum',
            )
        self.eval_episodes = eval_episodes
        self.env = env_fn(self.task_name)

        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.gripper_threshold = gripper_threshold
        self.dual_view = dual_view
        self.seed = seed

        self.logger_util_test = logger_util.LargestKRecorder(K=3)
        self.logger_util_test10 = logger_util.LargestKRecorder(K=5)

    def run(self, policy: BasePolicy):
        device = policy.device
        dtype = policy.dtype

        all_traj_rewards = []
        all_success_rates = []
        all_time = []
        all_steps = []       # env steps (n_action_steps * policy_calls)
        all_wall_time = []   # total wall-clock seconds per episode
        all_videos = []  # Collect videos for each episode
        env = self.env

        
        for episode_idx in tqdm.tqdm(range(self.eval_episodes), desc=f"Eval in Metaworld {self.task_name} Pointcloud Env", leave=False, mininterval=self.tqdm_interval_sec):
            
            # Fix seed per episode for reproducible env init and noise
            episode_seed = self.seed + episode_idx
            np.random.seed(episode_seed)
            torch.manual_seed(episode_seed)

            # start rollout
            obs = env.reset()
            policy.reset()

            done = False
            traj_reward = 0
            is_success = False
            actual_step_count = 0
            total_time = 0
            # Per-episode gripper tracking: store (policy_call_idx, max_raw_gripper)
            ep_gripper_trace = []   # list of max raw gripper across n_action_steps per call
            ep_close_calls  = []   # policy call indices where gripper snapped to CLOSED

            while not done:
                np_obs_dict = dict(obs)
                obs_dict = dict_apply(np_obs_dict,
                                      lambda x: torch.from_numpy(x).to(
                                          device=device))

                with torch.no_grad():
                    obs_dict_input = {}
                    obs_dict_input['agent_pos'] = obs_dict['agent_pos'].unsqueeze(0)
                    if self.dual_view:
                        obs_dict_input['topview_point_cloud'] = obs_dict['topview_point_cloud'].unsqueeze(0)
                        obs_dict_input['behindGripper_point_cloud'] = obs_dict['behindGripper_point_cloud'].unsqueeze(0)
                    else:
                        obs_dict_input['point_cloud'] = obs_dict['point_cloud'].unsqueeze(0)
                    # Debug: print shapes on first step of first episode
                    if actual_step_count == 0 and episode_idx == 0:
                        for _k, _v in obs_dict_input.items():
                            print(f"[DEBUG] {_k} shape: {_v.shape}  min/max: {_v.min():.3f}/{_v.max():.3f}")
                    start_time = time.time()
                    action_dict = policy.predict_action(obs_dict_input)
                    end_time = time.time()
                    total_time += end_time - start_time

                np_action_dict = dict_apply(action_dict,
                                            lambda x: x.detach().to('cpu').numpy())
                action = np_action_dict['action'].squeeze(0)  # (n_action_steps, Da)

                # Debug: print predicted actions on first step of first episode
                if actual_step_count == 0 and episode_idx == 0:
                    print(f"[DEBUG] Predicted action_pred shape: {np_action_dict['action_pred'].shape}")
                    pred_all = np_action_dict['action_pred'].squeeze(0)  # (T, Da)
                    print(f"[DEBUG] action_pred range: [{pred_all.min():.4f}, {pred_all.max():.4f}]")
                    print(f"[DEBUG] action (steps 0–7):\n{action}")
                    print(f"[DEBUG] action range: [{action.min():.4f}, {action.max():.4f}]")
                    if action.shape[-1] == 4:
                        g = action[:, 3]
                        print(f"[DEBUG] gripper dim3 (raw, before threshold): {g}  (train bimodal: 0.0 open / 0.9 closed)")

                # ── Track raw gripper across the episode ──────────────────────
                if action.shape[-1] >= 4:
                    max_raw_g = float(action[:, 3].max())
                    ep_gripper_trace.append(max_raw_g)

                # ── Gripper threshold (optional diagnostic override) ──────────
                # If gripper_threshold is set, snap gripper (dim3) to 0.0 or 0.9.
                # This bypasses the model's gripper prediction to test whether the
                # xyz trajectory is otherwise correct. NOT a final fix — retrain!
                if self.gripper_threshold is not None and action.shape[-1] >= 4:
                    raw_g = action[:, 3].copy()
                    action[:, 3] = np.where(raw_g > self.gripper_threshold, 0.9, 0.0)
                    if np.any(action[:, 3] > 0.3):
                        ep_close_calls.append(actual_step_count)
                    if actual_step_count == 0 and episode_idx == 0:
                        print(f"[DEBUG] gripper AFTER threshold ({self.gripper_threshold}): {action[:, 3]}")
                # ─────────────────────────────────────────────────────────────

                try:
                    obs, reward, done, info = env.step(action)
                except ValueError as e:
                    if 'Maximum path length' in str(e):
                        # MetaWorld max_path_length exceeded — treat as episode end
                        done = True
                        break
                    raise

                # NOTE: MultiStepWrapper.reward is a list that grows since reset(),
                # so aggregate(self.reward, 'sum') returns the CUMULATIVE total.
                # Use assignment (not +=) to avoid quadratic inflation.
                traj_reward = reward

                done = np.all(done)
                is_success = is_success or max(info['success'])
                # Early termination on success
                if is_success:
                    done = True
                actual_step_count += 1

            # ── Per-episode gripper summary ────────────────────────────────────
            status_icon = "✅" if is_success else "❌"
            if ep_gripper_trace:
                g_arr = np.array(ep_gripper_trace)
                thr = self.gripper_threshold if self.gripper_threshold is not None else float('nan')
                n_close = len(ep_close_calls)
                first_close = ep_close_calls[0] if ep_close_calls else -1
                print(f"[GRIPPER] Ep{episode_idx+1:02d} {status_icon}  "
                      f"policy_calls={actual_step_count}  "
                      f"gripper_raw: min={g_arr.min():.3f} max={g_arr.max():.3f} mean={g_arr.mean():.3f}  "
                      f"calls_closed={n_close}/{actual_step_count}  "
                      f"first_close_call={first_close}  "
                      f"(threshold={thr})")
            # ──────────────────────────────────────────────────────────────────

            all_success_rates.append(is_success)
            all_traj_rewards.append(traj_reward)
            all_time.append(total_time / max(actual_step_count, 1))
            all_steps.append(actual_step_count)
            all_wall_time.append(total_time)
            
            # Get video for this episode
            episode_video = env.env.get_video()
            if len(episode_video.shape) == 5:
                episode_video = episode_video[:, 0]  # select first frame
            all_videos.append(episode_video)
            

        max_rewards = collections.defaultdict(list)
        log_data = dict()

        log_data['mean_traj_rewards'] = np.mean(all_traj_rewards)
        log_data['mean_success_rates'] = np.mean(all_success_rates)
        log_data['mean_time'] = np.mean(all_time)

        log_data['test_mean_score'] = np.mean(all_success_rates)
        
        # Store per-episode details for CSV export
        log_data['episode_details'] = {
            'success':                 all_success_rates,
            'rewards':                 all_traj_rewards,
            'steps':                   all_steps,
            'wall_time_s':             all_wall_time,
            'inference_time_per_step': all_time,
        }
        
        cprint(f"test_mean_score: {np.mean(all_success_rates)}", 'green')

        self.logger_util_test.record(np.mean(all_success_rates))
        self.logger_util_test10.record(np.mean(all_success_rates))
        log_data['SR_test_L3'] = self.logger_util_test.average_of_largest_K()
        log_data['SR_test_L5'] = self.logger_util_test10.average_of_largest_K()
        

        # Use first video for wandb logging
        if len(all_videos) > 0:
            videos_wandb = wandb.Video(all_videos[0], fps=self.fps, format="mp4")
            log_data[f'sim_video_eval'] = videos_wandb
        
        # Return all videos for separate file saving
        log_data['all_videos'] = all_videos

        _ = env.reset()

        return log_data
