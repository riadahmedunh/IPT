"""
Environment runner for MetaWorld v3 tasks.

Uses ``MetaWorldV3Env`` (mujoco3 renderer, matches training-data format) wrapped
in the standard ``SimpleVideoRecordingWrapper → MultiStepWrapper`` chain.

Returns a log dict that includes ``test_mean_score`` (success rate), compatible
with the ``TopKCheckpointManager`` monitor key in ``train.py``.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import tqdm
import wandb
from termcolor import cprint

from flow_policy_3d.policy.base_policy import BasePolicy
from flow_policy_3d.common.pytorch_util import dict_apply
from flow_policy_3d.env_runner.base_runner import BaseRunner
import flow_policy_3d.common.logger_util as logger_util
# Import directly from module files to avoid pytorch3d / dm_env via package __init__.py
import importlib
_mstep = importlib.import_module('flow_policy_3d.gym_util.multistep_wrapper')
MultiStepWrapper = _mstep.MultiStepWrapper
_vidrec = importlib.import_module('flow_policy_3d.gym_util.video_recording_wrapper')
SimpleVideoRecordingWrapper = _vidrec.SimpleVideoRecordingWrapper
_v3env = importlib.import_module('flow_policy_3d.env.metaworld.metaworld_v3_env')
MetaWorldV3Env = _v3env.MetaWorldV3Env


class MetaWorldV3Runner(BaseRunner):
    """Evaluate a FlowPolicy on a MetaWorld v3 task.

    Parameters
    ----------
    task_name:
        MetaWorld v3 task, e.g. ``"drawer-open-v3"``.
    camera:
        Camera used during demo generation.  Must match training data.
    num_points:
        Number of points in each point cloud.
    eval_episodes:
        Number of independent rollouts per evaluation call.
    max_steps:
        Maximum environment steps per episode (``MetaWorld.max_path_length``).
    n_obs_steps:
        Number of observation history steps fed to the policy.
    n_action_steps:
        Number of actions executed per policy call.
    device:
        Torch device string (``"cuda"`` or ``"cpu"``).
    seed:
        Base seed; episode *i* uses ``seed + i`` for reproducibility.
    tqdm_interval_sec:
        Minimum seconds between tqdm refreshes.
    """

    def __init__(
        self,
        output_dir: str,
        task_name: str,
        camera: str = "corner3",
        num_points: int = 1024,
        img_size: int = 84,
        render_size: int = 480,
        eval_episodes: int = 10,
        max_steps: int = 200,
        n_obs_steps: int = 2,
        n_action_steps: int = 8,
        fps: int = 10,
        device: str = "cuda",
        seed: int = 42,
        tqdm_interval_sec: float = 5.0,
    ):
        super().__init__(output_dir)

        self.eval_episodes     = eval_episodes
        self.n_obs_steps       = n_obs_steps
        self.n_action_steps    = n_action_steps
        self.fps               = fps
        self.tqdm_interval_sec = tqdm_interval_sec
        self.seed              = seed

        base_env = MetaWorldV3Env(
            task_name=task_name,
            camera=camera,
            num_points=num_points,
            img_size=img_size,
            render_size=render_size,
            max_episode_steps=max_steps,
            seed=seed,
        )
        self.env = MultiStepWrapper(
            SimpleVideoRecordingWrapper(base_env),
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            max_episode_steps=max_steps,
            reward_agg_method="sum",
        )

        self.logger_util_test  = logger_util.LargestKRecorder(K=3)
        self.logger_util_test5 = logger_util.LargestKRecorder(K=5)

    # ------------------------------------------------------------------

    def run(self, policy: BasePolicy) -> dict:
        device = policy.device
        env    = self.env

        all_success  = []
        all_rewards  = []
        all_steps    = []
        all_inf_time = []
        videos       = []

        for ep_idx in tqdm.tqdm(
            range(self.eval_episodes),
            desc=f"MetaWorld v3 eval",
            leave=False,
            mininterval=self.tqdm_interval_sec,
        ):
            # Per-episode seed for reproducibility
            np.random.seed(self.seed + ep_idx)
            torch.manual_seed(self.seed + ep_idx)

            obs = env.reset()
            policy.reset()

            done          = False
            ep_reward     = 0.0
            is_success    = False
            step_count    = 0
            total_inf_sec = 0.0

            while not done:
                np_obs = dict(obs)
                obs_tensors = dict_apply(
                    np_obs,
                    lambda x: torch.from_numpy(x).to(device=device),
                )

                # Add batch dim for policy
                obs_input = {
                    "point_cloud": obs_tensors["point_cloud"].unsqueeze(0),
                    "agent_pos":   obs_tensors["agent_pos"].unsqueeze(0),
                }

                with torch.no_grad():
                    t0 = time.time()
                    action_dict = policy.predict_action(obs_input)
                    total_inf_sec += time.time() - t0

                action = (
                    dict_apply(action_dict, lambda x: x.detach().cpu().numpy())
                    ["action"]
                    .squeeze(0)
                )  # (n_action_steps, Da)

                try:
                    obs, reward, done, info = env.step(action)
                except ValueError as exc:
                    if "Maximum path length" in str(exc):
                        done = True
                        break
                    raise

                ep_reward = reward  # MultiStepWrapper accumulates via 'sum'
                done = bool(np.all(done))

                ep_success = bool(max(info.get("success", [False])))
                is_success = is_success or ep_success

                if is_success:
                    done = True

                step_count += 1

            all_success.append(is_success)
            all_rewards.append(float(ep_reward))
            all_steps.append(step_count)
            all_inf_time.append(total_inf_sec / max(step_count, 1))

            # Collect video for this episode (T, C, H, W)
            ep_video = env.env.get_video()
            if ep_video.ndim == 5:
                ep_video = ep_video[:, 0]
            videos.append(ep_video)

            status = "✅" if is_success else "❌"
            cprint(
                f"[Ep {ep_idx+1:02d}/{self.eval_episodes}] {status}  "
                f"steps={step_count}  reward={ep_reward:.2f}",
                "cyan",
            )

        sr = float(np.mean(all_success))
        cprint(f"[MetaWorldV3Runner] success_rate={sr:.3f}", "green")

        self.logger_util_test.record(sr)
        self.logger_util_test5.record(sr)

        log_data = {
            "test_mean_score":    sr,
            "mean_success_rate":  sr,
            "mean_reward":        float(np.mean(all_rewards)),
            "mean_steps":         float(np.mean(all_steps)),
            "mean_inference_sec": float(np.mean(all_inf_time)),
            "SR_test_L3":         self.logger_util_test.average_of_largest_K(),
            "SR_test_L5":         self.logger_util_test5.average_of_largest_K(),
        }

        # Log the first episode's video to wandb
        if videos:
            try:
                log_data["sim_video_eval"] = wandb.Video(
                    videos[0], fps=self.fps, format="mp4"
                )
            except Exception:
                pass  # moviepy not installed or wandb offline — skip video logging

        # Reset env to clear video buffer
        env.reset()

        return log_data
