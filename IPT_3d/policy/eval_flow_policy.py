#!/usr/bin/env python3
"""
Evaluate a trained FlowPolicy checkpoint on MetaWorld.

Features
--------
- Load any checkpoint (.ckpt) produced by train_cfm_flowpolicy.py
- Run N rollouts with an optional live CV2 window and save per-episode MP4 videos
- High-res rendering (configurable resolution)
- Per-episode and aggregate success/reward stats

Usage
-----
  # Use latest checkpoint (auto-detected from config output_dir):
  PYTHONNOUSERSITE=1 python eval_flow_policy.py \\
      --config config/metaworld_drawer_open_v3.yaml

  # Specific checkpoint path:
  PYTHONNOUSERSITE=1 python eval_flow_policy.py \\
      --config  config/metaworld_drawer_open_v3.yaml \\
      --ckpt    /path/to/outputs/.../checkpoints/latest.ckpt \\
      --episodes 20 --render_size 640

  # Best scored checkpoint:
  PYTHONNOUSERSITE=1 python eval_flow_policy.py \\
      --config config/metaworld_drawer_open_v3.yaml --ckpt best

  # Headless (no display window, just save videos):
  PYTHONNOUSERSITE=1 python eval_flow_policy.py \\
      --config config/metaworld_drawer_open_v3.yaml --no_display
"""

from __future__ import annotations

import sys
import os
import argparse
import pathlib
import time
import random
import collections
from datetime import datetime

# ---------------------------------------------------------------------------
# Bootstrap: FlowPolicy root must be on sys.path and be the cwd
# ---------------------------------------------------------------------------
_SCRIPT_DIR     = pathlib.Path(__file__).parent.resolve()
_FLOWPOLICY_ROOT = _SCRIPT_DIR / 'FlowPolicy' / 'FlowPolicy'
if _FLOWPOLICY_ROOT.exists():
    if str(_FLOWPOLICY_ROOT) not in sys.path:
        sys.path.insert(0, str(_FLOWPOLICY_ROOT))
    os.chdir(str(_FLOWPOLICY_ROOT))

import numpy as np
import torch
import cv2
import dill
from omegaconf import OmegaConf
import hydra

# Lazy env import — avoids dm_env / natsort / pytorch3d cascade at startup
import importlib
_v3env_mod  = importlib.import_module('flow_policy_3d.env.metaworld.metaworld_v3_env')
MetaWorldV3Env = _v3env_mod.MetaWorldV3Env

# Policy & workspace — these live in the same directory as this script
sys.path.insert(0, str(_SCRIPT_DIR))
from train_cfm_flowpolicy import cfg_to_omegaconf   # noqa: E402
from train import TrainFlowPolicyWorkspace            # noqa: E402

OmegaConf.register_new_resolver("eval", eval, replace=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_ckpt_path(ckpt_arg: str | None, cfg: OmegaConf) -> pathlib.Path:
    """Return a concrete .ckpt path from the --ckpt argument or auto-detect."""
    ckpt_dir = pathlib.Path(cfg.paths.output_dir) / 'checkpoints'

    if ckpt_arg is None or ckpt_arg == 'latest':
        p = ckpt_dir / 'latest.ckpt'
        if p.exists():
            return p
        candidates = sorted(ckpt_dir.glob('*.ckpt'), key=lambda f: f.stat().st_mtime)
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")
        return candidates[-1]

    if ckpt_arg == 'best':
        best, best_score = None, -1e10
        for f in ckpt_dir.glob('*.ckpt'):
            if 'latest' in f.name:
                continue
            try:
                score = float(f.name.split('test_mean_score=')[1].split('.ckpt')[0])
                if score > best_score:
                    best, best_score = f, score
            except (IndexError, ValueError):
                pass
        if best is None:
            raise FileNotFoundError(f"No scored checkpoints found in {ckpt_dir}")
        return best

    return pathlib.Path(ckpt_arg)


def load_policy(ckpt_path: pathlib.Path, cfg: OmegaConf, device: str):
    """Reconstruct the policy from cfg and load weights from the checkpoint.

    Uses TrainFlowPolicyWorkspace so the policy architecture and normalizer are
    built identically to training. The checkpoint's state_dicts (including the
    normalizer embedded in the model weights) are loaded via load_payload().
    """
    oc = cfg_to_omegaconf(cfg)

    # Creates model + ema_model with the correct architecture
    ws = TrainFlowPolicyWorkspace(oc)

    payload = torch.load(ckpt_path.open('rb'), pickle_module=dill,
                         map_location='cpu', weights_only=False)

    # Restore model/ema_model weights (and normalizer inside them); skip optimizer
    ws.load_payload(payload, exclude_keys=['optimizer'])

    # Prefer EMA model — typically lower-variance and better than base model
    policy = ws.ema_model if ws.ema_model is not None else ws.model
    policy.to(device)
    policy.eval()

    which = 'EMA' if ws.ema_model is not None else 'base'
    print(f"[INFO] Checkpoint : {ckpt_path}")
    print(f"[INFO] Using {which} model weights")
    return policy


def make_video_writer(path: pathlib.Path, fps: int, width: int, height: int
                      ) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter at {path}")
    return writer


def stack_obs(obs_deque: collections.deque, n_obs_steps: int) -> dict:
    """Stack the last n_obs_steps observations into (n_obs_steps, ...) arrays."""
    obs_list = list(obs_deque)
    result   = {}
    for key in obs_list[-1]:
        arr = np.array([o[key] for o in obs_list[-n_obs_steps:]])
        if len(obs_list) < n_obs_steps:
            pad = np.repeat(arr[:1], n_obs_steps - len(obs_list), axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        result[key] = arr
    return result


# ---------------------------------------------------------------------------
# Episode rollout
# ---------------------------------------------------------------------------

def run_episode(
    env: MetaWorldV3Env,
    policy,
    n_obs_steps: int,
    n_action_steps: int,
    max_steps: int,
    device: str,
    display: bool,
    window_name: str,
    delay_ms: int,
) -> tuple[bool, float, list[np.ndarray]]:
    """Run one episode. Returns (success, total_reward, rendered_frames)."""
    obs = env.reset()
    policy.reset()

    obs_deque    = collections.deque(maxlen=n_obs_steps)
    obs_deque.append(obs)
    frames       = []
    total_reward = 0.0
    is_success   = False
    step         = 0

    while step < max_steps:
        # ---- Build observation tensor with history ----
        stacked = stack_obs(obs_deque, n_obs_steps)
        obs_t = {
            k: torch.from_numpy(v).float().unsqueeze(0).to(device)
            for k, v in stacked.items()
        }

        # ---- Inference ----
        with torch.no_grad():
            action_dict = policy.predict_action(obs_t)
        actions = action_dict['action'].squeeze(0).cpu().numpy()  # (n_action_steps, Da)

        # ---- Execute action chunk ----
        for a_i in range(n_action_steps):
            if step >= max_steps:
                break
            obs, reward, done, info = env.step(actions[a_i])
            obs_deque.append(obs)
            total_reward += reward
            step         += 1

            # ---- Render high-res frame ----
            frame = env.render()          # (H, W, 3) uint8 RGB

            is_success = is_success or bool(info.get('success', False))
            hud_color  = (0, 220, 0) if is_success else (255, 80, 0)
            cv2.putText(frame,
                        f"step {step:3d}   reward {total_reward:.1f}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame,
                        "SUCCESS" if is_success else "running",
                        (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        hud_color, 2, cv2.LINE_AA)

            frames.append(frame.copy())

            if display:
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imshow(window_name, bgr)
                key = cv2.waitKey(delay_ms)
                if key in (ord('q'), 27):     # q or ESC → quit
                    raise KeyboardInterrupt("User quit")

            if done or is_success:
                break

        if done or is_success:
            break

    return is_success, total_reward, frames


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained FlowPolicy checkpoint")
    p.add_argument('--config',      required=True,
                   help="YAML used at training time (e.g. config/metaworld_drawer_open_v3.yaml)")
    p.add_argument('--ckpt',        default=None,
                   help="'latest' (default), 'best', or a full path to a .ckpt file")
    p.add_argument('--episodes',    type=int,   default=10,
                   help="Number of eval episodes (default 10)")
    p.add_argument('--max_steps',   type=int,   default=200,
                   help="Max env steps per episode (default 200)")
    p.add_argument('--render_size', type=int,   default=480,
                   help="Video frame resolution in pixels, square (default 480)")
    p.add_argument('--fps',         type=int,   default=15,
                   help="Video FPS (default 15)")
    p.add_argument('--device',      default='cuda',
                   help="Torch device (default cuda)")
    p.add_argument('--seed',        type=int,   default=0,
                   help="Base random seed (default 0)")
    p.add_argument('--output_dir',  default=None,
                   help="Directory for saved videos (default: <training_output>/eval_videos/)")
    p.add_argument('--no_display',  action='store_true',
                   help="Disable live CV2 window (headless mode)")
    p.add_argument('--delay_ms',    type=int,   default=1,
                   help="cv2.waitKey delay ms — increase to slow live display (default 1)")
    p.add_argument('--camera',      default=None,
                   help="Override the camera name from the config")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    cfg = OmegaConf.load(args.config)

    task_name   = cfg.env_runner.task_name
    camera      = args.camera or cfg.env_runner.camera
    num_points  = int(cfg.env_runner.num_points)
    img_size    = int(cfg.env_runner.get('img_size', 84))
    n_obs_steps = int(cfg.n_obs_steps)
    n_act_steps = int(cfg.n_action_steps)
    device      = args.device

    # Resolve checkpoint path
    ckpt_path = resolve_ckpt_path(args.ckpt, cfg)

    # Output directory
    out_root = pathlib.Path(args.output_dir or
                            (pathlib.Path(cfg.paths.output_dir) / 'eval_videos'))
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir  = out_root / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Video dir  : {run_dir}")

    # Build policy
    policy = load_policy(ckpt_path, cfg, device)

    # Build env (render_size controls the video frame resolution)
    env = MetaWorldV3Env(
        task_name=task_name,
        camera=camera,
        num_points=num_points,
        img_size=img_size,
        render_size=args.render_size,
        max_episode_steps=args.max_steps,
        seed=args.seed,
    )
    print(f"[INFO] Task: {task_name}  |  Camera: {camera}  |  Episodes: {args.episodes}")

    # Live display window
    display  = not args.no_display
    win_name = "FlowPolicy Eval  (press q/ESC to quit)"
    if display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, args.render_size, args.render_size)

    # ---- Rollout loop ----
    results = []
    try:
        for ep in range(args.episodes):
            np.random.seed(args.seed + ep)
            random.seed(args.seed + ep)
            torch.manual_seed(args.seed + ep)

            print(f"  [Ep {ep+1:02d}/{args.episodes}] running ...", end='', flush=True)
            t0 = time.time()

            success, reward, frames = run_episode(
                env=env,
                policy=policy,
                n_obs_steps=n_obs_steps,
                n_action_steps=n_act_steps,
                max_steps=args.max_steps,
                device=device,
                display=display,
                window_name=win_name,
                delay_ms=args.delay_ms,
            )

            elapsed = time.time() - t0
            tag     = "SUCCESS" if success else "FAIL   "
            print(f"  {tag}  reward={reward:.1f}  steps={len(frames)}  {elapsed:.1f}s")
            results.append({'ep': ep + 1, 'success': success,
                             'reward': reward, 'steps': len(frames)})

            # Save episode video
            if frames:
                H, W   = frames[0].shape[:2]
                vname  = f"ep{ep+1:02d}_{'success' if success else 'fail'}.mp4"
                vpath  = run_dir / vname
                writer = make_video_writer(vpath, args.fps, W, H)
                for fr in frames:
                    writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                writer.release()
                print(f"             saved {vname}")

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")
    finally:
        env.close()
        if display:
            cv2.destroyAllWindows()

    # ---- Summary ----
    if results:
        n   = len(results)
        sr  = sum(r['success'] for r in results) / n
        avg = sum(r['reward']  for r in results) / n

        print(f"\n{'─'*52}")
        print(f"  Episodes evaluated : {n}")
        print(f"  Success rate       : {sr*100:.1f}%  "
              f"({sum(r['success'] for r in results)}/{n})")
        print(f"  Avg reward         : {avg:.3f}")
        print(f"  Videos saved to    : {run_dir}")
        print(f"{'─'*52}")

        csv_path = run_dir / 'results.csv'
        with open(csv_path, 'w') as f:
            f.write("episode,success,reward,steps\n")
            for r in results:
                f.write(f"{r['ep']},{int(r['success'])},"
                        f"{r['reward']:.4f},{r['steps']}\n")
        print(f"  Results CSV        : {csv_path.name}")


if __name__ == '__main__':
    main()
