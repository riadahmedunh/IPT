#!/usr/bin/env python3
"""
View and inspect Adroit HDF5 demo files.

Displays:
  - File summary (episodes, timesteps, shapes, cameras)
  - Per-episode stats (length, cumulative reward, success steps)
  - RGB image strip from a selected episode (one frame every N steps)
  - Side-by-side rollout video of an episode (saved as MP4 or played live)
  - Optional point cloud visualisation (open3d, if installed)

Usage:
  # Print summary only
  python view_adroit_demos.py demos/adroit_door/adroit_door_top_10demos.hdf5

  # Summary + image strip for episode 0
  python view_adroit_demos.py demos/adroit_door/adroit_door_top_10demos.hdf5 --episode 0

  # Save rollout video to file
  python view_adroit_demos.py demos/adroit_door/adroit_door_top_10demos.hdf5 \\
      --episode 0 --video rollout_ep0.mp4

  # Play live (requires display)
  python view_adroit_demos.py demos/adroit_door/adroit_door_top_10demos.hdf5 \\
      --episode 0 --play
"""

from __future__ import annotations

import argparse
import sys
import os
import numpy as np
import h5py


# ---------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------

def _list_episodes(f: h5py.File) -> list[str]:
    data = f["data"]
    return sorted(data.keys(), key=lambda k: int(k.split("_")[1]))


def _cameras(f: h5py.File, ep: str) -> list[str]:
    obs = f[f"data/{ep}/obs"]
    skip = {"state", "hand_joints"}
    return [k for k in obs.keys() if k not in skip]


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(hdf5_path: str) -> None:
    with h5py.File(hdf5_path, "r") as f:
        meta = f["meta"]
        print("=" * 60)
        print(f"  File   : {hdf5_path}")
        print(f"  Task   : {meta.attrs.get('task', '?')} ({meta.attrs.get('env_id', '?')})")
        print(f"  Demos  : {meta.attrs.get('num_demos_collected', '?')} collected "
              f"/ {meta.attrs.get('num_demos', '?')} requested")
        print(f"  Cameras (storage) : {list(meta.attrs.get('cameras', []))}")
        print(f"  Policy cameras    : {list(meta.attrs.get('policy_cameras', []))}")
        print(f"  Action repeat     : {meta.attrs.get('action_repeat', '?')}")
        print(f"  Image res         : {meta.attrs.get('img_height', '?')}x"
              f"{meta.attrs.get('img_width', '?')}")
        print(f"  Num points        : {meta.attrs.get('num_points', '?')}")
        print(f"  Seed              : {meta.attrs.get('seed', '?')}")
        print("=" * 60)

        episodes = _list_episodes(f)
        print(f"\n  {len(episodes)} episodes:\n")
        print(f"  {'ep':>4}  {'steps':>6}  {'reward':>8}  {'success_steps':>14}  {'success%':>9}")
        print(f"  {'-'*4}  {'-'*6}  {'-'*8}  {'-'*14}  {'-'*9}")

        total_steps = 0
        for ep in episodes:
            ep_grp  = f[f"data/{ep}"]
            actions = ep_grp["action"]
            T       = actions.shape[0]
            reward  = float(np.array(ep_grp["reward"]).sum())
            success = np.array(ep_grp["success"])
            n_succ  = int(success.sum())
            pct     = 100.0 * n_succ / T
            idx     = int(ep.split("_")[1])
            print(f"  {idx:>4}  {T:>6}  {reward:>8.2f}  {n_succ:>14}  {pct:>8.1f}%")
            total_steps += T

        print(f"\n  Total timesteps : {total_steps:,}")

        # Print shapes from first episode
        ep0 = episodes[0]
        print(f"\n  Array shapes (episode 0):")
        obs_grp = f[f"data/{ep0}/obs"]
        print(f"    obs/state       : {obs_grp['state'].shape}  {obs_grp['state'].dtype}")
        print(f"    obs/hand_joints : {obs_grp['hand_joints'].shape}  {obs_grp['hand_joints'].dtype}")
        for cam in _cameras(f, ep0):
            print(f"    obs/{cam}/rgb        : {obs_grp[cam]['rgb'].shape}  {obs_grp[cam]['rgb'].dtype}")
            print(f"    obs/{cam}/pointcloud : {obs_grp[cam]['pointcloud'].shape}  {obs_grp[cam]['pointcloud'].dtype}")
        print(f"    action          : {f[f'data/{ep0}/action'].shape}  {f[f'data/{ep0}/action'].dtype}")
        print(f"    reward          : {f[f'data/{ep0}/reward'].shape}")
        print(f"    success         : {f[f'data/{ep0}/success'].shape}")
        print("=" * 60)


# ---------------------------------------------------------------------------
# Image strip — one frame per N steps, all cameras as rows
# ---------------------------------------------------------------------------

def show_image_strip(hdf5_path: str, episode_idx: int, every: int = 10,
                     save_path: str | None = None) -> None:
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
    except ImportError:
        print("matplotlib not installed — skipping image strip")
        return

    with h5py.File(hdf5_path, "r") as f:
        episodes = _list_episodes(f)
        ep       = episodes[episode_idx]
        obs_grp  = f[f"data/{ep}/obs"]
        cams     = _cameras(f, ep)
        success  = np.array(f[f"data/{ep}/success"])
        T        = success.shape[0]

        frame_indices = list(range(0, T, every))
        n_frames = len(frame_indices)
        n_rows   = len(cams)

        fig, axes = plt.subplots(
            n_rows, n_frames,
            figsize=(max(n_frames * 1.5, 8), max(n_rows * 2, 3)),
            squeeze=False,
        )
        fig.suptitle(f"Episode {episode_idx} — {T} steps  (every {every} frames)\n"
                     f"File: {os.path.basename(hdf5_path)}", fontsize=10)

        for row, cam in enumerate(cams):
            rgbs = np.array(obs_grp[f"{cam}/rgb"])  # (T, H, W, 3)
            for col, fidx in enumerate(frame_indices):
                ax = axes[row][col]
                img = rgbs[fidx]
                succ_flag = success[fidx]
                ax.imshow(img)
                ax.set_title(f"t={fidx}\n{'✓' if succ_flag else ''}", fontsize=6)
                ax.axis("off")
                if col == 0:
                    ax.set_ylabel(cam, fontsize=8)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"[INFO] Image strip saved → {save_path}")
        else:
            plt.show()


# ---------------------------------------------------------------------------
# Rollout video — side-by-side cameras + reward / success overlay
# ---------------------------------------------------------------------------

def render_rollout_video(hdf5_path: str, episode_idx: int,
                         output_path: str | None = None,
                         play: bool = False,
                         fps: int = 10) -> None:
    try:
        import cv2
    except ImportError:
        print("opencv-python not installed — cannot render video")
        return

    with h5py.File(hdf5_path, "r") as f:
        episodes = _list_episodes(f)
        ep       = episodes[episode_idx]
        obs_grp  = f[f"data/{ep}/obs"]
        cams     = _cameras(f, ep)
        actions  = np.array(f[f"data/{ep}/action"])
        rewards  = np.array(f[f"data/{ep}/reward"])
        success  = np.array(f[f"data/{ep}/success"])
        T        = actions.shape[0]

        # Load all camera RGB arrays
        cam_frames: dict[str, np.ndarray] = {}
        for cam in cams:
            cam_frames[cam] = np.array(obs_grp[f"{cam}/rgb"])  # (T, H, W, 3)

        H, W = list(cam_frames.values())[0].shape[1:3]

        # Panel dimensions
        PANEL_W   = 256
        PANEL_H   = int(PANEL_W * H / W)
        INFO_H    = 80
        frame_w   = PANEL_W * len(cams)
        frame_h   = PANEL_H + INFO_H

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

        win_name = f"Adroit Demo - Ep {episode_idx}"
        if play:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

        cumulative_reward = 0.0

        for t in range(T):
            cumulative_reward += rewards[t]

            # Build camera panels
            panels = []
            for cam in cams:
                img = cam_frames[cam][t]  # (H, W, 3) RGB uint8
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                img_bgr = cv2.resize(img_bgr, (PANEL_W, PANEL_H))
                # Camera label
                cv2.putText(img_bgr, cam, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (255, 255, 0), 1, cv2.LINE_AA)
                panels.append(img_bgr)

            top = np.concatenate(panels, axis=1)  # (PANEL_H, frame_w, 3)

            # Info bar
            info = np.zeros((INFO_H, frame_w, 3), dtype=np.uint8)
            succ_color = (0, 220, 80) if success[t] else (180, 180, 180)
            cv2.putText(info,
                        f"Ep {episode_idx}  t={t}/{T-1}  "
                        f"reward={rewards[t]:+.3f}  cumR={cumulative_reward:.2f}  "
                        f"success={'YES' if success[t] else 'no'}",
                        (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, succ_color, 1, cv2.LINE_AA)

            # Reward bar (green fill proportional to cumulative reward)
            max_r = float(np.abs(rewards).max()) * T or 1.0
            bar_w = int(PANEL_W * min(abs(cumulative_reward) / max_r, 1.0))
            bar_color = (0, 200, 80) if cumulative_reward >= 0 else (40, 40, 200)
            cv2.rectangle(info, (6, 36), (6 + bar_w, 56), bar_color, -1)
            cv2.rectangle(info, (6, 36), (6 + PANEL_W, 56), (120, 120, 120), 1)
            cv2.putText(info, "cumR", (8, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)

            # Action vector (mini bar chart — first 8 dims)
            a = actions[t]
            n_disp = min(len(a), 16)
            bar_slot = (frame_w - 12) // n_disp
            for i in range(n_disp):
                bh = int(abs(a[i]) * 20)
                bx = 6 + i * bar_slot
                bc = (80, 180, 255) if a[i] >= 0 else (80, 80, 255)
                cv2.rectangle(info, (bx, 72 - bh), (bx + bar_slot - 1, 72), bc, -1)

            frame = np.concatenate([top, info], axis=0)

            if writer:
                writer.write(frame)
            if play:
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(int(1000 / fps)) & 0xFF
                if key in (ord("q"), 27):
                    print("[INFO] Playback stopped.")
                    break

        if writer:
            writer.release()
            print(f"[INFO] Video saved → {output_path}")
        if play:
            cv2.waitKey(0)
            cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Point cloud viewer (optional — requires open3d)
# ---------------------------------------------------------------------------

def show_pointcloud(hdf5_path: str, episode_idx: int, frame_idx: int = 0) -> None:
    try:
        import open3d as o3d
    except ImportError:
        print("open3d not installed — skipping point cloud viewer")
        return

    with h5py.File(hdf5_path, "r") as f:
        episodes = _list_episodes(f)
        ep       = episodes[episode_idx]
        obs_grp  = f[f"data/{ep}/obs"]
        cams     = _cameras(f, ep)
        cam      = cams[0]  # use first camera
        pc       = np.array(obs_grp[f"{cam}/pointcloud"])[frame_idx]  # (N, 6)

    xyz = pc[:, :3].astype(np.float64)
    rgb = (pc[:, 3:6] / 255.0).astype(np.float64)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)

    print(f"[INFO] Point cloud — ep={episode_idx} t={frame_idx}  "
          f"N={xyz.shape[0]}  cam={cam}")
    o3d.visualization.draw_geometries([pcd],
        window_name=f"Adroit point cloud — ep {episode_idx} t {frame_idx}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect Adroit HDF5 demo files.")
    p.add_argument("hdf5", help="Path to .hdf5 demo file.")
    p.add_argument("--episode",  "-e", type=int, default=None,
                   help="Episode index to visualise (default: summary only).")
    p.add_argument("--every",         type=int, default=10,
                   help="Image strip: show one frame every N steps (default 10).")
    p.add_argument("--strip",         action="store_true",
                   help="Show/save image strip (requires matplotlib).")
    p.add_argument("--strip-out",     default=None,
                   help="Save image strip to this path instead of displaying.")
    p.add_argument("--video",         default=None,
                   help="Save rollout video to this .mp4 path.")
    p.add_argument("--play",          action="store_true",
                   help="Play rollout live in a cv2 window.")
    p.add_argument("--fps",           type=int, default=10,
                   help="Playback / video FPS (default 10).")
    p.add_argument("--peek",          default=None,
                   help="Save a PNG image strip of the episode (uses matplotlib, works headless). "
                        "Example: --peek peek.png")
    p.add_argument("--pointcloud",    action="store_true",
                   help="Show point cloud at --frame (requires open3d).")
    p.add_argument("--frame",         type=int, default=0,
                   help="Frame index for --pointcloud view (default 0).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.hdf5):
        print(f"ERROR: file not found: {args.hdf5}")
        sys.exit(1)

    print_summary(args.hdf5)

    if args.episode is None:
        return

    if args.peek:
        show_image_strip(args.hdf5, args.episode, every=args.every,
                         save_path=args.peek)

    if args.strip or args.strip_out:
        show_image_strip(args.hdf5, args.episode, every=args.every,
                         save_path=args.strip_out)

    if args.video or args.play:
        render_rollout_video(args.hdf5, args.episode,
                             output_path=args.video,
                             play=args.play,
                             fps=args.fps)

    if args.pointcloud:
        show_pointcloud(args.hdf5, args.episode, frame_idx=args.frame)

    # If episode specified but no action flags, default to image strip display
    if not args.strip and not args.strip_out and not args.video and not args.play and not args.pointcloud:
        show_image_strip(args.hdf5, args.episode, every=args.every)


if __name__ == "__main__":
    main()
