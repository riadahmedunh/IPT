#!/usr/bin/env python3
"""
Render videos from saved Adroit HDF5 demo files.

Each output video shows — side by side for every timestep:
  • RGB frame(s) from every saved camera (upscaled for visibility)
  • Point cloud scatter rendered as a top-down XY projection
  • Reward / success overlay

Usage:
  # All episodes, all cameras
  python render_adroit_demos.py --file demos/adroit_hammer/adroit_hammer_top_2demos.hdf5

  # Specific episodes
  python render_adroit_demos.py --file ... --episodes 0 1

  # One video per episode (default), or one combined video
  python render_adroit_demos.py --file ... --combined

  # Custom output directory and fps
  python render_adroit_demos.py --file ... --out_dir videos/ --fps 30

  # Print dataset info only
  python render_adroit_demos.py --file ... --info
"""

from __future__ import annotations

import argparse
import os

import cv2
import h5py
import numpy as np


# ---------------------------------------------------------------------------
# Point-cloud projection helper
# ---------------------------------------------------------------------------

def _render_pointcloud_topdown(
    pc: np.ndarray,
    canvas_size: int,
    margin: float = 0.05,
) -> np.ndarray:
    """Render a (N,6) point cloud as a top-down XY scatter → (H,W,3) uint8."""
    img = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    if len(pc) == 0:
        return img

    x = pc[:, 0]
    y = pc[:, 1]
    rgb = pc[:, 3:6].astype(np.float32)
    # Normalise rgb to [0,255] regardless of whether stored as [0,1] or [0,255]
    if rgb.max() <= 1.01:
        rgb = (rgb * 255).clip(0, 255)

    # Map world XY → pixel
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    pad  = span * margin

    def to_px(v, v_min):
        return ((v - v_min + pad) / (span + 2 * pad) * (canvas_size - 1)).astype(int)

    px = to_px(x, x_min).clip(0, canvas_size - 1)
    py = (canvas_size - 1 - to_px(y, y_min)).clip(0, canvas_size - 1)  # flip Y

    for i in range(len(px)):
        cv2.circle(img, (px[i], py[i]), 1,
                   (int(rgb[i, 2]), int(rgb[i, 1]), int(rgb[i, 0])), -1)  # BGR

    return img


def _render_pointcloud_side(
    pc: np.ndarray,
    canvas_size: int,
    margin: float = 0.05,
) -> np.ndarray:
    """Render a (N,6) point cloud as a YZ side-view scatter → (H,W,3) uint8."""
    img = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    if len(pc) == 0:
        return img

    x = pc[:, 1]   # Y world → horizontal axis
    y = pc[:, 2]   # Z world → vertical axis
    rgb = pc[:, 3:6].astype(np.float32)
    if rgb.max() <= 1.01:
        rgb = (rgb * 255).clip(0, 255)

    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    pad  = span * margin

    def to_px(v, v_min):
        return ((v - v_min + pad) / (span + 2 * pad) * (canvas_size - 1)).astype(int)

    px = to_px(x, x_min).clip(0, canvas_size - 1)
    py = (canvas_size - 1 - to_px(y, y_min)).clip(0, canvas_size - 1)

    for i in range(len(px)):
        cv2.circle(img, (px[i], py[i]), 1,
                   (int(rgb[i, 2]), int(rgb[i, 1]), int(rgb[i, 0])), -1)

    return img


# ---------------------------------------------------------------------------
# Text / overlay helpers
# ---------------------------------------------------------------------------

def _put_label(img: np.ndarray, text: str, pos=(4, 14), scale=0.4,
               color=(255, 255, 255)) -> np.ndarray:
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 1, cv2.LINE_AA)
    return img


def _make_panel(img_bgr: np.ndarray, label: str, size: int) -> np.ndarray:
    """Resize to square and add a label banner."""
    panel = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_NEAREST)
    _put_label(panel, label)
    return panel


# ---------------------------------------------------------------------------
# Core frame builder
# ---------------------------------------------------------------------------

def build_frame(
    t: int,
    ep_data: dict,
    cameras: list[str],
    panel_size: int,
    reward: float,
    success: bool,
    cumulative_reward: float,
) -> np.ndarray:
    """Build one composite video frame for timestep t."""
    panels = []

    # --- camera RGB panels ---
    for cam in cameras:
        key = f"{cam}_rgb"
        if key in ep_data:
            rgb = ep_data[key][t]                           # (H, W, 3) uint8
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            p   = _make_panel(bgr, f"cam: {cam}  t={t}", panel_size)
            panels.append(p)

    # --- point cloud top-down projection ---
    for cam in cameras:
        key = f"{cam}_pc"
        if key in ep_data:
            pc  = ep_data[key][t]                           # (N, 6)
            img = _render_pointcloud_topdown(pc, panel_size)
            _put_label(img, f"PC top-down  t={t}")
            panels.append(img)

    # --- point cloud side view ---
    for cam in cameras:
        key = f"{cam}_pc"
        if key in ep_data:
            pc  = ep_data[key][t]
            img = _render_pointcloud_side(pc, panel_size)
            _put_label(img, "PC side (YZ)")
            panels.append(img)

    # Stitch horizontally
    frame = np.concatenate(panels, axis=1)

    # Reward / success bar at bottom
    bar_h   = 24
    bar     = np.zeros((bar_h, frame.shape[1], 3), dtype=np.uint8)
    status  = f"reward={reward:.3f}  cumulative={cumulative_reward:.2f}"
    if success:
        status += "  [GOAL ACHIEVED]"
        bar[:] = (0, 100, 0)   # green tint
    cv2.putText(bar, status, (6, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)

    return np.concatenate([frame, bar], axis=0)


# ---------------------------------------------------------------------------
# Episode loader
# ---------------------------------------------------------------------------

def load_episode(hf: h5py.File, ep_idx: int) -> tuple[dict, list[str]]:
    grp = hf[f"data/episode_{ep_idx}"]
    ep  = {
        "reward":  grp["reward"][:],
        "success": grp["success"][:],
    }
    cameras   = []
    obs_group = grp["obs"]
    for cam in obs_group.keys():
        if isinstance(obs_group[cam], h5py.Group):
            cameras.append(cam)
            ep[f"{cam}_rgb"] = obs_group[cam]["rgb"][:]
            ep[f"{cam}_pc"]  = obs_group[cam]["pointcloud"][:]
    return ep, cameras


# ---------------------------------------------------------------------------
# Video writer for one episode
# ---------------------------------------------------------------------------

def render_episode(
    ep_data:  dict,
    cameras:  list[str],
    out_path: str,
    fps:      int,
    panel_size: int,
    ep_idx:   int,
    task:     str,
) -> None:
    T           = len(ep_data["reward"])
    dummy_frame = build_frame(0, ep_data, cameras, panel_size,
                              0.0, False, 0.0)
    h, w        = dummy_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    cumulative = 0.0
    for t in range(T):
        r       = float(ep_data["reward"][t])
        s       = bool(ep_data["success"][t])
        cumulative += r
        frame   = build_frame(t, ep_data, cameras, panel_size, r, s, cumulative)
        writer.write(frame)

    writer.release()
    n_success = int(ep_data["success"].sum())
    print(f"  episode_{ep_idx}: {T} steps, {n_success} goal steps, "
          f"cumR={cumulative:.2f} → {out_path}")


# ---------------------------------------------------------------------------
# Info printer
# ---------------------------------------------------------------------------

def print_info(hf: h5py.File) -> None:
    meta = dict(hf["meta"].attrs)
    print("\n=== Meta ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")

    n_eps = sum(1 for k in hf.get("data", {}) if k.startswith("episode_"))
    print(f"\n=== Episodes: {n_eps} ===")
    for i in range(n_eps):
        grp     = hf[f"data/episode_{i}"]
        T       = grp["reward"].shape[0]
        n_goal  = int(grp["success"][:].sum())
        cum_r   = float(grp["reward"][:].sum())
        cameras = [c for c in grp["obs"].keys()
                   if isinstance(grp["obs"][c], h5py.Group)]
        rgb_shape = grp[f"obs/{cameras[0]}/rgb"].shape if cameras else "N/A"
        pc_shape  = grp[f"obs/{cameras[0]}/pointcloud"].shape if cameras else "N/A"
        print(f"  episode_{i}: T={T}  goal_steps={n_goal}  cumR={cum_r:.2f}"
              f"  cameras={cameras}  rgb={rgb_shape}  pc={pc_shape}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render videos from Adroit HDF5 demo files."
    )
    p.add_argument("--file", required=True,
                   help="Path to the HDF5 file.")
    p.add_argument("--episodes", nargs="+", type=int, default=None,
                   help="Episode indices to render. Default: all.")
    p.add_argument("--out_dir", default=None,
                   help="Output directory. Default: same folder as --file.")
    p.add_argument("--fps",  type=int, default=20,
                   help="Video frame rate (default: 20).")
    p.add_argument("--panel_size", type=int, default=256,
                   help="Pixel size of each square panel (default: 256).")
    p.add_argument("--combined", action="store_true",
                   help="Write one combined video with all episodes concatenated.")
    p.add_argument("--info", action="store_true",
                   help="Print dataset info and exit.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with h5py.File(args.file, "r") as hf:
        if args.info:
            print_info(hf)
            return

        meta  = dict(hf["meta"].attrs)
        task  = str(meta.get("task", "unknown"))
        n_eps = sum(1 for k in hf.get("data", {}) if k.startswith("episode_"))

        episodes = args.episodes if args.episodes is not None else list(range(n_eps))
        out_dir  = args.out_dir or os.path.dirname(os.path.abspath(args.file))
        os.makedirs(out_dir, exist_ok=True)

        stem = os.path.splitext(os.path.basename(args.file))[0]

        print(f"[INFO] Task: {task}  |  episodes to render: {episodes}")
        print(f"[INFO] Output dir: {out_dir}")

        if args.combined:
            # ---- single combined video ----
            out_path   = os.path.join(out_dir, f"{stem}_all_episodes.mp4")
            writer     = None
            fourcc     = cv2.VideoWriter_fourcc(*"mp4v")

            for ep_idx in episodes:
                ep_data, cameras = load_episode(hf, ep_idx)
                T       = len(ep_data["reward"])
                cumulative = 0.0
                for t in range(T):
                    r  = float(ep_data["reward"][t])
                    s  = bool(ep_data["success"][t])
                    cumulative += r
                    frame = build_frame(t, ep_data, cameras,
                                        args.panel_size, r, s, cumulative)
                    # Add episode banner
                    banner = np.zeros((20, frame.shape[1], 3), dtype=np.uint8)
                    cv2.putText(banner, f"Episode {ep_idx}  |  {task}",
                                (6, 14), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, (200, 200, 200), 1, cv2.LINE_AA)
                    frame = np.concatenate([banner, frame], axis=0)

                    if writer is None:
                        h_, w_ = frame.shape[:2]
                        writer = cv2.VideoWriter(out_path, fourcc,
                                                 args.fps, (w_, h_))
                    writer.write(frame)

            if writer:
                writer.release()
                print(f"\n[INFO] Combined video → {out_path}")

        else:
            # ---- one video per episode ----
            for ep_idx in episodes:
                ep_data, cameras = load_episode(hf, ep_idx)
                out_path = os.path.join(
                    out_dir, f"{stem}_episode_{ep_idx}.mp4"
                )
                render_episode(
                    ep_data, cameras, out_path,
                    args.fps, args.panel_size, ep_idx, task,
                )

        print("[INFO] Done.")


if __name__ == "__main__":
    main()
