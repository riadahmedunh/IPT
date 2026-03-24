#!/usr/bin/env python3
"""
Visualize point clouds stored in a Zarr demo store.

Reads data/point_cloud (or any named PC array) and data/episode_ends from
a Zarr file produced by create_zarr.py, then displays each timestep
interactively using matplotlib 3-D scatter or Open3D (auto-detected).

Usage:
  # Interactive: step through timesteps with keyboard
  python visualize_zarr_pc.py --zarr zarr/metaworld_drawer-open-v3.zarr

  # Specific episode and timestep
  python visualize_zarr_pc.py --zarr zarr/metaworld_drawer-open-v3.zarr --episode 2 --timestep 10

  # Choose which PC array to visualize (default: point_cloud)
  python visualize_zarr_pc.py --zarr zarr/adroit_hammer.zarr --key point_cloud

  # Save a single frame as PNG instead of displaying it
  python visualize_zarr_pc.py --zarr zarr/metaworld_drawer-open-v3.zarr --save frame.png

  # List available arrays
  python visualize_zarr_pc.py --zarr zarr/metaworld_drawer-open-v3.zarr --info
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import zarr


# ---------------------------------------------------------------------------
# Backend detection: prefer Open3D, fall back to matplotlib
# ---------------------------------------------------------------------------

def _have_open3d() -> bool:
    try:
        import open3d  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Zarr helpers
# ---------------------------------------------------------------------------

def load_zarr(zarr_path: str):
    return zarr.open(zarr_path, mode='r')


def get_episode_bounds(root) -> list[tuple[int, int]]:
    """Return list of (start, end) index pairs per episode."""
    ends   = np.array(root['meta/episode_ends'])
    starts = np.concatenate([[0], ends[:-1]])
    return list(zip(starts.tolist(), ends.tolist()))


def print_info(root) -> None:
    meta = root['meta']
    print("\n=== Meta ===")
    for k, v in meta.attrs.items():
        if k != 'config':   # skip verbose config blob
            print(f"  {k}: {v}")

    bounds = get_episode_bounds(root)
    print(f"\n=== Data arrays ===")
    for k in root['data'].keys():
        arr = root[f'data/{k}']
        print(f"  {k}: {list(arr.shape)}  {arr.dtype}")

    print(f"\n=== Episodes: {len(bounds)} ===")
    for i, (s, e) in enumerate(bounds):
        print(f"  episode_{i}: steps [{s}, {e})  T={e - s}")
    print()


def load_episode_pc(root, pc_key: str, episode: int) -> np.ndarray:
    """Return (T, N, 6) float32 point cloud for one episode."""
    bounds = get_episode_bounds(root)
    s, e   = bounds[episode]
    return np.array(root[f'data/{pc_key}'][s:e])  # (T, N, 6)


# ---------------------------------------------------------------------------
# Open3D renderer
# ---------------------------------------------------------------------------

def _update_pcd(pcd, pc: np.ndarray) -> None:
    """Update an Open3D PointCloud in-place from a (N, 6) frame."""
    import open3d as o3d
    pts  = pc[:, :3].astype(np.float64)
    cols = pc[:, 3:6].astype(np.float64)
    if cols.max() > 1.01:
        cols = cols / 255.0
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(cols)


def _show_o3d(
    root,
    pc_key: str,
    start_episode: int,
    n_eps: int,
    fps: float,
    auto_next: bool,
) -> None:
    import open3d as o3d
    import time

    state = {
        'episode':  start_episode,
        'pc_seq':   None,          # loaded lazily per episode
        't':        0,
        'paused':   False,
        'done':     False,         # set True to exit the window loop
    }

    def _load_episode(ep: int):
        print(f"  Loading episode {ep} ...")
        state['pc_seq'] = load_episode_pc(root, pc_key, ep)
        state['t']      = 0
        state['episode'] = ep
        T = state['pc_seq'].shape[0]
        print(f"  episode {ep}: {T} frames.  "
              f"[Space] pause/resume  [N] next  [P] prev  [Q] quit")

    _load_episode(start_episode)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="Zarr Point Cloud", width=1024, height=768)

    pcd = o3d.geometry.PointCloud()
    _update_pcd(pcd, state['pc_seq'][0])
    vis.add_geometry(pcd)

    def toggle_pause(_vis):
        state['paused'] = not state['paused']

    def go_next(_vis):
        ep = state['episode'] + 1
        if ep >= n_eps:
            print("  Last episode reached.")
            return
        _load_episode(ep)
        _update_pcd(pcd, state['pc_seq'][0])
        vis.update_geometry(pcd)
        vis.get_view_control()  # keep camera

    def go_prev(_vis):
        ep = state['episode'] - 1
        if ep < 0:
            print("  Already at first episode.")
            return
        _load_episode(ep)
        _update_pcd(pcd, state['pc_seq'][0])
        vis.update_geometry(pcd)

    def quit_cb(_vis):
        state['done'] = True

    vis.register_key_callback(ord(' '), toggle_pause)
    vis.register_key_callback(ord('N'), go_next)
    vis.register_key_callback(ord('P'), go_prev)
    vis.register_key_callback(ord('Q'), quit_cb)

    delay = 1.0 / fps
    while vis.poll_events() and not state['done']:
        if not state['paused']:
            pc_seq   = state['pc_seq']
            t        = state['t']
            N_frames = pc_seq.shape[0]

            _update_pcd(pcd, pc_seq[t])
            vis.update_geometry(pcd)

            next_t = t + 1
            if next_t >= N_frames:
                # End of episode
                if auto_next:
                    ep = state['episode'] + 1
                    if ep < n_eps:
                        _load_episode(ep)
                        _update_pcd(pcd, state['pc_seq'][0])
                        vis.update_geometry(pcd)
                    else:
                        print("  All episodes done.")
                        state['paused'] = True
                else:
                    state['paused'] = True   # pause at last frame
                    print(f"  Episode {state['episode']} finished. "
                          f"Press [N] for next, [Space] to replay, [Q] to quit.")
            else:
                state['t'] = next_t

        vis.update_renderer()
        time.sleep(delay)

    vis.destroy_window()


# ---------------------------------------------------------------------------
# Matplotlib renderer
# ---------------------------------------------------------------------------

def _show_mpl_single(pc: np.ndarray, title: str, save_path: str | None) -> None:
    """Show or save a single (N, 6) point cloud frame with matplotlib."""
    import matplotlib
    if save_path is None:
        matplotlib.use('TkAgg') if _try_tk() else matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    xyz  = pc[:, :3]
    cols = pc[:, 3:6].astype(np.float32)
    if cols.max() > 1.01:
        cols = cols / 255.0

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2],
               c=cols, s=1, depthshade=True)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close()


def _show_mpl_interactive(pc_seq: np.ndarray, episode: int) -> None:
    """Step through frames with Left/Right arrow keys."""
    import matplotlib
    matplotlib.use('TkAgg') if _try_tk() else None
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    N_frames = pc_seq.shape[0]
    state    = {'t': 0}

    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')
    fig.suptitle(f"Episode {episode} — use ←/→ arrows  |  Q to quit", fontsize=10)

    def _draw(t: int):
        ax.cla()
        pc   = pc_seq[t]
        xyz  = pc[:, :3]
        cols = pc[:, 3:6].astype(np.float32)
        if cols.max() > 1.01:
            cols = cols / 255.0
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2],
                   c=cols, s=1, depthshade=True)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f"t = {t} / {N_frames - 1}")
        fig.canvas.draw_idle()

    def _on_key(event):
        t = state['t']
        if event.key == 'right':
            state['t'] = min(t + 1, N_frames - 1)
        elif event.key == 'left':
            state['t'] = max(t - 1, 0)
        elif event.key in ('q', 'Q', 'escape'):
            plt.close(fig)
            return
        _draw(state['t'])

    fig.canvas.mpl_connect('key_press_event', _on_key)
    _draw(0)
    print(f"  matplotlib: episode {episode}, {N_frames} frames. "
          f"Use ←/→ arrows to step, Q to quit.")
    plt.show()


def _try_tk() -> bool:
    try:
        import tkinter  # noqa: F401
        return True
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Visualize point clouds from a Zarr demo store."
    )
    p.add_argument('--zarr',     required=True,
                   help='Path to the Zarr store produced by create_zarr.py.')
    p.add_argument('--key',      default='point_cloud',
                   help='Name of the point cloud array under data/ (default: point_cloud).')
    p.add_argument('--episode',  type=int, default=0,
                   help='Episode index to visualize (default: 0).')
    p.add_argument('--timestep', type=int, default=None,
                   help='Single timestep to show. Omit for interactive mode.')
    p.add_argument('--fps',      type=float, default=10.0,
                   help='Playback speed for Open3D mode (default: 10).')
    p.add_argument('--save',     default=None,
                   help='Save a single frame as PNG instead of displaying.')
    p.add_argument('--info',       action='store_true',
                   help='Print Zarr metadata and exit.')
    p.add_argument('--backend',    choices=['auto', 'open3d', 'matplotlib'],
                   default='auto',
                   help='Visualization backend (default: auto).')
    p.add_argument('--auto_next',  action='store_true',
                   help='Automatically advance to the next episode when one finishes (Open3D only).')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    root = load_zarr(args.zarr)

    if args.info:
        print_info(root)
        return

    # Validate key
    if args.key not in root['data']:
        available = list(root['data'].keys())
        print(f"[ERROR] Key '{args.key}' not found in data/. Available: {available}")
        sys.exit(1)

    # Validate episode index
    bounds  = get_episode_bounds(root)
    n_eps   = len(bounds)
    if args.episode >= n_eps:
        print(f"[ERROR] Episode {args.episode} out of range (file has {n_eps} episodes).")
        sys.exit(1)

    # Single-frame mode (--timestep or --save) — load just that episode
    if args.timestep is not None or args.save is not None:
        pc_seq = load_episode_pc(root, args.key, args.episode)
        T      = pc_seq.shape[0]
        t      = args.timestep if args.timestep is not None else 0
        t      = max(0, min(t, T - 1))
        title  = f"Zarr: {args.zarr}  |  episode {args.episode}  |  t={t}"
        _show_mpl_single(pc_seq[t], title, args.save)
        return

    # Interactive mode — choose backend
    use_o3d = (args.backend == 'open3d') or \
              (args.backend == 'auto' and _have_open3d())

    if use_o3d:
        _show_o3d(root, args.key, args.episode, n_eps, args.fps, args.auto_next)
    else:
        if args.backend == 'open3d':
            print("[WARN] open3d not installed, falling back to matplotlib.")
        pc_seq = load_episode_pc(root, args.key, args.episode)
        print(f"  shape: {list(pc_seq.shape)}  dtype: {pc_seq.dtype}")
        _show_mpl_interactive(pc_seq, args.episode)


if __name__ == '__main__':
    main()
