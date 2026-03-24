#!/usr/bin/env python3
"""
Generic HDF5 → Zarr converter driven by YAML config files.

Each environment's HDF5 layout is described in a small YAML file under config/.
The converter reads the YAML, iterates over all episodes in the HDF5, extracts
state vectors and point clouds according to the spec, and writes a Zarr store
with the layout expected by the policy-training code:

    zarr_root/
    ├── data/
    │   ├── agent_pos          (N_total, robot_state_dim) float32  (robot state only)
    │   ├── point_cloud        (N_total, num_pts, 6)      float32  (one array per pc spec)
    │   ├── <other_pc_name>    (N_total, num_pts, 6)      float32
    │   └── action             (N_total, act_dim)         float32
    └── meta/
        ├── episode_ends       (num_episodes,)        int64
        └── attrs: task, num_episodes, total_timesteps, num_points, config

Shape validation
────────────────
  Every HDF5 dataset declared in the YAML must have a `shape` field giving the
  per-timestep shape (T axis excluded).  The converter validates the actual
  HDF5 dataset shape against this value *before* processing any episodes, and
  raises a descriptive error on mismatch.  Set `shape: null` to skip validation
  for a specific entry (e.g. unknown action dim, variable-length per-step data).

Supported environments and their config files
─────────────────────────────────────────────
  config/adroit_door.yaml          Adroit Hand – door
  config/adroit_hammer.yaml        Adroit Hand – hammer
  config/adroit_pen.yaml           Adroit Hand – pen
  config/adroit_relocate.yaml      Adroit Hand – relocate
  config/metaworld.yaml            MetaWorld (all tasks, pass --task to override name)
  config/dexart_faucet.yaml        DexArt – faucet
  config/dexart_bucket.yaml        DexArt – bucket
  config/dexart_toilet.yaml        DexArt – toilet
  config/robosuite.yaml            Robosuite dual-view RGB-D (stacking cups)

Usage
─────
  python create_zarr.py \\
      --config config/adroit_hammer.yaml \\
      --hdf5   IPT_3d/env/adroit/demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 \\
      --output zarr/adroit_hammer.zarr

  # override task name (useful for MetaWorld)
  python create_zarr.py \\
      --config config/metaworld.yaml \\
      --hdf5   demos/pick-place-v3.hdf5 \\
      --output zarr/metaworld_pick_place.zarr \\
      --task   pick-place-v3

  # process only first N episodes
  python create_zarr.py --config config/adroit_hammer.yaml \\
      --hdf5 demos/hammer.hdf5 --output zarr/hammer_small.zarr --limit 10
"""

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import yaml
import zarr
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Utility: voxel-grid point-cloud downsampling
# ---------------------------------------------------------------------------

def voxel_grid_sampling(points: np.ndarray, num_samples: int) -> np.ndarray:
    """Fast, fully-vectorised voxel-grid downsampling.  Returns indices.

    Deterministic: selects the first point (lowest original index) in each
    occupied voxel, then pads from the remaining points if the voxel count
    falls short of *num_samples*.

    Args:
        points:      (N, 3) XYZ coordinates.
        num_samples: Desired number of output points.

    Returns:
        (num_samples,) int32 index array into *points*.
    """
    N = len(points)
    if N <= num_samples:
        return np.arange(N)

    pts_min = points.min(axis=0)
    pts_max = points.max(axis=0)
    bbox    = pts_max - pts_min + 1e-6

    voxel_size = np.cbrt(bbox.prod() / num_samples)
    if voxel_size < 1e-6:
        voxel_size = bbox.max() / np.cbrt(num_samples)

    vi   = np.floor((points - pts_min) / voxel_size).astype(np.int64)
    keys = vi[:, 0] * 73856093 + vi[:, 1] * 19349663 + vi[:, 2] * 83492791
    _, first = np.unique(keys, return_index=True)
    first = np.sort(first)

    if len(first) >= num_samples:
        return first[:num_samples].astype(np.int32)

    # Pad: pick uniformly from points not already selected
    mask  = np.ones(N, dtype=bool)
    mask[first] = False
    extra       = np.where(mask)[0]
    needed      = num_samples - len(first)
    step        = max(1, len(extra) // needed)
    additional  = extra[::step][:needed]
    return np.concatenate([first, additional])[:num_samples].astype(np.int32)


def _resample_pc(arr: np.ndarray, N: int) -> np.ndarray:
    """Downsample or zero-pad a (M, 6) point cloud to exactly (N, 6)."""
    M   = arr.shape[0]
    out = np.zeros((N, 6), dtype=np.float32)
    if M == 0:
        return out
    if M >= N:
        idx    = voxel_grid_sampling(arr[:, :3], N)
        out[:] = arr[idx]
    else:
        out[:M] = arr
    return out


# ---------------------------------------------------------------------------
# Generic HDF5 → Zarr converter
# ---------------------------------------------------------------------------

class GenericHDF5ToZarrConverter:
    """Converts any HDF5 demo file to Zarr, driven by a YAML config dict."""

    def __init__(self, cfg: dict, hdf5_path: str):
        self.cfg       = cfg
        self.hdf5_path = hdf5_path
        self.num_pts   = cfg['output']['num_points']
        self.obs_cfg   = cfg['hdf5']['observations']
        # Validate that config uses 'agent_pos', not the old 'state' key
        if 'state' in self.obs_cfg:
            raise KeyError(
                "Config uses deprecated key 'state' under observations. "
                "Rename it to 'agent_pos' to use robot-only state."
            )

    # ------------------------------------------------------------------
    # Camera path resolution  ({camera} placeholder support)
    # ------------------------------------------------------------------

    def _resolve_camera_paths(self, f: h5py.File, first_ep_path: str) -> None:
        """Replace {camera} placeholder in point cloud paths with the actual
        camera name found in the HDF5 file.

        The camera is looked up in order:
          1. meta.attrs['cameras'][0]  (saved by generate_metaworld_demos.py)
          2. First sub-group of obs/ in the first episode that contains 'pointcloud'
        """
        for pc_spec in self.obs_cfg.get('point_clouds') or []:
            if '{camera}' not in pc_spec.get('path', ''):
                continue

            camera = None

            # 1. Try meta attrs
            if 'meta' in f and 'cameras' in f['meta'].attrs:
                cams = f['meta'].attrs['cameras']
                if len(cams) > 0:
                    camera = cams[0]

            # 2. Scan obs group for a sub-group containing 'pointcloud'
            if camera is None:
                ep_grp = f[first_ep_path]
                if 'obs' in ep_grp:
                    for key in ep_grp['obs'].keys():
                        if isinstance(ep_grp['obs'][key], h5py.Group) and \
                                'pointcloud' in ep_grp['obs'][key]:
                            camera = key
                            break

            if camera is None:
                raise KeyError(
                    f"Cannot resolve '{{camera}}' in path '{pc_spec['path']}': "
                    f"no camera found in meta.attrs or obs/ group."
                )

            resolved = pc_spec['path'].replace('{camera}', camera)
            print(f"  [camera] '{pc_spec['name']}' path resolved: {resolved}")
            pc_spec['path'] = resolved

    # ------------------------------------------------------------------
    # Episode discovery
    # ------------------------------------------------------------------

    def _list_episode_paths(self, f: h5py.File) -> list:
        """Return sorted list of absolute HDF5 paths to all episode groups."""
        ep_group = self.cfg['hdf5'].get('episode_group') or ''
        prefix   = self.cfg['hdf5']['episode_prefix']
        root     = f[ep_group] if ep_group else f
        keys     = sorted(
            [k for k in root.keys() if k.startswith(prefix)],
            key=lambda k: int(k.split('_')[-1]),
        )
        return [f"{ep_group}/{k}" if ep_group else k for k in keys]

    # ------------------------------------------------------------------
    # Shape validation  (runs once on first episode before main loop)
    # ------------------------------------------------------------------

    @staticmethod
    def _shape_mismatch_error(label: str, path: str,
                              expected: list, actual: list) -> None:
        raise ValueError(
            f"Shape mismatch for {label} '{path}':\n"
            f"  YAML declares shape {expected} (per timestep, T excluded)\n"
            f"  HDF5 dataset has   {actual} (per timestep, T excluded)\n"
            f"  Fix the 'shape' field in the YAML config to match the HDF5 data."
        )

    def _validate_shapes(self, f: h5py.File, first_ep_path: str) -> None:
        """Check all declared shapes against the first episode in the HDF5.

        Raises ValueError with a clear message if any shape does not match.
        Entries with shape: null are silently skipped.
        """
        ep_grp = f[first_ep_path]

        # --- agent_pos sources ---
        for spec in self.obs_cfg.get('agent_pos') or []:
            if spec.get('shape') is None:
                continue
            path = spec['path']
            if path not in ep_grp:
                raise KeyError(
                    f"agent_pos path '{path}' not found in episode group '{first_ep_path}'. "
                    f"Available keys: {list(ep_grp.keys())}"
                )
            actual   = list(ep_grp[path].shape[1:])
            expected = list(spec['shape'])
            if actual != expected:
                self._shape_mismatch_error('agent_pos source', path, expected, actual)

        # --- point clouds ---
        for pc_spec in self.obs_cfg.get('point_clouds') or []:
            if pc_spec.get('shape') is None:
                continue
            pc_type = pc_spec['type']
            if pc_type == 'precomputed':
                path     = pc_spec['path']
                actual   = list(ep_grp[path].shape[1:])   # [M, feat]
                expected = list(pc_spec['shape'])          # [N, feat]
                # Only validate the feature dimension (last dim).
                # Point count (first dim) may differ; resampling handles it.
                if actual[-1] != expected[-1]:
                    self._shape_mismatch_error(
                        f"point_cloud '{pc_spec['name']}' (feature dim)",
                        path, expected, actual
                    )
                if actual[0] != self.num_pts:
                    print(
                        f"  [NOTE] '{pc_spec['name']}' stored as {actual[0]} pts; "
                        f"will resample to num_points={self.num_pts}"
                    )
            # precomputed_per_step and rgbd: skip (no fixed HDF5 shape to check)

        # --- action ---
        act_spec = self.cfg['hdf5']['action']
        if act_spec.get('shape') is not None:
            path     = act_spec['path']
            actual   = list(ep_grp[path].shape[1:])
            expected = list(act_spec['shape'])
            if actual != expected:
                self._shape_mismatch_error('action', path, expected, actual)

    # ------------------------------------------------------------------
    # Agent-pos (robot state only) reading
    # ------------------------------------------------------------------

    def _read_agent_pos(self, ep_grp: h5py.Group) -> Optional[np.ndarray]:
        """Concatenate robot-state observation arrays -> (T, agent_pos_dim).

        Only robot-proprioceptive paths declared under 'agent_pos' in the
        YAML are used.  Object positions, goal positions, and any other
        task/scene observation are intentionally excluded.

        Supported *processing* values per spec entry:
          ee_pose           - (T,16) flattened column-major 4x4 transform
                              -> EE pos(3) + rotation matrix(9) = 12 dims
          gripper_symmetric - (T,1) single value -> (T,2) symmetric gripper
          (none/null)       - use raw array as-is
        """
        specs = self.obs_cfg.get('agent_pos') or []
        if not specs:
            return None

        parts = []
        for spec in specs:
            raw        = ep_grp[spec['path']][:]
            processing = spec.get('processing')

            if processing == 'ee_pose':
                T_  = raw.shape[0]
                pos = np.zeros((T_, 3), dtype=np.float32)
                rot = np.zeros((T_, 9), dtype=np.float32)
                for t in range(T_):
                    mat    = raw[t].reshape(4, 4).T
                    pos[t] = mat[:3, 3]
                    rot[t] = mat[:3, :3].flatten()
                parts.append(pos)
                parts.append(rot)

            elif processing == 'gripper_symmetric':
                arr = raw.astype(np.float32)
                if arr.ndim == 1:
                    arr = arr[:, None]
                if arr.shape[1] == 1:
                    arr = np.concatenate([arr, arr], axis=1)
                parts.append(arr)

            else:
                parts.append(raw.astype(np.float32))

        return np.concatenate(parts, axis=1)   # (T, agent_pos_dim)

    # ------------------------------------------------------------------
    # Point cloud reading
    # ------------------------------------------------------------------

    def _read_pointcloud(self, ep_grp: h5py.Group, spec: dict) -> np.ndarray:
        """Read or compute one point cloud stream -> (T, num_pts, 6).

        Supported *type* values:
          precomputed          - already (T, M, 6) in HDF5 at spec['path']
          precomputed_per_step - DexArt layout: path/step_0 ... step_T-1,
                                 each (M, 6)
          rgbd                 - back-project spec['rgb_path'] +
                                 spec['depth_path'] using spec['camera']
                                 intrinsics
        """
        N = self.num_pts
        t = spec['type']

        if t == 'precomputed':
            arr     = ep_grp[spec['path']][:]          # (T, M, 6)
            T_, M   = arr.shape[0], arr.shape[1]
            if M == N:
                return arr.astype(np.float32)
            out = np.zeros((T_, N, 6), dtype=np.float32)
            for i in range(T_):
                out[i] = _resample_pc(arr[i], N)
            return out

        elif t == 'precomputed_per_step':
            pc_grp = ep_grp[spec['path']]
            T_     = len(pc_grp)
            out    = np.zeros((T_, N, 6), dtype=np.float32)
            for i in range(T_):
                out[i] = _resample_pc(pc_grp[f'step_{i}'][:], N)
            return out

        elif t == 'rgbd':
            rgb   = ep_grp[spec['rgb_path']][:]    # (T, H, W, 3)
            depth = ep_grp[spec['depth_path']][:]  # (T, H, W)
            cam   = spec['camera']
            T_    = rgb.shape[0]
            out   = np.zeros((T_, N, 6), dtype=np.float32)
            for i in range(T_):
                out[i] = self._rgbd_to_pc(rgb[i], depth[i], cam)
            return out

        else:
            raise ValueError(
                f"Unknown point cloud type '{t}'. "
                "Valid values: precomputed | precomputed_per_step | rgbd"
            )

    def _rgbd_to_pc(self, rgb: np.ndarray, depth: np.ndarray,
                    cam: dict) -> np.ndarray:
        """Back-project one RGB-D frame to (num_pts, 6) float32."""
        N = self.num_pts
        H, W = depth.shape
        fx = cam.get('fx', float(W))
        fy = cam.get('fy', float(H))
        cx = cam.get('cx', W / 2.0)
        cy = cam.get('cy', H / 2.0)
        ds = cam.get('depth_scale', 1.0)

        u, v = np.meshgrid(np.arange(W), np.arange(H))
        d    = depth.flatten().astype(np.float32) * ds
        mask = d > 0.01
        u_v, v_v, d_v = u.flatten()[mask], v.flatten()[mask], d[mask]

        pts = np.column_stack([
            (u_v - cx) * d_v / fx,
            (v_v - cy) * d_v / fy,
            d_v,
            rgb.reshape(-1, 3)[mask].astype(np.float32),
        ])
        return _resample_pc(pts, N)

    # ------------------------------------------------------------------
    # Action reading
    # ------------------------------------------------------------------

    def _read_action(self, ep_grp: h5py.Group) -> np.ndarray:
        return ep_grp[self.cfg['hdf5']['action']['path']][:].astype(np.float32)

    # ------------------------------------------------------------------
    # Per-episode processing
    # ------------------------------------------------------------------

    def _process_episode(self, f: h5py.File, ep_path: str) -> dict:
        ep_grp = f[ep_path]
        result = {}

        agent_pos = self._read_agent_pos(ep_grp)
        if agent_pos is not None:
            result['agent_pos'] = agent_pos

        for pc_spec in self.obs_cfg.get('point_clouds') or []:
            result[pc_spec['name']] = self._read_pointcloud(ep_grp, pc_spec)

        result['action']  = self._read_action(ep_grp)
        result['_ep_len'] = result['action'].shape[0]
        return result

    # ------------------------------------------------------------------
    # Main entry-point
    # ------------------------------------------------------------------

    def convert(self, output_path: str,
                demo_limit: Optional[int] = None) -> str:
        print(f"HDF5 -> Zarr")
        print(f"  config : task={self.cfg['task']['name']}, "
              f"num_points={self.num_pts}")
        print(f"  input  : {self.hdf5_path}")
        print(f"  output : {output_path}")

        with h5py.File(self.hdf5_path, 'r') as f:
            ep_paths = self._list_episode_paths(f)
            if demo_limit:
                ep_paths = ep_paths[:demo_limit]
            print(f"  episodes: {len(ep_paths)}")

            # Resolve {camera} placeholders before validation
            self._resolve_camera_paths(f, ep_paths[0])

            # Validate all declared shapes against first episode before processing
            print("  Validating shapes against first episode...")
            self._validate_shapes(f, ep_paths[0])
            print("  Shape validation passed.")

            episodes = []
            for ep_path in tqdm(ep_paths, desc="Reading episodes"):
                episodes.append(self._process_episode(f, ep_path))

        self._save_zarr(episodes, output_path)
        return output_path

    def _save_zarr(self, episodes: list, output_path: str):
        skip      = {'_ep_len'}
        data_keys = [k for k in episodes[0] if k not in skip]

        arrays       = {k: np.concatenate([ep[k] for ep in episodes], axis=0)
                        for k in data_keys}
        episode_ends = np.cumsum([ep['_ep_len'] for ep in episodes],
                                 dtype=np.int64)

        zarr_root = zarr.open(output_path, mode='w')

        data_grp = zarr_root.create_group('data')
        for k, arr in arrays.items():
            data_grp.create_dataset(k, data=arr, chunks=True,
                                    compressor=zarr.Blosc())

        meta_grp = zarr_root.create_group('meta')
        meta_grp.create_dataset('episode_ends', data=episode_ends)
        meta_grp.attrs['task']             = self.cfg['task']['name']
        meta_grp.attrs['num_episodes']     = len(episodes)
        meta_grp.attrs['total_timesteps']  = int(episode_ends[-1])
        meta_grp.attrs['num_points']       = self.num_pts
        meta_grp.attrs['source_hdf5']      = str(self.hdf5_path)
        meta_grp.attrs['config']           = json.dumps(self.cfg, default=str)

        print(f"\nZarr saved -> {output_path}")
        print(f"  episodes      : {len(episodes)}")
        print(f"  total steps   : {int(episode_ends[-1]):,}")
        for k, arr in arrays.items():
            print(f"  {k:<30}: {list(arr.shape)}  {arr.dtype}")

        total_bytes = sum(
            os.path.getsize(os.path.join(r, fn))
            for r, _, files in os.walk(output_path)
            for fn in files
        )
        print(f"  disk size     : {total_bytes / 1e9:.3f} GB")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generic HDF5 -> Zarr converter driven by YAML config files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python create_zarr.py \\\n"
            "      --config config/adroit_hammer.yaml \\\n"
            "      --hdf5   IPT_3d/env/adroit/demos/adroit_hammer/adroit_hammer_top_100demos.hdf5 \\\n"
            "      --output zarr/adroit_hammer.zarr\n\n"
            "  python create_zarr.py \\\n"
            "      --config config/metaworld.yaml \\\n"
            "      --hdf5   demos/pick-place-v3.hdf5 \\\n"
            "      --output zarr/metaworld_pick_place.zarr \\\n"
            "      --task   pick-place-v3\n"
        ),
    )
    parser.add_argument('--config', required=True,
                        help='YAML config file (e.g. config/adroit_hammer.yaml)')
    parser.add_argument('--hdf5',   required=True,
                        help='Input HDF5 demo file')
    parser.add_argument('--output', required=True,
                        help='Output Zarr store path (directory)')
    parser.add_argument('--task',   default=None,
                        help='Override task name from config (useful for MetaWorld)')
    parser.add_argument('--limit',  type=int, default=None,
                        help='Process only first N episodes')
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.task:
        cfg['task']['name'] = args.task

    os.makedirs(Path(args.output).parent, exist_ok=True)

    converter = GenericHDF5ToZarrConverter(cfg, args.hdf5)
    converter.convert(args.output, demo_limit=args.limit)


if __name__ == '__main__':
    main()
