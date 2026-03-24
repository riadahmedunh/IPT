#!/usr/bin/env python3
"""
Generate Adroit Hand demonstration data using pre-trained VRL3 RL expert policies.

Follows the exact approach of 3D-Diffusion-Policy (DP3):
  https://github.com/YanjieZe/3D-Diffusion-Policy

Key design decisions (matching VRL3 training exactly):
  - Uses VRL3's AdroitEnv wrapper for policy inference so that the visual
    observation fed to the expert is IDENTICAL to training (no flip, correct
    multi-camera stack, channels-first uint8).
  - action_repeat=2: expert decides once per 2 env steps (as trained).
  - min_goal_achieved defaults to 10: episode accepted only when the goal is
    sustained for ≥10 sub-steps (matching VRL3's own demo generation).
  - Storage-side rendering (HDF5 RGB + point cloud) uses our own pipeline and
    can target any camera, independent of the policy cameras.

Required stack (install BEFORE running this script):
  1. mujoco-py 2.1.2.14
         cd <DP3>/third_party/mujoco-py-2.1.2.14 && pip install -e .
  2. gym 0.21.0
         cd <DP3>/third_party/gym-0.21.0 && pip install -e .
  3. mj_envs
         cd <DP3>/third_party/rrl-dependencies/mj_envs && pip install -e .
  4. mjrl
         cd <DP3>/third_party/rrl-dependencies/mjrl && pip install -e .

VRL3 expert checkpoints (download once):
  Google Drive:
    https://drive.google.com/file/d/1iNkSrLD_N4NrezLx58L1YoBBqYYg-33u/view
  Unzip → place the ckpts/ folder as:
    <DP3>/third_party/VRL3/ckpts/vrl3_door.pt
    <DP3>/third_party/VRL3/ckpts/vrl3_hammer.pt
    <DP3>/third_party/VRL3/ckpts/vrl3_pen.pt
    <DP3>/third_party/VRL3/ckpts/vrl3_relocate.pt

Usage:
  python generate_adroit_demos.py \\
      --task door \\
      --expert_ckpt /path/to/VRL3/ckpts/vrl3_door.pt \\
      --vrl3_src    /path/to/DP3/third_party/VRL3/src

  # Or via wrapper:
  bash generate_adroit_demos.sh

Supported tasks and cameras (mj_envs names):
  door      → door-v0      storage cameras: top    policy cameras: top
  hammer    → hammer-v0    storage cameras: top    policy cameras: top
  pen       → pen-v0       storage cameras: vil_camera  policy cameras: vil_camera
  relocate  → relocate-v0  storage cameras: cam1   policy cameras: cam1,cam2,cam3

HDF5 output layout:
  meta/       attrs: task, cameras, img_h, img_w, num_points, seed
  data/
    episode_0/
      obs/
        state       (T, obs_dim)  float32   full env observation vector
        hand_joints (T, 24)       float32   24 ShadowHand joint angles
        <cam>/
          rgb        (T, H, W, 3) uint8
          pointcloud (T, N, 6)    float32   [x,y,z,r,g,b]  world-frame
      action    (T, act_dim) float32
      reward    (T,)         float32
      success   (T,)         bool     True when goal_achieved flag is set
    episode_1/ ...
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any

import h5py
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Task config
# ---------------------------------------------------------------------------

TASK_CONFIG = {
    # storage_cams: cameras written to HDF5 (RGB + point cloud)
    # policy_cams:  cameras VRL3 was trained with — MUST match training exactly
    "door":     {"env_id": "door-v0",     "storage_cams": ["top"],        "policy_cams": ["top"]},
    "hammer":   {"env_id": "hammer-v0",   "storage_cams": ["top"],        "policy_cams": ["top"]},
    "pen":      {"env_id": "pen-v0",      "storage_cams": ["vil_camera"], "policy_cams": ["vil_camera"]},
    "relocate": {"env_id": "relocate-v0", "storage_cams": ["cam1"],       "policy_cams": ["cam1", "cam2", "cam3"]},
}

# VRL3 was trained with action_repeat=2 — one expert decision per 2 env steps
ACTION_REPEAT = 2

# Slice of qpos → 24 ShadowHand joint angles used as sensor input for VRL3
# Source: DP3 third_party/VRL3/src/rrl_local/rrl_multicam.py  BasicAdroitEnv.get_obs()
HAND_JOINT_SLICE = {
    "door-v0":     (4,  -2),   # qpos[4:-2]  → 24 hand joints
    "hammer-v0":   (2,  -7),   # qpos[2:-7]  → 24 hand joints
    "pen-v0":      (0,  -6),   # qpos[:-6]   → 24 hand joints
    "relocate-v0": (6,  -6),   # qpos[6:-6]  → 24 hand joints
}


# ---------------------------------------------------------------------------
# Point-cloud helpers  (mirrors DP3's PointCloudGenerator)
# ---------------------------------------------------------------------------

def _quat2mat(quat):
    """Convert [w, x, y, z] quaternion → 3×3 rotation matrix."""
    w, x, y, z = quat
    return np.array([
        [x*x - y*y - z*z + w*w,  2*(x*y - z*w),            2*(x*z + y*w)],
        [2*(x*y + z*w),          -x*x + y*y - z*z + w*w,    2*(y*z - x*w)],
        [2*(x*z - y*w),           2*(y*z + x*w),            -x*x - y*y + z*z + w*w],
    ], dtype=np.float64)


def _depth_to_meters(depth_raw: np.ndarray, sim) -> np.ndarray:
    """Convert mujoco-py raw [0,1] depth buffer → metric depth in metres.

    mujoco-py returns a non-linear OpenGL depth buffer.
    This is the standard linearisation used in DP3's depthimg2Meters().
    """
    extent = sim.model.stat.extent
    near   = sim.model.vis.map.znear * extent
    far    = sim.model.vis.map.zfar  * extent
    return near / (1.0 - depth_raw * (1.0 - near / far))


def _render_rgbd(sim, cam_name: str, width: int, height: int, flip: bool = True):
    """Render RGB and metric-depth via mujoco-py.

    flip=True  → used for STORAGE (HDF5 display-friendly, right-side up).
    flip=False → used for POLICY obs; VRL3's BasicAdroitEnv.get_obs() does NOT
                 flip — matching training requires the raw bottom-up image.

    Returns:
      rgb     (H, W, 3) uint8
      depth_m (H, W)    float32  in metres
    """
    # Separate calls for color and depth to avoid a mujoco-py bug where
    # sim.render(depth=True) can return an all-zero (black) RGB buffer on some
    # Linux/EGL setups because the color framebuffer is not populated when depth
    # is requested.  VRL3's own rrl_multicam.py always renders without depth=True
    # and uses device_id=0 — we match that here.
    rgb_raw   = sim.render(width, height, camera_name=cam_name, depth=False, device_id=0)
    _, depth_raw = sim.render(width, height, camera_name=cam_name, depth=True,  device_id=0)
    if flip:
        rgb   = rgb_raw  [::-1].copy()
        depth = depth_raw[::-1].copy()
    else:
        rgb   = rgb_raw.copy()
        depth = depth_raw.copy()
    depth_m = _depth_to_meters(depth, sim).astype(np.float32)
    return rgb, depth_m


def _depth_to_colored_pointcloud(
    rgb:      np.ndarray,
    depth_m:  np.ndarray,
    cam_name: str,
    sim,
    num_points: int,
    far_clip_ratio: float = 0.98,
) -> np.ndarray:
    """Back-project a metric depth image to a coloured point cloud in world frame.

    Follows DP3's PointCloudGenerator.generateCroppedPointCloud():
      - Intrinsics derived from cam_fovy
      - Extrinsics: body_pos + cam_mat0 + 180° X-axis flip (DP3 convention)

    Returns (num_points, 6) float32: [x, y, z, r, g, b]  rgb in [0, 255].
    """
    H, W = depth_m.shape

    cam_id = sim.model.camera_name2id(cam_name)
    fovy   = math.radians(sim.model.cam_fovy[cam_id])
    f      = H / (2.0 * math.tan(fovy / 2.0))
    cx, cy = W / 2.0, H / 2.0

    # Mask background / far pixels
    extent = sim.model.stat.extent
    zfar   = sim.model.vis.map.zfar * extent
    valid  = (depth_m > 0.001) & (depth_m < far_clip_ratio * zfar)

    v_idx, u_idx = np.where(valid)
    if len(v_idx) == 0:
        return np.zeros((num_points, 6), dtype=np.float32)

    z = depth_m[v_idx, u_idx]

    # Camera-space points (OpenCV convention: +X right, +Y down, +Z forward)
    x_c = (u_idx - cx) * z / f
    y_c = (v_idx - cy) * z / f
    z_c = z
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)   # (M, 3)

    # Camera → World  (DP3: c2w = c2b_r @ b2w_r,  b2w_r = 180° around X)
    cam_body_id = sim.model.cam_bodyid[cam_id]
    cam_pos     = sim.model.body_pos[cam_body_id]                   # (3,) fixed world position
    c2b_r = np.array(sim.model.cam_mat0[cam_id]).reshape(3, 3)
    b2w_r = _quat2mat([0, 1, 0, 0])                                 # 180° around X
    c2w_r = c2b_r @ b2w_r
    pts_world = pts_cam @ c2w_r.T + cam_pos                         # (M, 3)

    colors = rgb[v_idx, u_idx].astype(np.float32)                   # (M, 3) [0,255]

    # Down/upsample to exactly num_points
    M = len(pts_world)
    if M >= num_points:
        idx = np.random.choice(M, num_points, replace=False)
    else:
        idx = np.concatenate(
            [np.arange(M), np.random.choice(M, num_points - M, replace=True)]
        )

    pc = np.concatenate([pts_world[idx], colors[idx]], axis=-1).astype(np.float32)
    return pc


def _crop_pointcloud(
    pc: np.ndarray,
    crop_min: np.ndarray,
    crop_max: np.ndarray,
    num_points: int,
) -> np.ndarray:
    """Keep only points inside [crop_min, crop_max] bounding box."""
    mask  = np.all((pc[:, :3] >= crop_min) & (pc[:, :3] <= crop_max), axis=1)
    valid = pc[mask]
    M = len(valid)
    if M == 0:
        return np.zeros((num_points, 6), dtype=np.float32)
    if M >= num_points:
        idx = np.random.choice(M, num_points, replace=False)
    else:
        idx = np.concatenate(
            [np.arange(M), np.random.choice(M, num_points - M, replace=True)]
        )
    return valid[idx].astype(np.float32)


# ---------------------------------------------------------------------------
# Sensor state helper — kept for reference / standalone use
# ---------------------------------------------------------------------------

def _hand_joints(env_id: str, sim) -> np.ndarray:
    """Return 24-D ShadowHand joint angles from mujoco-py sim data.

    Not called during normal rollout collection (hand joints come from
    AdroitEnv's time_step.observation_sensor directly). Kept as a utility.
    """
    qpos = sim.data.qpos.ravel().astype(np.float32)
    a, b = HAND_JOINT_SLICE[env_id]
    return qpos[a:b].copy()


# ---------------------------------------------------------------------------
# Lightweight AdroitEnv wrapper — does NOT require dm_env
# ---------------------------------------------------------------------------
#
# VRL3's adroit.py imports dm_env at module level, making it an unavoidable
# transitive dependency even if AdroitEnv itself does not inherit from
# dm_env.Environment.  Avoid that by replicating the exact same behaviour
# using BasicAdroitEnv (a plain gym.Env subclass) from rrl_local directly.
# ---------------------------------------------------------------------------

class _AdroitTimeStep:
    """Return type used by _AdroitEnvWrapper — mimics ExtendedTimeStepAdroit."""
    __slots__ = ("observation", "observation_sensor",
                 "_is_last", "reward", "n_goal_achieved")

    def __init__(self, observation, observation_sensor,
                 is_last: bool, reward: float, n_goal_achieved: int):
        self.observation        = observation
        self.observation_sensor = observation_sensor
        self._is_last           = is_last
        self.reward             = reward
        self.n_goal_achieved    = n_goal_achieved

    def last(self) -> bool:
        return self._is_last


class _AdroitEnvWrapper:
    """Drop-in replacement for VRL3's AdroitEnv that avoids the dm_env import.

    Wraps BasicAdroitEnv (from rrl_local.rrl_multicam) which already handles:
      * multi-camera pixel rendering (channels-first uint8, NOT flipped)
      * action_repeat internally in step()
      * frame stacking
    """

    def __init__(self, env_name: str, cam_list: list,
                 num_repeats: int, num_frames: int, device: str):
        from mjrl.utils.gym_env import GymEnv                   # noqa: F401
        from rrl_local.rrl_multicam import BasicAdroitEnv        # noqa: F401

        height = width = 84
        latent_dim = height * width * len(cam_list) * num_frames
        gym_env = GymEnv(env_name)

        self._env = BasicAdroitEnv(
            gym_env,
            cameras=cam_list,
            height=height,
            width=width,
            latent_dim=latent_dim,
            hybrid_state=True,
            channels_first=True,
            num_repeats=num_repeats,
            num_frames=num_frames,
            device=device,
        )
        self.act_dim = gym_env.spec.action_dim

    def reset(self) -> _AdroitTimeStep:
        obs_pixels, obs_sensor = self._env.reset()
        return _AdroitTimeStep(
            observation=obs_pixels,
            observation_sensor=obs_sensor.astype(np.float32),
            is_last=False,
            reward=0.0,
            n_goal_achieved=0,
        )

    def step(self, action) -> _AdroitTimeStep:
        obs_all, reward, done, env_info = self._env.step(action)
        obs_pixels, obs_sensor = obs_all
        return _AdroitTimeStep(
            observation=obs_pixels,
            observation_sensor=obs_sensor.astype(np.float32),
            is_last=bool(done),
            reward=float(reward),
            n_goal_achieved=int(env_info.get("n_goal_achieved", 0)),
        )

    def get_mujoco_sim(self):
        return self._env.sim


# ---------------------------------------------------------------------------
# Single rollout — uses _AdroitEnvWrapper for policy-correct obs, raw sim for storage
# ---------------------------------------------------------------------------

def collect_rollout(
    adroit_env,
    expert_agent,
    env_id: str,
    storage_cams: list,
    width: int,
    height: int,
    num_points: int,
    crop_min,
    crop_max,
    min_goal_achieved: int,
    device: str,
) -> tuple[dict, bool]:
    """Run one episode and collect (storage) observations.

    adroit_env is a _AdroitEnvWrapper instance configured with:
      - action_repeat=2  (matches training)
      - num_frames=1
      - policy_cams      (correct multi-camera stack fed to the expert)

    The expert receives time_step.observation directly from the wrapper — the
    exact same format (unflipped, channels-first, multi-cam uint8 concat) that
    VRL3 was trained with.

    Storage cameras (HDF5) are rendered separately on the raw MuJoCo sim and
    ARE flipped to display-friendly orientation.
    """
    import torch

    time_step = adroit_env.reset()
    # _env → BasicAdroitEnv → _env → GymEnv → env → mj_envs env
    sim       = adroit_env.get_mujoco_sim()
    gym_env   = adroit_env._env._env   # GymEnv — used for raw obs vector

    traj: dict[str, Any] = {
        "obs_state":   [],
        "hand_joints": [],
        "action":      [],
        "reward":      [],
        "success":     [],
    }
    for cam in storage_cams:
        traj[f"{cam}_rgb"] = []
        traj[f"{cam}_pc"]  = []

    n_goal_achieved_total = 0

    while not time_step.last():
        # ── 1. Capture storage observations BEFORE the action ──────────
        for cam in storage_cams:
            # flip=True for display-friendly HDF5 storage
            rgb, depth_m = _render_rgbd(sim, cam, width, height, flip=True)
            pc = _depth_to_colored_pointcloud(rgb, depth_m, cam, sim, num_points)
            if crop_min is not None:
                pc = _crop_pointcloud(pc, crop_min, crop_max, num_points)
            traj[f"{cam}_rgb"].append(rgb)
            traj[f"{cam}_pc"] .append(pc)

        # ── 2. Capture raw state from the underlying GymEnv ────────────
        raw_obs    = gym_env.get_obs().astype(np.float32)     # full obs vector
        hand_j     = time_step.observation_sensor.astype(np.float32)  # 24-D
        traj["obs_state"]  .append(raw_obs)
        traj["hand_joints"].append(hand_j)

        # ── 3. Policy inference using AdroitEnv's observation ──────────
        # time_step.observation is EXACTLY what VRL3 was trained on:
        #   • NOT flipped (BasicAdroitEnv.get_obs() renders without [::-1])
        #   • channels-first uint8, multi-cam concatenated
        with torch.no_grad():
            action = expert_agent.act(
                obs=time_step.observation,
                step=0,
                eval_mode=True,
                obs_sensor=time_step.observation_sensor,
            )

        # ── 4. Step — action_repeat=2 is applied INSIDE AdroitEnv ──────
        time_step = adroit_env.step(action)
        # n_goal_achieved counts successful sub-steps within the action_repeat window
        n_goal_achieved_total += int(time_step.n_goal_achieved)

        traj["action"] .append(np.asarray(action,  dtype=np.float32))
        traj["reward"] .append(float(time_step.reward))
        traj["success"].append(bool(time_step.n_goal_achieved > 0))

        # Early termination once the task has been solved for long enough
        if n_goal_achieved_total >= min_goal_achieved:
            break

    success = n_goal_achieved_total >= min_goal_achieved
    return traj, success


# ---------------------------------------------------------------------------
# HDF5 helpers
# ---------------------------------------------------------------------------

def save_episode(hf: h5py.File, episode_idx: int, traj: dict, storage_cams: list) -> None:
    opts    = dict(compression="gzip", compression_opts=4)
    grp     = hf.create_group(f"data/episode_{episode_idx}")
    obs_grp = grp.create_group("obs")

    obs_grp.create_dataset("state",       data=np.array(traj["obs_state"],   dtype=np.float32), **opts)
    obs_grp.create_dataset("hand_joints", data=np.array(traj["hand_joints"], dtype=np.float32), **opts)

    for cam in storage_cams:
        cg = obs_grp.create_group(cam)
        cg.create_dataset("rgb",        data=np.array(traj[f"{cam}_rgb"], dtype=np.uint8),   **opts)
        cg.create_dataset("pointcloud", data=np.array(traj[f"{cam}_pc"],  dtype=np.float32), **opts)

    grp.create_dataset("action",  data=np.array(traj["action"],  dtype=np.float32), **opts)
    grp.create_dataset("reward",  data=np.array(traj["reward"],  dtype=np.float32), **opts)
    grp.create_dataset("success", data=np.array(traj["success"], dtype=bool),       **opts)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate Adroit expert demos (VRL3 + mj_envs + mujoco-py)."
    )
    p.add_argument("--task", default="door", choices=list(TASK_CONFIG.keys()),
                   help="Task short name: door | hammer | pen | relocate")
    p.add_argument("--expert_ckpt", required=True,
                   help="Path to VRL3 .pt checkpoint (e.g. .../VRL3/ckpts/vrl3_door.pt).")
    p.add_argument("--vrl3_src", default=None,
                   help="Path to <DP3>/third_party/VRL3/src (needed to unpickle VRL3Agent).")
    p.add_argument("--num_demos",  type=int, default=100,
                   help="Number of successful demos to collect.")
    p.add_argument("--cameras", nargs="+", default=None,
                   help="Storage camera name(s) for HDF5 (RGB + PC). "
                        "Defaults: door/hammer→top, pen→vil_camera, relocate→cam1. "
                        "Policy cameras are fixed per task and cannot be overridden here.")
    p.add_argument("--img_height", type=int, default=84)
    p.add_argument("--img_width",  type=int, default=84)
    p.add_argument("--num_points", type=int, default=1024,
                   help="Points N in each (N,6) point cloud.")
    p.add_argument("--min_goal_achieved", type=int, default=10,
                   help="Number of sub-steps (across action_repeat windows) with "
                        "goal_achieved=True required to accept an episode. "
                        "Default 10 matches VRL3's own demo generation script.")
    p.add_argument("--device", default="cuda",
                   help="Torch device for VRL3 inference (cuda | cpu).")
    p.add_argument("--output_dir", default="demos",
                   help="Directory to write the HDF5 file.")
    p.add_argument("--crop_min", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="World-frame lower crop bound for the point cloud.")
    p.add_argument("--crop_max", type=float, nargs=3, default=None,
                   metavar=("X", "Y", "Z"),
                   help="World-frame upper crop bound for the point cloud.")
    p.add_argument("--max_tries", type=int, default=5000,
                   help="Max rollout attempts before giving up.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _resolve_vrl3_src(vrl3_src: str | None) -> str:
    if vrl3_src is not None:
        return os.path.abspath(vrl3_src)
    # Walk up from this script looking for the standard DP3 layout
    here = os.path.abspath(__file__)
    for _ in range(10):
        candidate = os.path.join(os.path.dirname(here), "third_party", "VRL3", "src")
        if os.path.isdir(candidate):
            return candidate
        here = os.path.dirname(here)
    raise FileNotFoundError(
        "Could not locate VRL3/src automatically.\n"
        "Please pass --vrl3_src /path/to/third_party/VRL3/src"
    )


def main() -> None:
    args = parse_args()

    cfg          = TASK_CONFIG[args.task]
    env_id       = cfg["env_id"]
    storage_cams = args.cameras or cfg["storage_cams"]
    policy_cams  = cfg["policy_cams"]   # fixed — must match VRL3 training

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)

    # Add VRL3/src to sys.path so torch.load can unpickle the VRL3Agent object
    vrl3_src = _resolve_vrl3_src(args.vrl3_src)
    if vrl3_src not in sys.path:
        sys.path.insert(0, vrl3_src)
    print(f"[INFO] VRL3 src on path: {vrl3_src}")

    # ── Load VRL3 expert ──────────────────────────────────────────────────
    import torch
    print(f"[INFO] Loading expert checkpoint: {args.expert_ckpt}")
    loaded = torch.load(args.expert_ckpt, map_location="cpu", weights_only=False)
    agent  = loaded["agent"]
    agent.to(args.device)
    agent.train(False)
    print("[INFO] Expert policy ready.")

    # ── Build AdroitEnvWrapper with VRL3-correct settings ────────────────────────
    # action_repeat=2 and policy_cams ensure the expert receives the exact
    # same observation format it was trained on.
    # _AdroitEnvWrapper uses BasicAdroitEnv directly, avoiding the dm_env import
    # that would otherwise be required by VRL3's adroit.py.
    import mj_envs  # noqa: F401  side-effect: registers door-v0 etc.

    print(f"[INFO] Creating _AdroitEnvWrapper: {env_id}  policy_cams={policy_cams}")
    adroit_env = _AdroitEnvWrapper(
        env_name=env_id,
        cam_list=policy_cams,
        num_repeats=ACTION_REPEAT,   # 2 — matches VRL3 training
        num_frames=1,                # single frame (as in VRL3 demo gen script)
        device=args.device,
    )
    adroit_env._env.set_seed(args.seed)

    obs_dim = adroit_env._env._env.env.observation_space.shape[0]
    act_dim = adroit_env.act_dim
    print(f"[INFO] obs_dim={obs_dim}  act_dim={act_dim}  "
          f"storage_cams={storage_cams}  policy_cams={policy_cams}")
    print(f"[INFO] action_repeat={ACTION_REPEAT}  min_goal_achieved={args.min_goal_achieved}")

    crop_min = np.array(args.crop_min, dtype=np.float32) if args.crop_min else None
    crop_max = np.array(args.crop_max, dtype=np.float32) if args.crop_max else None

    os.makedirs(args.output_dir, exist_ok=True)
    cam_str     = "_".join(storage_cams)
    output_path = os.path.join(
        args.output_dir,
        f"adroit_{args.task}_{cam_str}_{args.num_demos}demos.hdf5",
    )
    print(f"[INFO] Output: {output_path}")

    num_collected = 0
    num_tries     = 0

    with h5py.File(output_path, "w") as hf:
        meta = hf.require_group("meta")
        meta.attrs["task"]               = args.task
        meta.attrs["env_id"]             = env_id
        meta.attrs["num_demos"]          = args.num_demos
        meta.attrs["cameras"]            = storage_cams
        meta.attrs["policy_cameras"]     = policy_cams
        meta.attrs["action_repeat"]      = ACTION_REPEAT
        meta.attrs["img_height"]         = args.img_height
        meta.attrs["img_width"]          = args.img_width
        meta.attrs["num_points"]         = args.num_points
        meta.attrs["obs_dim"]            = obs_dim
        meta.attrs["act_dim"]            = act_dim
        meta.attrs["min_goal_achieved"]  = args.min_goal_achieved
        meta.attrs["seed"]               = args.seed

        pbar = tqdm(total=args.num_demos, desc=f"Collecting {args.task} demos")

        while num_collected < args.num_demos and num_tries < args.max_tries:
            traj, success = collect_rollout(
                adroit_env=adroit_env,
                expert_agent=agent,
                env_id=env_id,
                storage_cams=storage_cams,
                width=args.img_width,
                height=args.img_height,
                num_points=args.num_points,
                crop_min=crop_min,
                crop_max=crop_max,
                min_goal_achieved=args.min_goal_achieved,
                device=args.device,
            )
            num_tries += 1

            if success:
                save_episode(hf, num_collected, traj, storage_cams)
                num_collected += 1
                pbar.update(1)
            else:
                n_g = sum(traj["success"])
                pbar.set_postfix({"tries": num_tries, "goal_achieved": n_g})

        pbar.close()
        hf["meta"].attrs["num_demos_collected"] = num_collected

    if num_collected < args.num_demos:
        print(
            f"[WARNING] Only {num_collected}/{args.num_demos} demos after "
            f"{num_tries} tries — verify the VRL3 checkpoint matches the task."
        )
    else:
        sr = num_collected / num_tries * 100
        print(f"[INFO] Collected {num_collected} demos in {num_tries} tries ({sr:.1f}% success rate).")

    print(f"[INFO] Saved → {output_path}")


if __name__ == "__main__":
    main()
