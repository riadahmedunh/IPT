#!/usr/bin/env python3
"""Quick smoke-test for the MetaWorld IPT pipeline."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent / "IPT_3d" / "policy"))

ZARR = "zarr/metaworld_door-open-v3.zarr"
CKPT = "outputs/metaworld_door_open_v3/checkpoints/epoch=360-train_loss=0.002.ckpt"

print("=" * 60)
print("1. Checking zarr structure")
import zarr
z = zarr.open(ZARR, "r")
print("  data keys:", list(z["data"].keys()))
for k, v in z["data"].items():
    print(f"    {k}: {v.shape}  {v.dtype}")
print("  n_episodes:", len(z["meta"]["episode_ends"]))

print("\n2. Testing env_config auto-detect")
from env_config import detect_env_from_zarr, get_env_config
env_type = detect_env_from_zarr(ZARR)
env_cfg  = get_env_config(env_type)
print(f"  env_family: {env_cfg['env_family']}")
print(f"  zarr_keys:  {env_cfg['zarr_keys']}")
state_dim  = max(env_cfg["state_names"].keys()) + 1
action_dim = max(env_cfg["action_names"].keys()) + 1
print(f"  state_dim: {state_dim}, action_dim: {action_dim}")

print("\n3. Testing create_config")
from train_real_robot_flowpolicy_dual_view import create_config
cfg = create_config(zarr_path=ZARR)
print(f"  env_type from cfg: {cfg.env_type}")
print(f"  action shape: {cfg.shape_meta['action']['shape']}")
print(f"  agent_pos shape: {cfg.shape_meta['obs']['agent_pos']['shape']}")

print("\n4. Loading policy checkpoint")
import torch
print(f"  Loading: {CKPT}")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
state_dict = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
keys = list(state_dict.keys())[:5]
print(f"  First 5 keys: {keys}")

print("\n5. Instantiating RealRobotFlowPolicy")
from train_real_robot_flowpolicy_dual_view import RealRobotFlowPolicy
from omegaconf import OmegaConf
policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=False)
policy_cfg.pop("_target_", None)
for k in ("shape_meta", "pointcloud_encoder_cfg"):
    if k in policy_cfg:
        policy_cfg[k] = OmegaConf.create(policy_cfg[k])
policy_cfg.pop("crop_shape", None)
policy = RealRobotFlowPolicy(**policy_cfg)
missing, unexpected = policy.load_state_dict(state_dict, strict=False)
print(f"  Missing: {len(missing)}, Unexpected: {len(unexpected)}")
print(f"  Policy param count: {sum(p.numel() for p in policy.parameters()):,}")

print("\n6. Testing load_zarr_data")
from env_config import load_zarr_data
zarr_data = load_zarr_data(ZARR, env_cfg)
print(f"  point_cloud shape: {zarr_data['point_cloud'].shape}")
print(f"  state shape: {zarr_data['state'].shape}")
print(f"  action shape: {zarr_data['action'].shape}")
eih = zarr_data.get("eye_in_hand_point_cloud")
print(f"  eye_in_hand_point_cloud: {None if eih is None else eih.shape}")

print("\n✅ All tests passed!")
