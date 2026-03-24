#!/usr/bin/env python3
"""
Stage 1 — Step 1: Extract Frozen Encoder Activations
=====================================================

Run the *pretrained* policy's observation encoder (DualViewFlowPolicyEncoder)
over the entire dataset, and save every timestep's feature vector to disk.

These saved features are then used by `train_sae.py` to train the TopKSAE
offline (encoder weights are frozen during SAE training).

Usage
-----
python extract_sae_activations.py \\
    --checkpoint  /path/to/policy_checkpoint.ckpt \\
    --zarr        /path/to/dataset.zarr \\
    --output      ./sae_activations.npy \\
    [--batch-size 256] \\
    [--n-obs-steps 2] \\
    [--use-pc-color]

Output
------
A single ``sae_activations.npy`` file of shape ``(N_frames, obs_feature_dim)``
where N_frames = total number of timesteps in the dataset.
A companion ``sae_activations_meta.json`` stores zarr path, checkpoint,
episode_ends, and encoder output dim for traceability.
"""

import sys
import os
import json
import argparse
import pathlib
import numpy as np
import torch
import torch.nn as nn
import zarr

# ── Project root and IPT_3d/policy on path ─────────────────────────────────
ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from train_real_robot_flowpolicy_dual_view import (
    RealRobotFlowPolicy,
    create_config,
)
from flow_policy_3d.common.pytorch_util import dict_apply
from env_config import get_env_config, detect_env_from_zarr, load_zarr_data, is_dual_view


# ─────────────────────────────────────────────────────────────────────────────

def load_policy(checkpoint_path: str, cfg) -> RealRobotFlowPolicy:
    """Load RealRobotFlowPolicy from a training checkpoint."""
    print(f"\n📦 Loading policy checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Support multiple checkpoint formats
    if "state_dicts" in ckpt:
        state_dict = ckpt["state_dicts"]["model"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # Infer action_dim from checkpoint to avoid size-mismatch errors.
    # model.final_conv.1.bias has shape (action_dim,)
    for key in ("model.final_conv.1.bias", "final_conv.1.bias"):
        if key in state_dict:
            ckpt_action_dim = state_dict[key].shape[0]
            current_action_dim = cfg.policy.shape_meta["action"]["shape"][0]
            if ckpt_action_dim != current_action_dim:
                print(f"  ⚠️  Overriding action_dim: config has {current_action_dim}, "
                      f"checkpoint has {ckpt_action_dim}")
                cfg.policy.shape_meta["action"]["shape"] = (ckpt_action_dim,)
                cfg.shape_meta["action"]["shape"] = (ckpt_action_dim,)
            break

    # Infer state_dim from checkpoint (obs_encoder.state_mlp.0.weight shape is [hidden, state_dim])
    for key in ("obs_encoder.state_mlp.0.weight",):
        if key in state_dict:
            ckpt_state_dim = state_dict[key].shape[1]
            current_state_dim = cfg.policy.shape_meta["obs"]["agent_pos"]["shape"][0]
            if ckpt_state_dim != current_state_dim:
                print(f"  ⚠️  Overriding state_dim: config has {current_state_dim}, "
                      f"checkpoint has {ckpt_state_dim}")
                cfg.policy.shape_meta["obs"]["agent_pos"]["shape"] = [ckpt_state_dim]
                cfg.shape_meta["obs"]["agent_pos"]["shape"] = [ckpt_state_dim]
            break

    # Infer n_obs_steps from checkpoint (cond_encoder input = diffusion_step_embed_dim + global_cond_dim)
    for key in ("model.mid_modules.0.cond_encoder.1.weight",):
        if key in state_dict:
            cond_input_dim = state_dict[key].shape[1]  # global_cond_dim + diffusion_step_embed_dim
            embed_dim = cfg.policy.get("diffusion_step_embed_dim", 128)
            # obs_feature_dim = encoder_output_dim + state_mlp_output (both 64 by default = 128)
            obs_feature_dim = 128  # SingleViewFlowPolicyEncoder default
            global_cond_dim = cond_input_dim - embed_dim
            if global_cond_dim > 0 and global_cond_dim % obs_feature_dim == 0:
                ckpt_n_obs_steps = global_cond_dim // obs_feature_dim
                current_n_obs = cfg.policy.get("n_obs_steps", 2)
                if ckpt_n_obs_steps != current_n_obs:
                    print(f"  ⚠️  Overriding n_obs_steps: config has {current_n_obs}, "
                          f"checkpoint has {ckpt_n_obs_steps}")
                    cfg.policy.n_obs_steps = ckpt_n_obs_steps
                    cfg.n_obs_steps = ckpt_n_obs_steps
                    cfg.task.dataset.n_obs_steps = ckpt_n_obs_steps
            break

    # Instantiate policy WITHOUT SAE (we want raw encoder features)
    policy_cfg = dict(cfg.policy)
    policy_cfg.pop("_target_", None)
    policy_cfg["use_sae"] = False

    policy = RealRobotFlowPolicy(**policy_cfg)
    missing, unexpected = policy.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  ⚠️  Missing keys  ({len(missing)}): {missing[:5]}{'...' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  ⚠️  Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
    print("  ✅ Policy loaded.")
    return policy


@torch.no_grad()
def extract_activations(
    policy: RealRobotFlowPolicy,
    zarr_path: str,
    batch_size: int,
    n_obs_steps: int,
    use_pc_color: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run every timestep through the observation encoder and collect features.

    Returns
    -------
    activations  : np.ndarray (N, d)   — one feature vector per timestep.
    episode_ends : np.ndarray (E,)     — episode boundary indices (from zarr meta).
    """
    policy = policy.to(device)
    policy.eval()

    # Extract the inner encoder (SingleViewFlowPolicyEncoder or SAEWrappedEncoder.encoder)
    encoder = policy.obs_encoder
    if hasattr(encoder, "encoder"):          # SAEWrappedEncoder — shouldn't happen here
        encoder = encoder.encoder

    # ── Load dataset using env_config for correct zarr keys ──────────────────
    print(f"\n📁 Opening zarr: {zarr_path}")
    env_cfg      = get_env_config(detect_env_from_zarr(zarr_path))
    zarr_data    = load_zarr_data(zarr_path, env_cfg)

    pc_data      = zarr_data["point_cloud"]         # (T, N, C)
    state_data   = zarr_data["state"]               # (T, D_state)
    episode_ends = zarr_data["episode_ends"]
    N            = len(pc_data)

    # For the EIH view (dual-view envs), load if available
    eih_data = zarr_data.get("eye_in_hand_point_cloud")  # None for single-view

    print(f"  • Total timesteps : {N}")
    print(f"  • Point cloud shape : {pc_data.shape}")
    if eih_data is not None:
        print(f"  • Eye-in-hand shape : {eih_data.shape}")
    print(f"  • State shape     : {state_data.shape}")

    # Trim colour channels if not using colour
    if not use_pc_color:
        pc_data = pc_data[..., :3]
        if eih_data is not None:
            eih_data = eih_data[..., :3]

    # ── Normalise with policy normalizer ─────────────────────────────────────
    # We run the encoder on individual frames (no temporal context here —
    # n_obs_steps=1 for the activation bank).  The normalizer is applied
    # per-feature on single frames.
    normalizer = policy.normalizer

    # ── Batched extraction ───────────────────────────────────────────────────
    all_activations = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)

        # Build observation dict (single frame, no temporal stacking)
        obs_dict = {
            "point_cloud": torch.from_numpy(pc_data[start:end]).to(device),
            "agent_pos":   torch.from_numpy(state_data[start:end]).to(device),
        }
        if eih_data is not None:
            obs_dict["eye_in_hand_point_cloud"] = torch.from_numpy(
                eih_data[start:end]).to(device)

        # Apply normalizer (expects (B, *shape), not (B, T, *shape))
        # We fake a T=1 dim, normalise, then squeeze
        obs_dict_t = {k: v.unsqueeze(1) for k, v in obs_dict.items()}
        nobs_t     = normalizer.normalize(obs_dict_t)
        obs_flat   = {k: v.squeeze(1) for k, v in nobs_t.items()}

        if not use_pc_color:
            obs_flat["point_cloud"] = obs_flat["point_cloud"][..., :3]
            if "eye_in_hand_point_cloud" in obs_flat:
                obs_flat["eye_in_hand_point_cloud"] = obs_flat["eye_in_hand_point_cloud"][..., :3]

        features = encoder(obs_flat)    # (B, d)
        all_activations.append(features.cpu().numpy())

        if (start // batch_size) % 20 == 0:
            print(f"  Processed {end}/{N} frames …")

    activations = np.concatenate(all_activations, axis=0)   # (N, d)
    print(f"\n✅ Extraction complete — activations shape: {activations.shape}")
    return activations, episode_ends


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract SAE training activations")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to pretrained policy .ckpt file")
    parser.add_argument("--zarr",       type=str, required=True,
                        help="Path to dataset .zarr")
    parser.add_argument("--output",     type=str, default="./sae_activations.npy",
                        help="Output .npy file for activations")
    parser.add_argument("--env-type",   type=str, default=None,
                        help="Environment type: metaworld, adroit, robosuite. "
                             "Auto-detected from zarr if not specified.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-obs-steps", type=int, default=2)
    parser.add_argument("--use-pc-color", action="store_true", default=True)
    parser.add_argument("--device",     type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")

    # Build a base config — auto-detect env from zarr
    cfg = create_config(zarr_path=args.zarr, env_type=args.env_type)
    cfg.task.dataset.zarr_path = args.zarr

    policy = load_policy(args.checkpoint, cfg)

    activations, episode_ends = extract_activations(
        policy       = policy,
        zarr_path    = args.zarr,
        batch_size   = args.batch_size,
        n_obs_steps  = args.n_obs_steps,
        use_pc_color = args.use_pc_color,
        device       = device,
    )

    # ── Save ─────────────────────────────────────────────────────────────────
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path), activations)
    print(f"💾 Saved activations → {out_path}  ({activations.nbytes / 1e6:.1f} MB)")

    meta_path = out_path.with_suffix(".meta.json")
    with open(meta_path, "w") as f:
        json.dump({
            "checkpoint":       args.checkpoint,
            "zarr":             args.zarr,
            "n_frames":         int(activations.shape[0]),
            "d_in":             int(activations.shape[1]),
            "n_episodes":       int(len(episode_ends)),
            "episode_ends":     episode_ends.tolist(),
            "use_pc_color":     args.use_pc_color,
        }, f, indent=2)
    print(f"📋 Saved metadata  → {meta_path}")


if __name__ == "__main__":
    main()
