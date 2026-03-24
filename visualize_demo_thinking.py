#!/usr/bin/env python3
"""
visualize_demo_thinking.py
==========================
Run a single demo through the policy, frame-by-frame, and render a video
showing the policy's SAE-decoded thinking overlaid on the agentview point cloud.

For every timestep the script:
  1. Feeds the frame (agentview PC + eye-in-hand PC + state) through the
     frozen policy encoder.
  2. Passes the encoder features through the trained TopKSAE to get the
     8192-dim sparse latent.
  3. Matches the active features to the semantic labels from
     thinking_profile.json (produced by extract_thinking.py).
  4. Renders a multi-panel figure:

     ┌──────────────────────────┬──────────────────────────────────────┐
     │  AgentView Point Cloud   │  Top-32 Feature Activation Bars     │
     │  (coloured by RGB,       │  (sorted by temporal centroid,      │
     │   birds-eye or front,    │   bar = current activation)         │
     │   + robot state overlay) │                                     │
     ├──────────────────────────┴──────────────────────────────────────┤
     │  POLICY THINKING: semantic intent → evidence                    │
     ├────────────────────────────────────────────────────────────────-┤
     │  Timeline: feature activation heatmap with cursor               │
     └─────────────────────────────────────────────────────────────────┘

  5. Encodes all frames into an MP4 via ffmpeg.

Usage
─────
python visualize_demo_thinking.py \
    --checkpoint  /path/to/policy.ckpt \
    --sae-ckpt    bell_papper_placing_sae/sae_checkpoints/sae_best.pt \
    --zarr        /media/carl_ma/MyPassport/bell_papper_placing/bell_papper_placing_dual_view.zarr \
    --thinking    bell_papper_placing_sae/thinking_profile.json \
    --episode     0 \
    --output      bell_papper_placing_sae/demo_thinking.mp4 \
    [--fps 10] [--d-hidden 8192] [--k 32] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from train_real_robot_flowpolicy_dual_view import (
    RealRobotFlowPolicy,
    create_config,
)
from flow_policy_3d.model.sae.top_k_sae import TopKSAE


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────

def load_policy_and_sae(checkpoint_path, sae_ckpt_path, d_hidden, k, device):
    """Load frozen policy encoder + trained SAE."""
    cfg = create_config()

    # Infer action_dim from checkpoint
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "state_dicts" in ckpt:
        state_dict = ckpt["state_dicts"]["model"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    for key in ("model.final_conv.1.bias", "final_conv.1.bias"):
        if key in state_dict:
            ckpt_action_dim = state_dict[key].shape[0]
            cfg.policy.shape_meta["action"]["shape"] = (ckpt_action_dim,)
            cfg.shape_meta["action"]["shape"] = (ckpt_action_dim,)
            break

    policy_cfg = dict(cfg.policy)
    policy_cfg.pop("_target_", None)
    policy_cfg["use_sae"] = False
    policy = RealRobotFlowPolicy(**policy_cfg)
    policy.load_state_dict(state_dict, strict=False)
    policy = policy.to(device).eval()

    # Extract bare encoder
    encoder = policy.obs_encoder
    if hasattr(encoder, "encoder"):
        encoder = encoder.encoder
    normalizer = policy.normalizer

    # Load SAE
    sae_ckpt = torch.load(sae_ckpt_path, map_location="cpu", weights_only=False)
    d_in = encoder.output_shape()
    sae = TopKSAE(d_in=d_in, d_hidden=d_hidden, k=k)
    sd = sae_ckpt.get("sae_state_dict", sae_ckpt.get("state_dict", sae_ckpt))
    sae.load_state_dict(sd)
    sae = sae.to(device).eval()

    return encoder, normalizer, sae


def load_demo(zarr_path, episode_idx, env_cfg=None, hdf5_path=None):
    """Load a single episode from zarr, using env_cfg for key mapping.
    Optionally loads RGB images from a paired HDF5 file."""
    import zarr as zarr_lib
    from env_config import detect_env_from_zarr, get_env_config, load_zarr_data

    if env_cfg is None:
        env_cfg = get_env_config(detect_env_from_zarr(zarr_path))

    z = zarr_lib.open(zarr_path, mode="r")
    episode_ends = z["meta"]["episode_ends"][:]
    start = int(episode_ends[episode_idx - 1]) if episode_idx > 0 else 0
    end   = int(episode_ends[episode_idx])

    # Primary (agentview) point cloud
    pc_key = env_cfg["zarr_keys"]["point_cloud"]
    agentview_pc = np.array(z["data"][pc_key][start:end], dtype=np.float32)

    # Eye-in-hand (dual-view only)
    eih_key = env_cfg["zarr_keys"].get("eye_in_hand_point_cloud")
    if eih_key is not None and eih_key in z["data"]:
        eye_in_hand_pc = np.array(z["data"][eih_key][start:end], dtype=np.float32)
    else:
        eye_in_hand_pc = agentview_pc   # fallback: reuse primary view

    state_key  = env_cfg["zarr_keys"]["state"]
    action_key = env_cfg["zarr_keys"]["action"]
    states  = np.array(z["data"][state_key][start:end],  dtype=np.float32)
    actions = np.array(z["data"][action_key][start:end], dtype=np.float32)

    # ── Load RGB images from HDF5 if provided ──────────────────────────────
    rgb_images = None
    if hdf5_path is not None:
        import h5py
        with h5py.File(hdf5_path, "r") as f:
            # Try common key patterns
            candidates = [
                f"data/episode_{episode_idx}/obs/topview/rgb",
                f"data/episode_{episode_idx}/obs/agentview/rgb",
                f"data/episode_{episode_idx}/obs/rgb",
            ]
            for key in candidates:
                if key in f:
                    rgb_images = np.array(f[key], dtype=np.uint8)  # (T, H, W, 3)
                    print(f"   Loaded RGB images from HDF5: {rgb_images.shape}")
                    break
            if rgb_images is None:
                print(f"   WARNING: no RGB key found in {hdf5_path} for episode {episode_idx}")

    return agentview_pc, eye_in_hand_pc, states, actions, rgb_images


@torch.no_grad()
def get_sae_latents_per_frame(encoder, normalizer, sae, agentview_pc,
                               eye_in_hand_pc, states, device, batch_size=64,
                               dual_view=False):
    """Run every frame through encoder→SAE, return (T, d_hidden) latents."""
    T = len(agentview_pc)
    d_hidden = sae.d_hidden
    latents_all = np.zeros((T, d_hidden), dtype=np.float32)

    for s in range(0, T, batch_size):
        e = min(s + batch_size, T)
        obs_dict = {
            "point_cloud": torch.from_numpy(agentview_pc[s:e]).to(device),
            "agent_pos":   torch.from_numpy(states[s:e]).to(device),
        }
        if dual_view:
            obs_dict["eye_in_hand_point_cloud"] = torch.from_numpy(
                eye_in_hand_pc[s:e]).to(device)
        # Normalise (fake T=1 dim, squeeze)
        obs_t = {k: v.unsqueeze(1) for k, v in obs_dict.items()}
        nobs_t = normalizer.normalize(obs_t)
        obs_flat = {k: v.squeeze(1) for k, v in nobs_t.items()}

        features = encoder(obs_flat)                 # (B, d_in)
        lat, _ = sae.encode(features)                # (B, d_hidden)
        latents_all[s:e] = lat.cpu().numpy()

    return latents_all


def load_thinking_profile(path):
    """Load thinking_profile.json and build lookup structures."""
    with open(path) as f:
        profile = json.load(f)

    label_dict = profile.get("label_dict", {})
    features_info = {}
    for feat in profile.get("features", []):
        fid = feat["id"]
        features_info[fid] = feat

    phases = profile.get("discovered_phases", [])
    return label_dict, features_info, phases


# ────────────────────────────────────────────────────────────────────────────
# Rendering
# ────────────────────────────────────────────────────────────────────────────

# Module-level env config (set from main() via --env-type)
# Defaults are robosuite for backward compatibility.
_ENV_CFG: dict = {
    "eef_pos_indices":          [7, 8, 9],
    "eef_z_index":              9,
    "gripper_indices":          [19, 20],
    "gripper_cmd_action_index": 6,
}

STATE_NAMES = {
    7: "eef_x", 8: "eef_y", 9: "eef_z",
    19: "grip_L", 20: "grip_R",
}
ACTION_NAMES = {
    0: "dx", 1: "dy", 2: "dz",
    3: "d_roll", 4: "d_pitch", 5: "d_yaw", 6: "grip_cmd",
}


def _build_corr_matrices(features_info):
    """
    Build per-feature correlation vectors for neural voting.
    Returns dict: fid -> {action_dim: r, ...} for action correlations.
    """
    action_corr = {}   # fid -> {dim_idx: r}
    state_corr  = {}   # fid -> {dim_idx: r}
    for fid, info in features_info.items():
        ac = {}
        for c in info.get("action_correlations", []):
            ac[c["dim"]] = c["r"]
        action_corr[fid] = ac

        sc = {}
        for c in info.get("state_correlations", []):
            sc[c["dim"]] = c["r"]
        state_corr[fid] = sc
    return action_corr, state_corr


def compute_full_corr_matrices(latents, actions, states):
    """
    Compute correlation of EVERY active feature with every action/state
    dimension, directly from this demo's data. Returns dense arrays.

    This ensures neural voting covers all 32 active features per frame,
    not just the 64 features stored in the thinking profile.

    Returns:
        action_corr_mat: (d_hidden, n_action)  — Pearson r per feature/dim
        state_corr_mat:  (d_hidden, n_state)
    """
    T, d_hidden = latents.shape
    n_action = actions.shape[1]
    n_state  = states.shape[1]

    # Only compute for features that fire at least 5 times
    fire_count = (latents > 0).sum(axis=0)
    active_fids = np.where(fire_count >= 5)[0]
    print(f"   Computing correlations for {len(active_fids)} active features ...")

    action_corr_mat = np.zeros((d_hidden, n_action), dtype=np.float32)
    state_corr_mat  = np.zeros((d_hidden, n_state),  dtype=np.float32)

    # Precompute centered/normalized action and state columns
    a_centered = actions - actions.mean(axis=0, keepdims=True)
    a_std = a_centered.std(axis=0, keepdims=True)
    a_std[a_std < 1e-10] = 1.0
    a_normed = a_centered / a_std

    s_centered = states - states.mean(axis=0, keepdims=True)
    s_std = s_centered.std(axis=0, keepdims=True)
    s_std[s_std < 1e-10] = 1.0
    s_normed = s_centered / s_std

    for fid in active_fids:
        lat_col = latents[:, fid]
        lat_c = lat_col - lat_col.mean()
        lat_s = lat_c.std()
        if lat_s < 1e-10:
            continue
        lat_n = lat_c / lat_s

        # Pearson r = mean(x_normed * y_normed)
        action_corr_mat[fid] = (lat_n[:, None] * a_normed).mean(axis=0)
        state_corr_mat[fid]  = (lat_n[:, None] * s_normed).mean(axis=0)

    return action_corr_mat, state_corr_mat


# Human-readable narration for neural vote signals
# Axis conventions (from trajectory analysis):
#   Z = vertical (up/down)
#   Y = lateral  (+Y = toward placement target, -Y = toward pickup object)
#   X = forward/back on table
#   grip_cmd: +1 = close, -1 = open
# These are overridden in main() from env_config.
_ACTION_LABELS: dict = {
    0: ("Reaching forward", "Pulling back"),
    1: ("Moving toward target", "Moving toward object"),
    2: ("Raising arm", "Lowering arm"),
    3: ("Adjusting wrist", "Adjusting wrist"),
    4: ("Adjusting wrist", "Adjusting wrist"),
    5: ("Adjusting wrist", "Adjusting wrist"),
    6: ("Closing gripper", "Opening gripper"),
}
_STATE_LABELS: dict = {
    7:  ("Arm extended forward", "Arm pulled back"),
    8:  ("Near target area", "Near pickup area"),
    9:  ("Arm raised", "Arm lowered"),
    19: ("Gripper open", "Gripper closed"),
    20: ("Gripper open", "Gripper closed"),
}
_CATEGORY: dict = {
    "Closing gripper": "grip", "Opening gripper": "grip",
    "Gripper open": "grip", "Gripper closed": "grip",
    "Raising arm": "vertical", "Lowering arm": "vertical",
    "Arm raised": "vertical", "Arm lowered": "vertical",
    "Moving toward target": "lateral", "Moving toward object": "lateral",
    "Near target area": "lateral", "Near pickup area": "lateral",
    "Reaching forward": "forward", "Pulling back": "forward",
    "Arm extended forward": "forward", "Arm pulled back": "forward",
    "Adjusting wrist": "wrist",
}


def render_video(
    agentview_pc, eye_in_hand_pc, states, actions, latents,
    label_dict, features_info, phases,
    output_path, fps, n_show_features=32,
    rgb_images=None,
):
    """Render the full diagnostic video."""
    T = len(agentview_pc)
    d_hidden = latents.shape[1]

    # ── Select top features (by firing rate in this demo) ─────────────
    firing_rates = (latents > 0).mean(axis=0)
    top_fids = np.argsort(firing_rates)[::-1][:n_show_features]

    # Sort by temporal centroid (when they fire)
    centroids = []
    for fid in top_fids:
        act = latents[:, fid]
        active = act > 0
        if active.sum() > 0:
            phase_arr = np.linspace(0, 1, T)
            c = float(phase_arr[active].mean())
        else:
            c = 0.5
        centroids.append(c)
    sort_order = np.argsort(centroids)
    top_fids = top_fids[sort_order]

    # Build labels for display
    display_labels = []
    for fid in top_fids:
        intent = label_dict.get(str(int(fid)), f"Feature #{fid}")
        # Truncate long labels
        if len(intent) > 45:
            intent = intent[:42] + "..."
        display_labels.append(f"#{fid} {intent}")

    # Build heatmap (n_features × T)
    heatmap = latents[:, top_fids].T   # (n_show, T)
    heatmap_vmax = max(heatmap.max(), 1e-6)

    # ── Pre-compute full correlation matrices for neural voting ─────
    print("   Computing full feature-action/state correlations for neural voting ...")
    action_corr_mat, state_corr_mat = compute_full_corr_matrices(
        latents, actions, states
    )

    # ── Render each frame ────────────────────────────────────────────
    print(f"\nRendering {T} frames ...")
    frame_images = []

    for t in range(T):
        fig = plt.figure(figsize=(20, 10), facecolor="#0d0d0d")
        gs = GridSpec(3, 2, width_ratios=[1, 1.2],
                      height_ratios=[3, 0.6, 1.2],
                      hspace=0.15, wspace=0.10,
                      top=0.93, bottom=0.04, left=0.04, right=0.97)

        progress_pct = t / max(T - 1, 1) * 100

        # ══════════════════════════════════════════════════════════════
        # LEFT: Two views stacked vertically
        #   Top:    Topview RGB camera image (from HDF5)
        #   Bottom: Front-view X-Z point cloud projection (arm height)
        # ══════════════════════════════════════════════════════════════
        inner_gs = gs[0, 0].subgridspec(2, 1, hspace=0.35)
        ax_rgb   = fig.add_subplot(inner_gs[0])
        ax_front = fig.add_subplot(inner_gs[1])

        # Gripper state / command (needed for overlay text)
        grip_indices = _ENV_CFG.get("gripper_indices") or []
        grip_cmd_idx = _ENV_CFG.get("gripper_cmd_action_index", None)
        grip_val = states[t, grip_indices[0]] if grip_indices and states.shape[1] > grip_indices[0] else 0.0
        grip_cmd = actions[t, grip_cmd_idx] if grip_cmd_idx is not None and actions.shape[1] > grip_cmd_idx else 0.0
        _has_gripper = bool(grip_indices or grip_cmd_idx is not None)

        if not _has_gripper:
            grip_txt, grip_col = "dexterous hand", "#888888"
        elif grip_cmd > 0.3:
            grip_txt, grip_col = "CLOSING", "#FFA726"
        elif grip_cmd < -0.3:
            grip_txt, grip_col = "OPENING", "#42A5F5"
        else:
            grip_txt, grip_col = f"hold ({grip_val:.2f})", "#888888"

        # ── Panel 1: Topview RGB camera ───────────────────────────────
        if rgb_images is not None:
            ax_rgb.imshow(rgb_images[t])
            ax_rgb.axis("off")
            ax_rgb.set_title("Topview Camera (RGB)", fontsize=7, color="#aaa", pad=2)
        else:
            ax_rgb.set_facecolor("#111")
            ax_rgb.axis("off")
            ax_rgb.text(0.5, 0.5, "No HDF5 image\n(pass --hdf5)",
                        transform=ax_rgb.transAxes, ha="center", va="center",
                        fontsize=7, color="#555")
            ax_rgb.set_title("Topview Camera (RGB)", fontsize=7, color="#aaa", pad=2)
        ax_rgb.text(0.5, -0.06,
            f"Step {t+1}/{T}   Gripper: {grip_txt}",
            transform=ax_rgb.transAxes, fontsize=6.5, color=grip_col,
            ha="center", va="top")

        # ── Panel 2: Front-view X-Z point cloud projection ────────────
        # Shows arm height (Z) vs. horizontal position (X) — most
        # complementary to the top-down RGB for seeing arm raise/lower.
        pc = agentview_pc[t]   # (N, 6)  xyz + rgb
        valid_mask = np.any(pc[:, :3] != 0, axis=1)
        valid_pc = pc[valid_mask]
        if len(valid_pc) > 4000:
            rng_idx = np.random.choice(len(valid_pc), 4000, replace=False)
            valid_pc = valid_pc[rng_idx]
        xyz_sub = valid_pc[:, :3]
        rgb_col = np.clip(valid_pc[:, 3:6].astype(np.float32) / 255.0, 0, 1)

        eef_indices = _ENV_CFG.get("eef_pos_indices") or []
        _has_eef = len(eef_indices) >= 3
        eef_x = states[t, eef_indices[0]] if _has_eef and states.shape[1] > eef_indices[0] else 0.0
        eef_z_idx = _ENV_CFG.get("eef_z_index")
        if eef_z_idx is None and _has_eef:
            eef_z_idx = eef_indices[2]
        eef_z = states[t, eef_z_idx] if eef_z_idx is not None and states.shape[1] > eef_z_idx else 0.0

        ax_front.set_facecolor("#111111")
        ax_front.set_aspect("equal", adjustable="datalim")
        ax_front.tick_params(labelsize=4, length=2, colors="#666")
        for sp in ax_front.spines.values():
            sp.set_edgecolor("#333")
        ax_front.scatter(xyz_sub[:, 0], xyz_sub[:, 2], c=rgb_col, s=1.5,
                         linewidths=0, rasterized=True)
        if _has_eef:
            ax_front.scatter([eef_x], [eef_z], marker="*", s=80,
                             c="#ffff00", zorder=5, linewidths=0)
        _env_family = _ENV_CFG.get("env_family", "")
        _pc_title = "Point Cloud – X-Z" if _env_family == "adroit" else "Front View – X-Z (arm height)"
        ax_front.set_title(_pc_title, fontsize=7, color="#888", pad=2)
        ax_front.set_xlabel("X", fontsize=5, color="#666")
        ax_front.set_ylabel("Z", fontsize=5, color="#666")

        # ══════════════════════════════════════════════════════════════
        # RIGHT: Feature Activation Bars
        # ══════════════════════════════════════════════════════════════
        ax_bars = fig.add_subplot(gs[0, 1])
        ax_bars.set_facecolor("#111")

        n = len(top_fids)
        y_pos = np.arange(n)
        bar_vals = latents[t, top_fids]
        bar_norm = bar_vals / max(bar_vals.max(), heatmap_vmax, 1e-6)

        # Color by activation strength
        colors = []
        for v in bar_norm:
            if v > 0.5:
                colors.append("#EF5350")    # hot = strong
            elif v > 0.2:
                colors.append("#FFA726")    # warm = moderate
            elif v > 0.01:
                colors.append("#42A5F5")    # cool = weak
            else:
                colors.append("#333")       # dark = silent

        ax_bars.barh(y_pos, bar_norm, height=0.7, color=colors, edgecolor="none")
        ax_bars.set_yticks(y_pos)
        ax_bars.set_yticklabels(display_labels, fontsize=4.5, color="#ccc")
        ax_bars.set_xlim(-0.02, 1.2)
        ax_bars.invert_yaxis()
        ax_bars.tick_params(axis="y", length=0)
        ax_bars.tick_params(axis="x", labelsize=5, colors="#666")
        for spine in ax_bars.spines.values():
            spine.set_edgecolor("#333")
        ax_bars.set_title("SAE Feature Activations (sorted by when they fire)",
                          fontsize=7, color="#aaa", pad=3)

        # ══════════════════════════════════════════════════════════════
        # MIDDLE ROW: Narration — Policy Thinking (neural voting)
        # ══════════════════════════════════════════════════════════════
        ax_narr = fig.add_subplot(gs[1, :])
        ax_narr.set_facecolor("#111")
        ax_narr.axis("off")

        # Count active features
        n_active = 0
        for fid in top_fids:
            if latents[t, fid] > 0.01:
                n_active += 1

        # ── Neural voting: what do the active features collectively encode? ─
        # For each action/state dimension, sum activation * correlation
        # across all analyzed features.  This reads the policy's actual
        # neural signal — not static labels, but dynamic per-frame voting.
        #
        # action_votes[d] = sum_f  latent[t,f] * corr[f,d]
        # This is just a dot product: latents[t] @ corr_matrix
        lat_t = latents[t]  # (d_hidden,)
        action_votes = lat_t @ action_corr_mat   # (n_action,)
        state_votes  = lat_t @ state_corr_mat    # (n_state,)

        # ── Convert vote magnitudes to descriptions ──────────────────
        thinking_parts = []

        # Action-driven thinking (what the policy wants to DO)
        vote_items = []
        for dim, (pos_label, neg_label) in _ACTION_LABELS.items():
            if dim < len(action_votes):
                v = action_votes[dim]
                if abs(v) > 0.05:
                    label = pos_label if v > 0 else neg_label
                    vote_items.append((abs(v), label))

        # State-awareness thinking (what the policy perceives)
        for dim, (pos_label, neg_label) in _STATE_LABELS.items():
            if dim < len(state_votes):
                v = state_votes[dim]
                if abs(v) > 0.1:
                    label = pos_label if v > 0 else neg_label
                    vote_items.append((abs(v) * 0.5, label))  # lower weight than actions

        # Sort by strength, deduplicate by category, take top 4
        vote_items.sort(key=lambda x: -x[0])
        seen = set()
        for strength, label in vote_items:
            key = _CATEGORY.get(label, label)
            if key not in seen:
                thinking_parts.append(label)
                seen.add(key)
            if len(thinking_parts) >= 4:
                break

        thinking_str = "  |  ".join(thinking_parts) if thinking_parts else "(idle)"

        # Determine which discovered phase we're in
        current_phase = "Unknown"
        for p in phases:
            if p["start_pct"] <= progress_pct <= p["end_pct"]:
                current_phase = f"{p['name']} ({p['start_pct']:.0f}–{p['end_pct']:.0f}%): {p['description']}"
                break

        # Line 1: Neural voting result — what the policy is thinking
        ax_narr.text(0.005, 0.85, f"THINKING:  {thinking_str}",
                     transform=ax_narr.transAxes, fontsize=10,
                     color="#42A5F5", fontweight="bold", va="top",
                     fontfamily="monospace")

        # Line 2: Phase + feature count
        ax_narr.text(0.005, 0.45, f"Phase: {current_phase}    ({n_active} active features)",
                     transform=ax_narr.transAxes, fontsize=7,
                     color="#888", va="top", fontfamily="monospace")

        # Line 3: Top 3 active features by activation strength
        active_feats = []
        for fid in top_fids:
            act_val = latents[t, fid]
            if act_val > 0.01:
                intent = label_dict.get(str(int(fid)), f"Feature #{fid}")
                active_feats.append((int(fid), act_val, intent))
        active_feats.sort(key=lambda x: -x[1])
        top3_str = "  |  ".join(
            f"#{fid} ({act:.2f}): {intent[:40]}"
            for fid, act, intent in active_feats[:3]
        )
        ax_narr.text(0.005, 0.10, f"Features: {top3_str}",
                     transform=ax_narr.transAxes, fontsize=6.5,
                     color="#666", va="top", fontfamily="monospace")

        # ══════════════════════════════════════════════════════════════
        # BOTTOM: Heatmap Timeline
        # ══════════════════════════════════════════════════════════════
        ax_heat = fig.add_subplot(gs[2, :])
        ax_heat.set_facecolor("#111")

        ax_heat.imshow(heatmap, aspect="auto", interpolation="nearest",
                       cmap="inferno", vmin=0, vmax=heatmap_vmax,
                       extent=[0, T, n - 0.5, -0.5])

        # Current time cursor
        ax_heat.axvline(t, color="white", linewidth=1.5, alpha=0.9)

        # Phase boundaries
        for p in phases:
            frame_lo = int(p["start_pct"] / 100 * T)
            frame_hi = int(p["end_pct"] / 100 * T)
            ax_heat.axvspan(frame_lo, frame_hi, alpha=0.08, color="#42A5F5")
            mid = (frame_lo + frame_hi) / 2
            ax_heat.text(mid, -0.8, p["name"], ha="center", fontsize=4.5,
                         color="#888", clip_on=True)

        # Labels on y-axis (only show every 4th for readability)
        tick_pos = list(range(0, n, max(1, n // 16)))
        ax_heat.set_yticks(tick_pos)
        ax_heat.set_yticklabels(
            [display_labels[i][:25] for i in tick_pos],
            fontsize=3.5, color="#888"
        )
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.tick_params(axis="x", labelsize=5, colors="#666")
        ax_heat.set_xlabel("Frame", fontsize=6, color="#666")
        ax_heat.set_title("Feature Activation Timeline (columns=frames, rows=features)",
                          fontsize=6, color="#aaa", pad=2)
        for spine in ax_heat.spines.values():
            spine.set_edgecolor("#333")

        # ══════════════════════════════════════════════════════════════
        # Title
        # ══════════════════════════════════════════════════════════════
        fig.suptitle(
            f"Policy Thinking Visualization  |  "
            f"Frame {t+1}/{T}  ({progress_pct:.0f}%)  |  "
            f"{n_active} active features",
            fontsize=11, color="white", y=0.97
        )

        # ── Rasterize ───────────────────────────────────────────────
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        buf = buf[:, :, :3].copy()
        frame_images.append(buf)
        plt.close(fig)

        if (t + 1) % 50 == 0 or t == T - 1:
            print(f"  Rendered {t+1}/{T} frames", flush=True)

    # ── Encode to MP4 ────────────────────────────────────────────────
    H, W, _ = frame_images[0].shape
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nEncoding video: {W}x{H} @ {fps}fps ...")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frame_images:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()

    if proc.returncode != 0:
        err = proc.stderr.read().decode()
        print(f"WARNING: ffmpeg error:\n{err}")
    else:
        dur = T / fps
        print(f"\nVideo saved: {output_path}")
        print(f"  {T} frames, {dur:.1f}s @ {fps}fps")

    # ── Print thinking summary (neural voting) ─────────────────────
    print(f"\n{'='*60}")
    print("THINKING SUMMARY (neural voting)")
    print(f"{'='*60}")

    for pct in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99]:
        frame = int(pct / 100 * (T - 1))
        n_act = int((latents[frame] > 0.01).sum())
        lat_f = latents[frame]
        a_votes = lat_f @ action_corr_mat
        s_votes = lat_f @ state_corr_mat

        parts = []
        items = []
        for dim, (pos_l, neg_l) in _ACTION_LABELS.items():
            if dim < len(a_votes):
                v = a_votes[dim]
                if abs(v) > 0.05:
                    items.append((abs(v), pos_l if v > 0 else neg_l))
        for dim, (pos_l, neg_l) in _STATE_LABELS.items():
            if dim < len(s_votes):
                v = s_votes[dim]
                if abs(v) > 0.1:
                    items.append((abs(v) * 0.5, pos_l if v > 0 else neg_l))
        items.sort(key=lambda x: -x[0])
        seen_cat = set()
        for strength, label in items:
            cat = _CATEGORY.get(label, label)
            if cat not in seen_cat:
                parts.append(label)
                seen_cat.add(cat)
            if len(parts) >= 4:
                break

        thinking = "  |  ".join(parts) if parts else "(idle)"
        print(f"  {pct:3d}%  ({n_act:3d} active)  {thinking}")

    return str(output_path)


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Visualize policy thinking on a demo episode"
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Policy .ckpt checkpoint")
    parser.add_argument("--sae-ckpt", required=True,
                        help="Trained SAE checkpoint (sae_best.pt)")
    parser.add_argument("--zarr", required=True,
                        help="Demo .zarr dataset path")
    parser.add_argument("--thinking", required=True,
                        help="thinking_profile.json from extract_thinking.py")
    parser.add_argument("--episode", type=int, default=0,
                        help="Episode index to visualize (0-based)")
    parser.add_argument("--output", default="demo_thinking.mp4",
                        help="Output video path")
    parser.add_argument("--env-type", type=str, default=None,
                        help="Environment type: metaworld, adroit, robosuite. "
                             "Auto-detected from zarr if not specified.")
    parser.add_argument("--hdf5", type=str, default=None,
                        help="HDF5 file containing RGB images (e.g. door-open-v3_topview_10demos.hdf5)")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--d-hidden", type=int, default=8192)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--n-features", type=int, default=32,
                        help="Number of top features to show")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Detect env type and override module globals ────────────────────────
    global _ENV_CFG, STATE_NAMES, ACTION_NAMES, _ACTION_LABELS, _STATE_LABELS, _CATEGORY
    from env_config import detect_env_from_zarr, get_env_config
    env_type = args.env_type or detect_env_from_zarr(args.zarr)
    env_cfg  = get_env_config(env_type)
    print(f"Env type: {env_type} — {env_cfg['description']}")

    # Update module-level env config for render_video()
    _ENV_CFG = env_cfg
    # Update STATE_NAMES/ACTION_NAMES (keep only the most informative dims)
    STATE_NAMES  = {k: v for k, v in env_cfg["state_names"].items()}
    ACTION_NAMES = {k: v for k, v in env_cfg["action_names"].items()}
    # Update neural voting labels from env_config
    _ACTION_LABELS = env_cfg["action_vote_labels"]
    _STATE_LABELS  = env_cfg["state_vote_labels"]
    _CATEGORY      = env_cfg["vote_categories"]

    # ── Load everything ──────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("LOADING COMPONENTS")
    print(f"{'='*60}")

    print(f"\n1. Loading policy + SAE ...")
    encoder, normalizer, sae = load_policy_and_sae(
        args.checkpoint, args.sae_ckpt, args.d_hidden, args.k, device
    )

    print(f"\n2. Loading demo episode {args.episode} from {args.zarr}")
    agentview_pc, eye_in_hand_pc, states, actions, rgb_images = load_demo(
        args.zarr, args.episode, env_cfg=env_cfg, hdf5_path=args.hdf5)
    T = len(agentview_pc)
    print(f"   {T} frames, pc_shape={agentview_pc.shape}, state={states.shape[1]}d")

    print(f"\n3. Running encoder+SAE on {T} frames ...")
    dual_view = env_cfg.get("n_views", 1) == 2
    latents = get_sae_latents_per_frame(
        encoder, normalizer, sae,
        agentview_pc, eye_in_hand_pc, states, device,
        dual_view=dual_view,
    )
    active_frac = (latents > 0).mean()
    print(f"   Latents: {latents.shape}, active fraction: {active_frac*100:.2f}%")

    print(f"\n4. Loading thinking profile: {args.thinking}")
    label_dict, features_info, phases = load_thinking_profile(args.thinking)
    print(f"   {len(label_dict)} feature labels, {len(phases)} discovered phases")

    # ── Render ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("RENDERING VIDEO")
    print(f"{'='*60}")

    render_video(
        agentview_pc, eye_in_hand_pc, states, actions, latents,
        label_dict, features_info, phases,
        args.output, args.fps, n_show_features=args.n_features,
        rgb_images=rgb_images,
    )


if __name__ == "__main__":
    main()
