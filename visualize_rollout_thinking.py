#!/usr/bin/env python3
"""
visualize_rollout_thinking.py
=============================
Run a LIVE rollout in the MetaWorld simulation environment and render the
policy's "thinking" visualization — identical four-panel layout to
visualize_demo_thinking.py, but driven by *actual* rollout data instead of
a pre-recorded HDF5 demo.

Pipeline
--------
  1. Load policy checkpoint  +  trained TopK-SAE  +  thinking profile
  2. Build MetaWorldV3Env from the training YAML config
  3. Run one rollout (with action-chunking, identical to eval_flow_policy.py)
     — collect per-step: point clouds, robot state, executed actions, RGB frames
  4. Run all collected frames through frozen encoder → SAE → sparse latents
  5. Render the multi-panel thinking video (same layout as demo script)

Video panels
------------
  ┌──────────────────────────────┬───────────────────────────────────────┐
  │  Top View RGB (live render)  │  Top-32 SAE Feature Activation Bars  │
  ├──────────────────────────────┤                                       │
  │  Corner View RGB (corner3)   │                                       │
  │                              │                                       │
  ├──────────────────────────────┴───────────────────────────────────────┤
  │  THINKING: neural-voting narration                                    │
  ├──────────────────────────────────────────────────────────────────────┤
  │  Feature activation heatmap timeline                                  │
  └──────────────────────────────────────────────────────────────────────┘

Usage
-----
  python visualize_rollout_thinking.py \\
      --config    IPT_3d/policy/config/metaworld_door_open_v3.yaml \\
      --ckpt      outputs/metaworld_door_open_v3/checkpoints/epoch=360-train_loss=0.002.ckpt \\
      --sae-ckpt  analysis/metaworld_door_open_v3/sae_best.pt \\
      --thinking  analysis/metaworld_door_open_v3/thinking_profile.json \\
      --output    analysis/metaworld_door_open_v3/rollout_thinking.mp4 \\
      [--env-type metaworld] [--seed 0] [--max-steps 200] [--fps 10] \\
      [--render-size 480] [--device cuda]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import subprocess
import sys
import numpy as np
import torch
import cv2

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from train_real_robot_flowpolicy_dual_view import RealRobotFlowPolicy, create_config
from flow_policy_3d.model.sae.top_k_sae import TopKSAE


# ─────────────────────────────────────────────────────────────────────────────
# 1. Loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_full_policy_and_sae(checkpoint_path, sae_ckpt_path,
                              zarr_path_hint, env_type, d_hidden, k, device):
    """
    Load the complete RealRobotFlowPolicy (for predict_action in rollout)
    AND extract its encoder+normalizer for SAE feature extraction.

    Returns
    -------
    policy      : RealRobotFlowPolicy — full policy with predict_action / reset
    encoder     : obs encoder module (frozen, for SAE feature extraction)
    normalizer  : LinearNormalizer (for preprocessing obs before encoding)
    sae         : trained TopKSAE
    n_obs_steps : int
    n_action_steps: int
    """
    cfg = create_config(zarr_path=zarr_path_hint, env_type=env_type)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "state_dicts" in ckpt:
        state_dict = ckpt["state_dicts"]["model"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    # Infer action dim from checkpoint if possible
    for key in ("model.final_conv.1.bias", "final_conv.1.bias"):
        if key in state_dict:
            ckpt_action_dim = state_dict[key].shape[0]
            cfg.policy.shape_meta["action"]["shape"] = (ckpt_action_dim,)
            cfg.shape_meta["action"]["shape"] = (ckpt_action_dim,)
            break

    policy_kwargs = dict(cfg.policy)
    policy_kwargs.pop("_target_", None)
    policy_kwargs["use_sae"] = False
    policy = RealRobotFlowPolicy(**policy_kwargs)
    policy.load_state_dict(state_dict, strict=False)
    policy = policy.to(device).eval()

    # Extract encoder and normalizer for SAE feature extraction
    encoder = policy.obs_encoder
    if hasattr(encoder, "encoder"):
        encoder = encoder.encoder
    normalizer = policy.normalizer

    n_obs_steps    = int(cfg.n_obs_steps)
    n_action_steps = int(cfg.n_action_steps)

    # Load SAE
    sae_ckpt = torch.load(sae_ckpt_path, map_location="cpu", weights_only=False)
    d_in = encoder.output_shape()
    sae = TopKSAE(d_in=d_in, d_hidden=d_hidden, k=k)
    sd = sae_ckpt.get("sae_state_dict", sae_ckpt.get("state_dict", sae_ckpt))
    sae.load_state_dict(sd)
    sae = sae.to(device).eval()

    return policy, encoder, normalizer, sae, n_obs_steps, n_action_steps


def load_thinking_profile(path):
    """Load thinking_profile.json — returns (label_dict, features_info, phases)."""
    with open(path) as f:
        profile = json.load(f)
    label_dict    = profile.get("label_dict", {})
    features_info = {feat["id"]: feat for feat in profile.get("features", [])}
    phases        = profile.get("discovered_phases", [])
    return label_dict, features_info, phases


# ─────────────────────────────────────────────────────────────────────────────
# 2. Rollout
# ─────────────────────────────────────────────────────────────────────────────

def _stack_obs(obs_deque: collections.deque, n_obs_steps: int) -> dict:
    """Stack the obs deque into (n_obs_steps, ...) arrays for predict_action."""
    obs_list = list(obs_deque)
    result   = {}
    for key in obs_list[-1]:
        arr = np.array([o[key] for o in obs_list[-n_obs_steps:]])
        if len(obs_list) < n_obs_steps:
            pad = np.repeat(arr[:1], n_obs_steps - len(obs_list), axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        result[key] = arr
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Live-thinking helpers
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _encode_single_step(encoder, normalizer, sae, pc, state, device):
    """Encode one obs frame (numpy arrays) → SAE latent vector (numpy, d_hidden)."""
    obs_dict = {
        "point_cloud": torch.from_numpy(pc[None]).to(device),
        "agent_pos":   torch.from_numpy(state[None]).to(device),
    }
    obs_t  = {k: v.unsqueeze(1) for k, v in obs_dict.items()}
    nobs_t = normalizer.normalize(obs_t)
    obs_f  = {k: v.squeeze(1) for k, v in nobs_t.items()}
    features = encoder(obs_f)
    lat, _   = sae.encode(features)
    return lat.squeeze(0).cpu().numpy()


def _render_live_thinking_frame(t, rgb_frame, corner_frame, state, action,
                                live_latents_arr,
                                demo_action_corr, demo_state_corr,
                                label_dict, env_cfg,
                                n_show_features=32, success=False):
    """
    Render a live thinking frame from SAE latents accumulated so far.
    Returns a BGR uint8 numpy array (scaled to ≤1400 px wide) for cv2.imshow.
    """
    T_so_far = live_latents_arr.shape[0]
    cur_lat  = live_latents_arr[-1]

    # Top features by cumulative firing rate (stable ordering across frames)
    firing_rates    = (live_latents_arr > 0).mean(0)
    top_fids        = np.argsort(firing_rates)[::-1][:n_show_features]
    n               = len(top_fids)
    # Within that top set, sort by current activation (highest fires = top of bars)
    top_fids_sorted = top_fids[np.argsort(cur_lat[top_fids])[::-1]]

    display_labels = []
    is_unknown_flag = []  # True if this fid has no label (out-of-distribution)
    for fid in top_fids_sorted:
        known = str(int(fid)) in label_dict
        is_unknown_flag.append(not known)
        if known:
            intent = label_dict[str(int(fid))]
            display_labels.append(f"#{fid} {intent[:42]}{'...' if len(intent) > 42 else ''}")
        else:
            display_labels.append(f"⚠ #{fid} [UNKNOWN]")

    heatmap      = live_latents_arr[:, top_fids_sorted].T   # (n, T_so_far)
    heatmap_vmax = max(heatmap.max(), 1e-6)

    # ── Narration: purely from top active SAE neuron labels ────────────────────────
    # Describe what the policy's internal representations encode — not the output actions.
    vote_categories = env_cfg.get("vote_categories", {})

    top_active = sorted(
        [(int(fid), float(cur_lat[fid]),
          label_dict.get(str(int(fid)), None),
          str(int(fid)) in label_dict)
         for fid in top_fids_sorted if cur_lat[fid] > 0.01],
        key=lambda x: -x[1]
    )
    # Hallucination: unknown neurons (not in demo distribution) firing strongly
    n_hallucinating = sum(1 for _, v, _, known in top_active if not known and v > 0.05)
    is_hallucinating = n_hallucinating >= 1
    seen, thinking_parts = set(), []
    for _fid, _val, lbl, known in top_active:
        if not known:
            continue  # skip — no semantic meaning available
        cat = vote_categories.get(lbl, lbl)
        if cat not in seen:
            thinking_parts.append(lbl[:50])
            seen.add(cat)
        if len(thinking_parts) >= 3:
            break
    if is_hallucinating:
        halluc_msg    = f"⚠ HALLUCINATING ({n_hallucinating} unknown neuron{'s' if n_hallucinating > 1 else ''} firing)"
    else:
        halluc_msg    = None
    thinking_str = "  |  ".join(thinking_parts) if thinking_parts else ("(idle)" if not is_hallucinating else "")

    # Env config helpers
    grip_indices = env_cfg.get("gripper_indices", [])
    grip_cmd_idx = env_cfg.get("gripper_cmd_action_index", None)
    grip_val = float(state[grip_indices[0]]) if grip_indices and len(state) > grip_indices[0] else 0.0
    grip_cmd = float(action[grip_cmd_idx])   if grip_cmd_idx is not None and len(action) > grip_cmd_idx else 0.0
    if grip_cmd > 0.3:
        grip_txt, grip_col = "CLOSING", "#FFA726"
    elif grip_cmd < -0.3:
        grip_txt, grip_col = "OPENING", "#42A5F5"
    else:
        grip_txt, grip_col = f"hold ({grip_val:.2f})", "#888888"

    n_active = int((cur_lat > 0.01).sum())

    fig = plt.figure(figsize=(18, 9), facecolor="#0d0d0d")
    gs  = GridSpec(3, 2,
                   width_ratios=[1, 1.2],
                   height_ratios=[3, 0.6, 1.2],
                   hspace=0.15, wspace=0.10,
                   top=0.93, bottom=0.04, left=0.04, right=0.97)

    # ── LEFT: top-view RGB + corner-view RGB ───────────────────────────────
    inner_gs   = gs[0, 0].subgridspec(2, 1, hspace=0.35)
    ax_rgb     = fig.add_subplot(inner_gs[0])
    ax_corner  = fig.add_subplot(inner_gs[1])

    ax_rgb.imshow(rgb_frame[::-1])
    ax_rgb.axis("off")
    ax_rgb.set_title("Top View (Rollout)", fontsize=7, color="#aaa", pad=2)
    result_txt = " ★ SUCCESS" if success else ""
    ax_rgb.text(0.5, -0.06, f"Step {t+1}   Gripper: {grip_txt}{result_txt}",
                transform=ax_rgb.transAxes, fontsize=6.5, color=grip_col,
                ha="center", va="top")

    if corner_frame is not None:
        ax_corner.imshow(corner_frame)
    else:
        ax_corner.set_facecolor("#111")
    ax_corner.axis("off")
    ax_corner.set_title("Corner View", fontsize=7, color="#888", pad=2)

    # ── RIGHT: feature activation bars ─────────────────────────────────────
    ax_bars = fig.add_subplot(gs[0, 1])
    ax_bars.set_facecolor("#111")
    y_pos    = np.arange(n)
    bar_vals = cur_lat[top_fids_sorted]
    bar_norm = bar_vals / max(bar_vals.max(), heatmap_vmax, 1e-6)
    colors = []
    for v, fid in zip(bar_norm, top_fids_sorted):
        known = str(int(fid)) in label_dict
        if not known and v > 0.01:
            colors.append("#FF1744")   # Hallucination — out-of-distribution neuron
        elif v > 0.5:
            colors.append("#69F0AE")   # High activation, known
        elif v > 0.2:
            colors.append("#FFA726")   # Medium activation, known
        elif v > 0.01:
            colors.append("#42A5F5")   # Low activation, known
        else:
            colors.append("#333")      # Inactive
    ax_bars.barh(y_pos, bar_norm, height=0.7, color=colors, edgecolor="none")
    ax_bars.set_yticks(y_pos)
    ax_bars.set_yticklabels(display_labels, fontsize=4.5)
    for tick_lbl, unknown in zip(ax_bars.get_yticklabels(), is_unknown_flag):
        tick_lbl.set_color("#FF4081" if unknown else "#ccc")
    ax_bars.set_xlim(-0.02, 1.2)
    ax_bars.invert_yaxis()
    ax_bars.tick_params(axis="y", length=0)
    ax_bars.tick_params(axis="x", labelsize=5, colors="#666")
    for spine in ax_bars.spines.values():
        spine.set_edgecolor("#333")
    ax_bars.set_title("SAE Feature Activations (sorted by current activation)",
                      fontsize=7, color="#aaa", pad=3)

    # ── MIDDLE: thinking narration ──────────────────────────────────────────
    ax_narr = fig.add_subplot(gs[1, :])
    ax_narr.set_facecolor("#111")
    ax_narr.axis("off")
    # THINKING line: hallucination warning in red, known semantics in blue
    ax_narr.text(0.005, 0.85, "THINKING:  ",
                 transform=ax_narr.transAxes, fontsize=10,
                 color="#aaa", fontweight="bold", va="top",
                 fontfamily="monospace")
    x_cursor = 0.13  # approximate x offset after "THINKING:  "
    if halluc_msg:
        ax_narr.text(x_cursor, 0.85, halluc_msg + ("  |  " if thinking_str else ""),
                     transform=ax_narr.transAxes, fontsize=10,
                     color="#FF1744", fontweight="bold", va="top",
                     fontfamily="monospace")
        x_cursor += 0.01  # semantic text placed just after on the same line via separate call below
        ax_narr.text(0.005, 0.45 + 0.18, thinking_str,
                     transform=ax_narr.transAxes, fontsize=9,
                     color="#42A5F5", fontweight="bold", va="top",
                     fontfamily="monospace")
    else:
        ax_narr.text(x_cursor, 0.85, thinking_str,
                     transform=ax_narr.transAxes, fontsize=10,
                     color="#42A5F5", fontweight="bold", va="top",
                     fontfamily="monospace")

    # Secondary line: top active SAE feature labels (neural evidence)
    top_feats_now = sorted(
        [(int(fid), float(cur_lat[fid]),
          label_dict.get(str(int(fid)), f"⚠ UNKNOWN #{fid}"),
          str(int(fid)) in label_dict)
         for fid in top_fids_sorted if cur_lat[fid] > 0.01],
        key=lambda x: -x[1]
    )
    feat_str = "  |  ".join(
        f"#{fid}({v:.2f}):{lbl[:25]}" + ("" if known else " ⚠")
        for fid, v, lbl, known in top_feats_now[:3]
    )
    ax_narr.text(0.005, 0.45, f"Neurons: {feat_str if feat_str else '(none active)'}",
                 transform=ax_narr.transAxes, fontsize=6.5,
                 color="#888", va="top", fontfamily="monospace")
    ax_narr.text(0.75, 0.45, f"Active: {n_active}   Step {t+1}",
                 transform=ax_narr.transAxes, fontsize=6.5,
                 color="#555", va="top", fontfamily="monospace")

    # ── BOTTOM: growing heatmap ─────────────────────────────────────────────
    ax_heat = fig.add_subplot(gs[2, :])
    ax_heat.set_facecolor("#111")
    ax_heat.imshow(heatmap, aspect="auto", interpolation="nearest",
                   cmap="inferno", vmin=0, vmax=heatmap_vmax,
                   extent=[0, T_so_far, n - 0.5, -0.5])
    ax_heat.axvline(T_so_far - 1, color="white", linewidth=1.5, alpha=0.9)
    tick_pos = list(range(0, n, max(1, n // 16)))
    ax_heat.set_yticks(tick_pos)
    ax_heat.set_yticklabels([display_labels[i][:25] for i in tick_pos],
                             fontsize=3.5, color="#888")
    ax_heat.tick_params(axis="y", length=0)
    ax_heat.tick_params(axis="x", labelsize=5, colors="#666")
    ax_heat.set_xlabel("Frame", fontsize=6, color="#666")
    ax_heat.set_title("Feature Activation Timeline (live \u2014 grows with rollout)",
                      fontsize=6, color="#aaa", pad=2)
    for spine in ax_heat.spines.values():
        spine.set_edgecolor("#333")

    result_suf = "  \u2713 SUCCESS" if success else ""
    fig.suptitle(
        f"IPT Policy Thinking (Live)  |  Step {t+1}  |  {n_active} active features{result_suf}",
        fontsize=11, color="white", y=0.97,
    )
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    h, w  = buf.shape[:2]
    scale = min(1.0, 1400 / w)
    return cv2.resize(
        cv2.cvtColor(buf, cv2.COLOR_RGB2BGR),
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_LINEAR,
    )


def run_rollout(policy, n_obs_steps, n_action_steps, max_steps,
                task_name, camera, num_points, render_size, seed, device,
                live: bool = True,
                encoder=None, normalizer=None, sae=None,
                label_dict=None, env_cfg=None, n_show_features=32,
                demo_action_corr=None, demo_state_corr=None,
                corner_camera: str = "corner3",
                env_type: str = "metaworld"):
    """
    Run one rollout and collect per-step data.
    If encoder/normalizer/sae are provided, SAE latents are computed inline
    per step (used for the live thinking window and returned to skip re-encoding).

    Returns
    -------
    pcs           : (T, N, 6)     float32
    states        : (T, D)        float32
    actions       : (T, Da)       float32
    rgb_frames    : (T, H, W, 3)  uint8   — primary camera (topview)
    corner_frames : (T, H, W, 3)  uint8   — corner_camera
    latents       : (T, d_hidden) float32  (zeros row if encoder not provided)
    success       : bool
    """
    import importlib

    if env_type == "adroit":
        # Adroit env: AdroitEnv + MujocoPointcloudWrapperAdroit (mujoco-py)
        _adroit_mod = importlib.import_module("flow_policy_3d.env.adroit.adroit")
        AdroitEnv = _adroit_mod.AdroitEnv
        _wrapper_mod = importlib.import_module("flow_policy_3d.gym_util.mjpc_diffusion_wrapper")
        MujocoPointcloudWrapperAdroit = _wrapper_mod.MujocoPointcloudWrapperAdroit

        inner_env = AdroitEnv(env_name=task_name, use_point_cloud=True)
        env = MujocoPointcloudWrapperAdroit(
            env=inner_env,
            env_name="adroit_" + task_name,
            use_point_crop=True,
        )
        _is_adroit = True
        # Get sim reference for rendering at arbitrary resolution
        _sim = inner_env.get_mujoco_sim()
        _adroit_cam = camera  # e.g. "top"
    else:
        # MetaWorld env (default)
        _mod = importlib.import_module("flow_policy_3d.env.metaworld.metaworld_v3_env")
        MetaWorldV3Env = _mod.MetaWorldV3Env
        env = MetaWorldV3Env(
            task_name=task_name,
            camera=camera,
            num_points=num_points,
            img_size=render_size,
            render_size=render_size,
            max_episode_steps=max_steps,
            seed=seed,
        )
        _is_adroit = False

    np.random.seed(seed)
    torch.manual_seed(seed)
    obs = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()

    obs_deque = collections.deque(maxlen=n_obs_steps)
    obs_deque.append(obs)

    d_hidden   = sae.d_hidden if sae is not None else 1
    pcs, states, actions, rgb_frames, corner_frames, live_latents = [], [], [], [], [], []
    is_success = False
    step_count = 0
    abort_live = False  # set True when user presses q/ESC (rollout continues)

    print(f"\nRunning rollout (max {max_steps} steps) ...")
    while step_count < max_steps:
        # ── Build stacked obs for policy inference ──────────────────────
        stacked = _stack_obs(obs_deque, n_obs_steps)
        # Only pass keys the policy expects (adroit obs has extra image/depth)
        _policy_keys = ("point_cloud", "agent_pos")
        obs_t   = {
            k: torch.from_numpy(v).float().unsqueeze(0).to(str(device))
            for k, v in stacked.items() if k in _policy_keys
        }

        # ── Predict action chunk ────────────────────────────────────────
        with torch.no_grad():
            action_dict = policy.predict_action(obs_t)
        chunk = action_dict["action"].squeeze(0).cpu().numpy()  # (n_action_steps, Da)

        # ── Execute each sub-action in the chunk ────────────────────────
        for a in chunk:
            if step_count >= max_steps:
                break

            # Record CURRENT obs (before stepping) + rendered frames
            pcs.append(obs["point_cloud"].copy())
            states.append(obs["agent_pos"].copy())
            actions.append(a.copy())

            if _is_adroit:
                # Adroit rendering via mujoco-py sim.render()
                top_raw = _sim.render(
                    width=render_size, height=render_size,
                    mode='offscreen', camera_name=_adroit_cam, device_id=0,
                )
                rgb_frames.append(top_raw[::-1].astype(np.uint8))
                # Use same camera for corner view (adroit has limited cameras)
                corner_frames.append(top_raw[::-1].astype(np.uint8))
            else:
                # MetaWorld rendering via mujoco3 renderer
                env._renderer_video.update_scene(env.env.data, camera="topview")
                top_raw = env._renderer_video.render().copy()
                rgb_frames.append(top_raw[::-1].astype(np.uint8))  # flip: MuJoCo bottom-up
                env._renderer_video.update_scene(env.env.data, camera=corner_camera)
                corner_raw = env._renderer_video.render().copy()
                corner_frames.append(corner_raw[::-1].astype(np.uint8))  # flip: MuJoCo bottom-up

            # Encode through SAE inline — used for live display AND for the final video
            if encoder is not None:
                lat = _encode_single_step(encoder, normalizer, sae,
                                          pcs[-1], states[-1], device)
            else:
                lat = np.zeros(d_hidden, dtype=np.float32)
            live_latents.append(lat)

            # Live thinking visualization window
            if live and not abort_live and encoder is not None and label_dict is not None:
                disp = _render_live_thinking_frame(
                    t=step_count,
                    rgb_frame=rgb_frames[-1],
                    corner_frame=corner_frames[-1],
                    state=states[-1],
                    action=a,
                    live_latents_arr=np.array(live_latents, dtype=np.float32),
                    demo_action_corr=demo_action_corr,
                    demo_state_corr=demo_state_corr,
                    label_dict=label_dict,
                    env_cfg=env_cfg,
                    n_show_features=n_show_features,
                    success=is_success,
                )
                cv2.imshow("Policy Thinking (Live)", disp)
                if cv2.waitKey(1) in (ord('q'), 27):
                    print("\nUser aborted live display (rollout continues).")
                    abort_live = True

            obs, reward, done, info = env.step(a)
            obs_deque.append(obs)
            step_count += 1
            if _is_adroit:
                is_success = is_success or bool(info.get("n_goal_achieved", 0) > 0)
            else:
                is_success = is_success or bool(info.get("success", False))

            if step_count % 50 == 0:
                print(f"  Step {step_count}/{max_steps}  success={is_success}")

            if done or is_success:
                break

        if done or is_success:
            break

    env.close()

    tag = "SUCCESS" if is_success else "FAILED"
    print(f"  Rollout done: {step_count} steps  [{tag}]")

    pcs           = np.array(pcs,          dtype=np.float32)  # (T, N, 6)
    states        = np.array(states,       dtype=np.float32)  # (T, D)
    actions       = np.array(actions,      dtype=np.float32)  # (T, Da)
    rgb_frames    = np.array(rgb_frames,   dtype=np.uint8)    # (T, H, W, 3)
    corner_frames = np.array(corner_frames, dtype=np.uint8)   # (T, H, W, 3)
    latents       = np.array(live_latents, dtype=np.float32)  # (T, d_hidden)

    return pcs, states, actions, rgb_frames, corner_frames, latents, is_success


# ─────────────────────────────────────────────────────────────────────────────
# 3. SAE encoding
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def get_sae_latents(encoder, normalizer, sae, pcs, states, device, batch_size=64):
    """Encode all frames: point_cloud + agent_pos → SAE latents."""
    T        = len(pcs)
    d_hidden = sae.d_hidden
    latents  = np.zeros((T, d_hidden), dtype=np.float32)

    for s in range(0, T, batch_size):
        e = min(s + batch_size, T)
        obs_dict = {
            "point_cloud": torch.from_numpy(pcs[s:e]).to(device),
            "agent_pos":   torch.from_numpy(states[s:e]).to(device),
        }
        # Normaliser expects (B, T_obs, ...) — use T_obs=1, then squeeze
        obs_t  = {k: v.unsqueeze(1) for k, v in obs_dict.items()}
        nobs_t = normalizer.normalize(obs_t)
        obs_f  = {k: v.squeeze(1) for k, v in nobs_t.items()}

        features   = encoder(obs_f)          # (B, d_in)
        lat, _     = sae.encode(features)    # (B, d_hidden)
        latents[s:e] = lat.cpu().numpy()

    return latents


# ─────────────────────────────────────────────────────────────────────────────
# 4. Correlation matrices (for neural-voting narration)
# ─────────────────────────────────────────────────────────────────────────────

def compute_corr_matrices(latents, actions, states):
    """Pearson r between each active SAE neuron and every action/state dim."""
    T, d_hidden = latents.shape
    n_action    = actions.shape[1]
    n_state     = states.shape[1]

    fire_count  = (latents > 0).sum(axis=0)
    active_fids = np.where(fire_count >= max(3, T // 20))[0]
    print(f"   Correlations for {len(active_fids)} active features ...")

    action_corr = np.zeros((d_hidden, n_action), dtype=np.float32)
    state_corr  = np.zeros((d_hidden, n_state),  dtype=np.float32)

    a_c = actions - actions.mean(0); a_s = a_c.std(0); a_s[a_s < 1e-10] = 1.0; a_n = a_c / a_s
    s_c = states  - states.mean(0);  s_s = s_c.std(0); s_s[s_s < 1e-10] = 1.0; s_n = s_c / s_s

    for fid in active_fids:
        col = latents[:, fid]; cc = col - col.mean(); cs = cc.std()
        if cs < 1e-10:
            continue
        cn = cc / cs
        action_corr[fid] = (cn[:, None] * a_n).mean(0)
        state_corr[fid]  = (cn[:, None] * s_n).mean(0)

    return action_corr, state_corr


@torch.no_grad()
def build_demo_correlations(analysis_dir, sae, zarr_path, env_cfg, device):
    """
    Build action_corr/state_corr from DEMO data (activations.npy + zarr).
    Results are cached in <analysis_dir>/demo_corr_matrices.npz so subsequent
    runs are instant.

    Returns (action_corr, state_corr) as float32 numpy arrays of shape
    (d_hidden, n_action) and (d_hidden, n_state), or (None, None) on failure.
    """
    import zarr as _zarr

    analysis_dir = pathlib.Path(analysis_dir)
    cache_path   = analysis_dir / "demo_corr_matrices.npz"

    if cache_path.exists():
        print(f"   Loading cached demo correlations: {cache_path}")
        data = np.load(str(cache_path))
        return data["action_corr"], data["state_corr"]

    acts_path = analysis_dir / "activations.npy"
    if not acts_path.exists():
        print(f"   WARNING: {acts_path} not found — live thinking will use fallback labels")
        return None, None

    if zarr_path is None:
        print("   WARNING: --zarr not provided — cannot build demo correlations")
        return None, None

    print(f"   Building demo correlations from {acts_path} + {zarr_path} ...")
    enc_feats = np.load(str(acts_path))   # (N, d_in=128)

    # Run encoder features through SAE to get latents
    sae.eval()
    lat_chunks = []
    bs = 512
    for i in range(0, len(enc_feats), bs):
        feat_t = torch.from_numpy(enc_feats[i:i+bs]).to(device)
        lat, _ = sae.encode(feat_t)
        lat_chunks.append(lat.cpu().numpy())
    demo_latents = np.concatenate(lat_chunks, axis=0)   # (N, d_hidden)

    # Load matching actions + states from zarr
    z = _zarr.open(zarr_path, mode='r')
    # Data may be nested under 'data/' group (standard zarr layout)
    data_grp = z['data'] if 'data' in z else z
    state_key  = env_cfg["zarr_keys"]["state"]
    action_key = env_cfg["zarr_keys"]["action"]
    demo_states  = data_grp[state_key][:]
    demo_actions = data_grp[action_key][:]

    N = min(len(demo_latents), len(demo_actions), len(demo_states))
    demo_latents  = demo_latents[:N]
    demo_actions  = demo_actions[:N]
    demo_states   = demo_states[:N]

    print(f"   Demo frames: {N}  latents={demo_latents.shape}")
    action_corr, state_corr = compute_corr_matrices(demo_latents, demo_actions, demo_states)

    np.savez(str(cache_path), action_corr=action_corr, state_corr=state_corr)
    print(f"   Cached demo correlations → {cache_path}")
    return action_corr, state_corr
# ─────────────────────────────────────────────────────────────────────────────

def render_thinking_video(
    pcs, states, actions, latents, rgb_frames,
    label_dict, phases,
    action_vote_labels, state_vote_labels, vote_categories,
    env_cfg,
    output_path, fps,
    n_show_features=32,
    success=False,
    demo_action_corr=None,
    demo_state_corr=None,
    corner_frames=None,
):
    """Render the full thinking video — identical layout to visualize_demo_thinking.py."""
    T        = len(pcs)
    d_hidden = latents.shape[1]

    # ── Select top features by firing rate, sort by temporal centroid ─
    firing_rates = (latents > 0).mean(0)
    top_fids     = np.argsort(firing_rates)[::-1][:n_show_features]
    phase_arr    = np.linspace(0, 1, T)
    centroids    = []
    for fid in top_fids:
        act = latents[:, fid]
        centroids.append(float(phase_arr[act > 0].mean()) if (act > 0).any() else 0.5)
    top_fids = top_fids[np.argsort(centroids)]

    display_labels = []
    is_unknown_flag = []  # True if this fid has no label (out-of-distribution)
    for fid in top_fids:
        known = str(int(fid)) in label_dict
        is_unknown_flag.append(not known)
        if known:
            intent = label_dict[str(int(fid))]
            display_labels.append(f"#{fid} {intent[:42]}{'...' if len(intent) > 42 else ''}")
        else:
            display_labels.append(f"⚠ #{fid} [UNKNOWN]")

    heatmap      = latents[:, top_fids].T            # (n_show, T)
    heatmap_vmax = max(heatmap.max(), 1e-6)
    n            = len(top_fids)

    # ── Env config helpers ─────────────────────────────────────────────
    grip_indices  = env_cfg.get("gripper_indices") or []
    grip_cmd_idx  = env_cfg.get("gripper_cmd_action_index", None)
    _has_gripper  = bool(grip_indices or grip_cmd_idx is not None)

    print(f"\nRendering {T} frames ...")
    frame_images = []

    for t in range(T):
        fig = plt.figure(figsize=(20, 10), facecolor="#0d0d0d")
        gs  = GridSpec(3, 2,
                       width_ratios=[1, 1.2],
                       height_ratios=[3, 0.6, 1.2],
                       hspace=0.15, wspace=0.10,
                       top=0.93, bottom=0.04, left=0.04, right=0.97)

        progress_pct = t / max(T - 1, 1) * 100

        # ── Gripper state ───────────────────────────────────────────────
        grip_val = float(states[t, grip_indices[0]]) if grip_indices and states.shape[1] > grip_indices[0] else 0.0
        grip_cmd = float(actions[t, grip_cmd_idx])   if grip_cmd_idx is not None and actions.shape[1] > grip_cmd_idx else 0.0
        if not _has_gripper:
            grip_txt, grip_col = "dexterous hand", "#888888"
        elif grip_cmd > 0.3:
            grip_txt, grip_col = "CLOSING", "#FFA726"
        elif grip_cmd < -0.3:
            grip_txt, grip_col = "OPENING", "#42A5F5"
        else:
            grip_txt, grip_col = f"hold ({grip_val:.2f})", "#888888"

        # ════════════════════════════════════════════════════════════════
        # LEFT: two stacked sub-panels
        # ════════════════════════════════════════════════════════════════
        inner_gs = gs[0, 0].subgridspec(2, 1, hspace=0.35)
        ax_rgb   = fig.add_subplot(inner_gs[0])
        ax_front = fig.add_subplot(inner_gs[1])

        # Panel 1 — RGB from live env render ─────────────────────────────
        ax_rgb.imshow(rgb_frames[t][::-1])
        ax_rgb.axis("off")
        ax_rgb.set_title("Top View (Rollout)", fontsize=7, color="#aaa", pad=2)
        result_txt = " \u2605 SUCCESS" if success and t == T - 1 else ""
        ax_rgb.text(0.5, -0.06,
                    f"Step {t+1}/{T}   Gripper: {grip_txt}{result_txt}",
                    transform=ax_rgb.transAxes, fontsize=6.5, color=grip_col,
                    ha="center", va="top")

        # Panel 2 — Corner view RGB ───────────────────────────────────────────
        if corner_frames is not None:
            ax_front.imshow(corner_frames[t])
        else:
            ax_front.set_facecolor("#111")
        ax_front.axis("off")
        ax_front.set_title("Corner View", fontsize=7, color="#888", pad=2)

        # ════════════════════════════════════════════════════════════════
        # RIGHT: Feature Activation Bars
        # ════════════════════════════════════════════════════════════════
        ax_bars = fig.add_subplot(gs[0, 1])
        ax_bars.set_facecolor("#111")

        y_pos    = np.arange(n)
        bar_vals = latents[t, top_fids]
        bar_norm = bar_vals / max(bar_vals.max(), heatmap_vmax, 1e-6)

        colors = []
        for v, fid in zip(bar_norm, top_fids):
            known = str(int(fid)) in label_dict
            if not known and v > 0.01:
                colors.append("#FF1744")   # Hallucination — out-of-distribution neuron
            elif v > 0.5:
                colors.append("#69F0AE")   # High activation, known
            elif v > 0.2:
                colors.append("#FFA726")   # Medium activation, known
            elif v > 0.01:
                colors.append("#42A5F5")   # Low activation, known
            else:
                colors.append("#333")      # Inactive

        ax_bars.barh(y_pos, bar_norm, height=0.7, color=colors, edgecolor="none")
        ax_bars.set_yticks(y_pos)
        ax_bars.set_yticklabels(display_labels, fontsize=4.5)
        for tick_lbl, unknown in zip(ax_bars.get_yticklabels(), is_unknown_flag):
            tick_lbl.set_color("#FF4081" if unknown else "#ccc")
        ax_bars.set_xlim(-0.02, 1.2)
        ax_bars.invert_yaxis()
        ax_bars.tick_params(axis="y", length=0)
        ax_bars.tick_params(axis="x", labelsize=5, colors="#666")
        for spine in ax_bars.spines.values():
            spine.set_edgecolor("#333")
        ax_bars.set_title("SAE Feature Activations (sorted by when they fire)",
                          fontsize=7, color="#aaa", pad=3)

        # ════════════════════════════════════════════════════════════════
        # MIDDLE: Narration from top active SAE neuron labels
        # ════════════════════════════════════════════════════════════════
        ax_narr = fig.add_subplot(gs[1, :])
        ax_narr.set_facecolor("#111")
        ax_narr.axis("off")

        n_active = int((latents[t] > 0.01).sum())
        lat_t    = latents[t]

        top_active_t = sorted(
            [(int(fid), float(lat_t[fid]),
              label_dict.get(str(int(fid)), None),
              str(int(fid)) in label_dict)
             for fid in top_fids if lat_t[fid] > 0.01],
            key=lambda x: -x[1]
        )
        # Hallucination: unknown neurons (not in demo distribution) firing strongly
        n_hallucinating = sum(1 for _, v, _, known in top_active_t if not known and v > 0.05)
        is_hallucinating = n_hallucinating >= 1
        seen, thinking_parts = set(), []
        for _fid, _val, lbl, known in top_active_t:
            if not known:
                continue  # skip — no semantic meaning available
            cat = vote_categories.get(lbl, lbl)
            if cat not in seen:
                thinking_parts.append(lbl[:50])
                seen.add(cat)
            if len(thinking_parts) >= 3:
                break
        if is_hallucinating:
            halluc_msg  = f"⚠ HALLUCINATING ({n_hallucinating} unknown neuron{'s' if n_hallucinating > 1 else ''} firing)"
        else:
            halluc_msg  = None
        thinking_str = "  |  ".join(thinking_parts) if thinking_parts else ("(idle)" if not is_hallucinating else "")

        current_phase = "Unknown"
        for p in phases:
            if p["start_pct"] <= progress_pct <= p["end_pct"]:
                current_phase = f"{p['name']} ({p['start_pct']:.0f}–{p['end_pct']:.0f}%): {p['description']}"
                break

        # THINKING line: hallucination warning in red, known semantics in blue
        ax_narr.text(0.005, 0.85, "THINKING:  ",
                     transform=ax_narr.transAxes, fontsize=10,
                     color="#aaa", fontweight="bold", va="top",
                     fontfamily="monospace")
        x_cursor = 0.13
        if halluc_msg:
            ax_narr.text(x_cursor, 0.85, halluc_msg + ("  |  " if thinking_str else ""),
                         transform=ax_narr.transAxes, fontsize=10,
                         color="#FF1744", fontweight="bold", va="top",
                         fontfamily="monospace")
            ax_narr.text(0.005, 0.45 + 0.18, thinking_str,
                         transform=ax_narr.transAxes, fontsize=9,
                         color="#42A5F5", fontweight="bold", va="top",
                         fontfamily="monospace")
        else:
            ax_narr.text(x_cursor, 0.85, thinking_str,
                         transform=ax_narr.transAxes, fontsize=10,
                         color="#42A5F5", fontweight="bold", va="top",
                         fontfamily="monospace")
        ax_narr.text(0.005, 0.45, f"Phase: {current_phase}    ({n_active} active features)",
                     transform=ax_narr.transAxes, fontsize=7,
                     color="#888", va="top", fontfamily="monospace")

        active_feats = sorted(
            [(int(fid), latents[t, fid],
              label_dict.get(str(int(fid)), f"⚠ UNKNOWN #{fid}"),
              str(int(fid)) in label_dict)
             for fid in top_fids if latents[t, fid] > 0.01],
            key=lambda x: -x[1]
        )
        top3_str = "  |  ".join(
            f"#{fid} ({v:.2f}): {intent[:40]}" + ("" if known else " ⚠")
            for fid, v, intent, known in active_feats[:3]
        )
        ax_narr.text(0.005, 0.10, f"Features: {top3_str}",
                     transform=ax_narr.transAxes, fontsize=6.5,
                     color="#666", va="top", fontfamily="monospace")

        # ════════════════════════════════════════════════════════════════
        # BOTTOM: Heatmap timeline
        # ════════════════════════════════════════════════════════════════
        ax_heat = fig.add_subplot(gs[2, :])
        ax_heat.set_facecolor("#111")
        ax_heat.imshow(heatmap, aspect="auto", interpolation="nearest",
                       cmap="inferno", vmin=0, vmax=heatmap_vmax,
                       extent=[0, T, n - 0.5, -0.5])
        ax_heat.axvline(t, color="white", linewidth=1.5, alpha=0.9)

        for p in phases:
            frame_lo = int(p["start_pct"] / 100 * T)
            frame_hi = int(p["end_pct"]   / 100 * T)
            ax_heat.axvspan(frame_lo, frame_hi, alpha=0.08, color="#42A5F5")
            ax_heat.text((frame_lo + frame_hi) / 2, -0.8, p["name"],
                         ha="center", fontsize=4.5, color="#888", clip_on=True)

        tick_pos = list(range(0, n, max(1, n // 16)))
        ax_heat.set_yticks(tick_pos)
        ax_heat.set_yticklabels([display_labels[i][:25] for i in tick_pos],
                                fontsize=3.5, color="#888")
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.tick_params(axis="x", labelsize=5, colors="#666")
        ax_heat.set_xlabel("Frame", fontsize=6, color="#666")
        ax_heat.set_title("Feature Activation Timeline",
                          fontsize=6, color="#aaa", pad=2)
        for spine in ax_heat.spines.values():
            spine.set_edgecolor("#333")

        # ── Title ───────────────────────────────────────────────────────
        result_suf = "  ✓ SUCCESS" if success else ""
        fig.suptitle(
            f"Rollout Thinking Visualization  |  "
            f"Frame {t+1}/{T}  ({progress_pct:.0f}%){result_suf}  |  "
            f"{n_active} active features",
            fontsize=11, color="white", y=0.97
        )

        # ── Rasterise ───────────────────────────────────────────────────
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frame_images.append(buf)
        plt.close(fig)
        if (t + 1) % 50 == 0 or t == T - 1:
            print(f"  Rendered {t+1}/{T} frames", flush=True)

    # ── Encode to MP4 via ffmpeg ────────────────────────────────────────
    H, W, _ = frame_images[0].shape
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nEncoding video: {W}x{H} @ {fps}fps → {output_path}")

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
        print(f"WARNING: ffmpeg error:\n{proc.stderr.read().decode()}")
    else:
        print(f"Video saved: {output_path}  ({T} frames, {T/fps:.1f}s @ {fps}fps)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run a live rollout and visualize policy thinking"
    )
    parser.add_argument("--config",   required=True,
                        help="Training YAML config (e.g. IPT_3d/policy/config/metaworld_door_open_v3.yaml)")
    parser.add_argument("--ckpt",     required=True,
                        help="Policy checkpoint (.ckpt)")
    parser.add_argument("--sae-ckpt", required=True,
                        help="Trained SAE checkpoint (sae_best.pt)")
    parser.add_argument("--thinking", required=True,
                        help="thinking_profile.json from extract_thinking.py")
    parser.add_argument("--output",   default="rollout_thinking.mp4",
                        help="Output video path")
    parser.add_argument("--env-type", default=None,
                        help="metaworld / adroit / robosuite (auto-detected from config)")
    parser.add_argument("--task",     default=None,
                        help="Override task name from config (e.g. door-open-v3)")
    parser.add_argument("--camera",   default=None,
                        help="Override camera name from config (e.g. topview)")
    parser.add_argument("--seed",         type=int, default=0)
    parser.add_argument("--max-steps",    type=int, default=200)
    parser.add_argument("--render-size",  type=int, default=480,
                        help="Env render resolution for the right-side RGB panel (default 480)")
    parser.add_argument("--fps",          type=int, default=10)
    parser.add_argument("--d-hidden",     type=int, default=8192)
    parser.add_argument("--k",            type=int, default=32)
    parser.add_argument("--n-features",   type=int, default=32)
    parser.add_argument("--device",       default="cuda")
    parser.add_argument("--zarr",         default=None,
                        help="Zarr dataset path used to pre-compute golden demo correlations "
                             "(recommended for accurate live thinking display)")
    parser.add_argument("--no-live",      action="store_true",
                        help="Disable live cv2 windows (use for headless/server environments)")
    args = parser.parse_args()
    live = not args.no_live

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Read task / camera from YAML config ──────────────────────────────────
    from omegaconf import OmegaConf
    yaml_cfg = OmegaConf.load(args.config)
    task_name  = args.task   or str(yaml_cfg.env_runner.task_name)
    num_points = int(yaml_cfg.env_runner.get("num_points", 1024))
    env_type   = args.env_type  # can be None — create_config auto-detects

    # ── Load env config for labels and vote logic ─────────────────────────────
    from env_config import get_env_config, detect_env_from_zarr
    if env_type is None:
        # Infer from config file path or task name
        config_lower = args.config.lower()
        if "adroit" in config_lower:
            env_type = "adroit"
        elif "robosuite" in config_lower:
            env_type = "robosuite"
        else:
            env_type = "metaworld"

    # Camera default depends on env type (adroit uses "top", metaworld uses "topview")
    _default_cam = "top" if env_type == "adroit" else "topview"
    camera = args.camera or str(yaml_cfg.env_runner.get("camera", _default_cam))

    print(f"Task: {task_name}   Camera: {camera}   env-type: {env_type}")

    env_cfg = get_env_config(env_type)
    print(f"Env config: {env_cfg['description']}")

    # ── Load policy + SAE ─────────────────────────────────────────────────────
    print(f"\n{'='*60}\nLOADING COMPONENTS\n{'='*60}")
    print("1. Loading policy + SAE ...")
    policy, encoder, normalizer, sae, n_obs_steps, n_action_steps = load_full_policy_and_sae(
        checkpoint_path=args.ckpt,
        sae_ckpt_path=args.sae_ckpt,
        zarr_path_hint=None,
        env_type=env_type,
        d_hidden=args.d_hidden,
        k=args.k,
        device=device,
    )

    # ── Load thinking profile ─────────────────────────────────────────────────
    print("2. Loading thinking profile ...")
    label_dict, features_info, phases = load_thinking_profile(args.thinking)
    print(f"   {len(label_dict)} labelled neurons, {len(phases)} phases")

    # ── Build / load demo correlation matrices ────────────────────────────────
    analysis_dir = pathlib.Path(args.sae_ckpt).parent
    print(f"\n2b. Building demo correlation matrices (analysis_dir={analysis_dir}) ...")
    demo_action_corr, demo_state_corr = build_demo_correlations(
        analysis_dir=analysis_dir,
        sae=sae,
        zarr_path=args.zarr,
        env_cfg=env_cfg,
        device=device,
    )
    if demo_action_corr is not None:
        print(f"    Demo corr ready: action_corr={demo_action_corr.shape}  state_corr={demo_state_corr.shape}")
    else:
        print("    Demo corr unavailable — live narration will use feature label fallback")

    # ── Run rollout ───────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nROLLOUT\n{'='*60}")
    print(f"3. Running rollout: task={task_name}  seed={args.seed}  max_steps={args.max_steps}")
    if live:
        print("Live window: ON  (policy thinking shown per step — press q/ESC to hide)")
    else:
        print("Live window: OFF (headless mode)")

    pcs, states, actions, rgb_frames, corner_frames, latents, success = run_rollout(
        policy=policy,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        max_steps=args.max_steps,
        task_name=task_name,
        camera=camera,
        num_points=num_points,
        render_size=args.render_size,
        seed=args.seed,
        device=device,
        live=live,
        encoder=encoder,
        normalizer=normalizer,
        sae=sae,
        label_dict=label_dict,
        env_cfg=env_cfg,
        n_show_features=args.n_features,
        demo_action_corr=demo_action_corr,
        demo_state_corr=demo_state_corr,
        corner_camera="corner3",
        env_type=env_type,
    )
    cv2.destroyAllWindows()  # close live window before rendering final video
    T = len(pcs)
    active_frac = (latents > 0).mean()
    print(f"   {T} frames collected  |  pcs={pcs.shape}  states={states.shape[1]}d")
    print(f"   Latents:  {latents.shape}  active fraction: {active_frac:.2%}")

    # ── Render video ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nRENDERING VIDEO\n{'='*60}")
    try:
        render_thinking_video(
            pcs=pcs,
            states=states,
            actions=actions,
            latents=latents,
            rgb_frames=rgb_frames,
            label_dict=label_dict,
            phases=phases,
            action_vote_labels=env_cfg["action_vote_labels"],
            state_vote_labels=env_cfg["state_vote_labels"],
            vote_categories=env_cfg["vote_categories"],
            env_cfg=env_cfg,
            output_path=args.output,
            fps=args.fps,
            n_show_features=args.n_features,
            success=success,
            demo_action_corr=demo_action_corr,
            demo_state_corr=demo_state_corr,
            corner_frames=corner_frames,
        )
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
