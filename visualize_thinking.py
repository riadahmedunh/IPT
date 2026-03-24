#!/usr/bin/env python3
"""
visualize_thinking.py
=====================
"What is the robot thinking?" — Human-readable SAE policy visualization.

For a chosen demo episode this script produces a single, self-explanatory figure:

  Row 1  — Agentview RGB point cloud (top-down), EEF marker, predicted path
  Row 2  — Active SAE concepts as coloured "thought chips" (plain English labels)
  Row 3  — Plain-English action summary ("Moving DOWN · CLOSING gripper")

Usage
-----
conda run -n grasp_splats python visualize_thinking.py \
    --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \
    --zarr /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \
    --output vis_thinking/ \
    --episode 0 \
    --n-frames 8 \
    --state-labels "reaching,above object,grasping,lifting,pouring,returning"

The --state-labels argument is optional.  Provide comma-separated human phase names
(fewer labels than frames is fine — they are stretched automatically).  Each label
appears as a yellow banner between the point-cloud scene and the SAE chip row, so you
can quickly check whether the policy's "thinking" matches the actual task state.

No external dependencies beyond the project env (matplotlib, numpy, torch, zarr).
"""

from __future__ import annotations

import sys, os, argparse, pathlib, json
import numpy as np
import torch
import zarr
import matplotlib
# Backend is chosen later in main() — Agg for save, interactive for --interactive
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

# Module-level gripper command index (overridden in main() via --env-type)
_GRIP_CMD_IDX: int = 6

# ─────────────────────────────────────────────────────────────────────────────
# Label translation
# ─────────────────────────────────────────────────────────────────────────────

# Each token in an auto_label maps to a short human phrase and a category colour
_TOKEN_MAP: dict[str, tuple[str, str]] = {
    # Spatial / positional
    "eef_high":         ("Hand HIGH",           "#42A5F5"),   # blue
    "eef_low":          ("Hand LOW",             "#1565C0"),   # dark blue
    "positive_eef_z":   ("Hand moving UP",       "#64B5F6"),
    "negative_eef_z":   ("Hand moving DOWN",     "#1E88E5"),
    "positive_eef_y":   ("Hand FORWARD",         "#26C6DA"),
    "negative_eef_y":   ("Hand BACKWARD",        "#00838F"),
    "positive_eef_x":   ("Hand RIGHT",           "#80DEEA"),
    "negative_eef_x":   ("Hand LEFT",            "#006064"),
    # Motion directions
    "drives_delta_y":   ("Controls Y-motion",    "#66BB6A"),   # green
    "drives_delta_x":   ("Controls X-motion",    "#388E3C"),
    "drives_delta_z":   ("Controls Z-motion",    "#A5D6A7"),
    "drives_delta_yaw": ("Controls YAW",         "#AED581"),
    "drives_delta_roll":("Controls ROLL",        "#C5E1A5"),
    # Gripper
    "drives_gripper_cmd":("→ GRIPPER",           "#FFA726"),   # orange
    "gripper_cmd":      ("→ GRIPPER",            "#FB8C00"),
    # Task phase
    "onset":            ("Task STARTING",        "#AB47BC"),   # purple
    "offset":           ("Task ENDING",          "#7B1FA2"),
    "negative_episode_phase": ("Early phase",    "#CE93D8"),
    "positive_episode_phase": ("Late phase",     "#9C27B0"),
    # Joints (less interesting — greyed)
    "positive_joint_1": ("Joint-1 (+)",          "#90A4AE"),
    "negative_joint_1": ("Joint-1 (−)",          "#78909C"),
    "positive_joint_2": ("Joint-2 (+)",          "#90A4AE"),
    "negative_joint_2": ("Joint-2 (−)",          "#78909C"),
    "positive_joint_3": ("Joint-3 (+)",          "#90A4AE"),
    "negative_joint_3": ("Joint-3 (−)",          "#78909C"),
    "positive_joint_4": ("Joint-4 (+)",          "#B0BEC5"),
    "negative_joint_4": ("Joint-4 (−)",          "#9E9E9E"),
    # Context
    "global_context":   ("Scene overview",       "#EF5350"),   # red
    "unlabelled":       ("Unknown concept",      "#616161"),
}

def label_to_human(auto_label: str, neuron_id: int) -> tuple[str, str]:
    """
    Convert an auto_label string like 'onset | drives_gripper_cmd | negative_eef_z'
    into the most salient human phrase and a colour for display.
    Returns (human_text, hex_colour).
    """
    if not auto_label or auto_label.strip() == "unlabelled":
        return f"Concept {neuron_id}", "#757575"

    tokens = [t.strip() for t in auto_label.split("|")]

    # Priority order: gripper > phase > spatial > motion > joint > context
    priority = [
        "drives_gripper_cmd", "gripper_cmd",
        "onset", "offset",
        "eef_high", "eef_low",
        "positive_eef_z", "negative_eef_z",
        "positive_eef_y", "negative_eef_y",
        "positive_eef_x", "negative_eef_x",
        "drives_delta_y", "drives_delta_x", "drives_delta_z",
        "drives_delta_yaw", "drives_delta_roll",
        "negative_episode_phase", "positive_episode_phase",
        "global_context",
    ]
    for key in priority:
        if key in tokens:
            human, colour = _TOKEN_MAP.get(key, (key.replace("_", " "), "#9E9E9E"))
            # Append secondary info if informative
            extras = [t for t in tokens if t != key and t not in (
                      "unlabelled", "positive_joint_1", "negative_joint_1",
                      "positive_joint_2", "negative_joint_2")]
            if extras:
                extra_human = _TOKEN_MAP.get(extras[0], (extras[0].replace("_", " "),))[0]
                human = f"{human} + {extra_human}"
            return human[:38], colour

    # Fallback: first token
    key = tokens[0]
    human, colour = _TOKEN_MAP.get(key, (key.replace("_", " "), "#9E9E9E"))
    return human[:38], colour


def action_to_english(action: np.ndarray, prev_eef: np.ndarray | None) -> str:
    """
    Translate a 7-DOF action vector into one plain-English line.
    action = [abs_x, abs_y, abs_z, rx, ry, rz, gripper]
    We infer intent from the direction the EEF is heading.
    """
    gripper_idx = _GRIP_CMD_IDX
    gripper = action[gripper_idx] if len(action) > gripper_idx else 0.0
    gripper_str = "🤏 CLOSING gripper" if gripper > 0 else "✋ OPEN gripper"

    if prev_eef is not None:
        dx = action[0] - prev_eef[0]
        dy = action[1] - prev_eef[1]
        dz = action[2] - prev_eef[2]

        parts = []
        thresh = 0.005  # meters
        if abs(dz) > thresh:
            parts.append("⬆ UP" if dz > 0 else "⬇ DOWN")
        if abs(dy) > thresh:
            parts.append("⬆ FWD" if dy > 0 else "⬇ BACK")
        if abs(dx) > thresh:
            parts.append("→ RIGHT" if dx > 0 else "← LEFT")
        # rotation
        drz = action[5] - 0  # if we had prev rot, but use magnitude
        if abs(action[3]) > 0.05 or abs(action[4]) > 0.05:
            parts.append("↻ rotating")

        move_str = "  ·  ".join(parts) if parts else "holding"
        return f"{move_str}   |   {gripper_str}"
    else:
        xyz_str = f"X={action[0]:+.3f}  Y={action[1]:+.3f}  Z={action[2]:+.3f}"
        return f"{xyz_str}   |   {gripper_str}"


# ─────────────────────────────────────────────────────────────────────────────
# Policy loading (minimal — just what we need)
# ─────────────────────────────────────────────────────────────────────────────

def load_policy(checkpoint: str, zarr_path: str, device: torch.device,
                sae_d_hidden: int = 8192, sae_k: int = 32,
                env_type: str | None = None):
    from train_real_robot_flowpolicy_dual_view import (
        RealRobotFlowPolicy, RealRobotDataset, create_config,
    )
    from finetune_with_sae import setup_normalizer

    cfg = create_config(zarr_path=zarr_path, env_type=env_type)
    cfg.task.dataset.zarr_path = zarr_path

    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=False)
    policy_cfg.pop("_target_", None)
    if "shape_meta" in policy_cfg:
        policy_cfg["shape_meta"] = OmegaConf.create(policy_cfg["shape_meta"])
    if "pointcloud_encoder_cfg" in policy_cfg:
        policy_cfg["pointcloud_encoder_cfg"] = OmegaConf.create(policy_cfg["pointcloud_encoder_cfg"])
    policy_cfg.pop("crop_shape", None)
    policy_cfg.update(dict(
        use_sae=True, sae_d_hidden=sae_d_hidden, sae_k=sae_k,
        sae_rec_loss_weight=0.1, sae_aux_loss_weight=0.3,
        sae_checkpoint=None, sae_dead_neuron_threshold=500, log_dir=None,
    ))
    policy = RealRobotFlowPolicy(**policy_cfg)

    # Load checkpoint directly onto the target device to avoid holding
    # a CPU copy + GPU copy simultaneously (which doubles VRAM/RAM usage).
    torch.cuda.empty_cache()
    print(f"Loading checkpoint: {checkpoint}")
    try:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    except RuntimeError as e:
        print(f"⚠️  Could not load checkpoint onto {device} ({e}); falling back to CPU.")
        device = torch.device("cpu")
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)

    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    policy.load_state_dict(state, strict=False)
    policy = policy.to(device)

    ds = RealRobotDataset(
        zarr_path=zarr_path, horizon=cfg.horizon,
        n_obs_steps=cfg.n_obs_steps,
        n_action_steps=cfg.policy.n_action_steps, train=True,
    )
    setup_normalizer(policy, ds)

    # Move normalizer tensors (stats) to the same device as the model so that
    # policy.normalizer.normalize() outputs device tensors directly.
    if hasattr(policy, "normalizer") and policy.normalizer is not None:
        policy.normalizer.to(device)

    policy.eval()
    print(f"✅ Policy loaded on {device}")
    return policy, ds, device


# ─────────────────────────────────────────────────────────────────────────────
# Main visualization
# ─────────────────────────────────────────────────────────────────────────────

def load_labels() -> dict[int, str]:
    p = ROOT / "analysis" / "auto_labels.json"
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    raw = data.get("label_dict", data)
    return {int(k): v for k, v in raw.items() if not isinstance(v, dict)}


def enable_zoom_on_3d_axes(fig, axes_list):
    """Enable scroll-wheel zoom on 3D axes (same as visualize_zarr_pointclouds.py)."""
    def on_scroll(event):
        if event.inaxes is None:
            return
        ax = event.inaxes
        if ax not in axes_list:
            return
        zoom_factor = 1.1 if event.button == "down" else 0.9
        xlim = ax.get_xlim3d()
        ylim = ax.get_ylim3d()
        zlim = ax.get_zlim3d()
        xc = (xlim[0] + xlim[1]) / 2;  xr = (xlim[1] - xlim[0]) * zoom_factor / 2
        yc = (ylim[0] + ylim[1]) / 2;  yr = (ylim[1] - ylim[0]) * zoom_factor / 2
        zc = (zlim[0] + zlim[1]) / 2;  zr = (zlim[1] - zlim[0]) * zoom_factor / 2
        ax.set_xlim3d([xc - xr, xc + xr])
        ax.set_ylim3d([yc - yr, yc + yr])
        ax.set_zlim3d([zc - zr, zc + zr])
        fig.canvas.draw_idle()
    fig.canvas.mpl_connect("scroll_event", on_scroll)


def render_pointcloud_3d(ax, pc_xyz: np.ndarray, pc_rgb: np.ndarray,
                          eef_xyz: np.ndarray, future_xyz: np.ndarray,
                          title: str, max_points: int = 8192) -> None:
    """
    Full 3D scatter — same approach as visualize_zarr_pointclouds.py.
    pc_xyz : (N,3)   pc_rgb : (N,3) raw stored values
    eef_xyz: (3,)    future_xyz: (K,3)
    """
    # Filter background using non-zero XYZ (same as visualize_zarr_pointclouds.py)
    valid_mask = np.any(pc_xyz != 0, axis=1)
    if valid_mask.sum() < 50:
        valid_mask = np.ones(len(pc_xyz), dtype=bool)

    pts     = pc_xyz[valid_mask]
    rgb_raw = pc_rgb[valid_mask].astype(np.float32)

    # Normalize to [0,1] — same as visualize_zarr_pointclouds.py: / 255.0
    rgb = np.clip(rgb_raw / 255.0, 0, 1)

    if len(pts) > max_points:
        sel = np.random.choice(len(pts), max_points, replace=False)
        pts, rgb = pts[sel], rgb[sel]

    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=rgb, s=1, alpha=0.8, rasterized=True, linewidths=0)

    # Equal aspect ratio (same as visualize_zarr_pointclouds.py)
    if len(pts) > 1:
        max_range = np.array([np.ptp(pts[:, 0]),
                               np.ptp(pts[:, 1]),
                               np.ptp(pts[:, 2])]).max() / 2.0
        mid = pts.mean(axis=0)
        ax.set_xlim3d(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim3d(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim3d(mid[2] - max_range, mid[2] + max_range)

    # EEF marker
    ax.scatter([eef_xyz[0]], [eef_xyz[1]], [eef_xyz[2]],
               marker="*", s=200, color="white",
               edgecolors="black", linewidths=0.8, depthshade=False)

    # Predicted future path
    if future_xyz.shape[0] > 0:
        n      = future_xyz.shape[0]
        colors = plt.cm.autumn(np.linspace(0, 1, n))
        ax.scatter(future_xyz[:, 0], future_xyz[:, 1], future_xyz[:, 2],
                   c=colors, s=18, depthshade=False)
        ax.plot(future_xyz[:, 0], future_xyz[:, 1], future_xyz[:, 2],
                color="yellow", linewidth=1.2, alpha=0.7)

    ax.set_xlabel("X (m)", fontsize=6, color="#888", labelpad=1)
    ax.set_ylabel("Y (m)", fontsize=6, color="#888", labelpad=1)
    ax.set_zlabel("Z (m)", fontsize=6, color="#888", labelpad=1)
    ax.set_title(title, fontsize=8, color="white", pad=3)
    ax.tick_params(labelsize=5, colors="#888")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.2)


def draw_thought_chips(ax, concepts: list[tuple[str, str]]) -> None:
    """
    Draw coloured rounded-rectangle chips with concept text, arranged in 2 rows.
    concepts: list of (human_text, hex_colour)
    """
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("#111111")

    if not concepts:
        ax.text(0.5, 0.5, "( no active concepts )",
                ha="center", va="center", fontsize=8, color="#666")
        return

    n        = len(concepts)
    cols     = min(n, 4)
    rows     = (n + cols - 1) // cols
    chip_w   = 0.88 / cols
    chip_h   = 0.38 / rows
    pad_x    = (1.0 - cols * chip_w) / (cols + 1)
    pad_y    = (1.0 - rows * chip_h) / (rows + 1)

    for i, (text, colour) in enumerate(concepts):
        r, c = divmod(i, cols)
        x = pad_x * (c + 1) + chip_w * c
        y = 1.0 - (pad_y * (r + 1) + chip_h * (r + 1))    # top→bottom

        rect = mpatches.FancyBboxPatch(
            (x, y), chip_w - 0.01, chip_h - 0.02,
            boxstyle="round,pad=0.01",
            linewidth=0, facecolor=colour, alpha=0.88,
            transform=ax.transAxes, clip_on=True,
        )
        ax.add_patch(rect)
        ax.text(x + (chip_w - 0.01) / 2,
                y + (chip_h - 0.02) / 2,
                text, ha="center", va="center",
                fontsize=6.2, fontweight="bold",
                color="white", transform=ax.transAxes,
                clip_on=True)


def make_consciousness_strip(
    policy,
    zarr_path:    str,
    labels:       dict[int, str],
    device,
    ep_idx:       int,
    n_frames:     int,
    out_path:     pathlib.Path,
    state_labels: list[str] | None = None,
) -> None:
    """Build and save the full consciousness strip figure."""
    z       = zarr.open(zarr_path, mode="r")
    ep_ends = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])

    ep_s = int(ep_starts[ep_idx])
    ep_e = int(ep_ends[ep_idx])
    ep_len = ep_e - ep_s
    To   = 2   # n_obs_steps

    # Evenly space frames, avoiding the last To frames
    usable = ep_len - To
    frame_steps = np.linspace(0, usable - 1, n_frames, dtype=int)

    # Resolve state labels — stretch/crop to match n_frames
    _slabels: list[str] = []
    if state_labels:
        if len(state_labels) == n_frames:
            _slabels = list(state_labels)
        else:
            # Interpolate: map label indices evenly across frames
            idxs = np.round(np.linspace(0, len(state_labels) - 1, n_frames)).astype(int)
            _slabels = [state_labels[i] for i in idxs]

    has_state_row = bool(_slabels)

    # ── Figure layout ──────────────────────────────────────────────────────
    # Rows: scene | state-label (optional) | thoughts | action text
    row_h = [3, 0.42, 1.4, 0.55] if has_state_row else [3, 1.4, 0.55]
    n_rows = len(row_h)
    fig = plt.figure(figsize=(n_frames * 3.2, sum(row_h) + 0.8),
                     facecolor="#0d0d0d")
    gs  = fig.add_gridspec(n_rows, n_frames,
                           height_ratios=row_h,
                           hspace=0.06, wspace=0.04,
                           top=0.91, bottom=0.04, left=0.01, right=0.99)

    fig.suptitle(
        f"What is the robot thinking?  —  Demo episode {ep_idx}  "
        f"(★ = robot hand,  ●●● = predicted path,  chips = active concepts)",
        fontsize=10, color="white", y=0.975,
    )

    # Pre-load the full episode actions for delta computation
    ep_actions = np.array(z["data"]["action"][ep_s: ep_e])

    print(f"Rendering {n_frames} frames from episode {ep_idx} …")

    for fi, rel_t in enumerate(frame_steps):
        t = ep_s + int(rel_t)
        print(f"   Frame {fi+1}/{n_frames}  (step {int(rel_t)})")

        # ── Load raw data ──────────────────────────────────────────────────
        pc_ag   = np.array(z["data"]["agentview_point_cloud"][t: t + To])  # (To,N,6)
        pc_eih  = np.array(z["data"]["eye_in_hand_point_cloud"][t: t + To])
        state   = np.array(z["data"]["state"][t: t + To])                  # (To,21)

        eef_xyz = state[0, :3]     # current EEF XYZ

        # ── Run policy ────────────────────────────────────────────────────
        obs = {
            "point_cloud":             torch.from_numpy(pc_ag.astype(np.float32)
                                         ).unsqueeze(0).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih.astype(np.float32)
                                         ).unsqueeze(0).to(device),
            "agent_pos":               torch.from_numpy(state.astype(np.float32)
                                         ).unsqueeze(0).to(device),
        }
        with torch.no_grad():
            result = policy.predict_action(obs)

        pred_act   = result["action"].squeeze(0).cpu().numpy()   # (n_act, 7)
        sae_lats   = result.get("sae_latents")

        # ── Top-N SAE concepts (pick top 6 by activation) ─────────────────
        top_concepts: list[tuple[str, str]] = []
        if sae_lats is not None:
            lat   = sae_lats.cpu().numpy().mean(axis=0)          # (d_hidden,)
            firing_ids = lat.nonzero()[0]                         # only non-zero
            if len(firing_ids) > 0:
                top_ids = firing_ids[np.argsort(lat[firing_ids])[::-1][:6]]
                for nid in top_ids:
                    lbl   = labels.get(int(nid), "unlabelled")
                    human, colour = label_to_human(lbl, int(nid))
                    top_concepts.append((human, colour))

        # ── Plain-English action ───────────────────────────────────────────
        prev_eef = ep_actions[max(0, int(rel_t) - 1), :3] if rel_t > 0 else None
        action_text = action_to_english(pred_act[0], prev_eef)

        # ── Row 0: 3D RGB point cloud (agentview) ─────────────────────────
        ax_pc = fig.add_subplot(gs[0, fi], projection="3d")

        pc_xyz      = pc_ag[0, :, :3]
        pc_rgb      = pc_ag[0, :, 3:].astype(np.float32)
        future_xyz  = pred_act[:, :3]
        gripper_val = pred_act[0, 6]
        frame_title = (f"step {int(rel_t)}  |  "
                       + ("🤏 closing" if gripper_val > 0 else "✋ open"))

        render_pointcloud_3d(ax_pc, pc_xyz, pc_rgb, eef_xyz, future_xyz, frame_title)

        # ── Row 1 (optional): Human state label ──────────────────────────
        row_thoughts = 1
        row_action   = 2
        if has_state_row:
            ax_sl = fig.add_subplot(gs[1, fi])
            ax_sl.set_facecolor("#0d0d0d"); ax_sl.axis("off")
            if fi == 0:
                ax_sl.text(-0.18, 0.5, "State:", transform=ax_sl.transAxes,
                           fontsize=7, color="#aaaaaa", va="center", rotation=90)
            slabel = _slabels[fi]
            ax_sl.text(0.5, 0.5, slabel,
                       ha="center", va="center", fontsize=8, fontweight="bold",
                       color="#FFEB3B",   # yellow — stands out against dark bg
                       transform=ax_sl.transAxes,
                       bbox=dict(boxstyle="round,pad=0.35",
                                 facecolor="#1a1200", edgecolor="#FFEB3B",
                                 linewidth=1.2, alpha=0.92))
            row_thoughts = 2
            row_action   = 3

        # ── Row (thoughts): Thought chips ─────────────────────────────────
        ax_th = fig.add_subplot(gs[row_thoughts, fi])
        ax_th.set_facecolor("#111111")
        if fi == 0:
            ax_th.text(-0.18, 0.5, "Thinking:", transform=ax_th.transAxes,
                       fontsize=7, color="#aaaaaa", va="center", rotation=90)
        draw_thought_chips(ax_th, top_concepts)

        # ── Row (action): Action text ──────────────────────────────────────
        ax_act = fig.add_subplot(gs[row_action, fi])
        ax_act.set_facecolor("#0d0d0d"); ax_act.axis("off")
        if fi == 0:
            ax_act.text(-0.18, 0.5, "Doing:", transform=ax_act.transAxes,
                        fontsize=7, color="#aaaaaa", va="center", rotation=90)
        ax_act.text(0.5, 0.5, action_text,
                    ha="center", va="center", fontsize=6.5,
                    color="#E0E0E0", transform=ax_act.transAxes,
                    bbox=dict(boxstyle="round,pad=0.3",
                              facecolor="#1e1e1e", edgecolor="#444", alpha=0.9))

    # ── Legend strip ──────────────────────────────────────────────────────
    legend_items = [
        mpatches.Patch(color="#42A5F5", label="Spatial (where hand is)"),
        mpatches.Patch(color="#66BB6A", label="Motion (direction)"),
        mpatches.Patch(color="#FFA726", label="Gripper control"),
        mpatches.Patch(color="#AB47BC", label="Task phase"),
        mpatches.Patch(color="#EF5350", label="Scene context"),
        Line2D([0], [0], marker="*", color="w", markersize=8,
               markerfacecolor="white", label="Current hand pos"),
        Line2D([0], [0], color="yellow", linewidth=1.5,
               label="Predicted path"),
    ]
    fig.legend(handles=legend_items, loc="lower center",
               ncol=len(legend_items), fontsize=7,
               facecolor="#1a1a1a", edgecolor="#444",
               labelcolor="white", framealpha=0.9,
               bbox_to_anchor=(0.5, -0.01))

    fig.savefig(out_path, dpi=160, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n✅ Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame data computation (shared by both modes)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_frame_data(policy, z, labels, device, ep_s, rel_t, ep_actions):
    """Run the policy for one frame and return a dict with everything needed to render."""
    To = 2
    t  = ep_s + int(rel_t)

    pc_ag  = np.array(z["data"]["agentview_point_cloud"][t: t + To])      # (To,N,6)
    pc_eih = np.array(z["data"]["eye_in_hand_point_cloud"][t: t + To])
    state  = np.array(z["data"]["state"][t: t + To])                       # (To,21)
    eef_xyz = state[0, :3]

    obs = {
        "point_cloud":             torch.from_numpy(pc_ag.astype(np.float32)
                                     ).unsqueeze(0).to(device),
        "eye_in_hand_point_cloud": torch.from_numpy(pc_eih.astype(np.float32)
                                     ).unsqueeze(0).to(device),
        "agent_pos":               torch.from_numpy(state.astype(np.float32)
                                     ).unsqueeze(0).to(device),
    }
    with torch.no_grad():
        result = policy.predict_action(obs)

    pred_act = result["action"].squeeze(0).cpu().numpy()   # (n_act, 7)
    sae_lats = result.get("sae_latents")

    top_concepts: list[tuple[str, str]] = []
    if sae_lats is not None:
        lat        = sae_lats.cpu().numpy().mean(axis=0)
        firing_ids = lat.nonzero()[0]
        if len(firing_ids) > 0:
            top_ids = firing_ids[np.argsort(lat[firing_ids])[::-1][:6]]
            for nid in top_ids:
                lbl   = labels.get(int(nid), "unlabelled")
                human, colour = label_to_human(lbl, int(nid))
                top_concepts.append((human, colour))

    prev_eef   = ep_actions[max(0, int(rel_t) - 1), :3] if rel_t > 0 else None
    action_txt = action_to_english(pred_act[0], prev_eef)

    return dict(
        pc_xyz       = pc_ag[0, :, :3],
        pc_rgb       = pc_ag[0, :, 3:].astype(np.float32),
        eih_xyz      = pc_eih[0, :, :3],
        eih_rgb      = pc_eih[0, :, 3:].astype(np.float32),
        eef_xyz      = eef_xyz,            # full 3D
        future_xyz   = pred_act[:, :3],    # full 3D
        gripper      = pred_act[0, 6],
        top_concepts = top_concepts,
        action_txt   = action_txt,
        rel_t        = int(rel_t),
    )


def _render_frame_into_fig(fig, fd, state_label: str | None = None) -> None:
    """Clear *fig* and draw AgentView 3D (left) + Eye-in-Hand 3D (right)."""
    fig.clf()
    fig.patch.set_facecolor("#0d0d0d")

    has_sl  = bool(state_label)
    row_h   = [5, 0.5, 1.8, 0.7] if has_sl else [5, 1.8, 0.7]
    n_rows  = len(row_h)

    # 2-column top row (agentview wide | wrist narrow), rest span both columns
    gs = fig.add_gridspec(n_rows, 2,
                          height_ratios=row_h, width_ratios=[2, 1],
                          hspace=0.10, wspace=0.08,
                          top=0.93, bottom=0.10, left=0.06, right=0.97)

    gripper_lbl = "🤏 closing" if fd["gripper"] > 0 else "✋ open"

    # ── AgentView 3D ──────────────────────────────────────────────────────────
    ax_main = fig.add_subplot(gs[0, 0], projection="3d")
    render_pointcloud_3d(ax_main, fd["pc_xyz"], fd["pc_rgb"],
                          fd["eef_xyz"], fd["future_xyz"],
                          f"AgentView – step {fd['rel_t']}  |  {gripper_lbl}",
                          max_points=8192)

    # ── Eye-in-Hand 3D ────────────────────────────────────────────────────────
    ax_wrist = fig.add_subplot(gs[0, 1], projection="3d")
    render_pointcloud_3d(ax_wrist, fd["eih_xyz"], fd["eih_rgb"],
                          fd["eef_xyz"], fd["future_xyz"],
                          "Eye-in-Hand",
                          max_points=8192)

    # Scroll-wheel zoom on both 3D panels
    enable_zoom_on_3d_axes(fig, [ax_main, ax_wrist])

    row_th  = 1
    row_act = 2

    # ── Optional state label (spans both columns) ─────────────────────────────
    if has_sl:
        ax_sl = fig.add_subplot(gs[1, :])
        ax_sl.set_facecolor("#0d0d0d"); ax_sl.axis("off")
        ax_sl.text(0.02, 0.5, "State:",
                   transform=ax_sl.transAxes, fontsize=8,
                   color="#aaaaaa", va="center")
        ax_sl.text(0.5, 0.5, state_label,
                   ha="center", va="center", fontsize=11, fontweight="bold",
                   color="#FFEB3B", transform=ax_sl.transAxes,
                   bbox=dict(boxstyle="round,pad=0.35",
                             facecolor="#1a1200", edgecolor="#FFEB3B",
                             linewidth=1.5, alpha=0.95))
        row_th  = 2
        row_act = 3

    # ── Thought chips (spans both columns) ───────────────────────────────────
    ax_th = fig.add_subplot(gs[row_th, :])
    ax_th.set_facecolor("#111111")
    ax_th.text(-0.04, 0.5, "Thinking:", transform=ax_th.transAxes,
               fontsize=8, color="#aaaaaa", va="center", rotation=90)
    draw_thought_chips(ax_th, fd["top_concepts"])

    # ── Action text (spans both columns) ─────────────────────────────────────
    ax_act = fig.add_subplot(gs[row_act, :])
    ax_act.set_facecolor("#0d0d0d"); ax_act.axis("off")
    ax_act.text(-0.04, 0.5, "Doing:", transform=ax_act.transAxes,
                fontsize=8, color="#aaaaaa", va="center", rotation=90)
    ax_act.text(0.5, 0.5, fd["action_txt"],
                ha="center", va="center", fontsize=9,
                color="#E0E0E0", transform=ax_act.transAxes,
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor="#1e1e1e", edgecolor="#444", alpha=0.9))


def make_interactive_viewer(
    policy,
    zarr_path:    str,
    labels:       dict[int, str],
    device,
    ep_idx:       int,
    n_frames:     int,
    state_labels: list[str] | None = None,
) -> None:
    """Interactive frame-by-frame viewer.  Arrow keys or slider to navigate."""
    from matplotlib.widgets import Slider

    z        = zarr.open(zarr_path, mode="r")
    ep_ends  = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s     = int(ep_starts[ep_idx])
    ep_e     = int(ep_ends[ep_idx])
    ep_len   = ep_e - ep_s
    To       = 2
    usable   = ep_len - To

    frame_steps = np.linspace(0, usable - 1, n_frames, dtype=int)
    ep_actions  = np.array(z["data"]["action"][ep_s: ep_e])

    # Resolve state labels
    _slabels: list[str] = []
    if state_labels:
        if len(state_labels) == n_frames:
            _slabels = list(state_labels)
        else:
            idxs = np.round(np.linspace(0, len(state_labels) - 1, n_frames)).astype(int)
            _slabels = [state_labels[i] for i in idxs]

    # Pre-compute all frames
    print(f"Pre-computing {n_frames} frames (ep {ep_idx}) …")
    frames: list[dict] = []
    for fi, rel_t in enumerate(frame_steps):
        print(f"   {fi+1}/{n_frames}  step {int(rel_t)}")
        frames.append(_compute_frame_data(
            policy, z, labels, device, ep_s, rel_t, ep_actions))
    print("Done — launching interactive viewer  (← → arrows or slider to navigate)")

    # ── Build figure ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(9, 10), facecolor="#0d0d0d")
    plt.subplots_adjust(bottom=0.10)

    # Slider at the bottom
    ax_slider = fig.add_axes([0.12, 0.02, 0.76, 0.03], facecolor="#222")
    slider    = Slider(ax_slider, "", 0, n_frames - 1,
                       valinit=0, valstep=1, color="#42A5F5")
    ax_slider.set_xlabel("frame", color="#888", fontsize=7, labelpad=1)

    current = {"fi": 0}

    def draw(fi: int) -> None:
        current["fi"] = fi
        sl = _slabels[fi] if _slabels else None
        _render_frame_into_fig(fig, frames[fi], state_label=sl)
        fig.suptitle(
            f"Episode {ep_idx}  ·  Frame {fi+1}/{n_frames}  "
            f"(step {frames[fi]['rel_t']})   "
            "[ ← → or slider to navigate  |  scroll/drag to zoom/pan ]",
            fontsize=9, color="white", y=0.99,
        )
        # Keep slider in sync without re-triggering
        slider.eventson = False
        slider.set_val(fi)
        slider.eventson = True
        fig.canvas.draw_idle()

    def on_slider(val):
        draw(int(round(val)))

    def on_key(event):
        fi = current["fi"]
        if event.key in ("right", "d"):
            fi = min(fi + 1, n_frames - 1)
        elif event.key in ("left", "a"):
            fi = max(fi - 1, 0)
        else:
            return
        draw(fi)

    slider.on_changed(on_slider)
    fig.canvas.mpl_connect("key_press_event", on_key)

    draw(0)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Robot consciousness strip visualizer")
    ap.add_argument("--checkpoint",    default="pouring_cereal_sae_finetuned/policy_sae_best.ckpt")
    ap.add_argument("--zarr",          default="/media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr")
    ap.add_argument("--output",        default="./vis_thinking/")
    ap.add_argument("--episode",       type=int, default=0)
    ap.add_argument("--n-frames",      type=int, default=8)
    ap.add_argument("--sae-d-hidden",  type=int, default=8192)
    ap.add_argument("--sae-k",         type=int, default=32)
    ap.add_argument("--device",        default="cuda")
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--env-type", type=str, default=None,
                    help="Environment: metaworld, adroit, robosuite. "
                         "Auto-detected from zarr if not specified.")
    ap.add_argument(
        "--state-labels",
        default=None,
        help="Comma-separated human state labels, one per frame (or fewer — will be"
             " stretched). Example: 'reaching,pre-grasp,grasping,lifting,placing'"
    )
    ap.add_argument(
        "--interactive", action="store_true",
        help="Open an interactive window (zoom/pan + arrow-key navigation) "
             "instead of saving a PNG strip."
    )
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Choose matplotlib backend before any figure is created
    if args.interactive:
        for _be in ("TkAgg", "Qt5Agg", "Qt6Agg", "WxAgg", "GTK4Agg"):
            try:
                matplotlib.use(_be)
                break
            except Exception:
                continue
    else:
        matplotlib.use("Agg")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Detect env type and set module-level gripper index
    global _GRIP_CMD_IDX
    from env_config import detect_env_from_zarr, get_env_config
    env_type = args.env_type or detect_env_from_zarr(args.zarr)
    env_cfg  = get_env_config(env_type)
    _GRIP_CMD_IDX = env_cfg.get("gripper_cmd_action_index", 6)
    print(f"Env type: {env_type} — gripper cmd idx: {_GRIP_CMD_IDX}")

    labels = load_labels()
    print(f"Loaded {len(labels)} neuron labels from auto_labels.json")

    policy, _, device = load_policy(
        args.checkpoint, args.zarr, device,
        args.sae_d_hidden, args.sae_k,
        env_type=env_type,
    )

    # Parse optional state labels
    state_labels: list[str] | None = None
    if args.state_labels:
        state_labels = [s.strip() for s in args.state_labels.split(",") if s.strip()]

    if args.interactive:
        make_interactive_viewer(
            policy, args.zarr, labels, device,
            ep_idx=args.episode,
            n_frames=args.n_frames,
            state_labels=state_labels,
        )
    else:
        out_dir = pathlib.Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"thinking_ep{args.episode}_f{args.n_frames}.png"
        make_consciousness_strip(
            policy, args.zarr, labels, device,
            ep_idx=args.episode,
            n_frames=args.n_frames,
            out_path=out_path,
            state_labels=state_labels,
        )
        print(f"\nView with:  eog {out_path}")


if __name__ == "__main__":
    main()
