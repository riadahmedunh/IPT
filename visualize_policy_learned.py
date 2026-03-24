#!/usr/bin/env python3
"""
visualize_policy_learned.py
===========================
Three complementary visualizations to answer: "What did the policy learn?"

══════════════════════════════════════════════════════════════════════════
MODE 1: dashboard  — Neuron Dictionary HTML page
══════════════════════════════════════════════════════════════════════════

    python visualize_policy_learned.py --mode dashboard \
        --zarr /path/to/dataset.zarr \
        --activations ./pouring_cereal_data/sae_activations.npy \
        --sae-ckpt ./pouring_cereal_sae_checkpoints/sae_epoch0499.pt \
        --output ./vis_learned/

  Creates a self-contained HTML page (neuron_dictionary.html) with:
    • Every labelled neuron as a card with inline exemplar images
    • Firing rate bar, mean activation, specificity score
    • Auto-label tags colour-coded by category
    • Sortable/filterable (by firing rate, label, activation)

══════════════════════════════════════════════════════════════════════════
MODE 2: timeline  — Episode Activation Spectrogram
══════════════════════════════════════════════════════════════════════════

    python visualize_policy_learned.py --mode timeline \
        --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \
        --zarr /path/to/dataset.zarr \
        --episode 0 \
        --output ./vis_learned/

  Produces:
    • Spectrogram: x=timestep, y=neuron (sorted by peak time), colour=activation
    • Top-neuron sparkline panel: individual traces for the 10 most active neurons
    • Phase annotation band from auto-labels

══════════════════════════════════════════════════════════════════════════
MODE 3: ablation  — Side-by-side Causal Comparison
══════════════════════════════════════════════════════════════════════════

    python visualize_policy_learned.py --mode ablation \
        --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \
        --zarr /path/to/dataset.zarr \
        --episode 0 --neuron 2912 \
        --n-frames 6 \
        --output ./vis_learned/

  Produces a figure with 2 rows × N columns:
    Row 1: Normal inference (point cloud + predicted path)
    Row 2: Neuron-ablated inference (same observation, neuron zeroed)
    Color-coded delta arrows showing how the path changed.
"""

from __future__ import annotations

import sys
import os
import argparse
import pathlib
import json
import base64
import io
import time
import numpy as np
import torch
import zarr

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))

from flow_policy_3d.model.sae.top_k_sae import TopKSAE


# ═════════════════════════════════════════════════════════════════════════════
# Shared utilities
# ═════════════════════════════════════════════════════════════════════════════

def load_auto_labels() -> dict[int, str]:
    p = ROOT / "analysis" / "auto_labels.json"
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    raw = data.get("label_dict", data)
    return {int(k): v for k, v in raw.items() if not isinstance(v, dict)}


def load_policy(checkpoint: str, zarr_path: str, device: torch.device,
                sae_d_hidden: int = 8192, sae_k: int = 32):
    """Load SAE-augmented policy (same as visualize_thinking.py)."""
    from omegaconf import OmegaConf
    from train_real_robot_flowpolicy_dual_view import (
        RealRobotFlowPolicy, RealRobotDataset, create_config,
    )
    from finetune_with_sae import setup_normalizer

    cfg = create_config()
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

    torch.cuda.empty_cache()
    print(f"Loading checkpoint: {checkpoint}")
    try:
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    except RuntimeError:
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
    if hasattr(policy, "normalizer") and policy.normalizer is not None:
        policy.normalizer.to(device)

    policy.eval()
    print(f"✅ Policy loaded on {device}")
    return policy, ds, device


def _fast_sae_latents_batch(policy, obs_batch: dict, device) -> np.ndarray | None:
    """Run encoder + SAE only (no flow-matching). Returns (B, d_hidden)."""
    enc = policy.obs_encoder
    nobs = policy.normalizer.normalize(obs_batch)
    nobs = {k: v.to(device) for k, v in nobs.items()}
    if not policy.use_pc_color:
        nobs["point_cloud"] = nobs["point_cloud"][..., :3]
        if "eye_in_hand_point_cloud" in nobs:
            nobs["eye_in_hand_point_cloud"] = nobs["eye_in_hand_point_cloud"][..., :3]

    B = next(iter(nobs.values())).shape[0]
    To = policy.n_obs_steps

    flat = {k: v[:, :To].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}

    if hasattr(enc, "sae") and hasattr(enc, "encoder"):
        with torch.no_grad():
            raw = enc.encoder(flat)
            _, latents = enc.sae(raw, track=False)
        lat = latents.view(B, To, -1).mean(dim=1)
        return lat.cpu().numpy()
    return None


def render_pc_to_b64png(
    xyz: np.ndarray, rgb: np.ndarray,
    eef_xyz: np.ndarray | None = None,
    future_xyz: np.ndarray | None = None,
    size: int = 280, dpi: int = 100,
) -> str:
    """
    Render a point cloud as TWO clear 2D projections side-by-side:
      Left  = front view (X horizontal, Z vertical)   — shows height
      Right = top-down   (X horizontal, -Y vertical)   — shows depth layout
    Much more readable than 3D scatter at thumbnail sizes.
    """
    valid = np.any(xyz != 0, axis=1)
    pts   = xyz[valid]
    rgb_v = np.clip(rgb[valid].astype(np.float32) / 255.0, 0, 1) if rgb is not None else None

    if len(pts) < 10:
        # Nearly empty point cloud → blank placeholder
        fig = plt.figure(figsize=(size * 2 / dpi, size / dpi), dpi=dpi, facecolor="#111")
        fig.text(0.5, 0.5, "(empty)", ha="center", va="center", color="#555", fontsize=8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, facecolor="#111", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    # Downsample for speed, but keep enough for clarity
    max_pts = 6000
    if len(pts) > max_pts:
        sel = np.random.choice(len(pts), max_pts, replace=False)
        pts = pts[sel]
        if rgb_v is not None:
            rgb_v = rgb_v[sel]

    # If no RGB available, colour by Z-height
    if rgb_v is None:
        z_norm = (pts[:, 2] - pts[:, 2].min()) / max(pts[:, 2].ptp(), 1e-6)
        rgb_v = plt.cm.viridis(z_norm)[:, :3]

    fig, (ax_front, ax_top) = plt.subplots(
        1, 2, figsize=(size * 2 / dpi, size / dpi), dpi=dpi, facecolor="#111111"
    )

    for ax in (ax_front, ax_top):
        ax.set_facecolor("#111111")
        ax.set_aspect("equal", adjustable="datalim")
        ax.tick_params(labelsize=0, length=0)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")

    # ── Left: Front view  (X → right,  Z → up) ──────────────────────────
    ax_front.scatter(pts[:, 0], pts[:, 2], c=rgb_v, s=1.8,
                     linewidths=0, rasterized=True)
    ax_front.set_title("front (X-Z)", fontsize=5, color="#888", pad=2)

    if eef_xyz is not None:
        ax_front.scatter([eef_xyz[0]], [eef_xyz[2]], marker="*", s=100,
                         c="#ffff00", zorder=5, linewidths=0)

    # ── Right: Top-down  (X → right,  -Y → up  so "away" is up) ─────────
    ax_top.scatter(pts[:, 0], -pts[:, 1], c=rgb_v, s=1.8,
                   linewidths=0, rasterized=True)
    ax_top.set_title("top (X-Y)", fontsize=5, color="#888", pad=2)

    if eef_xyz is not None:
        ax_top.scatter([eef_xyz[0]], [-eef_xyz[1]], marker="*", s=100,
                       c="#ffff00", zorder=5, linewidths=0)

    fig.tight_layout(pad=0.3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="#111111", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def render_pointcloud_3d(ax, pc_xyz, pc_rgb, eef_xyz, future_xyz,
                          title, max_points=8192, path_color="cyan"):
    """Render 3D scatter — shared by ablation mode."""
    valid = np.any(pc_xyz != 0, axis=1)
    if valid.sum() < 50:
        valid = np.ones(len(pc_xyz), dtype=bool)
    pts = pc_xyz[valid]
    rgb = np.clip(pc_rgb[valid].astype(np.float32) / 255.0, 0, 1)

    if len(pts) > max_points:
        sel = np.random.choice(len(pts), max_points, replace=False)
        pts, rgb = pts[sel], rgb[sel]

    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=rgb, s=1, alpha=0.8, linewidths=0, rasterized=True)

    if len(pts) > 1:
        max_range = np.ptp(pts, axis=0).max() / 2.0
        mid = pts.mean(axis=0)
        for i, setter in enumerate([ax.set_xlim3d, ax.set_ylim3d, ax.set_zlim3d]):
            setter(mid[i] - max_range, mid[i] + max_range)

    ax.scatter([eef_xyz[0]], [eef_xyz[1]], [eef_xyz[2]],
               marker="*", s=200, color="white", edgecolors="black",
               linewidths=0.8, depthshade=False)

    if future_xyz is not None and future_xyz.shape[0] > 0:
        n = future_xyz.shape[0]
        ax.plot(future_xyz[:, 0], future_xyz[:, 1], future_xyz[:, 2],
                color=path_color, linewidth=1.5, alpha=0.8)
        ax.scatter(future_xyz[:, 0], future_xyz[:, 1], future_xyz[:, 2],
                   c=path_color, s=12, depthshade=False)

    ax.set_title(title, fontsize=7, color="white", pad=3)
    ax.tick_params(labelsize=4, colors="#888")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, alpha=0.15)
    ax.set_xlabel(""); ax.set_ylabel(""); ax.set_zlabel("")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 1: Neuron Dictionary HTML Dashboard
# ═════════════════════════════════════════════════════════════════════════════

_LABEL_CATEGORY_COLORS = {
    "eef":      ("#42A5F5", "Spatial"),
    "drives":   ("#66BB6A", "Motion"),
    "gripper":  ("#FFA726", "Gripper"),
    "onset":    ("#AB47BC", "Phase"),
    "offset":   ("#AB47BC", "Phase"),
    "episode":  ("#CE93D8", "Phase"),
    "joint":    ("#90A4AE", "Joint"),
    "global":   ("#EF5350", "Context"),
}

def _tag_colour(token: str) -> tuple[str, str]:
    for prefix, (col, cat) in _LABEL_CATEGORY_COLORS.items():
        if prefix in token:
            return col, cat
    return "#757575", "Other"


def run_dashboard(
    activations_path: str,
    sae_ckpt_path:    str,
    zarr_path:        str,
    out_dir:          pathlib.Path,
    d_hidden:         int = 8192,
    k:                int = 32,
    top_neurons:      int = 100,
    top_frames:       int = 3,
    batch_size:       int = 1024,
    device:           torch.device = torch.device("cpu"),
) -> None:
    """Build a self-contained HTML neuron dictionary."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load activations
    print(f"📂 Loading activations: {activations_path}")
    raw_act = np.load(activations_path).astype(np.float32)
    N, d_in = raw_act.shape
    print(f"   {N} frames × {d_in} dims")

    # Load SAE
    print(f"🧠 Loading SAE: {sae_ckpt_path}")
    ckpt = torch.load(sae_ckpt_path, map_location="cpu", weights_only=False)
    sae = TopKSAE(d_in=d_in, d_hidden=d_hidden, k=k)
    sd = ckpt.get("sae_state_dict", ckpt.get("state_dict", ckpt))
    sae.load_state_dict(sd)
    sae = sae.to(device).eval()

    # Compute latent bank
    print("Computing latent bank …")
    latent_bank = np.zeros((N, d_hidden), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        x = torch.from_numpy(raw_act[s:e]).to(device)
        with torch.no_grad():
            lat, _ = sae.encode(x)
        latent_bank[s:e] = lat.cpu().numpy()
    print(f"   Latent bank: {latent_bank.shape}")

    # Global stats
    fired = latent_bank > 0
    firing_rate = fired.mean(axis=0)
    mean_act = np.where(fired.sum(axis=0) > 0,
                        latent_bank.sum(axis=0) / np.maximum(fired.sum(axis=0), 1), 0)
    max_act = latent_bank.max(axis=0)

    # Specificity: top-10%-frame concentration
    specificity = np.zeros(d_hidden)
    for nid in range(d_hidden):
        col = latent_bank[:, nid]
        total = col.sum()
        if total < 1e-6:
            continue
        k_frames = max(1, int(0.10 * N))
        top_sum = np.partition(col, -k_frames)[-k_frames:].sum()
        specificity[nid] = top_sum / total

    # Rank neurons
    rank_order = np.argsort(firing_rate)[::-1]
    top_nids = rank_order[:top_neurons].tolist()

    # Load point clouds
    print(f"📁 Loading point clouds from {zarr_path} …")
    z = zarr.open(zarr_path, mode="r")
    agentview_pc = np.array(z["data"]["agentview_point_cloud"][:], dtype=np.float32)

    # Load labels
    auto_labels = load_auto_labels()

    # Build neuron cards
    print(f"🔍 Rendering exemplars for {top_neurons} neurons …")
    cards = []
    t0 = time.time()

    for rank, nid in enumerate(top_nids):
        # Top exemplar frames
        acts_col = latent_bank[:, nid]
        top_idx = np.argsort(acts_col)[::-1][:top_frames]
        top_acts = acts_col[top_idx]

        # Render exemplar thumbnails as base64
        exemplar_imgs = []
        for fi, (frame_idx, act_val) in enumerate(zip(top_idx, top_acts)):
            if act_val <= 0:
                break
            pc = agentview_pc[frame_idx]
            b64 = render_pc_to_b64png(pc[:, :3], pc[:, 3:], size=160)
            exemplar_imgs.append((int(frame_idx), float(act_val), b64))

        label = auto_labels.get(nid, "unlabelled")
        tokens = [t.strip() for t in label.split("|")] if label != "unlabelled" else []

        cards.append(dict(
            neuron_id=nid,
            rank=rank,
            firing_rate=float(firing_rate[nid]),
            mean_act=float(mean_act[nid]),
            max_act=float(max_act[nid]),
            specificity=float(specificity[nid]),
            label=label,
            tokens=tokens,
            exemplars=exemplar_imgs,
        ))

        if (rank + 1) % 20 == 0:
            elapsed = time.time() - t0
            remaining = elapsed / (rank + 1) * (top_neurons - rank - 1)
            print(f"  [{rank+1}/{top_neurons}]  {elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining")

    # Generate HTML
    html = _generate_dashboard_html(cards, d_hidden, k, N)
    html_path = out_dir / "neuron_dictionary.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"\n✅ Dashboard saved: {html_path}")
    print(f"   Open in browser:  xdg-open {html_path}")


def _generate_dashboard_html(cards: list[dict], d_hidden: int, k: int, n_frames: int) -> str:
    """Generate self-contained HTML with embedded CSS/JS and inline images."""

    n_live = sum(1 for c in cards if c["firing_rate"] > 0)
    n_dead = d_hidden - n_live

    card_html_parts = []
    for c in cards:
        # Tag badges
        tag_html = ""
        for token in c["tokens"]:
            col, cat = _tag_colour(token)
            tag_html += (
                f'<span class="tag" style="background:{col};">'
                f'{token.replace("_", " ")}</span> '
            )
        if not c["tokens"]:
            tag_html = '<span class="tag" style="background:#555;">unlabelled</span>'

        # Exemplar images
        img_html = ""
        for frame_idx, act_val, b64 in c["exemplars"]:
            img_html += (
                f'<div class="exemplar">'
                f'<img src="data:image/png;base64,{b64}" />'
                f'<div class="exemplar-label">f{frame_idx}<br>{act_val:.2f}</div>'
                f'</div>'
            )

        # Stats bars
        fr_pct = min(c["firing_rate"] * 100, 100)
        spec_pct = min(c["specificity"] * 100, 100)

        card_html_parts.append(f"""
        <div class="card" data-firing="{c['firing_rate']:.6f}"
             data-mean="{c['mean_act']:.4f}" data-label="{c['label']}">
          <div class="card-header">
            <span class="neuron-id">#{c['neuron_id']}</span>
            <span class="rank">rank {c['rank']+1}</span>
          </div>
          <div class="tags">{tag_html}</div>
          <div class="stats">
            <div class="stat-row">
              <span class="stat-label">Firing rate</span>
              <div class="bar-bg"><div class="bar" style="width:{fr_pct:.1f}%;background:#42A5F5;"></div></div>
              <span class="stat-val">{c['firing_rate']:.1%}</span>
            </div>
            <div class="stat-row">
              <span class="stat-label">Mean act</span>
              <span class="stat-val">{c['mean_act']:.4f}</span>
            </div>
            <div class="stat-row">
              <span class="stat-label">Max act</span>
              <span class="stat-val">{c['max_act']:.4f}</span>
            </div>
            <div class="stat-row">
              <span class="stat-label">Specificity</span>
              <div class="bar-bg"><div class="bar" style="width:{spec_pct:.1f}%;background:#AB47BC;"></div></div>
              <span class="stat-val">{c['specificity']:.0%}</span>
            </div>
          </div>
          <div class="exemplars">{img_html}</div>
        </div>""")

    cards_block = "\n".join(card_html_parts)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SAE Neuron Dictionary — FlowPolicy</title>
<style>
  * {{ margin:0; padding:0; box-sizing:border-box; }}
  body {{ background:#0d0d0d; color:#e0e0e0; font-family: -apple-system, BlinkMacSystemFont,
         "Segoe UI", Roboto, sans-serif; padding:20px; }}
  h1 {{ text-align:center; color:#fff; margin-bottom:8px; font-size:1.6rem; }}
  .subtitle {{ text-align:center; color:#888; font-size:0.85rem; margin-bottom:18px; }}
  .summary {{ display:flex; justify-content:center; gap:30px; margin-bottom:20px; }}
  .summary-item {{ text-align:center; }}
  .summary-item .val {{ font-size:1.5rem; font-weight:bold; color:#42A5F5; }}
  .summary-item .lbl {{ font-size:0.75rem; color:#888; }}

  .controls {{ display:flex; justify-content:center; gap:12px; margin-bottom:20px; flex-wrap:wrap; }}
  .controls select, .controls input {{
    background:#1e1e1e; border:1px solid #444; color:#e0e0e0; padding:6px 12px;
    border-radius:4px; font-size:0.85rem;
  }}
  .controls label {{ color:#888; font-size:0.8rem; }}

  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(420px, 1fr)); gap:14px; }}

  .card {{
    background:#1a1a1a; border:1px solid #333; border-radius:8px;
    padding:12px; transition:border-color 0.2s;
  }}
  .card:hover {{ border-color:#42A5F5; }}

  .card-header {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:6px; }}
  .neuron-id {{ font-size:1.1rem; font-weight:bold; color:#fff; }}
  .rank {{ font-size:0.75rem; color:#666; }}

  .tags {{ margin-bottom:8px; }}
  .tag {{
    display:inline-block; padding:2px 8px; border-radius:10px;
    font-size:0.7rem; color:#fff; font-weight:600; margin-right:4px; margin-bottom:3px;
  }}

  .stats {{ margin-bottom:8px; }}
  .stat-row {{ display:flex; align-items:center; gap:6px; margin-bottom:3px; }}
  .stat-label {{ font-size:0.7rem; color:#888; min-width:70px; }}
  .stat-val {{ font-size:0.75rem; color:#ccc; min-width:50px; text-align:right; }}
  .bar-bg {{ flex:1; height:6px; background:#2a2a2a; border-radius:3px; overflow:hidden; }}
  .bar {{ height:100%; border-radius:3px; }}

  .exemplars {{ display:flex; gap:6px; overflow-x:auto; }}
  .exemplar {{ text-align:center; flex-shrink:0; }}
  .exemplar img {{ width:200px; height:100px; border-radius:4px; border:1px solid #333; object-fit:contain; background:#111; }}
  .exemplar-label {{ font-size:0.65rem; color:#888; margin-top:2px; }}

  .legend {{ display:flex; justify-content:center; gap:16px; margin-bottom:18px; flex-wrap:wrap; }}
  .legend-item {{ display:flex; align-items:center; gap:4px; font-size:0.75rem; color:#aaa; }}
  .legend-dot {{ width:12px; height:12px; border-radius:50%; }}
</style>
</head>
<body>
<h1>SAE Neuron Dictionary</h1>
<div class="subtitle">What concepts did the policy learn?</div>

<div class="summary">
  <div class="summary-item"><div class="val">{d_hidden}</div><div class="lbl">total neurons</div></div>
  <div class="summary-item"><div class="val">{n_live}</div><div class="lbl">live neurons</div></div>
  <div class="summary-item"><div class="val">{n_dead}</div><div class="lbl">dead neurons</div></div>
  <div class="summary-item"><div class="val">{k}</div><div class="lbl">K (active/step)</div></div>
  <div class="summary-item"><div class="val">{n_frames:,}</div><div class="lbl">dataset frames</div></div>
</div>

<div class="legend">
  <div class="legend-item"><div class="legend-dot" style="background:#42A5F5;"></div>Spatial</div>
  <div class="legend-item"><div class="legend-dot" style="background:#66BB6A;"></div>Motion</div>
  <div class="legend-item"><div class="legend-dot" style="background:#FFA726;"></div>Gripper</div>
  <div class="legend-item"><div class="legend-dot" style="background:#AB47BC;"></div>Phase</div>
  <div class="legend-item"><div class="legend-dot" style="background:#90A4AE;"></div>Joint</div>
  <div class="legend-item"><div class="legend-dot" style="background:#EF5350;"></div>Context</div>
</div>

<div class="controls">
  <div>
    <label>Sort by:</label>
    <select id="sortBy" onchange="sortCards()">
      <option value="firing" selected>Firing rate</option>
      <option value="mean">Mean activation</option>
      <option value="label">Label (A-Z)</option>
    </select>
  </div>
  <div>
    <label>Filter:</label>
    <input type="text" id="filterText" placeholder="e.g. gripper, onset, eef_high" oninput="filterCards()"/>
  </div>
  <div>
    <label><input type="checkbox" id="hideUnlabelled" onchange="filterCards()"/> Hide unlabelled</label>
  </div>
</div>

<div class="grid" id="cardGrid">
{cards_block}
</div>

<script>
function sortCards() {{
  const grid = document.getElementById('cardGrid');
  const cards = Array.from(grid.children);
  const key = document.getElementById('sortBy').value;
  cards.sort((a, b) => {{
    if (key === 'firing') return parseFloat(b.dataset.firing) - parseFloat(a.dataset.firing);
    if (key === 'mean') return parseFloat(b.dataset.mean) - parseFloat(a.dataset.mean);
    return a.dataset.label.localeCompare(b.dataset.label);
  }});
  cards.forEach(c => grid.appendChild(c));
}}

function filterCards() {{
  const text = document.getElementById('filterText').value.toLowerCase();
  const hideUn = document.getElementById('hideUnlabelled').checked;
  const cards = document.querySelectorAll('.card');
  cards.forEach(c => {{
    const label = c.dataset.label.toLowerCase();
    const matchText = !text || label.includes(text);
    const matchUnlabelled = !hideUn || label !== 'unlabelled';
    c.style.display = (matchText && matchUnlabelled) ? '' : 'none';
  }});
}}
</script>
</body></html>"""


# ═════════════════════════════════════════════════════════════════════════════
# MODE 2: Episode Activation Timeline (Spectrogram)
# ═════════════════════════════════════════════════════════════════════════════

def run_timeline(
    policy,
    zarr_path:   str,
    device,
    ep_idx:      int,
    out_dir:     pathlib.Path,
    auto_labels: dict[int, str],
    stride:      int = 1,
    batch_size:  int = 32,
    top_n:       int = 30,
) -> None:
    """
    Build an activation spectrogram for a single episode:
    - Full heatmap of top-N neurons over time
    - Individual sparklines for the top 10 most active neurons
    - Phase annotation bar
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    z = zarr.open(zarr_path, mode="r")
    ep_ends = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s = int(ep_starts[ep_idx])
    ep_e = int(ep_ends[ep_idx])
    To = 2
    usable = (ep_e - ep_s) - To

    steps = list(range(0, usable, stride))
    T = len(steps)
    print(f"\nEpisode {ep_idx}: scanning {T} frames (stride={stride}) …")

    # Collect latents
    all_lats = []
    for b_start in range(0, T, batch_size):
        batch_steps = steps[b_start: b_start + batch_size]
        B = len(batch_steps)

        pc_ag_buf = np.stack([
            z["data"]["agentview_point_cloud"][ep_s + s: ep_s + s + To]
            for s in batch_steps], axis=0).astype(np.float32)
        pc_eih_buf = np.stack([
            z["data"]["eye_in_hand_point_cloud"][ep_s + s: ep_s + s + To]
            for s in batch_steps], axis=0).astype(np.float32)
        state_buf = np.stack([
            z["data"]["state"][ep_s + s: ep_s + s + To]
            for s in batch_steps], axis=0).astype(np.float32)

        obs_batch = {
            "point_cloud": torch.from_numpy(pc_ag_buf).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih_buf).to(device),
            "agent_pos": torch.from_numpy(state_buf).to(device),
        }
        lat = _fast_sae_latents_batch(policy, obs_batch, device)
        if lat is None:
            print("No SAE found!"); return
        all_lats.append(lat)
        print(f"  {min(b_start + batch_size, T)}/{T}", end="\r")

    lats = np.vstack(all_lats)  # (T, d_hidden)
    print(f"\nDone — latent matrix {lats.shape}")

    # Select top-N neurons by total activation
    total_act = lats.sum(axis=0)
    top_nids = np.argsort(total_act)[::-1][:top_n]

    # Sort by peak time (when each neuron activates most strongly)
    peak_times = np.array([np.argmax(lats[:, nid]) for nid in top_nids])
    sort_by_peak = np.argsort(peak_times)
    top_nids_sorted = top_nids[sort_by_peak]

    sub_mat = lats[:, top_nids_sorted].T  # (top_n, T)

    # Also get top 10 for sparklines
    top10_nids = top_nids[:10]

    # Compute cosine-distance change signal
    norms = np.linalg.norm(lats, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1e-8, norms)
    lats_n = lats / norms
    change = 1.0 - (lats_n[:-1] * lats_n[1:]).sum(axis=1)
    window = max(3, T // 30)
    kernel = np.ones(window) / window
    change_smooth = np.convolve(change, kernel, mode="same")

    # ── Build figure ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(18, 12), facecolor="#0d0d0d")
    gs = fig.add_gridspec(4, 1, height_ratios=[4, 0.4, 3, 1.2],
                           hspace=0.08, top=0.93, bottom=0.05,
                           left=0.08, right=0.92)

    # ── Row 0: Spectrogram ───────────────────────────────────────────────
    ax_spec = fig.add_subplot(gs[0])
    ax_spec.set_facecolor("#0d0d0d")

    # Row-normalize for better visibility
    row_max = sub_mat.max(axis=1, keepdims=True).clip(min=1e-6)
    sub_mat_norm = sub_mat / row_max

    im = ax_spec.imshow(sub_mat_norm, aspect="auto", interpolation="nearest",
                         origin="lower", cmap="inferno", vmin=0, vmax=1,
                         extent=[0, T * stride, -0.5, top_n - 0.5])

    # Y-axis: neuron IDs + auto-label hints
    ytick_labels = []
    for nid in top_nids_sorted:
        hint = auto_labels.get(int(nid), "")
        if hint and hint != "unlabelled":
            short = hint.split("|")[0].strip()[:16]
            ytick_labels.append(f"#{nid} {short}")
        else:
            ytick_labels.append(f"#{nid}")

    ax_spec.set_yticks(range(top_n))
    ax_spec.set_yticklabels(ytick_labels, fontsize=5.5, color="#cccccc")
    ax_spec.set_title(f"Neuron Activation Spectrogram — Episode {ep_idx}  "
                      f"(top {top_n} neurons, sorted by peak time →)",
                      fontsize=10, color="white", pad=6)
    ax_spec.set_xlabel("")
    ax_spec.tick_params(axis="x", labelsize=6, colors="#888")
    ax_spec.tick_params(axis="y", length=0)
    ax_spec.spines[:].set_edgecolor("#333")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax_spec, shrink=0.8, pad=0.01)
    cbar.set_label("activation (row-normalised)", fontsize=7, color="#888")
    cbar.ax.tick_params(labelsize=6, colors="#888")

    # ── Row 1: Change signal ─────────────────────────────────────────────
    ax_change = fig.add_subplot(gs[1], sharex=ax_spec)
    ax_change.set_facecolor("#0d0d0d")
    ts = np.arange(T - 1) * stride
    ax_change.fill_between(ts, change_smooth, alpha=0.5, color="#ff5252")
    ax_change.plot(ts, change_smooth, color="#ff8a80", linewidth=0.8)
    ax_change.set_ylabel("change", fontsize=6, color="#888", rotation=0, labelpad=25)
    ax_change.tick_params(labelsize=5, colors="#666")
    ax_change.spines[:].set_edgecolor("#333")
    ax_change.set_xlim(0, T * stride)

    # ── Row 2: Individual neuron sparklines ──────────────────────────────
    ax_spark = fig.add_subplot(gs[2], sharex=ax_spec)
    ax_spark.set_facecolor("#0d0d0d")

    colours = plt.cm.Set1(np.linspace(0, 1, 10))
    legend_handles = []
    for i, nid in enumerate(top10_nids):
        trace = lats[:, nid]
        offset = (9 - i) * 1.0  # stack vertically
        ax_spark.fill_between(np.arange(T) * stride, offset, offset + trace / (trace.max() + 1e-6) * 0.8,
                               alpha=0.4, color=colours[i])
        ax_spark.plot(np.arange(T) * stride, offset + trace / (trace.max() + 1e-6) * 0.8,
                      color=colours[i], linewidth=0.8)

        hint = auto_labels.get(int(nid), "")
        short = hint.split("|")[0].strip()[:20] if hint and hint != "unlabelled" else ""
        label_text = f"#{nid} {short}".strip()
        legend_handles.append(Line2D([0], [0], color=colours[i], linewidth=2, label=label_text))

    ax_spark.set_ylim(-0.2, 10.2)
    ax_spark.set_yticks([])
    ax_spark.set_title("Top 10 Neuron Traces (stacked, individually scaled)",
                       fontsize=8, color="#aaa", pad=4)
    ax_spark.tick_params(labelsize=6, colors="#888")
    ax_spark.spines[:].set_edgecolor("#333")
    ax_spark.legend(handles=legend_handles, loc="upper right",
                     fontsize=5.5, framealpha=0.2, labelcolor="white",
                     ncol=2, handlelength=1.5)

    # ── Row 3: Robot state context (EEF height + gripper) ────────────────
    ax_ctx = fig.add_subplot(gs[3], sharex=ax_spec)
    ax_ctx.set_facecolor("#0d0d0d")

    state_data = np.array(z["data"]["state"][ep_s: ep_e - To + 1], dtype=np.float32)
    sampled_state = state_data[::stride][:T]

    eef_z = sampled_state[:, 2]  # Z height
    gripper = sampled_state[:, -1] if sampled_state.shape[1] > 6 else np.zeros(T)

    ax_ctx.plot(np.arange(T) * stride, eef_z, color="#42A5F5", linewidth=1, label="EEF height (Z)")
    ax_ctx2 = ax_ctx.twinx()
    ax_ctx2.plot(np.arange(T) * stride, gripper, color="#FFA726", linewidth=1, alpha=0.7, label="Gripper")
    ax_ctx2.tick_params(colors="#FFA726", labelsize=5)
    ax_ctx2.set_ylabel("gripper", fontsize=6, color="#FFA726", rotation=0, labelpad=25)

    ax_ctx.set_xlabel("timestep", fontsize=7, color="#888")
    ax_ctx.set_ylabel("Z (m)", fontsize=6, color="#42A5F5", rotation=0, labelpad=25)
    ax_ctx.tick_params(labelsize=5, colors="#42A5F5")
    ax_ctx.spines[:].set_edgecolor("#333")
    ax_ctx.set_xlim(0, T * stride)

    # Combined legend
    lines1, labels1 = ax_ctx.get_legend_handles_labels()
    lines2, labels2 = ax_ctx2.get_legend_handles_labels()
    ax_ctx.legend(lines1 + lines2, labels1 + labels2, fontsize=5.5,
                   loc="upper right", framealpha=0.2, labelcolor="white")

    fig.suptitle(
        f"Policy Thinking Timeline — Episode {ep_idx}\n"
        f"Spectrogram + individual traces + robot state",
        fontsize=11, color="white", y=0.98,
    )

    out_path = out_dir / f"timeline_ep{ep_idx}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n✅ Timeline saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 3: Side-by-Side Ablation Comparison
# ═════════════════════════════════════════════════════════════════════════════

def run_ablation(
    policy,
    zarr_path:   str,
    device,
    ep_idx:      int,
    neuron_id:   int,
    n_frames:    int,
    out_dir:     pathlib.Path,
    auto_labels: dict[int, str],
    interactive: bool = False,
) -> None:
    """
    For N frames in an episode, run inference normally and with neuron_id
    clamped to zero. Show side-by-side 3D point clouds with both predicted
    paths overlaid.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    z = zarr.open(zarr_path, mode="r")
    ep_ends = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s = int(ep_starts[ep_idx])
    ep_e = int(ep_ends[ep_idx])
    To = 2
    usable = (ep_e - ep_s) - To

    frame_steps = np.linspace(0, usable - 1, n_frames, dtype=int)

    label = auto_labels.get(neuron_id, "unlabelled")
    hint = label.split("|")[0].strip() if label != "unlabelled" else "unlabelled"
    print(f"\nAblation test: neuron #{neuron_id} ({hint})")
    print(f"Episode {ep_idx}: {n_frames} frames")

    # Collect normal + ablated predictions
    results = []
    for fi, rel_t in enumerate(frame_steps):
        t = ep_s + int(rel_t)
        print(f"  Frame {fi+1}/{n_frames} (step {int(rel_t)})", end="\r")

        pc_ag = np.array(z["data"]["agentview_point_cloud"][t: t + To])
        pc_eih = np.array(z["data"]["eye_in_hand_point_cloud"][t: t + To])
        state = np.array(z["data"]["state"][t: t + To])

        obs = {
            "point_cloud": torch.from_numpy(pc_ag.astype(np.float32)).unsqueeze(0).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih.astype(np.float32)).unsqueeze(0).to(device),
            "agent_pos": torch.from_numpy(state.astype(np.float32)).unsqueeze(0).to(device),
        }

        # Normal inference
        with torch.no_grad():
            result_normal = policy.predict_action(obs)
        pred_normal = result_normal["action"].squeeze(0).cpu().numpy()

        # Ablated inference: zero out the target neuron
        mask = torch.full((policy.sae.d_hidden,), float("nan"), device=device)
        mask[neuron_id] = 0.0

        with torch.no_grad():
            result_ablated = policy.predict_action(obs, steer_mask=mask)
        pred_ablated = result_ablated["action"].squeeze(0).cpu().numpy()

        # Compute delta
        delta_l2 = float(np.linalg.norm(pred_normal[:, :3] - pred_ablated[:, :3]))

        # SAE latents for normal
        sae_lats = result_normal.get("sae_latents")
        neuron_act = 0.0
        if sae_lats is not None:
            lat = sae_lats.cpu().numpy().mean(axis=0)
            neuron_act = float(lat[neuron_id])

        results.append(dict(
            step=int(rel_t),
            pc_xyz=pc_ag[0, :, :3],
            pc_rgb=pc_ag[0, :, 3:].astype(np.float32),
            eef_xyz=state[0, :3],
            normal_path=pred_normal[:, :3],
            ablated_path=pred_ablated[:, :3],
            normal_gripper=float(pred_normal[0, 6]),
            ablated_gripper=float(pred_ablated[0, 6]),
            delta_l2=delta_l2,
            neuron_act=neuron_act,
        ))

    print()

    # ── Build figure: 2 rows × n_frames columns ─────────────────────────
    # Row 0: Normal path (cyan)
    # Row 1: Ablated path (red) + delta arrows

    fig = plt.figure(
        figsize=(n_frames * 3.8, 9),
        facecolor="#0d0d0d",
    )
    gs = fig.add_gridspec(
        3, n_frames,
        height_ratios=[4, 4, 1],
        hspace=0.08, wspace=0.06,
        top=0.88, bottom=0.04, left=0.02, right=0.98,
    )

    fig.suptitle(
        f"Ablation: Neuron #{neuron_id} ({hint})\n"
        f"Row 1 = normal (cyan)  |  Row 2 = neuron zeroed (red)  |  "
        f"Episode {ep_idx}",
        fontsize=10, color="white", y=0.96,
    )

    all_axes = []
    for fi, r in enumerate(results):
        # Row 0: Normal
        ax_n = fig.add_subplot(gs[0, fi], projection="3d")
        all_axes.append(ax_n)

        grip_n = "close" if r["normal_gripper"] > 0 else "open"
        render_pointcloud_3d(
            ax_n, r["pc_xyz"], r["pc_rgb"], r["eef_xyz"], r["normal_path"],
            f"NORMAL  s{r['step']}  {grip_n}\nN#{neuron_id}={r['neuron_act']:.2f}",
            path_color="cyan",
        )

        # Row 1: Ablated
        ax_a = fig.add_subplot(gs[1, fi], projection="3d")
        all_axes.append(ax_a)

        grip_a = "close" if r["ablated_gripper"] > 0 else "open"
        render_pointcloud_3d(
            ax_a, r["pc_xyz"], r["pc_rgb"], r["eef_xyz"], r["ablated_path"],
            f"ABLATED  s{r['step']}  {grip_a}\n\u0394L2={r['delta_l2']:.4f}",
            path_color="#ff4444",
        )

        # Also overlay normal path as ghost on ablated view for comparison
        if r["normal_path"].shape[0] > 0:
            ax_a.plot(r["normal_path"][:, 0], r["normal_path"][:, 1],
                      r["normal_path"][:, 2],
                      color="cyan", linewidth=0.6, alpha=0.3, linestyle="--")

    # Row 2: Delta bar chart
    ax_bar = fig.add_subplot(gs[2, :])
    ax_bar.set_facecolor("#111111")
    deltas = [r["delta_l2"] for r in results]
    x_pos = np.arange(n_frames)
    colors = [plt.cm.RdYlGn_r(d / (max(deltas) + 1e-6)) for d in deltas]
    ax_bar.bar(x_pos, deltas, color=colors, edgecolor="none", width=0.7)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels([f"s{r['step']}" for r in results],
                             fontsize=7, color="#aaa")
    ax_bar.set_ylabel("path \u0394 L2", fontsize=7, color="#888")
    ax_bar.tick_params(labelsize=6, colors="#888")
    ax_bar.spines[:].set_edgecolor("#333")
    ax_bar.set_title(
        f"Trajectory difference (L2) when neuron #{neuron_id} is zeroed — "
        f"higher = more causal impact",
        fontsize=7.5, color="#aaa", pad=4,
    )

    # Legend
    legend_items = [
        Line2D([0], [0], color="cyan", linewidth=2, label="Normal path"),
        Line2D([0], [0], color="#ff4444", linewidth=2, label="Ablated path"),
        Line2D([0], [0], color="cyan", linewidth=1, linestyle="--",
               alpha=0.4, label="Normal ghost (on ablated row)"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=3,
               fontsize=7, facecolor="#1a1a1a", edgecolor="#444",
               labelcolor="white", framealpha=0.9)

    out_path = out_dir / f"ablation_ep{ep_idx}_n{neuron_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())

    if interactive:
        from visualize_thinking import enable_zoom_on_3d_axes
        enable_zoom_on_3d_axes(fig, all_axes)
        plt.show()
    else:
        plt.close(fig)

    print(f"\n✅ Ablation comparison saved: {out_path}")
    print(f"\nImpact summary for neuron #{neuron_id} ({hint}):")
    print(f"  Mean path \u0394 L2: {np.mean(deltas):.4f}")
    print(f"  Max  path \u0394 L2: {np.max(deltas):.4f}")
    print(f"  Gripper changed: {sum(1 for r in results if (r['normal_gripper'] > 0) != (r['ablated_gripper'] > 0))}/{n_frames} frames")
    if np.mean(deltas) > 0.01:
        print(f"  → This neuron has SIGNIFICANT causal impact on the trajectory.")
    else:
        print(f"  → This neuron has MINIMAL direct trajectory impact.")


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Visualize what the SAE-augmented policy learned",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--mode", choices=["dashboard", "timeline", "ablation"], required=True)

    # Shared
    ap.add_argument("--zarr", default="/media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr")
    ap.add_argument("--output", default="./vis_learned/")
    ap.add_argument("--device", default="cuda")

    # Dashboard-specific
    ap.add_argument("--activations", default="./pouring_cereal_data/sae_activations.npy",
                    help="Pre-extracted encoder activations (.npy)")
    ap.add_argument("--sae-ckpt", default="./pouring_cereal_sae_checkpoints/sae_epoch0499.pt")
    ap.add_argument("--d-hidden", type=int, default=8192)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--top-neurons", type=int, default=100)
    ap.add_argument("--top-frames", type=int, default=3,
                    help="Exemplar thumbnails per neuron in dashboard")

    # Timeline + Ablation
    ap.add_argument("--checkpoint", default="pouring_cereal_sae_finetuned/policy_sae_best.ckpt")
    ap.add_argument("--sae-d-hidden", type=int, default=8192)
    ap.add_argument("--sae-k", type=int, default=32)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)

    # Timeline-specific
    ap.add_argument("--top-n", type=int, default=30,
                    help="Number of neurons in spectrogram")

    # Ablation-specific
    ap.add_argument("--neuron", type=int, default=None,
                    help="Neuron ID to ablate")
    ap.add_argument("--n-frames", type=int, default=6)
    ap.add_argument("--interactive", action="store_true")

    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = pathlib.Path(args.output)

    # Choose backend
    if args.interactive:
        for _be in ("TkAgg", "Qt5Agg", "Qt6Agg"):
            try:
                matplotlib.use(_be); break
            except Exception:
                continue
    else:
        matplotlib.use("Agg")

    auto_labels = load_auto_labels()
    print(f"Loaded {len(auto_labels)} auto-labels")

    if args.mode == "dashboard":
        run_dashboard(
            activations_path=args.activations,
            sae_ckpt_path=args.sae_ckpt,
            zarr_path=args.zarr,
            out_dir=out_dir,
            d_hidden=args.d_hidden,
            k=args.k,
            top_neurons=args.top_neurons,
            top_frames=args.top_frames,
            device=device,
        )

    elif args.mode == "timeline":
        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
        )
        run_timeline(
            policy, args.zarr, device,
            ep_idx=args.episode,
            out_dir=out_dir,
            auto_labels=auto_labels,
            stride=args.stride,
            batch_size=args.batch_size,
            top_n=args.top_n,
        )

    elif args.mode == "ablation":
        if args.neuron is None:
            ap.error("--mode ablation requires --neuron <id>")

        policy, _, device = load_policy(
            args.checkpoint, args.zarr, device,
            args.sae_d_hidden, args.sae_k,
        )
        run_ablation(
            policy, args.zarr, device,
            ep_idx=args.episode,
            neuron_id=args.neuron,
            n_frames=args.n_frames,
            out_dir=out_dir,
            auto_labels=auto_labels,
            interactive=args.interactive,
        )


if __name__ == "__main__":
    main()
