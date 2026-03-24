#!/usr/bin/env python3
"""
policy_health_monitor.py
========================
"Is the policy on track or about to fail?"

Builds a GOLDEN PATTERN from all successful demo trajectories, then
compares any single trajectory against it to detect deviations.

Think of it like an EKG for the robot's brain:
  - The golden pattern = the healthy heartbeat
  - A test trajectory = a patient's live EKG
  - Red zones = the heartbeat is off → the policy is failing

═══════════════════════════════════════════════════════════════════

MODE 1: build   — Extract & save the golden pattern from demos
─────────────────────────────────────────────────────────────────

  python policy_health_monitor.py --mode build \\
      --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \\
      --zarr /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \\
      --output ./golden_pattern/

  Saves:
    golden_pattern.npz  — mean, std, percentile bands for every neuron
                          at each % of episode progress (0–100%)
    golden_pattern.png  — reference heatmap

═══════════════════════════════════════════════════════════════════

MODE 2: compare — Check one episode against the golden pattern
─────────────────────────────────────────────────────────────────

  python policy_health_monitor.py --mode compare \\
      --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \\
      --zarr /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \\
      --golden ./golden_pattern/golden_pattern.npz \\
      --episode 5 \\
      --output ./golden_pattern/

  Saves:
    compare_ep5.png — side-by-side: golden vs this episode + deviation map
    Also prints anomaly score per phase to terminal.

═══════════════════════════════════════════════════════════════════

MODE 3: live    — Compact 32-neuron monitor panel (for screenshots
                  or paper figures)
─────────────────────────────────────────────────────────────────

  python policy_health_monitor.py --mode live \\
      --checkpoint pouring_cereal_sae_finetuned/policy_sae_best.ckpt \\
      --zarr /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \\
      --golden ./golden_pattern/golden_pattern.npz \\
      --episode 5 \\
      --output ./golden_pattern/

  Shows a compact panel: 32 horizontal bars (one per active neuron),
  golden band + actual trajectory dot, with ✓/⚠/✗ status per neuron.
"""

from __future__ import annotations

import sys
import os
import argparse
import pathlib
import json
import time
import numpy as np
import torch
import zarr

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))


# ═════════════════════════════════════════════════════════════════════════════
# Shared utilities (same as visualize_policy_learned.py)
# ═════════════════════════════════════════════════════════════════════════════

def load_auto_labels() -> dict[int, str]:
    p = ROOT / "analysis" / "auto_labels.json"
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    raw = data.get("label_dict", data)
    return {int(k): v for k, v in raw.items() if not isinstance(v, dict)}


# Token → (English, colour) — from visualize_thinking.py
_TOKEN_MAP: dict[str, tuple[str, str]] = {
    "eef_high":         ("Hand HIGH",        "#42A5F5"),
    "eef_low":          ("Hand LOW",         "#1565C0"),
    "positive_eef_z":   ("Moving UP",        "#64B5F6"),
    "negative_eef_z":   ("Moving DOWN",      "#1E88E5"),
    "positive_eef_y":   ("Forward",          "#26C6DA"),
    "negative_eef_y":   ("Backward",         "#00838F"),
    "positive_eef_x":   ("Right",            "#80DEEA"),
    "negative_eef_x":   ("Left",             "#006064"),
    "drives_delta_y":   ("Y-motion",         "#66BB6A"),
    "drives_delta_x":   ("X-motion",         "#388E3C"),
    "drives_delta_z":   ("Z-motion",         "#A5D6A7"),
    "drives_delta_yaw": ("YAW",             "#AED581"),
    "drives_delta_roll":("ROLL",            "#C5E1A5"),
    "drives_gripper_cmd":("GRIPPER",         "#FFA726"),
    "gripper_cmd":      ("GRIPPER",          "#FB8C00"),
    "onset":            ("START",            "#AB47BC"),
    "offset":           ("END",              "#7B1FA2"),
    "negative_episode_phase": ("Early",      "#CE93D8"),
    "positive_episode_phase": ("Late",       "#9C27B0"),
    "global_context":   ("Context",          "#EF5350"),
}


def neuron_short_label(nid: int, auto_labels: dict[int, str]) -> str:
    """Return a compact human label for a neuron: '#1234 GRIPPER' or '#1234'."""
    raw = auto_labels.get(nid, "")
    if not raw or raw == "unlabelled":
        return f"#{nid}"
    # Pick first meaningful token
    for token in raw.split("|"):
        token = token.strip()
        if token in _TOKEN_MAP:
            return f"#{nid} {_TOKEN_MAP[token][0]}"
    return f"#{nid} {raw.split('|')[0].strip()[:12]}"


def neuron_colour(nid: int, auto_labels: dict[int, str]) -> str:
    """Return a hex colour for a neuron based on its label category."""
    raw = auto_labels.get(nid, "")
    if not raw or raw == "unlabelled":
        return "#757575"
    for token in raw.split("|"):
        token = token.strip()
        if token in _TOKEN_MAP:
            return _TOKEN_MAP[token][1]
    return "#757575"


def load_policy(checkpoint: str, zarr_path: str, device: torch.device,
                sae_d_hidden: int = 8192, sae_k: int = 32):
    """Load SAE-augmented policy."""
    from omegaconf import OmegaConf
    from train_real_robot_flowpolicy_dual_view import (
        RealRobotFlowPolicy, RealRobotDataset, create_config,
    )
    from finetune_with_sae import setup_normalizer

    cfg = create_config()
    cfg.task.dataset.zarr_path = zarr_path

    # ── Infer correct action / state dims from the zarr itself ───────────
    z_tmp = zarr.open(zarr_path, mode="r")
    action_dim = z_tmp["data"]["action"].shape[-1]   # 7 for pouring cereal
    state_dim  = z_tmp["data"]["state"].shape[-1]     # 21
    # Override the hardcoded 10-d defaults in create_config()
    cfg.shape_meta.action.shape = [action_dim]
    cfg.shape_meta.obs.agent_pos.shape = [state_dim]

    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=False)
    policy_cfg.pop("_target_", None)

    # Patch the nested shape_meta copy inside policy_cfg too
    if "shape_meta" in policy_cfg:
        policy_cfg["shape_meta"]["action"] = {"shape": [action_dim]}
        policy_cfg["shape_meta"]["obs"]["agent_pos"] = {"shape": [state_dim]}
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

    # ── Reset CUDA state completely before loading ───────────────────────
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        import gc; gc.collect()

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    policy.load_state_dict(state, strict=False)
    del ckpt, state
    import gc; gc.collect()

    # Move to GPU
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        policy = policy.to(device)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print(f"⚠️  CUDA OOM moving model to {device}, falling back to CPU")
            device = torch.device("cpu")
            policy = policy.to(device)
        else:
            raise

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


def _fast_sae_latents_batch(policy, obs_batch, device):
    """Run encoder + SAE only (no denoising). Returns (B, d_hidden)."""
    enc = policy.obs_encoder
    nobs = policy.normalizer.normalize(obs_batch)
    nobs = {k: v.to(device) for k, v in nobs.items()}
    if not policy.use_pc_color:
        nobs["point_cloud"] = nobs["point_cloud"][..., :3]
        if "eye_in_hand_point_cloud" in nobs:
            nobs["eye_in_hand_point_cloud"] = nobs["eye_in_hand_point_cloud"][..., :3]
    B  = next(iter(nobs.values())).shape[0]
    To = policy.n_obs_steps
    flat = {k: v[:, :To].reshape(-1, *v.shape[2:]) for k, v in nobs.items()}
    if hasattr(enc, "sae") and hasattr(enc, "encoder"):
        with torch.no_grad():
            raw = enc.encoder(flat)
            _, latents = enc.sae(raw, track=False)
        return latents.view(B, To, -1).mean(dim=1).cpu().numpy()
    return None


# ═════════════════════════════════════════════════════════════════════════════
# Scan one episode → (T, d_hidden) activation matrix
# ═════════════════════════════════════════════════════════════════════════════

def scan_episode(policy, z, device, ep_idx: int,
                 stride: int = 1, batch_size: int = 32) -> np.ndarray:
    """Return (T, d_hidden) SAE activations for every frame in one episode."""
    ep_ends   = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s = int(ep_starts[ep_idx])
    ep_e = int(ep_ends[ep_idx])
    To   = 2
    usable = (ep_e - ep_s) - To

    steps = list(range(0, usable, stride))
    T     = len(steps)
    all_lats = []

    for b_start in range(0, T, batch_size):
        batch_steps = steps[b_start: b_start + batch_size]

        pc_ag  = np.stack([z["data"]["agentview_point_cloud"][ep_s + s: ep_s + s + To]
                           for s in batch_steps], axis=0).astype(np.float32)
        pc_eih = np.stack([z["data"]["eye_in_hand_point_cloud"][ep_s + s: ep_s + s + To]
                           for s in batch_steps], axis=0).astype(np.float32)
        st_buf = np.stack([z["data"]["state"][ep_s + s: ep_s + s + To]
                           for s in batch_steps], axis=0).astype(np.float32)

        obs = {
            "point_cloud":             torch.from_numpy(pc_ag).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih).to(device),
            "agent_pos":               torch.from_numpy(st_buf).to(device),
        }
        lat = _fast_sae_latents_batch(policy, obs, device)
        if lat is None:
            print("  ⚠ No SAE found in policy."); return np.array([])
        all_lats.append(lat)

    return np.vstack(all_lats)  # (T, d_hidden)


def resample_to_percent(lats: np.ndarray, n_bins: int = 100) -> np.ndarray:
    """
    Resample (T, d_hidden) to (n_bins, d_hidden) via linear interpolation,
    normalising the trajectory to 0-100%.
    """
    T = lats.shape[0]
    if T == 0:
        return np.zeros((n_bins, lats.shape[1] if lats.ndim > 1 else 0))
    src_pct = np.linspace(0, 1, T)
    dst_pct = np.linspace(0, 1, n_bins)
    result  = np.zeros((n_bins, lats.shape[1]), dtype=np.float32)
    for nid in range(lats.shape[1]):
        result[:, nid] = np.interp(dst_pct, src_pct, lats[:, nid])
    return result


# ═════════════════════════════════════════════════════════════════════════════
# MODE 1: BUILD — extract the golden pattern from all demos
# ═════════════════════════════════════════════════════════════════════════════

def run_build(policy, zarr_path, device, out_dir, stride=1, batch_size=32,
              n_bins=100):
    out_dir.mkdir(parents=True, exist_ok=True)
    z = zarr.open(zarr_path, mode="r")
    ep_ends = z["meta"]["episode_ends"][:]
    n_ep    = len(ep_ends)

    print(f"\n{'='*60}")
    print(f"Building golden pattern from {n_ep} demo episodes")
    print(f"{'='*60}\n")

    all_resampled = []
    for ep in range(n_ep):
        print(f"  Episode {ep+1}/{n_ep} …", end=" ", flush=True)
        lats = scan_episode(policy, z, device, ep, stride, batch_size)
        if lats.size == 0:
            continue
        resampled = resample_to_percent(lats, n_bins)
        all_resampled.append(resampled)
        print(f"{lats.shape[0]} frames → {n_bins} bins")

    stacked = np.stack(all_resampled, axis=0)  # (n_ep, n_bins, d_hidden)

    # Statistics at each % point
    mean_pat = stacked.mean(axis=0)          # (n_bins, d_hidden)
    std_pat  = stacked.std(axis=0)           # (n_bins, d_hidden)
    p10_pat  = np.percentile(stacked, 10, axis=0)
    p90_pat  = np.percentile(stacked, 90, axis=0)

    # Identify the most important neurons: those with highest mean firing across the pattern
    mean_total = mean_pat.sum(axis=0)  # (d_hidden,)
    top_nids = np.argsort(mean_total)[::-1]

    # Keep neurons that actually fire (mean > 0 at any point)
    ever_fires = (mean_pat.max(axis=0) > 0)
    live_nids  = top_nids[ever_fires[top_nids]]

    # Save
    np.savez_compressed(
        str(out_dir / "golden_pattern.npz"),
        mean=mean_pat, std=std_pat,
        p10=p10_pat, p90=p90_pat,
        top_neuron_ids=live_nids,
        n_episodes=n_ep, n_bins=n_bins,
    )
    print(f"\n✅ Golden pattern saved: {out_dir / 'golden_pattern.npz'}")
    print(f"   {n_ep} episodes × {n_bins} bins")
    print(f"   {len(live_nids)} neurons ever fire (out of {mean_pat.shape[1]})")

    # ── Visualize the golden pattern ─────────────────────────────────────
    auto_labels = load_auto_labels()
    _plot_golden_pattern(mean_pat, std_pat, p10_pat, p90_pat,
                         live_nids, auto_labels, n_ep, out_dir)
    return str(out_dir / "golden_pattern.npz")


def _plot_golden_pattern(mean_pat, std_pat, p10_pat, p90_pat,
                         live_nids, auto_labels, n_ep, out_dir,
                         top_n=50):
    """Heatmap of the golden pattern: top N neurons sorted by peak time."""
    show_nids = live_nids[:top_n]

    # Sort by when each neuron peaks (earliest → latest)
    peak_times = np.array([np.argmax(mean_pat[:, nid]) for nid in show_nids])
    sort_order = np.argsort(peak_times)
    show_nids  = show_nids[sort_order]

    mat = mean_pat[:, show_nids].T  # (top_n, n_bins)

    # Row-normalise for visibility
    row_max = mat.max(axis=1, keepdims=True).clip(min=1e-6)
    mat_norm = mat / row_max

    n = len(show_nids)
    fig, ax = plt.subplots(figsize=(16, max(6, n * 0.22)), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    im = ax.imshow(mat_norm, aspect="auto", interpolation="bilinear",
                    origin="lower", cmap="inferno", vmin=0, vmax=1,
                    extent=[0, 100, -0.5, n - 0.5])

    # Y-axis labels
    yticks = []
    for nid in show_nids:
        yticks.append(neuron_short_label(int(nid), auto_labels))
    ax.set_yticks(range(n))
    ax.set_yticklabels(yticks, fontsize=5.5, color="#cccccc")
    ax.tick_params(axis="y", length=0)

    ax.set_xlabel("Episode progress (%)", fontsize=9, color="#aaa")
    ax.set_title(
        f"Golden Pattern — averaged over {n_ep} successful demos\n"
        f"(row-normalised, sorted by when each neuron peaks earliest → latest)",
        fontsize=11, color="white", pad=8,
    )
    ax.tick_params(axis="x", labelsize=8, colors="#888")
    ax.spines[:].set_edgecolor("#333")

    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cbar.set_label("activation (normalised)", fontsize=7, color="#888")
    cbar.ax.tick_params(labelsize=6, colors="#888")

    # Annotate peak positions
    for i, nid in enumerate(show_nids):
        pk = peak_times[sort_order[i]] if i < len(sort_order) else np.argmax(mean_pat[:, nid])
        ax.plot(pk, i, "w|", markersize=4, markeredgewidth=0.8, alpha=0.7)

    out_path = out_dir / "golden_pattern.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Pattern heatmap saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 2: COMPARE — check one episode against the golden pattern
# ═════════════════════════════════════════════════════════════════════════════

def run_compare(policy, zarr_path, device, golden_path, ep_idx,
                out_dir, stride=1, batch_size=32):
    out_dir.mkdir(parents=True, exist_ok=True)
    auto_labels = load_auto_labels()

    # Load golden pattern
    gp = np.load(golden_path)
    mean_pat = gp["mean"]
    std_pat  = gp["std"]
    p10_pat  = gp["p10"]
    p90_pat  = gp["p90"]
    top_nids = gp["top_neuron_ids"]
    n_bins   = int(gp["n_bins"])

    # Scan the test episode
    z = zarr.open(zarr_path, mode="r")
    print(f"\nScanning episode {ep_idx} …")
    lats = scan_episode(policy, z, device, ep_idx, stride, batch_size)
    ep_resampled = resample_to_percent(lats, n_bins)  # (n_bins, d_hidden)

    # Pick top 40 neurons for display
    top_n = min(40, len(top_nids))
    show_nids = top_nids[:top_n]

    # Sort by peak time in golden pattern
    peak_times = np.array([np.argmax(mean_pat[:, nid]) for nid in show_nids])
    sort_order = np.argsort(peak_times)
    show_nids  = show_nids[sort_order]
    n = len(show_nids)

    # Extract columns for display
    gold_mat = mean_pat[:, show_nids].T   # (n, n_bins)
    test_mat = ep_resampled[:, show_nids].T  # (n, n_bins)
    std_mat  = std_pat[:, show_nids].T

    # Row-normalise using golden max (so scales are comparable)
    gold_max = gold_mat.max(axis=1, keepdims=True).clip(min=1e-6)
    gold_norm = gold_mat / gold_max
    test_norm = test_mat / gold_max  # same scale!

    # Deviation: how many std away is the test from the golden mean?
    deviation = np.abs(test_mat - gold_mat) / std_mat.clip(min=1e-6)
    deviation = deviation.clip(0, 5)  # cap at 5 std

    # Per-timestep anomaly score: mean deviation across all neurons
    anomaly_per_t = deviation.mean(axis=0)  # (n_bins,)

    # ── Build 3-panel figure ─────────────────────────────────────────────
    fig = plt.figure(figsize=(20, max(8, n * 0.22 + 4)), facecolor="#0d0d0d")
    gs = fig.add_gridspec(4, 2, height_ratios=[4, 4, 1.5, 1],
                           width_ratios=[1, 1],
                           hspace=0.12, wspace=0.08,
                           top=0.92, bottom=0.05, left=0.10, right=0.92)

    extent = [0, 100, -0.5, n - 0.5]
    yticks_labels = [neuron_short_label(int(nid), auto_labels) for nid in show_nids]

    # ── Panel A: Golden pattern ──────────────────────────────────────────
    ax_gold = fig.add_subplot(gs[0, 0])
    ax_gold.set_facecolor("#0d0d0d")
    ax_gold.imshow(gold_norm, aspect="auto", interpolation="bilinear",
                    origin="lower", cmap="inferno", vmin=0, vmax=1.2,
                    extent=extent)
    ax_gold.set_yticks(range(n))
    ax_gold.set_yticklabels(yticks_labels, fontsize=5, color="#ccc")
    ax_gold.tick_params(axis="y", length=0)
    ax_gold.set_title("GOLDEN PATTERN (expected)", fontsize=9, color="#66BB6A", pad=4)
    ax_gold.set_xlabel(""); ax_gold.tick_params(axis="x", labelsize=6, colors="#888")
    ax_gold.spines[:].set_edgecolor("#333")

    # ── Panel B: Test episode ────────────────────────────────────────────
    ax_test = fig.add_subplot(gs[0, 1])
    ax_test.set_facecolor("#0d0d0d")
    ax_test.imshow(test_norm, aspect="auto", interpolation="bilinear",
                    origin="lower", cmap="inferno", vmin=0, vmax=1.2,
                    extent=extent)
    ax_test.set_yticks(range(n))
    ax_test.set_yticklabels(yticks_labels, fontsize=5, color="#ccc")
    ax_test.tick_params(axis="y", length=0)
    ax_test.set_title(f"EPISODE {ep_idx} (actual)", fontsize=9, color="#42A5F5", pad=4)
    ax_test.set_xlabel(""); ax_test.tick_params(axis="x", labelsize=6, colors="#888")
    ax_test.spines[:].set_edgecolor("#333")

    # ── Panel C: Deviation map ───────────────────────────────────────────
    ax_dev = fig.add_subplot(gs[1, :])
    ax_dev.set_facecolor("#0d0d0d")
    im_dev = ax_dev.imshow(deviation, aspect="auto", interpolation="bilinear",
                            origin="lower", cmap="RdYlGn_r", vmin=0, vmax=3,
                            extent=extent)
    ax_dev.set_yticks(range(n))
    ax_dev.set_yticklabels(yticks_labels, fontsize=5, color="#ccc")
    ax_dev.tick_params(axis="y", length=0)
    ax_dev.set_title("DEVIATION MAP  (green=OK, red=anomalous, measured in std)",
                      fontsize=9, color="#FFA726", pad=4)
    ax_dev.tick_params(axis="x", labelsize=6, colors="#888")
    ax_dev.spines[:].set_edgecolor("#333")
    cbar_d = fig.colorbar(im_dev, ax=ax_dev, shrink=0.5, pad=0.01)
    cbar_d.set_label("std from mean", fontsize=7, color="#888")
    cbar_d.ax.tick_params(labelsize=6, colors="#888")

    # ── Panel D: Per-neuron anomaly summary (bar chart) ──────────────
    ax_bar = fig.add_subplot(gs[2, 0])
    ax_bar.set_facecolor("#111")
    neuron_anomaly = deviation.mean(axis=1)  # (n,) mean deviation per neuron
    bar_colours = [("#ff4444" if v > 1.5 else "#FFA726" if v > 0.8 else "#66BB6A")
                   for v in neuron_anomaly]
    ax_bar.barh(range(n), neuron_anomaly, color=bar_colours, height=0.7, edgecolor="none")
    ax_bar.set_yticks(range(n))
    ax_bar.set_yticklabels(yticks_labels, fontsize=5, color="#ccc")
    ax_bar.set_xlabel("mean deviation (std)", fontsize=7, color="#888")
    ax_bar.set_title("Per-neuron anomaly", fontsize=8, color="#aaa", pad=4)
    ax_bar.axvline(1.0, color="#FFA726", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_bar.axvline(2.0, color="#ff4444", linestyle="--", linewidth=0.8, alpha=0.7)
    ax_bar.tick_params(labelsize=5, colors="#888")
    ax_bar.spines[:].set_edgecolor("#333")

    # ── Panel E: Anomaly score over time ─────────────────────────────────
    ax_anom = fig.add_subplot(gs[2, 1])
    ax_anom.set_facecolor("#111")
    pct = np.linspace(0, 100, n_bins)
    # Colour fill: green < 0.8, orange 0.8-1.5, red > 1.5
    ax_anom.fill_between(pct, anomaly_per_t, alpha=0.3, color="#ff5252")
    ax_anom.plot(pct, anomaly_per_t, color="#ff8a80", linewidth=1.2)
    ax_anom.axhline(0.8, color="#FFA726", linestyle="--", linewidth=0.8, label="warning")
    ax_anom.axhline(1.5, color="#ff4444", linestyle="--", linewidth=0.8, label="anomaly")
    ax_anom.set_xlabel("episode progress (%)", fontsize=7, color="#888")
    ax_anom.set_ylabel("anomaly score", fontsize=7, color="#888")
    ax_anom.set_title("Anomaly Score Over Time", fontsize=8, color="#aaa", pad=4)
    ax_anom.set_xlim(0, 100)
    ax_anom.tick_params(labelsize=6, colors="#888")
    ax_anom.spines[:].set_edgecolor("#333")
    ax_anom.legend(fontsize=6, loc="upper right", framealpha=0.2, labelcolor="#aaa")

    # ── Panel F: Status verdict ──────────────────────────────────────────
    ax_verdict = fig.add_subplot(gs[3, :])
    ax_verdict.set_facecolor("#0d0d0d")
    ax_verdict.axis("off")

    overall = float(anomaly_per_t.mean())
    peak_anomaly = float(anomaly_per_t.max())
    peak_pct = float(pct[np.argmax(anomaly_per_t)])

    if overall < 0.8 and peak_anomaly < 1.5:
        verdict = "✅  HEALTHY — This trajectory matches the golden pattern"
        v_col = "#66BB6A"
    elif overall < 1.2 and peak_anomaly < 2.5:
        verdict = f"⚠️  WARNING — Deviation at ~{peak_pct:.0f}% progress (score={peak_anomaly:.2f})"
        v_col = "#FFA726"
    else:
        verdict = f"❌  ANOMALY — Major deviation at ~{peak_pct:.0f}% (score={peak_anomaly:.2f}). Likely failure."
        v_col = "#ff4444"

    # Find the most anomalous neurons
    worst_neurons = np.argsort(neuron_anomaly)[::-1][:5]
    worst_text = "  Top deviating neurons:  " + "  |  ".join(
        f"{yticks_labels[i]} ({neuron_anomaly[i]:.1f}σ)" for i in worst_neurons
    )

    ax_verdict.text(0.5, 0.7, verdict, ha="center", va="center",
                     fontsize=13, fontweight="bold", color=v_col,
                     transform=ax_verdict.transAxes)
    ax_verdict.text(0.5, 0.2, worst_text, ha="center", va="center",
                     fontsize=8, color="#aaa",
                     transform=ax_verdict.transAxes)

    fig.suptitle(
        f"Policy Health Monitor — Episode {ep_idx} vs Golden Pattern\n"
        f"Overall anomaly: {overall:.2f}σ  |  Peak: {peak_anomaly:.2f}σ at {peak_pct:.0f}%",
        fontsize=12, color="white", y=0.97,
    )

    out_path = out_dir / f"compare_ep{ep_idx}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n✅ Comparison saved: {out_path}")

    # ── Terminal summary ─────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  VERDICT: {verdict}")
    print(f"  Overall anomaly:  {overall:.2f}σ")
    print(f"  Peak anomaly:     {peak_anomaly:.2f}σ at {peak_pct:.0f}% progress")
    print(f"\n  Most deviating neurons:")
    for i in worst_neurons:
        nid = int(show_nids[i])
        print(f"    {yticks_labels[i]:>30}  —  {neuron_anomaly[i]:.2f}σ from expected")
    print(f"{'='*60}")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 3: LIVE — compact 32-neuron bar panel at a specific % progress
# ═════════════════════════════════════════════════════════════════════════════

def run_live(policy, zarr_path, device, golden_path, ep_idx,
             out_dir, stride=1, batch_size=32, n_snapshots=8):
    """
    Show N snapshots evenly spaced through the episode.
    Each snapshot: 32 horizontal bars — golden band + actual dot.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    auto_labels = load_auto_labels()

    gp = np.load(golden_path)
    mean_pat = gp["mean"]
    std_pat  = gp["std"]
    top_nids = gp["top_neuron_ids"]
    n_bins   = int(gp["n_bins"])

    z = zarr.open(zarr_path, mode="r")
    print(f"\nScanning episode {ep_idx} for live panel …")
    lats = scan_episode(policy, z, device, ep_idx, stride, batch_size)
    ep_resampled = resample_to_percent(lats, n_bins)

    # Show top 32 neurons (matching K=32)
    show_n = min(32, len(top_nids))
    show_nids = top_nids[:show_n]

    # Sort by peak time
    peak_times = np.array([np.argmax(mean_pat[:, nid]) for nid in show_nids])
    sort_order = np.argsort(peak_times)
    show_nids  = show_nids[sort_order]
    n = len(show_nids)

    snapshot_bins = np.linspace(0, n_bins - 1, n_snapshots, dtype=int)
    labels = [neuron_short_label(int(nid), auto_labels) for nid in show_nids]
    colours = [neuron_colour(int(nid), auto_labels) for nid in show_nids]

    fig, axes = plt.subplots(1, n_snapshots, figsize=(n_snapshots * 3.2, max(6, n * 0.22)),
                              facecolor="#0d0d0d", sharey=True)
    if n_snapshots == 1:
        axes = [axes]

    for si, bin_idx in enumerate(snapshot_bins):
        ax = axes[si]
        ax.set_facecolor("#111")
        pct = bin_idx / (n_bins - 1) * 100

        gold_vals = mean_pat[bin_idx, show_nids]
        gold_std  = std_pat[bin_idx, show_nids]
        test_vals = ep_resampled[bin_idx, show_nids]

        # Normalise for display (to max golden activation)
        scale = max(gold_vals.max(), test_vals.max(), 1e-6)

        y_pos = np.arange(n)

        # Golden band: mean ± 1 std
        lo = np.maximum(gold_vals - gold_std, 0) / scale
        hi = (gold_vals + gold_std) / scale
        ax.barh(y_pos, hi, height=0.7, color="#1a3a1a", edgecolor="none", zorder=1)
        ax.barh(y_pos, lo, height=0.7, color="#111", edgecolor="none", zorder=2)

        # Golden mean line
        ax.barh(y_pos, gold_vals / scale, height=0.15, color="#66BB6A",
                edgecolor="none", zorder=3, alpha=0.8)

        # Actual value: coloured dot
        for i in range(n):
            v = test_vals[i] / scale
            g = gold_vals[i] / scale
            dev = abs(test_vals[i] - gold_vals[i]) / max(gold_std[i], 1e-6)

            if dev < 1.0:
                dot_col = "#66BB6A"   # green = OK
                marker  = "✓"
            elif dev < 2.0:
                dot_col = "#FFA726"   # orange = warning
                marker  = "⚠"
            else:
                dot_col = "#ff4444"   # red = anomaly
                marker  = "✗"

            ax.plot(v, i, "o", color=dot_col, markersize=5, zorder=5,
                    markeredgecolor="white", markeredgewidth=0.3)

        ax.set_xlim(-0.05, 1.3)
        ax.set_title(f"{pct:.0f}%", fontsize=9, color="white", pad=3)
        ax.tick_params(axis="x", labelsize=5, colors="#666")
        ax.spines[:].set_edgecolor("#333")

        if si == 0:
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=5.5, color="#ccc")
            ax.tick_params(axis="y", length=0)

    fig.suptitle(
        f"32-Neuron Health Panel — Episode {ep_idx}\n"
        f"Green band = expected range  |  Dot = actual  |  "
        f"🟢 OK  🟡 warning  🔴 anomaly",
        fontsize=10, color="white", y=0.99,
    )

    legend_items = [
        mpatches.Patch(color="#1a3a1a", label="Expected range (mean ± 1σ)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#66BB6A",
               markersize=6, label="Actual (OK)", linewidth=0),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFA726",
               markersize=6, label="Actual (warning)", linewidth=0),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ff4444",
               markersize=6, label="Actual (anomaly)", linewidth=0),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=4,
               fontsize=7, facecolor="#1a1a1a", edgecolor="#444",
               labelcolor="white", framealpha=0.9)

    plt.tight_layout(rect=[0, 0.04, 1, 0.94])
    out_path = out_dir / f"live_ep{ep_idx}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n✅ Live panel saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# MODE 4: VIDEO — play the demo as a video with activations side-by-side
# ═════════════════════════════════════════════════════════════════════════════

def _render_pc_frame(pc_ag, pc_eih):
    """Render agentview + eye-in-hand point clouds as a single image (RGB array).
    Returns (H, W, 3) uint8 numpy array."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3), facecolor="#0d0d0d")

    for ax, pc, title in [(ax1, pc_ag, "AgentView"), (ax2, pc_eih, "Eye-in-Hand")]:
        ax.set_facecolor("#0d0d0d")
        xyz = pc[:, :3]
        rgb = pc[:, 3:6] if pc.shape[1] >= 6 else None

        # Front view: X vs Z
        if rgb is not None:
            colours = np.clip(rgb, 0, 1)
        else:
            colours = "#42A5F5"

        ax.scatter(xyz[:, 0], xyz[:, 2], c=colours, s=0.3, alpha=0.8, rasterized=True)
        ax.set_title(title, fontsize=7, color="#aaa", pad=2)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=4, colors="#555")
        ax.spines[:].set_edgecolor("#333")
        ax.set_xlabel("X", fontsize=5, color="#666")
        ax.set_ylabel("Z", fontsize=5, color="#666")

    plt.tight_layout(pad=0.5)
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return buf


def run_video(policy, zarr_path, device, golden_path, ep_idx,
              out_dir, stride=2, batch_size=32, fps=10):
    """
    Render a video of the demo playing with neuron activations side-by-side.

    Layout per frame:
    ┌──────────────────┬─────────────────────┐
    │  Point Cloud     │  32-Neuron Bars     │
    │  (front view)    │  golden band + dot  │
    ├──────────────────┴─────────────────────┤
    │  Anomaly Timeline (with cursor)        │
    └────────────────────────────────────────┘
    """
    import subprocess
    import tempfile
    import io

    out_dir.mkdir(parents=True, exist_ok=True)
    auto_labels = load_auto_labels()

    # Load golden pattern
    gp = np.load(golden_path)
    mean_pat = gp["mean"]     # (n_bins, d_hidden)
    std_pat  = gp["std"]
    top_nids = gp["top_neuron_ids"]
    n_bins   = int(gp["n_bins"])

    # ── Load phase-aware neuron labels ──────────────────────────────────
    # These are pre-computed by analyze_neuron_phases.py with per-phase
    # correlation analysis (not just global correlation which mislabels
    # late-phase neurons).
    z = zarr.open(zarr_path, mode="r")
    ep_ends   = z["meta"]["episode_ends"][:]

    PHASE_LABEL_PATH = pathlib.Path(__file__).parent / "neuron_phase_labels.json"
    if PHASE_LABEL_PATH.exists():
        import json
        with open(PHASE_LABEL_PATH) as f:
            _phase_labels_data = json.load(f)
        neuron_labels_phys = {}  # nid → (label, category)
        _neuron_full_info  = {}  # nid → full dict with active_phases, explanation
        for nid_str, info in _phase_labels_data.get("neuron_labels", {}).items():
            nid = int(nid_str)
            neuron_labels_phys[nid] = (info["label"], info["category"])
            _neuron_full_info[nid]  = info
        print(f"  Loaded {len(neuron_labels_phys)} phase-aware neuron labels from {PHASE_LABEL_PATH.name}")
    else:
        print(f"  ⚠ {PHASE_LABEL_PATH.name} not found — run analyze_neuron_phases.py first")
        print(f"    Falling back to neuron IDs only")
        neuron_labels_phys = {}
        _neuron_full_info  = {}

    # Expanded category colors for the richer phase-aware taxonomy
    CATEGORY_COLORS = {
        # Phase-specific categories
        "init":         "#42A5F5",  # blue
        "reaching":     "#29B6F6",  # light blue
        "grasping":     "#FFA726",  # orange
        "manipulation": "#AB47BC",  # purple (lift+tilt)
        "pouring":      "#EF5350",  # red
        "returning":    "#66BB6A",  # green
        # Cross-phase categories
        "context":      "#26C6DA",  # cyan (globally active)
        "transition":   "#FFCA28",  # amber (bridges 2 phases)
        "multi_phase":  "#8D6E63",  # brown (active in multiple)
        # Legacy fallbacks
        "position": "#42A5F5", "gripper": "#FFA726", "rotation": "#AB47BC",
        "joint": "#26C6DA", "action": "#66BB6A", "phase": "#EF5350",
    }

    # Phase-specific narration: what does each neuron mean IN the current phase?
    # Maps (phase_name, category) → verb phrase for narration
    PHASE_NARRATION = {
        ("INIT", "init"):           "monitoring start position",
        ("INIT", "context"):        "tracking global reference",
        ("REACHING", "reaching"):   "guiding arm toward cereal",
        ("REACHING", "context"):    "tracking approach trajectory",
        ("DESCEND+GRASP", "grasping"): "controlling grasp sequence",
        ("DESCEND+GRASP", "transition"): "preparing grasp→lift transition",
        ("DESCEND+GRASP", "context"):   "coordinating descent",
        ("LIFT+TILT", "manipulation"):  "controlling lift & tilt angle",
        ("LIFT+TILT", "transition"):    "managing grasp→pour handoff",
        ("LIFT+TILT", "context"):       "tracking arm configuration",
        ("POURING", "pouring"):     "controlling pour angle & position",
        ("POURING", "returning"):   "preparing return trajectory",
        ("POURING", "context"):     "monitoring pour execution",
        ("POURING", "multi_phase"): "tracking orientation for pour",
        ("RETURNING", "returning"): "commanding return motion",
        ("RETURNING", "context"):   "guiding arm back to start",
        ("RETURNING", "multi_phase"): "tracking return orientation",
    }

    def _get_phase_narration(nid, phase_name):
        """Get a phase-appropriate description of what a neuron is doing."""
        info = _neuron_full_info.get(nid, {})
        cat = info.get("category", "phase")
        label = info.get("label", f"#{nid}")
        active_phases = info.get("active_phases", [])

        # Check if this neuron is expected to be active in current phase
        # Map internal phase names to video PHASES names
        phase_map = {
            "INIT": "INIT", "REACHING": "REACHING",
            "DESCEND+GRASP": "DESCEND_GRASP", "LIFT+TILT": "LIFT_TILT",
            "POURING": "POURING", "RETURNING": "RETURNING",
        }
        internal_phase = phase_map.get(phase_name, phase_name)
        is_expected = internal_phase in active_phases

        # Get narration verb
        narr = PHASE_NARRATION.get((phase_name, cat), None)
        if narr is None:
            # Fallback: use the label itself
            narr = label

        return label, cat, narr, is_expected

    # Define task phases from average state trajectory
    PHASES = [
        (0,  8,  "INIT",          "Hand at start position, gripper open"),
        (8,  22, "REACHING",      "Moving toward cereal box"),
        (22, 38, "DESCEND+GRASP", "Lowering hand, closing gripper"),
        (38, 55, "LIFT+TILT",     "Lifting box, tilting toward bowl"),
        (55, 80, "POURING",       "Approaching red plate and tilting"),
        (80, 99, "RETURNING",     "Shaking cereal out, finishing task"),
    ]

    def _get_phase(pct):
        for s, e, name, desc in PHASES:
            if s <= pct < e:
                return name, desc
        return "DONE", "Task complete"
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    ep_s = int(ep_starts[ep_idx])
    ep_e = int(ep_ends[ep_idx])
    To   = 2
    ep_len = ep_e - ep_s

    # ── Pre-scan all activations for the episode ─────────────────────────
    print(f"\n{'='*60}")
    print(f"Rendering video for episode {ep_idx} ({ep_len} frames)")
    print(f"{'='*60}")
    print(f"Step 1/2: Scanning SAE activations …")
    lats = scan_episode(policy, z, device, ep_idx, stride, batch_size)
    T = lats.shape[0]
    ep_resampled = resample_to_percent(lats, n_bins)

    # Pick top 32 neurons
    show_n = min(32, len(top_nids))
    show_nids = top_nids[:show_n]
    peak_times = np.array([np.argmax(mean_pat[:, nid]) for nid in show_nids])
    sort_order = np.argsort(peak_times)
    show_nids  = show_nids[sort_order]
    n = len(show_nids)

    # Build physical labels for the bar chart
    labels = []
    label_colors = []
    for nid in show_nids:
        lbl, cat = neuron_labels_phys.get(int(nid), (f"#{nid}", "phase"))
        labels.append(f"#{nid} {lbl}")
        label_colors.append(CATEGORY_COLORS.get(cat, "#888"))

    # Pre-compute anomaly score at each frame
    gold_at_t = np.zeros((T, n), dtype=np.float32)
    std_at_t  = np.zeros((T, n), dtype=np.float32)
    test_at_t = np.zeros((T, n), dtype=np.float32)
    anomaly_scores = np.zeros(T, dtype=np.float32)

    for t in range(T):
        pct_idx = int(t / max(T - 1, 1) * (n_bins - 1))
        pct_idx = min(pct_idx, n_bins - 1)
        gold_at_t[t] = mean_pat[pct_idx, show_nids]
        std_at_t[t]  = std_pat[pct_idx, show_nids]
        test_at_t[t] = lats[t, show_nids]
        dev = np.abs(test_at_t[t] - gold_at_t[t]) / std_at_t[t].clip(min=1e-6)
        anomaly_scores[t] = dev.clip(0, 5).mean()

    # Pre-compute heatmap data: golden pattern (n_bins × n neurons) for show_nids
    golden_heatmap = mean_pat[:, show_nids].T   # (n_neurons, n_bins)
    # Episode actual heatmap resampled to same n_bins
    ep_heatmap = ep_resampled[:, show_nids].T   # (n_neurons, n_bins)
    # Shared vmax for consistent color scale
    heatmap_vmax = max(golden_heatmap.max(), ep_heatmap.max(), 1e-6)

    # Global scale for bars
    global_max = max(gold_at_t.max(), test_at_t.max(), 1e-6)

    # Steps corresponding to actual zarr frames
    steps = list(range(0, (ep_e - ep_s) - To, stride))

    # ── Render frames ────────────────────────────────────────────────────
    print(f"Step 2/2: Rendering {T} frames …")

    # Set up ffmpeg pipe
    out_path = out_dir / f"video_ep{ep_idx}.mp4"
    # We'll render first frame to determine size
    # Then pipe all frames to ffmpeg

    frame_images = []

    for t in range(T):
        pct = t / max(T - 1, 1) * 100

        # ── Build composite figure ───────────────────────────────────────
        fig = plt.figure(figsize=(20, 9), facecolor="#0d0d0d")
        gs = fig.add_gridspec(3, 3, width_ratios=[1.2, 1, 1.3],
                               height_ratios=[3, 0.8, 1],
                               hspace=0.12, wspace=0.10,
                               top=0.92, bottom=0.04, left=0.04, right=0.97)

        # ── LEFT: Golden Pattern Heatmap with cursor ─────────────────────
        ax_heat = fig.add_subplot(gs[0, 0])
        ax_heat.set_facecolor("#111")
        # Show the episode's actual activations as heatmap
        ax_heat.imshow(ep_heatmap, aspect="auto", interpolation="nearest",
                       cmap="inferno", vmin=0, vmax=heatmap_vmax,
                       extent=[0, 100, n - 0.5, -0.5])
        # Overlay golden pattern contours for reference
        ax_heat.contour(np.linspace(0, 100, n_bins), np.arange(n),
                        golden_heatmap, levels=[heatmap_vmax * 0.3, heatmap_vmax * 0.6],
                        colors=["#66BB6A"], linewidths=0.6, alpha=0.5)
        # Cursor line at current progress
        ax_heat.axvline(pct, color="white", linewidth=1.5, alpha=0.9)
        ax_heat.set_yticks(np.arange(n))
        ax_heat.set_yticklabels(labels, fontsize=4, color="#ccc")
        for tick_label, col in zip(ax_heat.get_yticklabels(), label_colors):
            tick_label.set_color(col)
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.tick_params(axis="x", labelsize=5, colors="#666")
        ax_heat.set_xlabel("Progress (%)", fontsize=5, color="#666")
        ax_heat.set_title("Neuron Activation Heatmap (green contour = golden pattern)",
                          fontsize=7, color="#aaa", pad=3)
        # Phase region shading on heatmap
        phase_colors_heat = ["#1a237e", "#0d47a1", "#01579b", "#006064", "#004d40", "#1b5e20"]
        for pi, (ps, pe, pname, _) in enumerate(PHASES):
            ax_heat.axvspan(ps, pe, alpha=0.06,
                            color=phase_colors_heat[pi % len(phase_colors_heat)])

        # ── MIDDLE: Top-down point cloud ─────────────────────────────────
        frame_idx = ep_s + steps[t] if t < len(steps) else ep_s
        pc_ag = z["data"]["agentview_point_cloud"][frame_idx]

        # Filter out zero-padding points
        valid = np.any(pc_ag[:, :3] != 0, axis=1)
        pts = pc_ag[valid]

        # Downsample for speed but keep enough for clarity
        max_pts = 5000
        if len(pts) > max_pts:
            sel = np.random.RandomState(42).choice(len(pts), max_pts, replace=False)
            pts = pts[sel]

        xyz = pts[:, :3]
        if pts.shape[1] >= 6:
            rgb = pts[:, 3:6].copy()
            if rgb.max() > 1.5:
                rgb = rgb / 255.0
            rgb = np.clip(rgb, 0, 1)
        else:
            z_norm = (xyz[:, 2] - xyz[:, 2].min()) / max(xyz[:, 2].ptp(), 1e-6)
            rgb = plt.cm.viridis(z_norm)[:, :3]

        # Top-down view (X→right, -Y→up so "away" is up)
        ax_top = fig.add_subplot(gs[0, 1])
        ax_top.set_facecolor("#111")
        ax_top.scatter(xyz[:, 0], -xyz[:, 1], c=rgb, s=2.0,
                        linewidths=0, alpha=0.95, rasterized=True)
        ax_top.set_title("AgentView — top-down (X-Y)", fontsize=8, color="#aaa", pad=3)
        ax_top.set_aspect("equal", adjustable="datalim")
        ax_top.tick_params(labelsize=4, colors="#555")
        ax_top.spines[:].set_edgecolor("#333")
        ax_top.set_xlabel("X", fontsize=5, color="#666")
        ax_top.set_ylabel("-Y (depth)", fontsize=5, color="#666")

        # ── RIGHT: 32-Neuron bars ────────────────────────────────────────
        ax_bars = fig.add_subplot(gs[0, 2])
        ax_bars.set_facecolor("#111")

        y_pos = np.arange(n)
        gold_v = gold_at_t[t] / global_max
        gold_s = std_at_t[t] / global_max
        test_v = test_at_t[t] / global_max

        # Golden band: mean ± 1σ
        lo = np.maximum(gold_v - gold_s, 0)
        hi = gold_v + gold_s
        ax_bars.barh(y_pos, hi, height=0.7, color="#1a3a1a", edgecolor="none", zorder=1)
        ax_bars.barh(y_pos, lo, height=0.7, color="#111", edgecolor="none", zorder=2)
        # Golden mean line
        ax_bars.barh(y_pos, gold_v, height=0.15, color="#66BB6A",
                     edgecolor="none", zorder=3, alpha=0.8)

        # Actual dots
        for i in range(n):
            dev = abs(test_at_t[t, i] - gold_at_t[t, i]) / max(std_at_t[t, i], 1e-6)
            if dev < 1.0:
                dot_col = "#66BB6A"
            elif dev < 2.0:
                dot_col = "#FFA726"
            else:
                dot_col = "#ff4444"
            ax_bars.plot(test_v[i], i, "o", color=dot_col, markersize=4,
                         zorder=5, markeredgecolor="white", markeredgewidth=0.3)

        ax_bars.set_yticks(y_pos)
        ax_bars.set_yticklabels(labels, fontsize=4.5, color="#ccc")
        # Color each Y label by category
        for tick_label, col in zip(ax_bars.get_yticklabels(), label_colors):
            tick_label.set_color(col)
        ax_bars.tick_params(axis="y", length=0)
        ax_bars.set_xlim(-0.02, 1.2)
        ax_bars.tick_params(axis="x", labelsize=5, colors="#666")
        ax_bars.spines[:].set_edgecolor("#333")
        ax_bars.set_title("Neuron Activity  (band=expected, dot=actual)",
                           fontsize=7, color="#aaa", pad=3)

        # ── MIDDLE ROW: Narration text panel ─────────────────────────────
        ax_narr = fig.add_subplot(gs[1, :])
        ax_narr.set_facecolor("#111")
        ax_narr.axis("off")

        phase_name, phase_desc = _get_phase(pct)

        # Find top 5 currently active neurons (by actual activation)
        active_idx = np.argsort(test_at_t[t])[::-1][:5]
        active_thoughts = []
        for i in active_idx:
            if test_at_t[t, i] > 0.01:
                nid = int(show_nids[i])
                lbl, cat, narr, is_expected = _get_phase_narration(nid, phase_name)
                dev = abs(test_at_t[t, i] - gold_at_t[t, i]) / max(std_at_t[t, i], 1e-6)
                if dev < 1.0:
                    status_icon = "✓"
                elif dev < 2.0:
                    status_icon = "⚠"
                else:
                    status_icon = "✗"
                # Show phase-aware narration instead of static label
                if is_expected:
                    active_thoughts.append(f"{status_icon} #{nid} {narr} ({test_at_t[t,i]:.2f})")
                else:
                    # Neuron active but not expected in this phase — flag it
                    active_thoughts.append(f"{status_icon} #{nid} {lbl} [unexpected] ({test_at_t[t,i]:.2f})")

        # Find neurons deviating > 1.5σ
        deviating = []
        for i in range(n):
            dev = abs(test_at_t[t, i] - gold_at_t[t, i]) / max(std_at_t[t, i], 1e-6)
            if dev > 1.5:
                nid = int(show_nids[i])
                lbl, cat, narr, is_expected = _get_phase_narration(nid, phase_name)
                expected = "ON" if gold_at_t[t, i] > test_at_t[t, i] else "OFF"
                deviating.append(f"#{nid} {lbl} should be {expected}")

        # Build narration lines with expressive policy-thinking descriptions
        score = anomaly_scores[t]
        narr_phase = f"Phase: {phase_name}  —  {phase_desc}"
        narr_think = "Active: " + "  |  ".join(active_thoughts) if active_thoughts else "Active: (none)"

        # ── Policy mental state based on anomaly severity ────────────
        n_deviating = len(deviating)
        n_unexpected = sum(1 for th in active_thoughts if "[unexpected]" in th)

        if score < 0.5:
            narr_alert = f"🧠 Policy is confident — executing {phase_name.lower()} cleanly"
            alert_col = "#66BB6A"
        elif score < 0.8:
            narr_alert = f"🧠 Policy is focused — minor hesitation but on track"
            alert_col = "#81C784"
        elif score < 1.2:
            if n_unexpected > 0:
                narr_alert = (f"🧠 Policy is uncertain — activating {n_unexpected} unexpected neuron(s), "
                              f"may be improvising")
            else:
                narr_alert = (f"🧠 Policy is unsure — {n_deviating} neuron(s) drifting from learned pattern, "
                              f"still attempting {phase_name.lower()}")
            alert_col = "#FFA726"
        elif score < 2.0:
            if n_deviating > 3:
                narr_alert = (f"🧠 Policy is struggling — {n_deviating} neurons off-pattern, "
                              f"losing grip on {phase_name.lower()} strategy")
            else:
                narr_alert = (f"🧠 Policy is confused — expected {phase_name.lower()} behavior "
                              f"but internal representation is drifting")
            alert_col = "#FF7043"
        elif score < 3.0:
            narr_alert = (f"🧠 Policy is lost — does not recognize this situation, "
                          f"neurons firing erratically ({n_deviating} off-pattern)")
            alert_col = "#ff4444"
        else:
            narr_alert = (f"🧠 Policy has no idea what to do — activation pattern is "
                          f"completely unlike any learned behavior ({score:.1f}σ from expected)")
            alert_col = "#ff1744"

        # Append specific deviation details if any
        if deviating and score >= 0.8:
            detail = "  |  ".join(deviating[:2])
            narr_detail = f"   ↳ {detail}"
        else:
            narr_detail = ""

        ax_narr.text(0.01, 0.85, narr_phase, transform=ax_narr.transAxes,
                      fontsize=10, color="#42A5F5", fontweight="bold", va="top",
                      fontfamily="monospace")
        ax_narr.text(0.01, 0.52, narr_think, transform=ax_narr.transAxes,
                      fontsize=7.5, color="#ccc", va="top", fontfamily="monospace")
        ax_narr.text(0.01, 0.22, narr_alert, transform=ax_narr.transAxes,
                      fontsize=8.5, color=alert_col, va="top", fontfamily="monospace",
                      fontweight="bold")
        if narr_detail:
            ax_narr.text(0.01, 0.02, narr_detail, transform=ax_narr.transAxes,
                          fontsize=6.5, color="#999", va="top", fontfamily="monospace")

        # ── BOTTOM: Anomaly timeline ─────────────────────────────────────
        ax_timeline = fig.add_subplot(gs[2, :])
        ax_timeline.set_facecolor("#111")
        time_pcts = np.linspace(0, 100, T)

        # Fill + line
        ax_timeline.fill_between(time_pcts[:t+1], anomaly_scores[:t+1],
                                  alpha=0.25, color="#ff5252")
        ax_timeline.plot(time_pcts[:t+1], anomaly_scores[:t+1],
                          color="#ff8a80", linewidth=1.2)
        # Threshold lines
        ax_timeline.axhline(0.8, color="#FFA726", linestyle="--", linewidth=0.7, alpha=0.7)
        ax_timeline.axhline(1.5, color="#ff4444", linestyle="--", linewidth=0.7, alpha=0.7)
        # Moving cursor
        ax_timeline.axvline(pct, color="white", linewidth=1.5, alpha=0.9)
        ax_timeline.plot(pct, anomaly_scores[t], "o", color="white",
                          markersize=6, zorder=10)

        ax_timeline.set_xlim(0, 100)
        ax_timeline.set_ylim(0, max(anomaly_scores.max() * 1.2, 2.0))
        ax_timeline.set_xlabel("Episode progress (%)", fontsize=7, color="#888")
        ax_timeline.set_ylabel("Anomaly (σ)", fontsize=7, color="#888")
        ax_timeline.tick_params(labelsize=5, colors="#666")
        ax_timeline.spines[:].set_edgecolor("#333")

        # Score label at cursor — expressive policy state
        if score < 0.5:
            status = "✅ CONFIDENT"
            s_col  = "#66BB6A"
        elif score < 0.8:
            status = "✅ FOCUSED"
            s_col  = "#81C784"
        elif score < 1.2:
            status = "⚠️ UNCERTAIN"
            s_col  = "#FFA726"
        elif score < 2.0:
            status = "⚠️ CONFUSED"
            s_col  = "#FF7043"
        elif score < 3.0:
            status = "❌ LOST"
            s_col  = "#ff4444"
        else:
            status = "❌ NO IDEA"
            s_col  = "#ff1744"

        ax_timeline.text(pct + 1.5, score + 0.05, f"{score:.2f}σ",
                          fontsize=7, color=s_col, va="bottom",
                          fontweight="bold", clip_on=True)

        # Phase region shading on timeline
        phase_colors = ["#1a237e", "#0d47a1", "#01579b", "#006064", "#004d40", "#1b5e20"]
        for pi, (ps, pe, pname, _) in enumerate(PHASES):
            ax_timeline.axvspan(ps, pe, alpha=0.08,
                                 color=phase_colors[pi % len(phase_colors)])
            ax_timeline.text((ps + pe) / 2, max(anomaly_scores.max() * 1.15, 1.8),
                              pname, ha="center", fontsize=5, color="#666",
                              clip_on=True)

        # ── Title ────────────────────────────────────────────────────────
        fig.suptitle(
            f"Episode {ep_idx}  —  Frame {t+1}/{T}  —  "
            f"Progress {pct:.0f}%  —  {status}",
            fontsize=11, color="white", y=0.97,
        )

        # ── Rasterize to array ───────────────────────────────────────────
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        buf = buf[:, :, :3].copy()  # RGBA → RGB
        frame_images.append(buf)
        plt.close(fig)

        if (t + 1) % 20 == 0 or t == T - 1:
            print(f"  Rendered {t+1}/{T} frames", flush=True)

    # ── Encode video with ffmpeg ─────────────────────────────────────────
    H, W, _ = frame_images[0].shape
    print(f"\nEncoding video: {W}x{H} @ {fps}fps …")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frame_images:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()

    if proc.returncode != 0:
        err = proc.stderr.read().decode()
        print(f"⚠️  ffmpeg error:\n{err}")
    else:
        dur = T / fps
        print(f"\n✅ Video saved: {out_path}")
        print(f"   {T} frames, {dur:.1f}s @ {fps}fps")
        print(f"   Play with: xdg-open {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Policy Health Monitor")
    ap.add_argument("--mode", choices=["build", "compare", "live", "video"], required=True)
    ap.add_argument("--checkpoint", default="pouring_cereal_sae_finetuned/policy_sae_best.ckpt")
    ap.add_argument("--zarr", default="/media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr")
    ap.add_argument("--output", default="./golden_pattern/")
    ap.add_argument("--golden", default=None, help="Path to golden_pattern.npz (for compare/live)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--sae-d-hidden", type=int, default=8192)
    ap.add_argument("--sae-k", type=int, default=32)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-snapshots", type=int, default=8,
                    help="Number of time-snapshots for live mode")
    ap.add_argument("--fps", type=int, default=10, help="Video framerate")
    args = ap.parse_args()

    matplotlib.use("Agg")
    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = pathlib.Path(args.output)

    policy, _, device = load_policy(
        args.checkpoint, args.zarr, device,
        args.sae_d_hidden, args.sae_k,
    )

    if args.mode == "build":
        run_build(policy, args.zarr, device, out_dir,
                  args.stride, args.batch_size)

    elif args.mode == "compare":
        golden = args.golden or str(out_dir / "golden_pattern.npz")
        run_compare(policy, args.zarr, device, golden, args.episode,
                    out_dir, args.stride, args.batch_size)

    elif args.mode == "live":
        golden = args.golden or str(out_dir / "golden_pattern.npz")
        run_live(policy, args.zarr, device, golden, args.episode,
                 out_dir, args.stride, args.batch_size, args.n_snapshots)

    elif args.mode == "video":
        golden = args.golden or str(out_dir / "golden_pattern.npz")
        run_video(policy, args.zarr, device, golden, args.episode,
                  out_dir, args.stride, args.batch_size, args.fps)


if __name__ == "__main__":
    main()
