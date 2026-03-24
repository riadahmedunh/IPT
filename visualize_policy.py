#!/usr/bin/env python3
"""
SAE Policy Evaluation & Visualization
======================================

Offline evaluation + visualization suite for the Stage-2 fine-tuned
SAE-augmented FlowPolicy on the pouring cereal task.

Ten figure panels:
  Fig 1  — Training curves (val loss + SAE dead% over epochs)
  Fig 2  — Action prediction quality (L2 error per DOF, CDF)
  Fig 3  — Action prediction scatter (pred vs GT for each DOF)
  Fig 4  — SAE neuron health  (firing-freq histogram + dead-neuron map)
  Fig 5  — Demo rollout trajectories (GT vs predicted, 4 demos)
  Fig 6  — SAE concept geometry (PCA of decoder columns)

  SAE Interpretability panels:
  Fig 7  — Episode activation raster  ("What is the robot thinking?")
  Fig 8  — Concept → action correlation heatmap  ("Which neuron drives which DOF?")
  Fig 9  — Steering experiment  (ablate / amplify named neurons → action delta)
  Fig 10 — 3D point cloud + active concept labels  (4 key frames of a demo)

Usage
-----
python visualize_policy.py \\
    --checkpoint  pouring_cereal_sae_finetuned/policy_sae_best.ckpt \\
    --zarr        /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \\
    [--output     ./vis_output/] \\
    [--n-eval     300]   # val samples for action quality metrics \\
    [--n-demos    4]     # demos to show in trajectory plot \\
    [--device     cuda]

All figures are saved as high-resolution PNGs in --output.
A single-page PDF summary is also produced.
"""

from __future__ import annotations

import sys
import os
import argparse
import pathlib
import json
import glob
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))

from train_real_robot_flowpolicy_dual_view import (
    RealRobotFlowPolicy, RealRobotDataset, create_config, dict_apply,
)
from finetune_with_sae import load_policy_with_sae, setup_normalizer

# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────
BLUE   = "#2196F3"
ORANGE = "#FF9800"
GREEN  = "#4CAF50"
RED    = "#F44336"
PURPLE = "#9C27B0"
GREY   = "#9E9E9E"

DOF_LABELS = ["Pos-X", "Pos-Y", "Pos-Z", "Rot-X", "Rot-Y", "Rot-Z", "Gripper"]


# ═════════════════════════════════════════════════════════════════════════════
# Policy loading
# ═════════════════════════════════════════════════════════════════════════════

def load_finetuned_policy(
    checkpoint:   str,
    zarr:         str,
    device:       torch.device,
    sae_d_hidden: int = 8192,
    sae_k:        int = 32,
) -> RealRobotFlowPolicy:
    """
    Load the Stage-2 fine-tuned SAE policy from a checkpoint.

    Unlike Stage-0/1 loading, the finetuned checkpoint was saved from a model
    that already has the SAEWrappedEncoder in place, so keys look like:
      obs_encoder.encoder.*   (the inner PointNet encoder)
      obs_encoder.sae.*       (the SAE inside SAEWrappedEncoder)
    No key-remapping is needed — we build the skeleton and load directly.
    """
    cfg = create_config()
    cfg.task.dataset.zarr_path = zarr

    # ── Build dataset (needed for normaliser) ────────────────────────────
    ds = RealRobotDataset(
        zarr_path      = zarr,
        horizon        = cfg.horizon,
        n_obs_steps    = cfg.n_obs_steps,
        n_action_steps = cfg.policy.n_action_steps,
        train          = True,
    )

    # ── Build policy skeleton directly (no weight loading here) ──────────
    # We use setup_normalizer's twin approach: replicate what load_policy_with_sae
    # does to build the model, but skip weight loading so we can load the
    # finetuned checkpoint cleanly (no Stage-0 key remapping needed).
    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=False)
    policy_cfg.pop("_target_", None)
    if "shape_meta" in policy_cfg:
        policy_cfg["shape_meta"] = OmegaConf.create(policy_cfg["shape_meta"])
    if "pointcloud_encoder_cfg" in policy_cfg:
        policy_cfg["pointcloud_encoder_cfg"] = OmegaConf.create(policy_cfg["pointcloud_encoder_cfg"])
    policy_cfg.pop("crop_shape", None)
    policy_cfg["use_sae"]                   = True
    policy_cfg["sae_d_hidden"]              = sae_d_hidden
    policy_cfg["sae_k"]                     = sae_k
    policy_cfg["sae_rec_loss_weight"]       = 0.1
    policy_cfg["sae_aux_loss_weight"]       = 0.3
    policy_cfg["sae_checkpoint"]            = None   # don't load from file; we load below
    policy_cfg["sae_dead_neuron_threshold"] = 500
    policy_cfg["log_dir"]                   = None
    policy = RealRobotFlowPolicy(**policy_cfg)

    # ── Load finetuned checkpoint directly — no remapping ────────────────
    print(f"\n📦 Loading finetuned checkpoint: {checkpoint}")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    missing, unexpected = policy.load_state_dict(state, strict=False)
    non_sae_missing = [k for k in missing if "sae" not in k]
    if non_sae_missing:
        print(f"   ⚠️  Missing non-SAE keys: {non_sae_missing[:5]}")
    if unexpected:
        print(f"   ⚠️  Unexpected keys: {unexpected[:5]}")
    if not non_sae_missing:
        print(f"   ✅ All weights loaded cleanly.")

    setup_normalizer(policy, ds)

    # ── Move to device with CUDA OOM fallback ────────────────────────────
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        policy = policy.to(device)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or "AcceleratorError" in type(e).__name__:
            print(f"   ⚠️  CUDA OOM — falling back to CPU for inference.")
            device = torch.device("cpu")
            policy = policy.to(device)
        else:
            raise

    policy.eval()
    print(f"✅ Fine-tuned policy on {device} — SAE={policy.use_sae}")
    return policy, ds, device


# ═════════════════════════════════════════════════════════════════════════════
# Offline evaluation
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_offline(
    policy:    RealRobotFlowPolicy,
    val_ds:    RealRobotDataset,
    device:    torch.device,
    n_samples: int = 300,
) -> dict:
    """
    Run predict_action on a subset of the val set.

    Returns dict with:
      gt_actions  : (N, n_action_steps, 7) ground-truth
      pred_actions: (N, n_action_steps, 7) predicted
      sae_latents : (N*n_obs_steps, d_hidden) sparse activations (if SAE active)
      l2_per_dof  : (N, 7) mean L2 error per sample per DOF
    """
    policy.eval()
    n_samples = min(n_samples, len(val_ds))
    indices   = np.random.choice(len(val_ds), n_samples, replace=False)

    gt_actions_list   = []
    pred_actions_list = []
    sae_latents_list  = []

    print(f"🔍 Running offline evaluation on {n_samples} val samples …")
    for i, idx in enumerate(indices):
        if i % 50 == 0:
            print(f"   [{i}/{n_samples}]")
        sample = val_ds[idx]
        obs    = {k: v.unsqueeze(0).to(device)
                  for k, v in sample["obs"].items()}          # add batch dim
        gt     = sample["action"].numpy()                     # (horizon, 7)

        result = policy.predict_action(obs)
        pred   = result["action"].squeeze(0).cpu().numpy()    # (n_action_steps, 7)

        T = min(pred.shape[0], gt.shape[0])
        gt_actions_list.append(gt[:T])
        pred_actions_list.append(pred[:T])

        if "sae_latents" in result:
            sae_latents_list.append(result["sae_latents"].cpu().numpy())

    gt_actions   = np.stack(gt_actions_list,   axis=0)   # (N, T, 7)
    pred_actions = np.stack(pred_actions_list, axis=0)   # (N, T, 7)
    sae_latents  = (np.concatenate(sae_latents_list, axis=0)
                    if sae_latents_list else None)        # (N*To, d_hidden)

    l2_per_sample = np.sqrt(((pred_actions - gt_actions) ** 2).mean(axis=1))  # (N,7)

    print(f"   ✅ Evaluation done  |  mean L2 = {l2_per_sample.mean():.4f}")
    return {
        "gt_actions":   gt_actions,
        "pred_actions": pred_actions,
        "sae_latents":  sae_latents,
        "l2_per_dof":   l2_per_sample,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Figure 1 — Training curves
# ═════════════════════════════════════════════════════════════════════════════

def fig_training_curves(checkpoint_dir: str, out_dir: pathlib.Path) -> None:
    """Parse the finetune_with_sae epoch summary table from stdout-captured log."""
    ckpt_dir = pathlib.Path(checkpoint_dir)

    # Try to find a train_log.txt written by the training run
    log_candidates = list(ckpt_dir.glob("train_log.txt")) + \
                     list(ckpt_dir.glob("*.txt")) + \
                     list(ckpt_dir.glob("*.log"))

    epochs, train_losses, val_losses, dead_pcts, sae_recs = [], [], [], [], []

    for log_path in log_candidates:
        try:
            with open(log_path) as f:
                for line in f:
                    line = line.strip()
                    # The epoch table line looks like:
                    #   "     5  0.112345  0.098765  0.023456   47.3%  9.54e-05  215.2s"
                    parts = line.split()
                    if (len(parts) >= 6
                            and parts[0].isdigit()
                            and "%" in parts[4]):
                        try:
                            epoch    = int(parts[0])
                            train_l  = float(parts[1])
                            val_l    = float(parts[2])
                            sae_rec  = float(parts[3])
                            dead_pct = float(parts[4].replace("%", ""))
                            epochs.append(epoch)
                            train_losses.append(train_l)
                            val_losses.append(val_l)
                            sae_recs.append(sae_rec)
                            dead_pcts.append(dead_pct)
                        except ValueError:
                            continue
            if epochs:
                break
        except Exception:
            continue

    if not epochs:
        print("   ⚠️  No training log found — skipping Fig 1")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Stage-2 Fine-Tuning Curves", fontsize=14, fontweight="bold")

    # Loss curves
    ax = axes[0]
    ax.plot(epochs, train_losses, color=BLUE,   label="Train loss")
    ax.plot(epochs, val_losses,   color=ORANGE, label="Val loss")
    ax.axhline(0.090, color=RED, linestyle="--", alpha=0.7, label="Stage-0 baseline (0.090)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Total loss")
    ax.set_title("Train / Val Loss"); ax.legend(); ax.grid(alpha=0.3)

    # SAE rec loss
    ax = axes[1]
    ax.plot(epochs, sae_recs, color=GREEN)
    ax.set_xlabel("Epoch"); ax.set_ylabel("SAE rec loss (MSE)")
    ax.set_title("SAE Reconstruction Loss"); ax.grid(alpha=0.3)

    # Dead neuron %
    ax = axes[2]
    ax.plot(epochs, dead_pcts, color=PURPLE)
    ax.axhline(50, color=GREY, linestyle="--", alpha=0.5, label="50% reference")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Dead neurons (%)")
    ax.set_ylim(0, 100); ax.set_title("Dead Neuron %"); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "fig1_training_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 2 — Action prediction quality
# ═════════════════════════════════════════════════════════════════════════════

def fig_action_quality(eval_result: dict, out_dir: pathlib.Path) -> None:
    l2 = eval_result["l2_per_dof"]   # (N, 7)
    n  = l2.shape[0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Action Prediction Quality  (N={n} val samples)",
                 fontsize=14, fontweight="bold")

    # ── Box plot per DOF ──────────────────────────────────────────────────
    ax = axes[0]
    bp = ax.boxplot(l2, labels=DOF_LABELS, patch_artist=True,
                    medianprops=dict(color="white", linewidth=2))
    colors = plt.cm.tab10(np.linspace(0, 1, 7))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_ylabel("L2 Error (action units)")
    ax.set_title("Per-DOF L2 Error Distribution")
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=30)

    mean_l2 = l2.mean(axis=0)
    for i, m in enumerate(mean_l2):
        ax.text(i + 1, ax.get_ylim()[1] * 0.95, f"μ={m:.3f}",
                ha="center", va="top", fontsize=8, color="black")

    # ── CDF of overall L2 ────────────────────────────────────────────────
    ax = axes[1]
    overall_l2 = l2.mean(axis=-1)          # mean over DOFs per sample
    sorted_l2  = np.sort(overall_l2)
    cdf        = np.arange(1, n + 1) / n

    ax.plot(sorted_l2, cdf, color=BLUE, linewidth=2)
    # Mark 50th and 90th percentile
    p50 = np.percentile(sorted_l2, 50)
    p90 = np.percentile(sorted_l2, 90)
    ax.axvline(p50, color=GREEN,  linestyle="--", alpha=0.8, label=f"P50 = {p50:.3f}")
    ax.axvline(p90, color=ORANGE, linestyle="--", alpha=0.8, label=f"P90 = {p90:.3f}")
    ax.set_xlabel("Mean L2 Error (all DOFs)"); ax.set_ylabel("CDF")
    ax.set_title("Overall L2 Error CDF"); ax.legend(); ax.grid(alpha=0.3)

    # Annotation box
    ax.text(0.97, 0.05,
            f"Mean:   {overall_l2.mean():.4f}\n"
            f"Median: {np.median(overall_l2):.4f}\n"
            f"Std:    {overall_l2.std():.4f}",
            transform=ax.transAxes, ha="right", va="bottom",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6),
            fontsize=9)

    plt.tight_layout()
    out_path = out_dir / "fig2_action_quality.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 3 — Pred vs GT scatter per DOF
# ═════════════════════════════════════════════════════════════════════════════

def fig_action_scatter(eval_result: dict, out_dir: pathlib.Path) -> None:
    gt   = eval_result["gt_actions"]    # (N, T, 7)
    pred = eval_result["pred_actions"]  # (N, T, 7)

    # Flatten timestep dim
    gt_flat   = gt.reshape(-1, 7)    # (N*T, 7)
    pred_flat = pred.reshape(-1, 7)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Predicted vs Ground-Truth Actions (Per DOF)", fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for d in range(7):
        ax = axes[d]
        x, y = gt_flat[:, d], pred_flat[:, d]
        ax.scatter(x, y, s=2, alpha=0.3, color=BLUE, rasterized=True)

        # Perfect prediction line
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color=RED, linewidth=1.5, label="y=x")

        # R²
        corr = np.corrcoef(x, y)[0, 1]
        r2   = corr ** 2
        rmse = np.sqrt(np.mean((x - y) ** 2))
        ax.set_title(f"{DOF_LABELS[d]}  (R²={r2:.3f}, RMSE={rmse:.3f})")
        ax.set_xlabel("GT"); ax.set_ylabel("Pred")
        ax.grid(alpha=0.2)

    axes[-1].axis("off")  # 8th panel unused

    plt.tight_layout()
    out_path = out_dir / "fig3_action_scatter.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 4 — SAE neuron health
# ═════════════════════════════════════════════════════════════════════════════

def fig_sae_health(
    policy:      RealRobotFlowPolicy,
    eval_result: dict,
    out_dir:     pathlib.Path,
) -> None:
    if not policy.use_sae:
        print("   ⚠️  SAE not active — skipping Fig 4")
        return

    sae        = policy.sae
    d_hidden   = sae.d_hidden
    latents    = eval_result["sae_latents"]   # (M, d_hidden) or None

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"SAE Neuron Health  (d_hidden={d_hidden}, k={sae.k})",
                 fontsize=14, fontweight="bold")

    # ── Panel A: firing frequency histogram ──────────────────────────────
    ax = axes[0]
    steps_since = sae.steps_since_fired.cpu().numpy()   # (d_hidden,)
    threshold   = sae.dead_neuron_threshold
    dead_mask   = steps_since > threshold
    dead_pct    = dead_mask.mean() * 100

    ax.hist(steps_since[~dead_mask], bins=50, color=GREEN, alpha=0.7,
            label=f"Live ({(~dead_mask).sum()})")
    ax.hist(steps_since[dead_mask],  bins=50, color=RED,   alpha=0.7,
            label=f"Dead ({dead_mask.sum()},  {dead_pct:.1f}%)")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold={threshold}")
    ax.set_xlabel("Steps since last fired"); ax.set_ylabel("Neuron count")
    ax.set_title("Neuron Firing Recency"); ax.legend(); ax.grid(alpha=0.3)

    # ── Panel B: neuron dead map (grid) ──────────────────────────────────
    ax = axes[1]
    side   = int(np.ceil(np.sqrt(d_hidden)))
    padded = np.zeros(side * side)
    padded[:d_hidden] = dead_mask.astype(float)
    grid   = padded.reshape(side, side)
    im = ax.imshow(grid, cmap="RdYlGn_r", vmin=0, vmax=1,
                   interpolation="nearest", aspect="equal")
    ax.set_title(f"Dead-Neuron Map  ({dead_pct:.1f}% dead)")
    ax.set_xlabel("Neuron index (col)"); ax.set_ylabel("Neuron index (row)")
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.03, label="Dead=1 / Live=0")

    # ── Panel C: activation magnitude of live neurons ─────────────────────
    ax = axes[2]
    if latents is not None:
        # Mean activation when fired (non-zero only)
        mean_act = np.zeros(d_hidden)
        fire_cnt = np.zeros(d_hidden)
        for row in latents:
            nonzero = row != 0
            mean_act[nonzero] += row[nonzero]
            fire_cnt[nonzero] += 1
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_act = np.where(fire_cnt > 0, mean_act / fire_cnt, 0)

        live_acts = mean_act[~dead_mask]
        fire_rate = fire_cnt[~dead_mask] / max(len(latents), 1)

        sc = ax.scatter(fire_rate, live_acts,
                        s=4, alpha=0.4, c=live_acts,
                        cmap="plasma", rasterized=True)
        fig.colorbar(sc, ax=ax, label="Mean activation (when fired)")
        ax.set_xlabel("Firing rate (fraction of samples)")
        ax.set_ylabel("Mean activation magnitude")
        ax.set_title("Live Neuron: Activity vs Magnitude")
        ax.grid(alpha=0.2)

        # Annotate top-5 neurons
        top5 = np.argsort(fire_rate)[-5:]
        for idx in top5:
            ax.annotate(f"N{np.where(~dead_mask)[0][idx]}",
                        xy=(fire_rate[idx], live_acts[idx]),
                        fontsize=7, color="black",
                        xytext=(3, 3), textcoords="offset points")
    else:
        ax.text(0.5, 0.5, "No latent data\n(run with SAE enabled)",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Live Neuron Activity")

    plt.tight_layout()
    out_path = out_dir / "fig4_sae_health.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 5 — Demo rollout trajectories
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def fig_demo_trajectories(
    policy:  RealRobotFlowPolicy,
    val_ds:  RealRobotDataset,
    device:  torch.device,
    n_demos: int,
    out_dir: pathlib.Path,
) -> None:
    """
    For each of n_demos consecutive-window sequences from the val set, collect
    multi-step predictions and overlay them on the GT action trajectory.
    """
    policy.eval()
    n_demos  = min(n_demos, 4)
    n_action = policy.n_action_steps    # steps predicted per call

    # Grab evenly-spaced starting points covering the val set
    step = max(1, len(val_ds) // n_demos)
    starts = [i * step for i in range(n_demos)]

    fig, axes = plt.subplots(n_demos, 7, figsize=(22, 3.5 * n_demos))
    fig.suptitle("Rollout Trajectories: GT (blue) vs Predicted (orange)",
                 fontsize=14, fontweight="bold")
    if n_demos == 1:
        axes = axes[np.newaxis, :]

    print(f"🎬 Rendering {n_demos} demo trajectory plots …")

    for di, start_idx in enumerate(starts):
        # Collect a sequence of ~40 windows for a readable trajectory
        window_len = min(40, len(val_ds) - start_idx)
        gt_traj   = []
        pred_traj = []

        for w in range(window_len):
            sample = val_ds[start_idx + w]
            obs    = {k: v.unsqueeze(0).to(device)
                      for k, v in sample["obs"].items()}
            gt_act = sample["action"].numpy()           # (horizon, 7)
            result = policy.predict_action(obs)
            pred   = result["action"].squeeze(0).cpu().numpy()  # (n_action, 7)

            T = min(pred.shape[0], gt_act.shape[0])
            # Only take the first action from each window (non-overlapping)
            gt_traj.append(gt_act[0])
            pred_traj.append(pred[0])

        gt_traj   = np.array(gt_traj)    # (window_len, 7)
        pred_traj = np.array(pred_traj)  # (window_len, 7)
        steps     = np.arange(len(gt_traj))

        for d in range(7):
            ax = axes[di, d]
            ax.plot(steps, gt_traj[:, d],   color=BLUE,   linewidth=1.5,
                    label="GT" if (di == 0 and d == 0) else "")
            ax.plot(steps, pred_traj[:, d], color=ORANGE, linewidth=1.5,
                    linestyle="--",
                    label="Pred" if (di == 0 and d == 0) else "")
            ax.set_title(DOF_LABELS[d] if di == 0 else "")
            ax.set_xlabel("Step" if di == n_demos - 1 else "")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.2)

            # RMSE annotation
            rmse = np.sqrt(np.mean((gt_traj[:, d] - pred_traj[:, d]) ** 2))
            ax.text(0.98, 0.95, f"RMSE={rmse:.3f}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=7, color=RED)

        axes[di, 0].set_ylabel(f"Demo {di+1}", fontsize=9)

    # Global legend
    legend_elements = [
        Line2D([0], [0], color=BLUE,   lw=2, label="Ground Truth"),
        Line2D([0], [0], color=ORANGE, lw=2, linestyle="--", label="Predicted"),
    ]
    fig.legend(handles=legend_elements, loc="upper right",
               bbox_to_anchor=(1.0, 1.0), fontsize=10)

    plt.tight_layout()
    out_path = out_dir / "fig5_demo_trajectories.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 6 — SAE concept geometry (PCA of decoder columns)
# ═════════════════════════════════════════════════════════════════════════════

def fig_concept_geometry(
    policy:      RealRobotFlowPolicy,
    eval_result: dict,
    out_dir:     pathlib.Path,
) -> None:
    if not policy.use_sae:
        print("   ⚠️  SAE not active — skipping Fig 6")
        return

    try:
        from sklearn.decomposition import PCA
    except ImportError:
        print("   ⚠️  scikit-learn not found — skipping Fig 6 (pip install scikit-learn)")
        return

    sae      = policy.sae
    d_hidden = sae.d_hidden
    W_dec    = sae.decoder.weight.detach().cpu().numpy().T  # (d_hidden, d_in)

    # Dead mask
    dead_mask = sae.steps_since_fired.cpu().numpy() > sae.dead_neuron_threshold

    # Firing frequency from eval latents
    latents  = eval_result["sae_latents"]
    if latents is not None:
        fire_cnt = (latents != 0).sum(axis=0).astype(float)  # (d_hidden,)
        fire_cnt /= max(latents.shape[0], 1)
    else:
        fire_cnt = np.zeros(d_hidden)

    # PCA → 2D
    pca  = PCA(n_components=2)
    emb  = pca.fit_transform(W_dec)   # (d_hidden, 2)
    var  = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("SAE Decoder Column Geometry  (PCA of concept directions)",
                 fontsize=14, fontweight="bold")

    # ── Panel A: coloured by dead/live ───────────────────────────────────
    ax = axes[0]
    ax.scatter(emb[dead_mask, 0],  emb[dead_mask, 1],
               s=2, alpha=0.3, color=RED,   label=f"Dead ({dead_mask.sum()})",
               rasterized=True)
    ax.scatter(emb[~dead_mask, 0], emb[~dead_mask, 1],
               s=3, alpha=0.5, color=GREEN, label=f"Live ({(~dead_mask).sum()})",
               rasterized=True)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)"); ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
    ax.set_title("Concept Directions — Dead vs Live")
    ax.legend(markerscale=4); ax.grid(alpha=0.2)

    # ── Panel B: coloured by firing rate ─────────────────────────────────
    ax = axes[1]
    sc = ax.scatter(emb[:, 0], emb[:, 1],
                    s=3, alpha=0.5, c=fire_cnt,
                    cmap="plasma", norm=matplotlib.colors.LogNorm(
                        vmin=max(fire_cnt.min(), 1e-6), vmax=fire_cnt.max()
                    ) if fire_cnt.max() > 0 else None,
                    rasterized=True)
    if fire_cnt.max() > 0:
        fig.colorbar(sc, ax=ax, label="Firing rate (log scale)")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)"); ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
    ax.set_title("Concept Directions — Firing Rate")
    ax.grid(alpha=0.2)

    # Annotate top-5 most-fired neurons
    if fire_cnt.max() > 0:
        top5 = np.argsort(fire_cnt)[-5:]
        for idx in top5:
            ax.annotate(f"N{idx}",
                        xy=(emb[idx, 0], emb[idx, 1]),
                        fontsize=8, color="white", fontweight="bold",
                        xytext=(4, 4), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.5))

    plt.tight_layout()
    out_path = out_dir / "fig6_concept_geometry.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Helpers for interpretability figures
# ═════════════════════════════════════════════════════════════════════════════

def _load_auto_labels(root: pathlib.Path) -> dict[int, str]:
    """Load neuron labels from analysis/auto_labels.json → {neuron_id: label}."""
    label_path = root / "analysis" / "auto_labels.json"
    if not label_path.exists():
        return {}
    with open(label_path) as f:
        data = json.load(f)
    raw = data.get("label_dict", data)
    return {int(k): v for k, v in raw.items() if not isinstance(v, dict)}


def _neuron_label(nid: int, labels: dict[int, str], max_len: int = 34) -> str:
    lbl = labels.get(nid, "unlabelled")
    text = f"N{nid}: {lbl}"
    return text if len(text) <= max_len else text[:max_len - 1] + "…"


@torch.no_grad()
def _run_episode_latents(
    policy:   RealRobotFlowPolicy,
    raw_ds:   RealRobotDataset,
    device:   torch.device,
    ep_idx:   int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Slide a window over a full raw episode and collect SAE latents, predicted
    actions, and EEF positions at each step.

    Returns
    -------
    latents   : (T_ep, d_hidden) — mean over obs steps
    pred_acts : (T_ep, 7)        — first predicted action at each step
    eef_xyz   : (T_ep, 3)        — EEF XYZ from state (first obs step)
    """
    policy.eval()
    ep_start = int(raw_ds.episode_starts[ep_idx])
    ep_end   = int(raw_ds.episode_ends[ep_idx])
    To       = raw_ds.n_obs_steps

    latents_list, preds_list, eef_list = [], [], []

    for t in range(ep_start, ep_end - To + 1):
        pc_ag  = raw_ds.agentview_pc_data[t: t + To]      # (To, N, 6)
        pc_eih = raw_ds.eye_in_hand_pc_data[t: t + To]
        state  = raw_ds.state_data[t: t + To]              # (To, 21)

        obs = {
            "point_cloud":             torch.from_numpy(pc_ag ).float().unsqueeze(0).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih).float().unsqueeze(0).to(device),
            "agent_pos":               torch.from_numpy(state ).float().unsqueeze(0).to(device),
        }

        result = policy.predict_action(obs)

        lats = result.get("sae_latents")
        if lats is not None:
            latents_list.append(lats.cpu().numpy().mean(axis=0))          # (d_hidden,)
        pred = result["action"].squeeze(0).cpu().numpy()                  # (n_act, 7)
        preds_list.append(pred[0])                                        # first action step
        eef_list.append(state[0, :3])                                     # EEF XYZ

    if not latents_list:
        d = policy.sae.d_hidden if policy.use_sae else 1
        latents_list = [np.zeros(d)] * len(preds_list)

    return (np.stack(latents_list),
            np.stack(preds_list),
            np.stack(eef_list))


# ═════════════════════════════════════════════════════════════════════════════
# Figure 7 — Episode Activation Raster  ("What is the robot thinking?")
# ═════════════════════════════════════════════════════════════════════════════

def fig_episode_raster(
    policy:  RealRobotFlowPolicy,
    raw_ds:  RealRobotDataset,
    device:  torch.device,
    out_dir: pathlib.Path,
    ep_idx:  int = 0,
    top_n:   int = 50,
) -> None:
    """
    Raster heatmap of SAE neuron activations over a full demo episode.
    Rows = top-N most active neurons (labeled with auto_label),
    Columns = timestep. Color = activation magnitude.

    This answers: "What concepts is the robot firing at each moment?"
    """
    if not policy.use_sae:
        print("   ⚠️  SAE not active — skipping Fig 7")
        return

    print(f"🧠 Computing episode activation raster (ep {ep_idx}) …")
    latents, pred_acts, eef_xyz = _run_episode_latents(policy, raw_ds, device, ep_idx)
    # latents: (T, d_hidden)

    labels   = _load_auto_labels(ROOT)
    T        = latents.shape[0]

    # Select top_n neurons by peak activation over the episode
    peak     = latents.max(axis=0)               # (d_hidden,)
    top_ids  = np.argsort(peak)[::-1][:top_n]    # descending

    raster   = latents[:, top_ids].T             # (top_n, T)
    row_lbls = [_neuron_label(nid, labels) for nid in top_ids]

    fig, axes = plt.subplots(
        2, 1, figsize=(min(T * 0.22, 28), 14),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    fig.suptitle(
        f"SAE Episode Activation Raster  —  Demo {ep_idx}  ({T} steps, top {top_n} concepts)",
        fontsize=13, fontweight="bold",
    )

    # ── Panel A: raster ──
    ax = axes[0]
    im = ax.imshow(raster, aspect="auto", cmap="hot", interpolation="nearest",
                   vmin=0, vmax=np.percentile(raster[raster > 0], 95) if raster.max() > 0 else 1)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(row_lbls, fontsize=6.5)
    ax.set_xlabel("Timestep"); ax.set_ylabel("SAE Neuron (concept)")
    ax.set_title("Concept Activation  (brighter = stronger fire)")
    fig.colorbar(im, ax=ax, fraction=0.015, label="Activation")

    # Vertical phase markers from episode action (gripper open→close transitions)
    gripper = raw_ds.action_data[
        int(raw_ds.episode_starts[ep_idx]) :
        int(raw_ds.episode_starts[ep_idx]) + T, 6
    ]
    transitions = np.where(np.abs(np.diff(gripper)) > 0.05)[0]
    for tx in transitions:
        ax.axvline(tx, color="cyan", linewidth=1.0, alpha=0.6)

    # ── Panel B: EEF Z height over time (context) ──
    ax2 = axes[1]
    ax2.plot(eef_xyz[:, 2], color=BLUE,   linewidth=1.5, label="EEF Z")
    ax2.plot(gripper[:T],   color=ORANGE, linewidth=1.5, linestyle="--", label="Gripper cmd")
    for tx in transitions:
        ax2.axvline(tx, color="cyan", linewidth=1.0, alpha=0.5)
    ax2.set_xlabel("Timestep"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    ax2.set_title("EEF Height & Gripper Command (context)")

    plt.tight_layout()
    out_path = out_dir / "fig7_episode_raster.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 8 — Concept → Action Correlation Heatmap
# ═════════════════════════════════════════════════════════════════════════════

def fig_concept_action_correlation(
    eval_result: dict,
    out_dir:     pathlib.Path,
    top_n:       int = 40,
) -> None:
    """
    Heatmap: rows = top-N neurons (labeled), cols = 7 action DOFs.
    Cell colour = Pearson correlation between neuron activation and action value.

    This answers: "Which concept drives which movement?"
    e.g.  Neuron 1290 (negative_episode_phase | drives_gripper_cmd) → high |r| on Gripper
    """
    latents  = eval_result.get("sae_latents")   # (M, d_hidden)  or None
    if latents is None:
        print("   ⚠️  No sae_latents in eval_result — skipping Fig 8")
        return

    pred_acts = eval_result["pred_actions"]      # (N, T, 7)
    mean_acts = pred_acts.mean(axis=1)           # (N, 7) — collapse timestep dim

    # latents shape can be (N*To, d_hidden); align with N
    N = mean_acts.shape[0]
    To = latents.shape[0] // N if latents.shape[0] >= N else 1
    # average over obs steps to get (N, d_hidden)
    lat_per_sample = latents[: N * To].reshape(N, To, -1).mean(axis=1)  # (N, d_hidden)

    d_hidden = lat_per_sample.shape[1]
    labels   = _load_auto_labels(ROOT)

    # Compute Pearson correlations: (d_hidden, 7)
    corr = np.zeros((d_hidden, 7))
    for d in range(7):
        y = mean_acts[:, d]
        # vectorised: subtract mean
        X = lat_per_sample - lat_per_sample.mean(axis=0, keepdims=True)
        Y = y - y.mean()
        num = (X * Y[:, None]).mean(axis=0)
        den = X.std(axis=0) * Y.std() + 1e-8
        corr[:, d] = num / den

    # Select top_n neurons by max |corr| over any DOF
    max_abs = np.abs(corr).max(axis=1)
    top_ids = np.argsort(max_abs)[::-1][:top_n]
    sub_corr = corr[top_ids]                     # (top_n, 7)
    row_lbls = [_neuron_label(nid, labels) for nid in top_ids]

    fig, ax = plt.subplots(figsize=(10, top_n * 0.30 + 2))
    fig.suptitle("Concept → Action Correlation  (Mechanistic Readout)",
                 fontsize=13, fontweight="bold")

    im = ax.imshow(sub_corr, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(7))
    ax.set_xticklabels(DOF_LABELS, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(row_lbls, fontsize=7)
    ax.set_xlabel("Action DOF"); ax.set_ylabel("SAE Neuron (concept)")
    ax.set_title(f"Pearson r  (top {top_n} neurons by |r|)")
    fig.colorbar(im, ax=ax, fraction=0.025, label="Pearson r  [-1, +1]")

    # Annotate cells with |r| > 0.3
    for i in range(top_n):
        for j in range(7):
            v = sub_corr[i, j]
            if abs(v) > 0.30:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center",
                        fontsize=6, color="white" if abs(v) > 0.55 else "black",
                        fontweight="bold")

    plt.tight_layout()
    out_path = out_dir / "fig8_concept_action_correlation.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 9 — Steering Experiment  (Ablation + Amplification)
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def fig_steering_experiment(
    policy:  RealRobotFlowPolicy,
    val_ds:  RealRobotDataset,
    device:  torch.device,
    out_dir: pathlib.Path,
    n_probe: int = 30,
) -> None:
    """
    For 5 semantically labeled neuron categories, probe:
      baseline  — normal predict_action
      ablate    — steer_mask zeros that neuron
      amplify   — steer_mask triples that neuron

    Plots mean ± std action-delta per DOF for each steering type.
    Directly demonstrates mechanistic steerability.
    """
    if not policy.use_sae:
        print("   ⚠️  SAE not active — skipping Fig 9")
        return

    labels   = _load_auto_labels(ROOT)
    d_hidden = policy.sae.d_hidden

    # Pick one representative neuron per semantic category
    categories = {
        "onset / task-start":      ["onset"],
        "gripper command":         ["drives_gripper_cmd"],
        "EEF height":              ["eef_high", "eef_low"],
        "lateral motion (Y)":      ["drives_delta_y"],
        "yaw rotation":            ["drives_delta_yaw"],
    }

    selected: list[tuple[str, int, str]] = []   # (category, neuron_id, label_str)
    for cat_name, keywords in categories.items():
        best = None
        for nid, lbl in labels.items():
            if lbl == "unlabelled":
                continue
            if any(kw in lbl for kw in keywords):
                best = (cat_name, nid, lbl)
                break
        if best:
            selected.append(best)

    if not selected:
        print("   ⚠️  No labeled neurons found — skipping Fig 9")
        return

    # Random val indices for probing
    probe_ids = np.random.choice(len(val_ds), min(n_probe, len(val_ds)), replace=False)

    # For each category: collect (baseline, ablate, amplify) action arrays
    results = {}
    for cat_name, nid, lbl in selected:
        print(f"   Steering N{nid} ({lbl[:40]}) …")
        baseline_acts, ablate_acts, amplify_acts = [], [], []

        # Build masks once (broadcast over d_hidden)
        ablate_mask   = torch.ones(d_hidden, device=device)
        ablate_mask[nid] = 0.0             # zero this neuron

        amplify_mask  = torch.ones(d_hidden, device=device)
        amplify_mask[nid] = 3.0            # triple this neuron

        for idx in probe_ids:
            sample = val_ds[idx]
            obs = {k: v.unsqueeze(0).to(device) for k, v in sample["obs"].items()}

            act_base = policy.predict_action(obs)["action"].squeeze(0).cpu().numpy()
            act_abl  = policy.predict_action(obs, steer_mask=ablate_mask)["action"].squeeze(0).cpu().numpy()
            act_amp  = policy.predict_action(obs, steer_mask=amplify_mask)["action"].squeeze(0).cpu().numpy()

            baseline_acts.append(act_base.mean(axis=0))
            ablate_acts.append(act_abl.mean(axis=0))
            amplify_acts.append(act_amp.mean(axis=0))

        results[cat_name] = {
            "neuron":    nid,
            "label":     lbl,
            "baseline":  np.stack(baseline_acts),  # (n_probe, 7)
            "ablate":    np.stack(ablate_acts),
            "amplify":   np.stack(amplify_acts),
        }

    n_cats = len(results)
    fig, axes = plt.subplots(n_cats, 1, figsize=(13, 3.8 * n_cats))
    fig.suptitle("Mechanistic Steering Experiment  —  Ablation & Amplification",
                 fontsize=13, fontweight="bold")
    if n_cats == 1:
        axes = [axes]

    x = np.arange(7)
    w = 0.25

    for ax, (cat_name, res) in zip(axes, results.items()):
        base = res["baseline"]
        abl  = res["ablate"]
        amp  = res["amplify"]

        delta_abl = abl - base      # (n_probe, 7)
        delta_amp = amp - base

        ax.bar(x - w,     delta_abl.mean(0),  w, yerr=delta_abl.std(0),
               color=RED,   alpha=0.8, capsize=4, label="Ablate (×0)")
        ax.bar(x,         np.zeros(7),        w,
               color=GREY,  alpha=0.4, label="Baseline (Δ=0)")
        ax.bar(x + w,     delta_amp.mean(0),  w, yerr=delta_amp.std(0),
               color=GREEN, alpha=0.8, capsize=4, label="Amplify (×3)")

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(DOF_LABELS, rotation=20, ha="right")
        ax.set_ylabel("Action Δ"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{cat_name}  →  N{res['neuron']}: {res['label'][:60]}")
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out_path = out_dir / "fig9_steering_experiment.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Figure 10 — 3D Point Cloud + Active Concept Labels  (4 key frames)
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def fig_pointcloud_concepts(
    policy:  RealRobotFlowPolicy,
    raw_ds:  RealRobotDataset,
    device:  torch.device,
    out_dir: pathlib.Path,
    ep_idx:  int = 0,
    n_frames: int = 4,
    pc_subsample: int = 512,
) -> None:
    """
    For n_frames evenly-spaced timesteps of a demo episode:
      • Render agentview point cloud top-down (X-Y), colored by height (Z)
      • Mark EEF position as a star
      • Draw predicted action arrow  (next XYZ target relative to current EEF)
      • Annotate text box with the top-5 firing SAE neurons and their labels

    This makes the SAE's internal state human-readable *in scene space*.
    """
    if not policy.use_sae:
        print("   ⚠️  SAE not active — skipping Fig 10")
        return

    labels   = _load_auto_labels(ROOT)
    ep_start = int(raw_ds.episode_starts[ep_idx])
    ep_end   = int(raw_ds.episode_ends[ep_idx])
    To       = raw_ds.n_obs_steps
    T_ep     = ep_end - ep_start - To + 1

    if T_ep < n_frames:
        print(f"   ⚠️  Episode too short for {n_frames} frames — skipping Fig 10")
        return

    frame_steps = np.linspace(0, T_ep - 1, n_frames, dtype=int)

    fig = plt.figure(figsize=(6 * n_frames, 7))
    fig.suptitle(
        f"Scene Understanding: Active SAE Concepts on Point Cloud  (Demo {ep_idx})",
        fontsize=13, fontweight="bold",
    )

    for fi, rel_t in enumerate(frame_steps):
        t = ep_start + rel_t
        pc_ag  = raw_ds.agentview_pc_data[t: t + To]      # (To, N, 6)
        pc_eih = raw_ds.eye_in_hand_pc_data[t: t + To]
        state  = raw_ds.state_data[t: t + To]              # (To, 21)

        obs = {
            "point_cloud":             torch.from_numpy(pc_ag ).float().unsqueeze(0).to(device),
            "eye_in_hand_point_cloud": torch.from_numpy(pc_eih).float().unsqueeze(0).to(device),
            "agent_pos":               torch.from_numpy(state ).float().unsqueeze(0).to(device),
        }
        result   = policy.predict_action(obs)
        pred_act = result["action"].squeeze(0).cpu().numpy()   # (n_act, 7)
        lats_raw = result.get("sae_latents")

        # ── Top-5 firing neurons for this frame ──────────────────────────
        if lats_raw is not None:
            lat = lats_raw.cpu().numpy().mean(axis=0)          # (d_hidden,)
            top5_ids  = np.argsort(lat)[::-1][:5]
            top5_vals = lat[top5_ids]
        else:
            top5_ids, top5_vals = [], []

        # ── Point cloud: first obs step, subsample ────────────────────────
        pc = pc_ag[0]                                          # (N, 6)
        if pc.shape[0] > pc_subsample:
            sel = np.random.choice(pc.shape[0], pc_subsample, replace=False)
            pc  = pc[sel]

        xs, ys, zs = pc[:, 0], pc[:, 1], pc[:, 2]
        # Color by height (Z) normalised to [0,1]
        zn = (zs - zs.min()) / (zs.max() - zs.min() + 1e-8)

        # ── EEF & action arrow ────────────────────────────────────────────
        eef      = state[0, :3]                                # current EEF XYZ
        next_eef = pred_act[0, :3]                             # first predicted action XYZ
        dx, dy   = next_eef[0] - eef[0], next_eef[1] - eef[1]

        ax = fig.add_subplot(1, n_frames, fi + 1)
        sc = ax.scatter(xs, ys, c=zn, cmap="plasma", s=4, alpha=0.6, rasterized=True)
        ax.plot(eef[0], eef[1], marker="*", color="yellow",
                markersize=14, markeredgecolor="black", zorder=5, label="EEF")
        ax.annotate("", xy=(eef[0] + dx, eef[1] + dy), xytext=(eef[0], eef[1]),
                    arrowprops=dict(arrowstyle="->", color="cyan", lw=2.5))
        ax.set_title(f"t = {rel_t}", fontsize=10)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
        ax.set_aspect("equal"); ax.grid(alpha=0.2)
        plt.colorbar(sc, ax=ax, fraction=0.04, label="Height (norm)")

        # ── Concept annotation box ────────────────────────────────────────
        if len(top5_ids) > 0:
            lines = ["── Active Concepts ──"]
            for rank, (nid, val) in enumerate(zip(top5_ids, top5_vals), 1):
                lbl = labels.get(int(nid), "unlabelled")
                short = lbl[:30] + "…" if len(lbl) > 30 else lbl
                lines.append(f"#{rank} N{nid} [{val:.2f}]\n   {short}")
            box_text = "\n".join(lines)
            ax.text(0.02, 0.02, box_text,
                    transform=ax.transAxes, fontsize=6.5, va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="black",
                              alpha=0.72, edgecolor="white"),
                    color="white", family="monospace")

    plt.tight_layout()
    out_path = out_dir / "fig10_pointcloud_concepts.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   💾 Saved: {out_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Summary stats printout
# ═════════════════════════════════════════════════════════════════════════════

def print_summary(policy: RealRobotFlowPolicy, eval_result: dict) -> None:
    l2      = eval_result["l2_per_dof"]         # (N, 7)
    overall = l2.mean(axis=-1)

    print("\n" + "═" * 60)
    print("📊  POLICY EVALUATION SUMMARY")
    print("═" * 60)
    print(f"  Samples evaluated : {l2.shape[0]}")
    print(f"  Overall mean L2   : {overall.mean():.4f} ± {overall.std():.4f}")
    print(f"  P50 L2            : {np.percentile(overall, 50):.4f}")
    print(f"  P90 L2            : {np.percentile(overall, 90):.4f}")
    print()
    print(f"  Per-DOF mean L2:")
    for d, (label, err) in enumerate(zip(DOF_LABELS, l2.mean(axis=0))):
        bar = "█" * int(err * 200)
        print(f"    {label:8s}  {err:.4f}  {bar}")

    if policy.use_sae:
        stats = policy.sae.get_neuron_stats()
        print()
        print(f"  SAE dead neurons  : {stats['n_dead_neurons']} / {stats['d_hidden']}"
              f"  ({stats['pct_dead_neurons']:.1f}%)")
        print(f"  SAE live neurons  : {stats['n_live_neurons']}")
        print(f"  Active per step   : {stats['k']}")
    print("═" * 60 + "\n")


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="SAE Policy Visualization")
    parser.add_argument("--checkpoint", type=str,
                        default="pouring_cereal_sae_finetuned/policy_sae_best.ckpt",
                        help="Fine-tuned SAE policy checkpoint (.ckpt)")
    parser.add_argument("--zarr",       type=str,
                        default="/media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr",
                        help="Path to the zarr dataset")
    parser.add_argument("--output",     type=str, default="./vis_output/",
                        help="Directory to save figures")
    parser.add_argument("--n-eval",     type=int, default=300,
                        help="Val samples for action quality metrics (Figs 2-3)")
    parser.add_argument("--n-demos",    type=int, default=4,
                        help="Number of demo trajectories to plot (Fig 5)")
    parser.add_argument("--sae-d-hidden", type=int, default=8192)
    parser.add_argument("--sae-k",        type=int, default=32)
    parser.add_argument("--device",       type=str, default="cuda")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n🖥️  Device  : {device}")
    print(f"📁 Output  : {out_dir}")
    print(f"📦 Checkpoint: {args.checkpoint}\n")

    # ── Load policy ───────────────────────────────────────────────────────
    policy, train_ds, device = load_finetuned_policy(
        checkpoint   = args.checkpoint,
        zarr         = args.zarr,
        device       = device,
        sae_d_hidden = args.sae_d_hidden,
        sae_k        = args.sae_k,
    )
    val_ds = train_ds.get_validation_dataset()
    print(f"📊 Val set size: {len(val_ds)}")

    # ── Offline evaluation (used by Figs 2, 3, 4, 6) ─────────────────────
    eval_result = evaluate_offline(
        policy    = policy,
        val_ds    = val_ds,
        device    = device,   # uses effective device (may have fallen back to CPU)
        n_samples = args.n_eval,
    )

    # ── Print summary ─────────────────────────────────────────────────────
    print_summary(policy, eval_result)

    # ── Generate figures ──────────────────────────────────────────────────
    ckpt_dir = str(pathlib.Path(args.checkpoint).parent)

    print("\n📈 Generating figures …")
    print("  Fig 1: Training curves")
    fig_training_curves(ckpt_dir, out_dir)

    print("  Fig 2: Action prediction quality")
    fig_action_quality(eval_result, out_dir)

    print("  Fig 3: Action prediction scatter")
    fig_action_scatter(eval_result, out_dir)

    print("  Fig 4: SAE neuron health")
    fig_sae_health(policy, eval_result, out_dir)

    print("  Fig 5: Demo rollout trajectories")
    fig_demo_trajectories(policy, val_ds, device, args.n_demos, out_dir)

    print("  Fig 6: SAE concept geometry")
    fig_concept_geometry(policy, eval_result, out_dir)

    print("  Fig 7: Episode activation raster (what is the robot thinking?)")
    fig_episode_raster(policy, train_ds, device, out_dir, ep_idx=0)

    print("  Fig 8: Concept → action correlation heatmap")
    fig_concept_action_correlation(eval_result, out_dir)

    print("  Fig 9: Steering experiment (ablate / amplify named neurons)")
    fig_steering_experiment(policy, val_ds, device, out_dir)

    print("  Fig 10: 3D point cloud + active concept labels")
    fig_pointcloud_concepts(policy, train_ds, device, out_dir, ep_idx=0, n_frames=4)

    # ── Combine into a single PDF ─────────────────────────────────────────
    png_files = sorted(out_dir.glob("fig*.png"))
    if png_files:
        try:
            from matplotlib.backends.backend_pdf import PdfPages
            pdf_path = out_dir / "policy_evaluation_report.pdf"
            with PdfPages(pdf_path) as pdf:
                for png in png_files:
                    img = plt.imread(str(png))
                    fig, ax = plt.subplots(figsize=(img.shape[1] / 100,
                                                    img.shape[0] / 100))
                    ax.imshow(img); ax.axis("off")
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
            print(f"\n📄 PDF report: {pdf_path}")
        except Exception as e:
            print(f"   (PDF generation skipped: {e})")

    print(f"\n✅ All figures saved to: {out_dir}")
    print("   Run:  eog vis_output/   or   open vis_output/*.png")


if __name__ == "__main__":
    main()
