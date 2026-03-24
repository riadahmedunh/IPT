#!/usr/bin/env python3
"""
Interpretability Toolkit: SAE Feature Labeling & Causal Analysis
================================================================

This script implements the full interpretability pipeline:

1. **Max-Activating Exemplar Search**
   For each of the top-N SAE neurons, find the K dataset frames where that
   neuron fires most strongly.  Save the corresponding AgentView and
   Eye-in-Hand images (or point-cloud renders) to::

       analysis/neuron_{id}/
           rank_01_frame{f}_agentview.png
           rank_01_frame{f}_eye_in_hand.png
           ...
           summary.json    ← neuron stats + top-frame indices

2. **Concept Activation Statistics**
   Compute per-neuron firing frequency, mean activation, and co-activation
   patterns across the dataset.

3. **Causal Intervention Test** (optional)
   For each candidate neuron, run two rollouts:
     (a) normal inference
     (b) neuron clamped to zero
   Compare the predicted action trajectories to confirm causal impact.

Usage
-----
python analyze_sae_features.py \\
    --policy-checkpoint  ./sae_finetuned_checkpoint/policy_sae_best.ckpt \\
    --sae-checkpoint     ./sae_checkpoints/sae_best.pt \\
    --zarr               /path/to/dataset.zarr \\
    --activations        ./sae_activations.npy \\
    --output             ./analysis/ \\
    [--top-neurons 100] \\
    [--top-frames  5] \\
    [--d-hidden    8192] \\
    [--k           32]

Output structure
----------------
analysis/
  neuron_0000/
    summary.json              ← rank, mean_act, firing_rate, top_frame_indices
    rank_01_frame03421_agentview.png
    rank_01_frame03421_eye_in_hand.png
    rank_02_frame07842_agentview.png
    ...
  neuron_0001/
    ...
  global_stats.json           ← per-neuron firing rates, mean acts
  coactivation_matrix.npy     ← (d_hidden, d_hidden) pairwise co-activation
"""

from __future__ import annotations

import sys
import json
import argparse
import pathlib
import time
import numpy as np
import torch
import zarr

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "FlowPolicy" / "FlowPolicy"))

from flow_policy_3d.model.sae.top_k_sae import TopKSAE
from train_real_robot_flowpolicy_dual_view import (
    RealRobotFlowPolicy,
    create_config,
)
from flow_policy_3d.common.pytorch_util import dict_apply


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


def render_point_cloud_to_image(
    points: np.ndarray,
    title:  str = "",
    size:   int = 256,
) -> np.ndarray:
    """
    Render a point cloud (N, 3) or (N, 6) to an RGB image via matplotlib.
    Falls back to a blank image if matplotlib is unavailable.
    """
    plt = _try_import_matplotlib()
    if plt is None:
        return np.zeros((size, size, 3), dtype=np.uint8)

    xyz = points[:, :3]
    rgb = None
    if points.shape[1] >= 6:
        rgb = np.clip(points[:, 3:6], 0.0, 1.0)

    fig = plt.figure(figsize=(size / 72, size / 72), dpi=72)
    ax  = fig.add_subplot(111, projection="3d")
    c   = rgb if rgb is not None else xyz[:, 2]      # colour by Z depth
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2],
               c=c, s=0.5, alpha=0.7, depthshade=True)
    ax.set_title(title, fontsize=6, pad=2)
    ax.axis("off")
    fig.tight_layout(pad=0)

    # Render to numpy array
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return buf


def save_image(arr: np.ndarray, path: pathlib.Path) -> None:
    """Save an HxWx3 uint8 array as PNG (uses PIL if available, else raw npy)."""
    try:
        from PIL import Image
        Image.fromarray(arr).save(str(path))
    except ImportError:
        np.save(str(path.with_suffix(".npy")), arr)


# ─────────────────────────────────────────────────────────────────────────────
# SAE Activation Bank
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_activation_bank(
    sae:         TopKSAE,
    activations: np.ndarray,
    batch_size:  int,
    device:      torch.device,
) -> np.ndarray:
    """
    Run all pre-extracted encoder features through the SAE encoder to get
    the sparse latent codes for every frame.

    Parameters
    ----------
    activations : (N, d_in)  — encoder features from extract_sae_activations.py

    Returns
    -------
    latent_bank : (N, d_hidden) float32 — sparse SAE activations per frame.
    """
    sae.eval()
    N = len(activations)
    latent_bank = np.zeros((N, sae.d_hidden), dtype=np.float32)

    for start in range(0, N, batch_size):
        end   = min(start + batch_size, N)
        x     = torch.from_numpy(activations[start:end]).to(device)
        lat, _ = sae.encode(x)
        latent_bank[start:end] = lat.cpu().numpy()

    print(f"  ✅ Latent bank computed: {latent_bank.shape}")
    return latent_bank


# ─────────────────────────────────────────────────────────────────────────────
# Global Statistics
# ─────────────────────────────────────────────────────────────────────────────

def compute_global_stats(latent_bank: np.ndarray) -> dict:
    """
    Compute per-neuron statistics across the full dataset.

    Returns
    -------
    stats dict with:
      firing_rate   : (d_hidden,) — fraction of frames each neuron fires.
      mean_act      : (d_hidden,) — mean activation when neuron is active.
      max_act       : (d_hidden,) — max activation observed.
      total_firings : (d_hidden,) — total count of frames with non-zero activation.
    """
    print("\n📊 Computing global neuron statistics …")
    fired      = latent_bank > 0                       # (N, d_hidden) bool
    N          = latent_bank.shape[0]

    firing_rate   = fired.mean(axis=0)                 # (d_hidden,)
    total_firings = fired.sum(axis=0)                  # (d_hidden,)

    # Mean activation conditioned on firing (avoid div-by-zero for dead neurons)
    sum_act       = latent_bank.sum(axis=0)
    mean_act      = np.where(total_firings > 0, sum_act / np.maximum(total_firings, 1), 0.0)
    max_act       = latent_bank.max(axis=0)

    return {
        "firing_rate":   firing_rate,
        "mean_act":      mean_act,
        "max_act":       max_act,
        "total_firings": total_firings,
        "n_frames":      N,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Max-Activating Exemplar Search
# ─────────────────────────────────────────────────────────────────────────────

def find_top_frames(
    latent_bank: np.ndarray,
    neuron_id:   int,
    top_k:       int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the top-K frames where `neuron_id` has the highest activation.

    Returns
    -------
    indices      : (top_k,) int   — frame indices in the dataset.
    activations  : (top_k,) float — corresponding activation values.
    """
    acts    = latent_bank[:, neuron_id]
    top_idx = np.argsort(acts)[::-1][:top_k]
    return top_idx, acts[top_idx]


def save_neuron_exemplars(
    neuron_id:     int,
    frame_indices: np.ndarray,
    activations:   np.ndarray,
    agentview_pc:  np.ndarray,
    eye_in_hand_pc: np.ndarray,
    out_dir:       pathlib.Path,
) -> dict:
    """
    Render and save AgentView + Eye-in-Hand visualisations for each top frame.
    Also writes a summary.json for the neuron.
    """
    neuron_dir = out_dir / f"neuron_{neuron_id:04d}"
    neuron_dir.mkdir(parents=True, exist_ok=True)

    frame_records = []
    for rank, (frame_idx, act_val) in enumerate(zip(frame_indices, activations), start=1):
        frame_idx = int(frame_idx)
        act_val   = float(act_val)

        # Render AgentView
        av_pts = agentview_pc[frame_idx]        # (N_pts, 6)
        av_img = render_point_cloud_to_image(
            av_pts, title=f"N{neuron_id} rank{rank} act={act_val:.3f}"
        )
        av_path = neuron_dir / f"rank_{rank:02d}_frame{frame_idx:06d}_agentview.png"
        save_image(av_img, av_path)

        # Render Eye-in-Hand
        eih_pts = eye_in_hand_pc[frame_idx]     # (N_pts, 6)
        eih_img = render_point_cloud_to_image(
            eih_pts, title=f"N{neuron_id} rank{rank} act={act_val:.3f}"
        )
        eih_path = neuron_dir / f"rank_{rank:02d}_frame{frame_idx:06d}_eye_in_hand.png"
        save_image(eih_img, eih_path)

        frame_records.append({
            "rank":       rank,
            "frame_idx":  frame_idx,
            "activation": act_val,
            "agentview":  av_path.name,
            "eye_in_hand": eih_path.name,
        })

    summary = {
        "neuron_id":    neuron_id,
        "top_frames":   frame_records,
    }
    with open(neuron_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Causal Intervention Test
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def causal_intervention_test(
    policy:     RealRobotFlowPolicy,
    obs_dict:   dict,
    neuron_id:  int,
    device:     torch.device,
) -> dict:
    """
    For a single observation, compare:
      (a) baseline action  — normal inference.
      (b) ablated action   — neuron_id clamped to 0.

    Returns
    -------
    dict with keys:
      'baseline_action'  : (n_action_steps, Da)
      'ablated_action'   : (n_action_steps, Da)
      'action_delta_l2'  : scalar — L2 distance between trajectories.
      'neuron_id'        : int
    """
    policy.eval()

    # Move obs to device
    obs_d = {k: v.unsqueeze(0).to(device) if v.dim() < 3 else v.to(device)
             for k, v in obs_dict.items()}

    # Baseline
    result_base    = policy.predict_action(obs_d)
    baseline_action = result_base["action"].squeeze(0).cpu().numpy()

    # Ablation: zero out neuron_id
    mask = torch.full((policy.sae.d_hidden,), float("nan"), device=device)
    mask[neuron_id] = 0.0

    result_ablated  = policy.predict_action(obs_d, steer_mask=mask)
    ablated_action  = result_ablated["action"].squeeze(0).cpu().numpy()

    delta_l2 = float(np.linalg.norm(baseline_action - ablated_action))

    return {
        "neuron_id":        neuron_id,
        "baseline_action":  baseline_action.tolist(),
        "ablated_action":   ablated_action.tolist(),
        "action_delta_l2":  delta_l2,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SAE Feature Labeling & Analysis")
    parser.add_argument("--policy-checkpoint", type=str, required=True)
    parser.add_argument("--sae-checkpoint",    type=str, required=True)
    parser.add_argument("--zarr",              type=str, required=True)
    parser.add_argument("--activations",       type=str, required=True,
                        help="sae_activations.npy from extract_sae_activations.py")
    parser.add_argument("--output",            type=str, default="./analysis/")
    parser.add_argument("--top-neurons",       type=int, default=100,
                        help="Analyse the top-N neurons by firing rate")
    parser.add_argument("--top-frames",        type=int, default=5,
                        help="Top-K max-activating frames per neuron")
    parser.add_argument("--d-hidden",          type=int, default=8192)
    parser.add_argument("--k",                 type=int, default=32)
    parser.add_argument("--batch-size",        type=int, default=1024)
    parser.add_argument("--run-causal-test",   action="store_true", default=False,
                        help="Run causal intervention test on top-10 neurons")
    parser.add_argument("--device",            type=str, default="cuda")
    args = parser.parse_args()

    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"🖥️  Device  : {device}")
    print(f"📁 Output  : {out_dir}")

    # ── Load pre-extracted activations ────────────────────────────────────────
    print(f"\n📂 Loading activations: {args.activations}")
    raw_activations = np.load(args.activations).astype(np.float32)
    N, d_in = raw_activations.shape
    print(f"   Shape: {raw_activations.shape}")

    # ── Load SAE ─────────────────────────────────────────────────────────────
    print(f"\n🧠 Loading SAE: {args.sae_checkpoint}")
    ckpt = torch.load(args.sae_checkpoint, map_location="cpu", weights_only=False)
    sae  = TopKSAE(d_in=d_in, d_hidden=args.d_hidden, k=args.k)
    sd   = ckpt.get("sae_state_dict", ckpt.get("state_dict", ckpt))
    sae.load_state_dict(sd)
    sae  = sae.to(device)
    print("   ✅ SAE loaded.")

    # ── Compute SAE latent bank ───────────────────────────────────────────────
    latent_bank = compute_activation_bank(
        sae, raw_activations, args.batch_size, device
    )

    # ── Global statistics ─────────────────────────────────────────────────────
    stats = compute_global_stats(latent_bank)

    # Rank neurons by firing rate (most active → most likely to be interpretable)
    rank_by_firing = np.argsort(stats["firing_rate"])[::-1]
    top_neurons    = rank_by_firing[:args.top_neurons].tolist()

    global_stats_serialisable = {
        "top_neurons_by_firing_rate":   top_neurons,
        "firing_rate":   stats["firing_rate"].tolist(),
        "mean_act":      stats["mean_act"].tolist(),
        "max_act":       stats["max_act"].tolist(),
        "total_firings": stats["total_firings"].tolist(),
        "n_frames":      int(stats["n_frames"]),
        "d_hidden":      args.d_hidden,
        "k":             args.k,
        "n_live_neurons": int((stats["firing_rate"] > 0).sum()),
        "n_dead_neurons": int((stats["firing_rate"] == 0).sum()),
    }

    with open(out_dir / "global_stats.json", "w") as f:
        json.dump(global_stats_serialisable, f, indent=2)
    print(f"📋 Global stats saved → {out_dir / 'global_stats.json'}")
    print(f"   Live neurons: {global_stats_serialisable['n_live_neurons']} / {args.d_hidden}")
    print(f"   Dead neurons: {global_stats_serialisable['n_dead_neurons']} / {args.d_hidden}")

    # ── Load zarr point clouds for visualisation ───────────────────────────────
    print(f"\n📁 Loading zarr point clouds for rendering …")
    z = zarr.open(args.zarr, mode="r")
    agentview_pc   = np.array(z["data"]["agentview_point_cloud"][:],   dtype=np.float32)
    eye_in_hand_pc = np.array(z["data"]["eye_in_hand_point_cloud"][:], dtype=np.float32)
    print(f"   AgentView:   {agentview_pc.shape}")
    print(f"   Eye-in-Hand: {eye_in_hand_pc.shape}")

    # ── Max-activating exemplars for top-N neurons ────────────────────────────
    print(f"\n🔍 Finding top-{args.top_frames} exemplars for {args.top_neurons} neurons …")
    all_summaries = []
    t0 = time.time()

    for i, nid in enumerate(top_neurons):
        frame_indices, frame_acts = find_top_frames(
            latent_bank, nid, top_k=args.top_frames
        )
        summary = save_neuron_exemplars(
            neuron_id      = nid,
            frame_indices  = frame_indices,
            activations    = frame_acts,
            agentview_pc   = agentview_pc,
            eye_in_hand_pc = eye_in_hand_pc,
            out_dir        = out_dir,
        )
        summary["global_rank"]    = i
        summary["firing_rate"]    = float(stats["firing_rate"][nid])
        summary["mean_act"]       = float(stats["mean_act"][nid])
        summary["max_act"]        = float(stats["max_act"][nid])
        summary["total_firings"]  = int(stats["total_firings"][nid])
        all_summaries.append(summary)

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1:3d}/{args.top_neurons}]  {elapsed:.1f}s elapsed  "
                  f"(~{elapsed/(i+1)*(args.top_neurons-i-1):.0f}s remaining)")

    # Master index of all analysed neurons
    with open(out_dir / "neuron_index.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n📋 Neuron index saved → {out_dir / 'neuron_index.json'}")

    # ── Co-activation matrix (for the top neurons only) ───────────────────────
    if args.top_neurons <= 256:
        print("\n🔗 Computing co-activation matrix …")
        sub = latent_bank[:, top_neurons]             # (N, top_neurons)
        fired_sub = (sub > 0).astype(np.float32)
        coact = (fired_sub.T @ fired_sub) / N         # (top_neurons, top_neurons)
        np.save(str(out_dir / "coactivation_matrix.npy"), coact)
        print(f"   Saved → {out_dir / 'coactivation_matrix.npy'}")

    # ── Causal Intervention Test ──────────────────────────────────────────────
    if args.run_causal_test:
        print(f"\n⚗️  Running causal intervention tests on top-10 neurons …")
        cfg    = create_config()
        cfg.task.dataset.zarr_path = args.zarr
        policy_cfg = dict(cfg.policy)
        policy_cfg.pop("_target_", None)
        policy_cfg["use_sae"]        = True
        policy_cfg["sae_d_hidden"]   = args.d_hidden
        policy_cfg["sae_k"]          = args.k
        policy_cfg["sae_checkpoint"] = args.sae_checkpoint

        policy = RealRobotFlowPolicy(**policy_cfg)

        ckpt = torch.load(args.policy_checkpoint, map_location="cpu", weights_only=False)
        sd   = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        policy.load_state_dict(sd, strict=False)

        from train_real_robot_flowpolicy_dual_view import RealRobotDataset
        ds  = RealRobotDataset(zarr_path=args.zarr, horizon=cfg.horizon,
                               n_obs_steps=cfg.n_obs_steps)
        policy.set_normalizer(ds.get_normalizer())
        policy = policy.to(device)

        causal_results = []
        # Use a representative observation (first frame of first episode)
        sample = ds[0]
        obs_dict = {k: v.unsqueeze(0).to(device) for k, v in sample["obs"].items()}

        for nid in top_neurons[:10]:
            result = causal_intervention_test(policy, obs_dict, nid, device)
            causal_results.append(result)
            print(f"   Neuron {nid:4d} → action Δ L2 = {result['action_delta_l2']:.4f}")

        with open(out_dir / "causal_test_results.json", "w") as f:
            json.dump(causal_results, f, indent=2)
        print(f"📋 Causal test results → {out_dir / 'causal_test_results.json'}")

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"✅ Analysis complete!  Output in: {out_dir}")
    print(f"   Analysed {args.top_neurons} neurons × {args.top_frames} exemplars each")
    print(f"   Directory structure:")
    print(f"     {out_dir}/neuron_XXXX/  ← AgentView + EyeInHand renders")
    print(f"     {out_dir}/global_stats.json")
    print(f"     {out_dir}/neuron_index.json  ← firing rates, top frames")
    if args.run_causal_test:
        print(f"     {out_dir}/causal_test_results.json")
    print("=" * 70)
    print("\n💡 Labelling guide:")
    print("   Look at the top-5 images per neuron.  If they all show a consistent")
    print("   scene element (e.g. hand near bowl), label the neuron manually in")
    print("   neuron_index.json under the 'label' key.  Then zero it out with")
    print("   policy.predict_action(obs, steer_mask) to confirm causal meaning.")


if __name__ == "__main__":
    main()
