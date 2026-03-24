#!/usr/bin/env python3
"""
extract_thinking.py — Extract the exact thinking of the policy
==============================================================

This script answers: "At each moment, what is the policy thinking?"

No hardcoded phases.  No manual labels.  The SAE features ARE the thoughts.

How it works
────────────
1. Load the SAE latent bank (8192-dim sparse vectors, one per demo frame).
2. For each feature, compute:
   a) WHAT it tracks — correlations with every state/action dimension
   b) WHEN it fires — exact temporal centroid and spread (no phases needed)
   c) HOW MUCH it fires — activation magnitude statistics
3. Discover natural task phases by clustering the temporal centroids of
   all features — phases EMERGE from the data, not from human labels.
4. Output a complete "thinking profile" that shows, at every % of task
   progress, which features are active and what each one means.

The output is a self-contained JSON you can:
  • Read to understand the policy
  • Feed to visualize_thinking.py for video overlays
  • Use in RolloutMonitor for live dashboards

Usage
─────
python extract_thinking.py \
    --activations  bell_papper_placing_sae/sae_activations.npy \
    --sae-ckpt     bell_papper_placing_sae/sae_checkpoints/sae_best.pt \
    --zarr         /path/to/bell_papper_placing_dual_view.zarr \
    --output       bell_papper_placing_sae/thinking_profile.json \
    [--d-hidden 8192] [--k 32] [--top-n 64]
"""

from __future__ import annotations

import sys
import json
import argparse
import pathlib
import numpy as np
import torch
import zarr
from collections import defaultdict

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from flow_policy_3d.model.sae.top_k_sae import TopKSAE

# ─── Robot signal names ────────────────────────────────────────────────────
STATE_NAMES = {
    0: "joint_0", 1: "joint_1", 2: "joint_2", 3: "joint_3",
    4: "joint_4", 5: "joint_5", 6: "joint_6",
    7: "eef_x",   8: "eef_y",   9: "eef_z",
    10: "rot_00", 11: "rot_01", 12: "rot_02",
    13: "rot_10", 14: "rot_11", 15: "rot_12",
    16: "rot_20", 17: "rot_21", 18: "rot_22",
    19: "gripper_L", 20: "gripper_R",
}
ACTION_NAMES = {
    0: "dx", 1: "dy", 2: "dz",
    3: "d_roll", 4: "d_pitch", 5: "d_yaw", 6: "gripper_cmd",
}

# Human-readable groups
STATE_GROUPS = {
    "joints":   list(range(0, 7)),
    "position": [7, 8, 9],
    "rotation": list(range(10, 19)),
    "gripper":  [19, 20],
}
ACTION_GROUPS = {
    "translation": [0, 1, 2],
    "rotation":    [3, 4, 5],
    "gripper":     [6],
}


def pearson(a, b):
    """Pearson r, safe for constant arrays."""
    a = a - a.mean()
    b = b - b.mean()
    d = np.std(a) * np.std(b) * len(a)
    if d < 1e-10:
        return 0.0
    r = float(np.dot(a, b) / d)
    return 0.0 if np.isnan(r) else r


# ═════════════════════════════════════════════════════════════════════════════
# 1.  Per-feature analysis — WHAT does it mean, WHEN does it fire
# ═════════════════════════════════════════════════════════════════════════════

def analyze_feature(
    fid: int,
    latent_bank: np.ndarray,   # (N, d_hidden)
    states:      np.ndarray,   # (N, D_state)
    actions:     np.ndarray,   # (N, D_action)
    phase_arr:   np.ndarray,   # (N,) 0→1 fractional position in episode
    n_bins:      int = 100,
) -> dict:
    """
    Complete analysis of one SAE feature.

    Returns
    -------
    dict with keys:
        id, firing_rate, mean_activation,
        temporal: {centroid, spread, onset, offset, peak_bin},
        state_correlations: [{dim, name, r}, ...],
        action_correlations: [{dim, name, r}, ...],
        summary: human-readable one-line description
    """
    act = latent_bank[:, fid]          # (N,)
    active = act > 0                   # bool mask

    firing_rate = float(active.mean())
    mean_act    = float(act[active].mean()) if active.any() else 0.0

    # ── WHEN does it fire (temporal analysis) ────────────────────────────
    if active.sum() < 5:
        temporal = {
            "centroid":   0.5,
            "spread":     0.5,
            "onset_pct":  0,
            "offset_pct": 100,
            "peak_bin":   50,
            "profile":    [0.0] * n_bins,
        }
    else:
        firing_phases = phase_arr[active]
        centroid      = float(firing_phases.mean())
        spread        = float(firing_phases.std())

        # Build a profile: average activation at each % of trajectory
        profile = np.zeros(n_bins)
        counts  = np.zeros(n_bins)
        bins = np.clip((phase_arr * n_bins).astype(int), 0, n_bins - 1)
        for i in range(len(act)):
            b = bins[i]
            profile[b] += act[i]
            counts[b]  += 1
        with np.errstate(divide='ignore', invalid='ignore'):
            profile = np.where(counts > 0, profile / counts, 0.0)

        peak_bin = int(np.argmax(profile))
        threshold = 0.2 * profile.max() if profile.max() > 0 else 0

        onset = 0
        for i in range(n_bins):
            if profile[i] > threshold:
                onset = i
                break
        offset = n_bins - 1
        for i in range(n_bins - 1, -1, -1):
            if profile[i] > threshold:
                offset = i
                break

        temporal = {
            "centroid":   round(centroid * 100, 1),     # percentage
            "spread":     round(spread * 100, 1),
            "onset_pct":  round(onset / n_bins * 100, 1),
            "offset_pct": round(offset / n_bins * 100, 1),
            "peak_bin":   peak_bin,
            "profile":    [round(float(x), 5) for x in profile],
        }

    # ── WHAT does it track (state correlations) ──────────────────────────
    state_corrs = []
    for d in range(states.shape[1]):
        r = pearson(act, states[:, d])
        if abs(r) >= 0.2:     # low threshold — we keep many and sort by |r|
            state_corrs.append({
                "dim":  d,
                "name": STATE_NAMES.get(d, f"s{d}"),
                "r":    round(r, 3),
            })
    state_corrs.sort(key=lambda x: -abs(x["r"]))

    # ── WHAT action does it drive ────────────────────────────────────────
    action_corrs = []
    for d in range(actions.shape[1]):
        r = pearson(act, actions[:, d])
        if abs(r) >= 0.2:
            action_corrs.append({
                "dim":  d,
                "name": ACTION_NAMES.get(d, f"a{d}"),
                "r":    round(r, 3),
            })
    action_corrs.sort(key=lambda x: -abs(x["r"]))

    # ── Compose summary ──────────────────────────────────────────────────
    summary = _compose_summary(fid, temporal, state_corrs, action_corrs, firing_rate)

    return {
        "id":                  fid,
        "firing_rate":         round(firing_rate, 4),
        "mean_activation":     round(mean_act, 4),
        "temporal":            temporal,
        "state_correlations":  state_corrs[:5],   # top-5
        "action_correlations": action_corrs[:5],
        "summary":             summary,
    }


def _infer_intent(state_corrs, action_corrs, temporal, firing_rate):
    """
    Build a factual, data-driven label from raw correlations + timing.

    Uses _INTENT_SIGNALS from env_config (loaded at startup) so labels are
    always env-specific and human-readable.  No hardcoded field names.

    Returns a short descriptive string like:
      "grip closing, lifting arm, approaching"
    """
    sc = {c["name"]: c["r"] for c in state_corrs[:5]}
    ac = {c["name"]: c["r"] for c in action_corrs[:5]}
    # Merge; action signals at same key win (more diagnostic for policy thinking)
    all_sigs = {**sc, **ac}

    # ── Collect candidates from env-configured signal table ──────────
    candidates = []
    for sig_name, cfg in _INTENT_SIGNALS.items():
        r = all_sigs.get(sig_name, 0.0)
        thresh = cfg.get("threshold", 0.15)
        if abs(r) >= thresh:
            label = cfg["pos"] if r > 0 else cfg["neg"]
            cat   = cfg.get("category", label)  # for dedup; default = label itself
            candidates.append((label, abs(r), cat))

    # ── Deduplicate by category (keep strongest per category) ────────
    best: dict[str, tuple] = {}
    for label, strength, cat in candidates:
        if cat not in best or strength > best[cat][1]:
            best[cat] = (label, strength)

    desc_parts = sorted(best.values(), key=lambda x: -x[1])

    # ── Fallback: joint / rotation state when nothing matched ────────
    if not desc_parts:
        joint_hits = []
        # Check all joint_N dims found in correlation results (covers 7-DOF arm and 24-DOF hand)
        n_state_dims = max((c["dim"] for c in action_corrs + [{"dim": 0}]), default=0) + 1
        n_joints = max(len(STATE_NAMES), n_state_dims, 24)
        for i in range(n_joints):
            r = sc.get(f"joint_{i}", 0)
            if abs(r) >= 0.2:
                joint_hits.append((f"j{i}{'↑' if r > 0 else '↓'}", abs(r)))
        if joint_hits:
            joint_hits.sort(key=lambda x: -x[1])
            desc_parts = [(" ".join(j[0] for j in joint_hits[:3]), joint_hits[0][1])]
        else:
            for i in range(3):
                for j in range(3):
                    r = sc.get(f"rot_{i}{j}", 0)
                    if abs(r) >= 0.2:
                        desc_parts = [(f"rot_{i}{j}{'↑' if r > 0 else '↓'}", abs(r))]
                        break
                if desc_parts:
                    break

    if not desc_parts:
        return "broadly active" if firing_rate > 0.5 else "sparse context"

    return ", ".join(d[0] for d in desc_parts[:3])


def _compose_summary(fid, temporal, state_corrs, action_corrs, firing_rate):
    """
    Two-part summary:  factual signal description  +  raw evidence
    The description part is the data-driven label.
    The evidence part shows the top correlations for verification.
    """
    # ── Data-driven label ────────────────────────────────────────────────
    intent = _infer_intent(state_corrs, action_corrs, temporal, firing_rate)

    # ── Raw evidence (top correlations + timing for debugging) ─────────
    evidence = []
    for c in state_corrs[:2]:
        direction = "↑" if c["r"] > 0 else "↓"
        evidence.append(f"{c['name']}{direction}({c['r']:+.2f})")
    for c in action_corrs[:2]:
        direction = "↑" if c["r"] > 0 else "↓"
        evidence.append(f"{c['name']}{direction}({c['r']:+.2f})")

    # Add timing to the evidence bracket
    spread = temporal["spread"]
    onset  = temporal["onset_pct"]
    offset = temporal["offset_pct"]
    if spread < 10:
        when = f"@{temporal['centroid']:.0f}%"
    else:
        when = f"{onset:.0f}–{offset:.0f}%"
    evidence.append(when)

    evidence_str = ", ".join(evidence)
    return f"{intent} [{evidence_str}]"


# ═════════════════════════════════════════════════════════════════════════════
# 2.  Discover natural phases from temporal centroids (no manual labels)
# ═════════════════════════════════════════════════════════════════════════════

def discover_phases(features: list[dict], n_phases: int = 0) -> list[dict]:
    """
    Discover natural task phases by clustering features' temporal centroids.

    If n_phases=0, chooses the number automatically using gap heuristics.

    Returns a list of phases:
        [{"name": "Phase 1", "start_pct": 0, "end_pct": 25,
          "description": "...", "dominant_features": [...]}, ...]
    """
    # Collect centroids of features that actually fire
    entries = []
    for f in features:
        if f["firing_rate"] < 0.001:
            continue
        entries.append({
            "id":       f["id"],
            "centroid": f["temporal"]["centroid"],
            "spread":   f["temporal"]["spread"],
            "summary":  f["summary"],
        })

    if not entries:
        return []

    centroids = np.array([e["centroid"] for e in entries])

    # ── Auto-determine number of phases if not specified ─────────────────
    if n_phases <= 0:
        # Use the sorted centroids and look for large gaps
        sorted_c = np.sort(centroids)
        gaps = np.diff(sorted_c)
        if len(gaps) == 0:
            n_phases = 1
        else:
            # Find gaps that are > 1.5× the median gap
            median_gap = max(np.median(gaps), 1.0)
            big_gaps = np.where(gaps > 1.5 * median_gap)[0]
            # Phase boundaries are at the big gaps
            # Limit to reasonable range [3, 8]
            n_phases = max(3, min(8, len(big_gaps) + 1))

    # ── Simple 1D k-means on centroids ───────────────────────────────────
    # (No scipy needed — centroids are 1D percentages)
    boundaries = np.linspace(0, 100, n_phases + 1)

    # Iterate k-means
    for _ in range(20):
        # Assign each feature to nearest phase center
        centers = (boundaries[:-1] + boundaries[1:]) / 2
        assignments = np.argmin(
            np.abs(centroids[:, None] - centers[None, :]), axis=1
        )
        # Recompute boundaries from cluster edges
        new_bounds = [0.0]
        for k in range(n_phases):
            members = centroids[assignments == k]
            if len(members) > 0:
                upper = members.max()
                # Boundary between this cluster and next
                next_members = centroids[assignments == k + 1] if k + 1 < n_phases else np.array([100.0])
                if len(next_members) > 0:
                    midpoint = (upper + next_members.min()) / 2
                else:
                    midpoint = upper + 5
                new_bounds.append(min(midpoint, 100.0))
            else:
                new_bounds.append(new_bounds[-1] + 100 / n_phases)
        new_bounds[-1] = 100.0
        boundaries = np.array(new_bounds[:n_phases + 1])

    # ── Build phase descriptions ─────────────────────────────────────────
    phases = []
    for k in range(n_phases):
        lo = boundaries[k]
        hi = boundaries[k + 1]
        members = [e for e, a in zip(entries, assignments) if a == k]

        # Dominant features in this phase
        members.sort(key=lambda x: -abs(x["centroid"] - (lo + hi) / 2))
        dominant = members[:5]

        # Describe by the most common state/action correlations
        desc = _describe_phase(features, [m["id"] for m in members])

        phases.append({
            "name":              f"Phase {k + 1}",
            "start_pct":         round(float(lo), 1),
            "end_pct":           round(float(hi), 1),
            "n_features":        len(members),
            "description":       desc,
            "dominant_features":  [m["id"] for m in dominant],
        })

    return phases


def _describe_phase(features: list[dict], member_ids: list[int]) -> str:
    """Auto-generate a phase description by aggregating semantic intents."""
    features_by_id = {f["id"]: f for f in features}

    # Collect all semantic intents (strip the [evidence] bracket)
    intents = []
    for fid in member_ids:
        f = features_by_id.get(fid)
        if f is None:
            continue
        summary = f["summary"]
        # Extract just the intent part (before the first '[')
        intent = summary.split("[")[0].strip()
        if intent:
            intents.append(intent)

    if not intents:
        return "General task context"

    # Count unique intents and pick the most common
    from collections import Counter
    intent_counts = Counter(intents)
    # Take top-2 most common intents
    top_intents = [intent for intent, _ in intent_counts.most_common(2)]
    return " + ".join(top_intents)


# ═════════════════════════════════════════════════════════════════════════════
# 3.  Timeline — what is the policy thinking at each moment
# ═════════════════════════════════════════════════════════════════════════════

def build_timeline(features: list[dict], n_bins: int = 100) -> list[dict]:
    """
    For each percentage-bin of the trajectory, list the active features
    and summarize the policy's "moment-by-moment thinking".

    Returns list of 100 dicts (one per %-bin):
        {"pct": 0, "thoughts": [
            {"feature_id": 42, "activation": 0.73,
             "intent": "Closing gripper to grasp", "evidence": "gripper_L↑, cmd:gripper_cmd↓"},
             ...
        ], "dominant_thought": "Closing gripper to grasp the object"}
    """
    timeline = []
    for b in range(n_bins):
        active_here = []
        for f in features:
            profile = f["temporal"]["profile"]
            if len(profile) > b and profile[b] > 0.01:
                # Parse the summary into intent and evidence
                summary = f["summary"]
                if "[" in summary:
                    intent = summary.split("[")[0].strip()
                    evidence = summary.split("[")[1].rstrip("]").strip()
                else:
                    intent = summary
                    evidence = ""

                active_here.append({
                    "feature_id":  f["id"],
                    "activation":  profile[b],
                    "intent":      intent,
                    "evidence":    evidence,
                    "summary":     summary,
                })
        # Sort by activation strength
        active_here.sort(key=lambda x: -x["activation"])

        # Compose dominant thought: take unique intents from top features
        seen_intents = []
        for t in active_here[:8]:
            if t["intent"] not in seen_intents:
                seen_intents.append(t["intent"])
            if len(seen_intents) >= 3:
                break

        dominant = " → ".join(seen_intents) if seen_intents else "(silent)"

        timeline.append({
            "pct":              b,
            "n_active":         len(active_here),
            "thoughts":         active_here[:10],   # top-10 for output size
            "dominant_thought":  dominant,
        })

    return timeline


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Extract the exact thinking of the policy from SAE features"
    )
    parser.add_argument("--activations", required=True,
                        help="sae_activations.npy from extract_sae_activations.py")
    parser.add_argument("--sae-ckpt", required=True,
                        help="sae_best.pt from train_sae.py")
    parser.add_argument("--zarr", required=True,
                        help="Path to demo .zarr dataset")
    parser.add_argument("--output", default="thinking_profile.json",
                        help="Output JSON path")
    parser.add_argument("--env-type", type=str, default=None,
                        help="Environment type: metaworld, adroit, robosuite. "
                             "Auto-detected from zarr if not specified.")
    parser.add_argument("--d-hidden", type=int, default=8192)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--top-n", type=int, default=64,
                        help="Analyze top N features by firing rate")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # ── Configure env-specific names and signals ──────────────────────────
    global STATE_NAMES, ACTION_NAMES, STATE_GROUPS, ACTION_GROUPS, _INTENT_SIGNALS
    from env_config import get_env_config, detect_env_from_zarr, load_zarr_data
    env_type = args.env_type or detect_env_from_zarr(args.zarr)
    env_cfg  = get_env_config(env_type)
    STATE_NAMES    = env_cfg["state_names"]
    ACTION_NAMES   = env_cfg["action_names"]
    STATE_GROUPS   = env_cfg["state_groups"]
    ACTION_GROUPS  = env_cfg["action_groups"]
    _INTENT_SIGNALS = env_cfg["intent_signals"]
    print(f"Env type: {env_type} — {env_cfg['description']}")
    # ── Load raw activations ─────────────────────────────────────────────
    print("=" * 70)
    print("EXTRACTING POLICY THINKING")
    print("=" * 70)

    print(f"\n1. Loading activations: {args.activations}")
    raw_acts = np.load(args.activations).astype(np.float32)
    d_in = raw_acts.shape[1]
    print(f"   Shape: {raw_acts.shape} ({raw_acts.nbytes / 1e6:.1f} MB)")

    # ── Compute SAE latent bank ──────────────────────────────────────────
    print(f"\n2. Computing SAE latent bank (d_hidden={args.d_hidden}, k={args.k})")
    ckpt = torch.load(args.sae_ckpt, map_location="cpu", weights_only=False)
    sae = TopKSAE(d_in=d_in, d_hidden=args.d_hidden, k=args.k)
    sd = ckpt.get("sae_state_dict", ckpt.get("state_dict", ckpt))
    sae.load_state_dict(sd)
    sae = sae.to(device).eval()

    batch_size = 1024
    latent_bank = np.zeros((len(raw_acts), args.d_hidden), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(raw_acts), batch_size):
            e = min(s + batch_size, len(raw_acts))
            x = torch.from_numpy(raw_acts[s:e]).to(device)
            lat, _ = sae.encode(x)
            latent_bank[s:e] = lat.cpu().numpy()

    active_frac = (latent_bank > 0).mean()
    print(f"   Latent bank: {latent_bank.shape}")
    print(f"   Active fraction: {active_frac * 100:.2f}% (expect ~{args.k / args.d_hidden * 100:.2f}%)")

    # ── Load zarr using env_config keys ────────────────────────────────────
    print(f"\n3. Loading demo data: {args.zarr}")
    zarr_data    = load_zarr_data(args.zarr, env_cfg)
    states       = zarr_data["state"]
    actions      = zarr_data["action"]
    episode_ends = zarr_data["episode_ends"]
    n_eps = len(episode_ends)
    print(f"   {n_eps} episodes, state={states.shape[1]}d, action={actions.shape[1]}d")

    # ── Compute episode phase (0→1 position within each episode) ─────────
    phase_arr = np.zeros(len(states), dtype=np.float32)
    prev = 0
    for end in episode_ends:
        end = int(end)
        ep_len = end - prev
        if ep_len > 0:
            phase_arr[prev:end] = np.linspace(0, 1, ep_len)
        prev = end

    # ── Find top-N features by firing rate ───────────────────────────────
    firing_rates = (latent_bank > 0).mean(axis=0)
    top_fids = np.argsort(firing_rates)[::-1][:args.top_n]
    print(f"\n4. Analyzing top {args.top_n} features by firing rate")
    print(f"   Feature IDs: {list(top_fids[:10])}...")

    # ── Analyze each feature ─────────────────────────────────────────────
    features = []
    for i, fid in enumerate(top_fids):
        f = analyze_feature(int(fid), latent_bank, states, actions, phase_arr)
        features.append(f)
        if (i + 1) % 10 == 0:
            print(f"   [{i + 1}/{args.top_n}] done")

    # ── Print feature summaries ──────────────────────────────────────────
    print(f"\n{'─' * 70}")
    print(f"FEATURE SUMMARIES (sorted by when they fire)")
    print(f"{'─' * 70}")

    by_time = sorted(features, key=lambda f: f["temporal"]["centroid"])
    print(f"{'ID':>6}  {'Fire%':>5}  {'When':>14}  Summary")
    print(f"{'─' * 70}")
    for f in by_time:
        t = f["temporal"]
        when = f"{t['onset_pct']:.0f}–{t['offset_pct']:.0f}%"
        print(f"  {f['id']:4d}  {f['firing_rate'] * 100:5.1f}%  {when:>14}  {f['summary']}")

    # ── Discover phases automatically ────────────────────────────────────
    print(f"\n{'─' * 70}")
    print("DISCOVERED PHASES (from feature temporal clustering)")
    print(f"{'─' * 70}")

    phases = discover_phases(features)
    for p in phases:
        print(f"\n  {p['name']} ({p['start_pct']:.0f}%–{p['end_pct']:.0f}%)")
        print(f"    {p['n_features']} features · {p['description']}")
        for fid in p["dominant_features"][:3]:
            f = next((ff for ff in features if ff["id"] == fid), None)
            if f:
                print(f"      #{fid}: {f['summary']}")

    # ── Build moment-by-moment timeline ──────────────────────────────────
    print(f"\n{'─' * 70}")
    print("MOMENT-BY-MOMENT THINKING (sampled every 10%)")
    print(f"{'─' * 70}")

    timeline = build_timeline(features)

    for t in timeline[::10]:   # print every 10%
        print(f"\n  {t['pct']:3d}% — {t['n_active']} active features")
        print(f"    Thinking: {t['dominant_thought']}")
        for th in t["thoughts"][:3]:
            print(f"      #{th['feature_id']:4d} (act={th['activation']:.3f}): {th['intent']}")

    # ── Save complete output ─────────────────────────────────────────────
    # Strip profiles from timeline to keep file size reasonable
    timeline_compact = []
    for t in timeline:
        tc = dict(t)
        # Keep only top-10 thoughts per bin
        tc["thoughts"] = tc["thoughts"][:10]
        timeline_compact.append(tc)

    # Strip profiles from features (they're large arrays)
    features_compact = []
    for f in features:
        fc = dict(f)
        fc["temporal"] = {k: v for k, v in f["temporal"].items() if k != "profile"}
        features_compact.append(fc)

    output = {
        "metadata": {
            "n_features_analyzed": len(features),
            "d_hidden":   args.d_hidden,
            "k":          args.k,
            "n_frames":   int(len(raw_acts)),
            "n_episodes": n_eps,
            "zarr":       args.zarr,
        },
        "features":           features_compact,
        "discovered_phases":  phases,
        "timeline":           timeline_compact,
        # Flat label dict compatible with visualize_thinking.py and RolloutMonitor
        "label_dict": {
            str(f["id"]): f["summary"].split("[")[0].strip() for f in features
        },
    }

    with open(out_path, "w") as ff:
        json.dump(output, ff, indent=2)

    print(f"\n{'=' * 70}")
    print(f"Saved → {out_path}")
    print(f"{'=' * 70}")

    # ── Quick validation: does the thinking change over the trajectory? ──
    n_unique = len(set(t["dominant_thought"] for t in timeline))
    print(f"\n✓ {n_unique} distinct thoughts across 100 time bins")
    if n_unique < 5:
        print("  ⚠ Very few distinct thoughts — the policy may be monotonic")
        print("    or the SAE may need more training.")
    else:
        print("  ✓ Good diversity — the policy has distinct thinking stages.")


if __name__ == "__main__":
    main()
