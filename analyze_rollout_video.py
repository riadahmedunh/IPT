#!/usr/bin/env python3
"""
analyze_rollout_video.py
========================
Offline analysis of a real-robot rollout recording.

During rollout, franka_flow_rollout_cereal.py saves SAE latents, point
clouds, RGB frames, actions, and robot state into a compact .npz file.
This script loads that recording plus the golden pattern and neuron
labels, and renders a diagnostic video — just like policy_health_monitor
video mode but for REAL ROBOT rollouts.

Usage
─────
  python analyze_rollout_video.py \
      --recording rollout_recording/rollout_trial_1.npz \
      --golden    /home/franka_deoxys/fr3/golden_pattern/golden_pattern.npz \
      --neuron_labels /home/franka_deoxys/fr3/neuron_phase_labels.json \
      --output    rollout_analysis/ \
      --fps 10

Layout per frame:
┌──────────────────────┬─────────────┬─────────────────────┐
│  Activation Heatmap  │  RGB frame  │  32-Neuron Bars     │
│  (inferno + golden)  │  (camera)   │  golden band + dot  │
├──────────────────────┴─────────────┴─────────────────────┤
│  Narration: Phase — Active features — Policy thinking    │
├──────────────────────────────────────────────────────────┤
│  Phase Confidence Timeline (with cursor)                 │
└──────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import numpy as np

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════════════════════════════════════
# Task phases (matching policy_health_monitor)
# ═══════════════════════════════════════════════════════════════════════════
PHASES = [
    (0,   8,  "INIT",          "Hand at start position, gripper open"),
    (8,  22,  "REACHING",      "Moving toward cereal box"),
    (22, 38,  "DESCEND+GRASP", "Lowering hand, closing gripper"),
    (38, 55,  "LIFT+TILT",     "Lifting box, tilting toward bowl"),
    (55, 80,  "POURING",       "Approaching red plate and tilting"),
    (80, 99,  "RETURNING",     "Shaking cereal out, finishing task"),
]

CATEGORY_COLORS = {
    "init": "#42A5F5", "reaching": "#29B6F6", "grasping": "#FFA726",
    "manipulation": "#AB47BC", "pouring": "#EF5350", "returning": "#66BB6A",
    "context": "#26C6DA", "transition": "#FFCA28", "multi_phase": "#8D6E63",
    "position": "#42A5F5", "gripper": "#FFA726", "rotation": "#AB47BC",
    "joint": "#26C6DA", "action": "#66BB6A", "phase": "#EF5350",
}

def resample_to_bins(data, n_bins):
    """Resample (T, D) array to (n_bins, D) by linear interpolation."""
    T, D = data.shape
    src_x = np.linspace(0, 1, T)
    dst_x = np.linspace(0, 1, n_bins)
    out = np.zeros((n_bins, D), dtype=np.float32)
    for d in range(D):
        out[:, d] = np.interp(dst_x, src_x, data[:, d])
    return out


# Mapping between neuron_phase_labels.json names ↔ PHASES display names
_JSON_TO_DISPLAY = {
    "INIT": "INIT", "REACHING": "REACHING",
    "DESCEND_GRASP": "DESCEND+GRASP", "LIFT_TILT": "LIFT+TILT",
    "POURING": "POURING", "RETURNING": "RETURNING",
}
_DISPLAY_TO_JSON = {v: k for k, v in _JSON_TO_DISPLAY.items()}

# Ordered phase names (same order as PHASES list)
_PHASE_ORDER = ["INIT", "REACHING", "DESCEND+GRASP", "LIFT+TILT", "POURING", "RETURNING"]

_PHASE_COLOR_MAP = {
    "INIT": "#1a237e", "REACHING": "#0d47a1",
    "DESCEND+GRASP": "#01579b", "LIFT+TILT": "#006064",
    "POURING": "#004d40", "RETURNING": "#1b5e20",
    "UNKNOWN": "#b71c1c",
}

# What the policy BELIEVES it's doing, interpreted from neuron categories
_CATEGORY_BELIEF = {
    "init":         "at start position, ready",
    "reaching":     "moving arm toward cereal box",
    "grasping":     "closing gripper on box",
    "manipulation": "lifting/tilting the box",
    "pouring":      "pouring cereal onto plate",
    "returning":    "shaking out cereal, returning",
    "context":      "tracking global arm state",
    "transition":   "transitioning between actions",
    "multi_phase":  "in intermediate state",
}


def detect_phases_from_activations(sae_latents, show_nids, neuron_full_info,
                                    mean_pat, std_pat, n_bins):
    """
    Detect task phase by reading individual SAE features.

    Each SAE feature is a monosemantic concept (sparse autoencoder
    interpretability).  We read the policy's mind by checking WHICH
    features are actively firing and what phases they belong to.

    Method — proximity-based neuron voting (no template matching):
      1.  Each neuron has labeled active_phases from neuron_phase_labels.json.
      2.  At each frame, each active neuron votes for its labeled phases,
          weighted by activation × proximity_to_expected.
          proximity = max(0, 1 - |act - expected_mean| / (3 × expected_std))
          This ensures a neuron votes for a phase only when its activation
          MATCHES what's expected during that phase — not when the ratio
          act/expected is high (which would favor phases with low expected).
      3.  Votes are averaged per phase (dividing by # neurons per phase)
          to prevent bias toward phases with more labeled neurons.
      4.  Light median smoothing (±3 frames).
      5.  Progress within detected phase estimated from golden bins
          (non-circular: phase is from labels, progress from golden).

    Returns
    -------
    detected_phases : list[str]      — length T, phase names, "UNKNOWN"
    confidence      : np.ndarray     — (T,) winning_vote / total_votes
    vote_strength   : np.ndarray     — (T,) absolute max vote (low = unknown)
    phase_votes     : np.ndarray     — (T, 6) smoothed per-phase avg vote
    progress_pcts   : np.ndarray     — (T,) float in [0, 100)
    unknown_thresh  : float          — vote strength threshold (golden-calibrated)
    anomaly_scores  : np.ndarray     — (T,) golden deviation z-score
    anomaly_thresh  : float          — anomaly threshold (mean z > this)
    is_anomalous    : np.ndarray     — (T,) bool, phase detected but pattern wrong
    """
    T = sae_latents.shape[0]
    n = len(show_nids)
    phase_names = [pname for _, _, pname, _ in PHASES]
    n_phases = len(phase_names)

    # ── 1. Per-neuron phase membership + expected activation ────────
    neuron_phase_idx = []         # list of list[int] per neuron
    neuron_exp_mean  = np.zeros((n, n_phases), dtype=np.float32)
    neuron_exp_std   = np.zeros((n, n_phases), dtype=np.float32)

    for i, nid in enumerate(show_nids):
        nid_int = int(nid)
        info = neuron_full_info.get(nid_int, {})
        json_phases = info.get("active_phases", [])
        display_phases = [_JSON_TO_DISPLAY.get(jp, jp) for jp in json_phases]
        pidxs = [phase_names.index(dp) for dp in display_phases
                 if dp in phase_names]
        neuron_phase_idx.append(pidxs)
        for pi in pidxs:
            ps, pe = PHASES[pi][0], PHASES[pi][1]
            b0 = int(ps / 100 * n_bins)
            b1 = max(int(pe / 100 * n_bins), b0 + 1)
            neuron_exp_mean[i, pi] = mean_pat[b0:b1, nid_int].mean()
            neuron_exp_std[i, pi]  = std_pat[b0:b1, nid_int].mean()

    # Count neurons labelled for each phase
    neurons_per_phase = np.zeros(n_phases, dtype=np.float32)
    for pidxs in neuron_phase_idx:
        for pi in pidxs:
            neurons_per_phase[pi] += 1
    neurons_per_phase = neurons_per_phase.clip(1)

    # ── 2. Proximity-based voting ───────────────────────────────────
    #   A neuron votes for a phase when its activation MATCHES the
    #   expected level for that phase.  vote = act × proximity, where
    #   proximity = max(0, 1 − |act − expected| / (3 × std)).
    #   This prevents the ratio-inflation bug where phases with LOW
    #   expected values got disproportionately HIGH votes.
    raw_votes = np.zeros((T, n_phases), dtype=np.float32)
    obs = sae_latents[:, show_nids]                            # (T, n)

    for i in range(n):
        act = np.maximum(obs[:, i], 0.0)                       # (T,)
        for pi in neuron_phase_idx[i]:
            exp_m = neuron_exp_mean[i, pi]
            exp_s = max(neuron_exp_std[i, pi], 0.3)
            # How many stds away from expected?
            z = np.abs(act - exp_m) / exp_s
            # Proximity: 1.0 at expected, decays to 0 at 3σ
            proximity = np.maximum(1.0 - z / 3.0, 0.0)
            # Vote = activation × proximity (silent neurons → 0)
            raw_votes[:, pi] += act * proximity

    avg_votes = raw_votes / neurons_per_phase[None, :]         # (T, n_phases)

    # ── 3. Median smoothing (±3 frames) ────────────────────────────
    half_win = min(3, max(T // 30, 1))
    smoothed = np.copy(avg_votes)
    for t in range(T):
        lo = max(0, t - half_win)
        hi = min(T, t + half_win + 1)
        smoothed[t] = np.median(avg_votes[lo:hi], axis=0)

    # ── 4. Phase detection + golden anomaly scoring ────────────────
    detected_idx = np.argmax(smoothed, axis=1)

    total_v = smoothed.sum(axis=1).clip(1e-8)
    winning_v = smoothed[np.arange(T), detected_idx]
    confidence = (winning_v / total_v).astype(np.float32)
    vote_strength = winning_v.astype(np.float32)

    # ── 4a. Golden-calibrated vote threshold ───────────────────────
    #   Run the SAME voting on the golden MEAN (a perfect demo).
    #   This gives the expected vote magnitudes when everything is
    #   correct.  NOT self-referential: a bad rollout cannot lower
    #   its own threshold.
    gold_sub = mean_pat[:, show_nids]                          # (n_bins, n)
    gold_votes = np.zeros((n_bins, n_phases), dtype=np.float32)
    for i in range(n):
        act_g = np.maximum(gold_sub[:, i], 0.0)               # (n_bins,)
        for pi in neuron_phase_idx[i]:
            exp_m = neuron_exp_mean[i, pi]
            exp_s = max(neuron_exp_std[i, pi], 0.3)
            z_g = np.abs(act_g - exp_m) / exp_s
            prox_g = np.maximum(1.0 - z_g / 3.0, 0.0)
            gold_votes[:, pi] += act_g * prox_g
    gold_avg_votes = gold_votes / neurons_per_phase[None, :]
    gold_vote_str = gold_avg_votes.max(axis=1)
    golden_median_vs = float(np.median(gold_vote_str))
    unknown_threshold = max(golden_median_vs * 0.25, 0.1)

    # ── 4b. Per-frame golden anomaly score ─────────────────────────
    #   Even when a phase "wins" the vote, the FULL activation vector
    #   may deviate from what successful demos look like.
    #   This catches: "policy thinks LIFT+TILT but the grasp failed —
    #   the observations are different, so activations deviate."
    #   Metric: mean z-score across all tracked neurons at the
    #   best-matching golden bin (direction-matched via cosine).
    anomaly_scores = np.zeros(T, dtype=np.float32)
    gold_norms = np.linalg.norm(gold_sub, axis=1).clip(1e-8)  # (n_bins,)
    for t in range(T):
        act_vec = obs[t]                                        # (n,)
        norm_act = np.linalg.norm(act_vec)
        if norm_act < 1e-8:
            anomaly_scores[t] = 5.0                             # silent = max anomaly
            continue
        # Best-matching golden bin via cosine (direction match)
        cosines = (gold_sub @ act_vec) / (gold_norms * norm_act)
        best_bin = int(np.argmax(cosines))
        # Z-scores at that bin (magnitude deviations)
        gold_vec = mean_pat[best_bin, show_nids]
        std_vec = np.maximum(std_pat[best_bin, show_nids], 0.3)
        z_scores = np.abs(act_vec - gold_vec) / std_vec
        anomaly_scores[t] = float(np.minimum(z_scores, 5.0).mean())

    # Smooth anomaly scores
    raw_anomaly = anomaly_scores.copy()
    for t in range(T):
        lo = max(0, t - half_win)
        hi = min(T, t + half_win + 1)
        anomaly_scores[t] = np.median(raw_anomaly[lo:hi])

    # Anomaly threshold: in a correct demo, mean z ≈ 0.8–1.2.
    # At 2.0, neurons are on average 2σ from expected → significant.
    anomaly_threshold = 2.0

    # ── 4c. Combined classification ────────────────────────────────
    detected_phases = []
    is_anomalous = np.zeros(T, dtype=bool)
    for t in range(T):
        if vote_strength[t] < unknown_threshold:
            detected_phases.append("UNKNOWN")
        else:
            detected_phases.append(phase_names[detected_idx[t]])
        # Anomalous: phase detected but golden pattern deviates
        if (vote_strength[t] >= unknown_threshold
                and anomaly_scores[t] > anomaly_threshold):
            is_anomalous[t] = True

    # ── 5. Progress within detected phase (golden, non-circular) ───
    progress_pcts = np.zeros(T, dtype=np.float32)

    for t in range(T):
        pi = detected_idx[t]
        ps, pe = PHASES[pi][0], PHASES[pi][1]
        b0 = int(ps / 100 * n_bins)
        b1 = max(int(pe / 100 * n_bins), b0 + 1)
        phase_bins = gold_sub[b0:b1]                           # (pbins, n)
        dots = phase_bins @ obs[t]
        best_local = int(np.argmax(dots))
        progress_pcts[t] = (b0 + best_local) / max(n_bins - 1, 1) * 100.0

    # Light progress smoothing
    sm_pct = np.copy(progress_pcts)
    for t in range(T):
        lo = max(0, t - half_win)
        hi = min(T, t + half_win + 1)
        sm_pct[t] = np.median(progress_pcts[lo:hi])
    progress_pcts = np.clip(sm_pct, 0.0, 99.9).astype(np.float32)

    return (detected_phases, confidence, vote_strength, smoothed, progress_pcts,
            unknown_threshold, anomaly_scores, anomaly_threshold, is_anomalous)


# ═══════════════════════════════════════════════════════════════════════════
# Main rendering
# ═══════════════════════════════════════════════════════════════════════════
def render_video(recording_path, golden_path, label_path, output_dir, fps=10):
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load recording ──────────────────────────────────────────────
    print(f"Loading recording: {recording_path}")
    rec = np.load(recording_path)
    sae_latents   = rec["sae_latents"]       # (T, d_hidden)
    steps         = rec["steps"]             # (T,)
    agent_pos     = rec["agent_positions"]   # (T, 21)
    actions       = rec["actions"]           # (T, 7)
    pcs           = rec["agentview_pcs"]     # (T, max_pts, 6)
    pc_lengths    = rec["pc_lengths"]        # (T,)
    rgbs          = rec["agentview_rgbs"]    # (T, H, W, 3)
    max_steps     = int(rec["max_steps"])
    T             = int(rec["n_frames"])

    print(f"  {T} frames, d_hidden={sae_latents.shape[1]}, max_steps={max_steps}")

    # ── Load golden pattern ─────────────────────────────────────────
    print(f"Loading golden pattern: {golden_path}")
    gp = np.load(golden_path)
    mean_pat  = gp["mean"]            # (n_bins, d_hidden)
    std_pat   = gp["std"]
    top_nids  = gp["top_neuron_ids"]
    n_bins    = int(gp["n_bins"])

    # Pick top 32 neurons, sorted by peak time
    show_n = min(32, len(top_nids))
    show_nids = top_nids[:show_n]
    peak_times = np.array([np.argmax(mean_pat[:, nid]) for nid in show_nids])
    sort_order = np.argsort(peak_times)
    show_nids = show_nids[sort_order]
    n = len(show_nids)

    # ── Load neuron labels ──────────────────────────────────────────
    neuron_labels_map = {}
    neuron_full_info = {}
    if label_path and pathlib.Path(label_path).exists():
        with open(label_path) as f:
            data = json.load(f)
        for nid_str, info in data.get("neuron_labels", {}).items():
            nid = int(nid_str)
            neuron_labels_map[nid] = (info["label"], info["category"])
            neuron_full_info[nid] = info
        print(f"  Loaded {len(neuron_labels_map)} neuron labels")
    else:
        print(f"  No neuron labels found, using IDs only")

    # Build display labels
    labels = []
    label_colors = []
    for nid in show_nids:
        lbl, cat = neuron_labels_map.get(int(nid), (f"#{nid}", "phase"))
        labels.append(f"#{nid} {lbl}")
        label_colors.append(CATEGORY_COLORS.get(cat, "#888"))

    # ── Pre-compute per-frame data ──────────────────────────────────
    golden_heatmap = mean_pat[:, show_nids].T      # (n, n_bins)
    ep_heatmap_raw = sae_latents[:, show_nids]     # (T, n)
    ep_resampled = resample_to_bins(ep_heatmap_raw, n_bins)
    ep_heatmap = ep_resampled.T                    # (n, n_bins)
    heatmap_vmax = max(golden_heatmap.max(), ep_heatmap.max(), 1e-6)

    # ── Phase detection by reading individual SAE features ─────────
    # Each SAE feature is a monosemantic concept.  We read which
    # features are active, what phases they belong to, and vote.
    # Phase comes from neuron labels — no template matching.
    (detected_phases, phase_confidence, vote_strength,
     phase_votes, progress_pcts, unknown_threshold,
     anomaly_scores, anomaly_threshold, is_anomalous) = \
        detect_phases_from_activations(
            sae_latents, show_nids, neuron_full_info, mean_pat, std_pat, n_bins
        )

    # Pre-compute phase runs for timeline (consecutive same-phase spans)
    phase_runs = []
    _run_start = 0
    for _i in range(1, T):
        if detected_phases[_i] != detected_phases[_run_start]:
            phase_runs.append((_run_start, _i, detected_phases[_run_start]))
            _run_start = _i
    phase_runs.append((_run_start, T, detected_phases[_run_start]))

    # Pre-compute anomaly runs for timeline
    anomaly_runs = []
    _in_anom = False
    for _i in range(T):
        if is_anomalous[_i] and not _in_anom:
            _anom_start = _i
            _in_anom = True
        elif not is_anomalous[_i] and _in_anom:
            anomaly_runs.append((_anom_start, _i))
            _in_anom = False
    if _in_anom:
        anomaly_runs.append((_anom_start, T))

    # Print phase detection summary
    from collections import Counter
    phase_counts = Counter(detected_phases)
    n_anom = int(is_anomalous.sum())
    print(f"  Phase detection (SAE feature voting):")
    for pname in _PHASE_ORDER + ["UNKNOWN"]:
        cnt = phase_counts.get(pname, 0)
        if cnt > 0:
            mask = np.array([dp == pname for dp in detected_phases])
            avg_conf = phase_confidence[mask].mean()
            tag = "  *** FAILURE" if pname == "UNKNOWN" else ""
            print(f"    {pname:15s}  {cnt:3d} frames ({cnt/T*100:.0f}%)  avg_confidence={avg_conf:.2f}{tag}")
    print(f"  Unknown threshold: {unknown_threshold:.3f} (golden-calibrated)")
    print(f"  Anomaly threshold: {anomaly_threshold:.1f} (mean z-score)")
    print(f"  Anomalous frames:  {n_anom} / {T} ({n_anom/T*100:.0f}%)")
    if n_anom > 0:
        print(f"    \u26a0 Policy detected a phase but activations deviate from golden demos!")
    print(f"  Progress range: {progress_pcts[0]:.0f}% -> {progress_pcts[-1]:.0f}%")

    # For each frame: golden expected/std at the estimated progress bin
    # (non-circular: phase from voting, progress from golden within phase)
    gold_at_t = np.zeros((T, n), dtype=np.float32)
    std_at_t  = np.zeros((T, n), dtype=np.float32)
    test_at_t = sae_latents[:, show_nids]  # (T, n)

    for t in range(T):
        pct_idx = int(progress_pcts[t] / 100.0 * (n_bins - 1))
        pct_idx = min(pct_idx, n_bins - 1)
        gold_at_t[t] = mean_pat[pct_idx, show_nids]
        std_at_t[t]  = std_pat[pct_idx, show_nids]

    global_max = max(gold_at_t.max(), test_at_t.max(), 1e-6)

    # ── Render frames ───────────────────────────────────────────────
    print(f"\nRendering {T} frames …")
    frame_images = []

    for t in range(T):
        pct = float(progress_pcts[t])

        fig = plt.figure(figsize=(22, 9), facecolor="#0d0d0d")
        gs = fig.add_gridspec(3, 3, width_ratios=[1.2, 0.8, 1.3],
                              height_ratios=[3, 0.8, 1],
                              hspace=0.12, wspace=0.12,
                              top=0.92, bottom=0.04, left=0.04, right=0.97)

        # ── LEFT: Activation Heatmap ────────────────────────────────
        ax_heat = fig.add_subplot(gs[0, 0])
        ax_heat.set_facecolor("#111")
        ax_heat.imshow(ep_heatmap, aspect="auto", interpolation="nearest",
                       cmap="inferno", vmin=0, vmax=heatmap_vmax,
                       extent=[0, 100, n - 0.5, -0.5])
        ax_heat.contour(np.linspace(0, 100, n_bins), np.arange(n),
                        golden_heatmap,
                        levels=[heatmap_vmax * 0.3, heatmap_vmax * 0.6],
                        colors=["#66BB6A"], linewidths=0.6, alpha=0.5)
        ax_heat.axvline(pct, color="white", linewidth=1.5, alpha=0.9)
        ax_heat.set_yticks(np.arange(n))
        ax_heat.set_yticklabels(labels, fontsize=4, color="#ccc")
        for tick_label, col in zip(ax_heat.get_yticklabels(), label_colors):
            tick_label.set_color(col)
        ax_heat.tick_params(axis="y", length=0)
        ax_heat.tick_params(axis="x", labelsize=5, colors="#666")
        ax_heat.set_xlabel("Progress (%)", fontsize=5, color="#666")
        ax_heat.set_title("Neuron Activation Heatmap (green = golden pattern)",
                          fontsize=7, color="#aaa", pad=3)
        phase_colors_h = ["#1a237e", "#0d47a1", "#01579b", "#006064", "#004d40", "#1b5e20"]
        for pi, (ps, pe, pname, _) in enumerate(PHASES):
            ax_heat.axvspan(ps, pe, alpha=0.06,
                            color=phase_colors_h[pi % len(phase_colors_h)])

        # ── MIDDLE: Camera RGB + Point Cloud ────────────────────────
        ax_cam = fig.add_subplot(gs[0, 1])
        ax_cam.set_facecolor("#111")
        # Show RGB frame
        rgb_frame = rgbs[t]
        ax_cam.imshow(rgb_frame)
        ax_cam.set_title(f"AgentView  (step {int(steps[t])})", fontsize=8, color="#aaa", pad=3)
        ax_cam.tick_params(labelsize=4, colors="#555")
        for spine in ax_cam.spines.values():
            spine.set_edgecolor("#333")

        # Gripper state from action vector (last dim = gripper cmd)
        grip_cmd = float(actions[t, -1]) if actions.shape[1] >= 7 else 0.0
        if grip_cmd > 0.3:
            grip_txt, grip_col = "GRIPPER: CLOSING", "#FFA726"
        elif grip_cmd < -0.3:
            grip_txt, grip_col = "GRIPPER: OPENING", "#42A5F5"
        else:
            grip_txt, grip_col = f"GRIPPER: {grip_cmd:+.2f}", "#888"
        ax_cam.text(0.5, 0.02, grip_txt, transform=ax_cam.transAxes,
                    fontsize=7, color=grip_col, fontweight="bold",
                    ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="#000", alpha=0.7))

        # Movement direction from action delta
        if actions.shape[1] >= 6:
            dx, dy, dz = float(actions[t, 0]), float(actions[t, 1]), float(actions[t, 2])
            move_mag = (dx**2 + dy**2 + dz**2)**0.5
            if move_mag > 0.005:
                parts = []
                if abs(dx) > 0.003: parts.append(f"{'R' if dx>0 else 'L'}{abs(dx):.3f}")
                if abs(dy) > 0.003: parts.append(f"{'F' if dy>0 else 'B'}{abs(dy):.3f}")
                if abs(dz) > 0.003: parts.append(f"{'U' if dz>0 else 'D'}{abs(dz):.3f}")
                move_txt = "Move: " + " ".join(parts)
            else:
                move_txt = "Move: ~still"
            ax_cam.text(0.5, 0.97, move_txt, transform=ax_cam.transAxes,
                        fontsize=5.5, color="#ccc",
                        ha="center", va="top",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#000", alpha=0.6))

        # ── RIGHT: 32-Neuron bars ───────────────────────────────────
        ax_bars = fig.add_subplot(gs[0, 2])
        ax_bars.set_facecolor("#111")

        y_pos = np.arange(n)
        gold_v = gold_at_t[t] / global_max
        gold_s = std_at_t[t] / global_max
        test_v = test_at_t[t] / global_max

        lo = np.maximum(gold_v - gold_s, 0)
        hi = gold_v + gold_s
        ax_bars.barh(y_pos, hi, height=0.7, color="#1a3a1a", edgecolor="none", zorder=1)
        ax_bars.barh(y_pos, lo, height=0.7, color="#111", edgecolor="none", zorder=2)
        ax_bars.barh(y_pos, gold_v, height=0.15, color="#66BB6A",
                     edgecolor="none", zorder=3, alpha=0.8)

        for i in range(n):
            d = abs(test_at_t[t, i] - gold_at_t[t, i]) / max(std_at_t[t, i], 1e-6)
            if d < 1.0:
                dot_col = "#66BB6A"
            elif d < 2.0:
                dot_col = "#FFA726"
            else:
                dot_col = "#ff4444"
            ax_bars.plot(test_v[i], i, "o", color=dot_col, markersize=4,
                         zorder=5, markeredgecolor="white", markeredgewidth=0.3)

        ax_bars.set_yticks(y_pos)
        ax_bars.set_yticklabels(labels, fontsize=4.5, color="#ccc")
        for tick_label, col in zip(ax_bars.get_yticklabels(), label_colors):
            tick_label.set_color(col)
        ax_bars.tick_params(axis="y", length=0)
        ax_bars.set_xlim(-0.02, 1.2)
        ax_bars.tick_params(axis="x", labelsize=5, colors="#666")
        for spine in ax_bars.spines.values():
            spine.set_edgecolor("#333")
        ax_bars.set_title("Neuron Activity  (band=expected, dot=actual)",
                          fontsize=7, color="#aaa", pad=3)

        # ── MIDDLE ROW: Narration (SAE Feature Extraction) ───────────
        ax_narr = fig.add_subplot(gs[1, :])
        ax_narr.set_facecolor("#111")
        ax_narr.axis("off")

        # Phase detected from SAE feature voting
        phase_name = detected_phases[t]
        is_unknown = (phase_name == "UNKNOWN")
        is_anom = bool(is_anomalous[t])
        anom_score = anomaly_scores[t]
        phase_desc = ""
        for ps, pe, pn, pd in PHASES:
            if pn == phase_name:
                phase_desc = pd
                break
        if is_unknown:
            phase_desc = "No features match any known phase \u2014 possible failure"
        elif is_anom:
            phase_desc += " \u2014 BUT activation pattern deviates from golden"
        conf = phase_confidence[t]
        v_str = vote_strength[t]
        json_phase = _DISPLAY_TO_JSON.get(phase_name, phase_name)

        # ── Read the policy's mind: which features are active ───────
        active_order = np.argsort(test_at_t[t])[::-1]
        thoughts = []
        for i in active_order:
            act = test_at_t[t, i]
            if act < 0.1:
                break
            nid = int(show_nids[i])
            info = neuron_full_info.get(nid, {})
            lbl = info.get("label", f"#{nid}")
            thoughts.append((nid, lbl, act, info))

        # ── Semantic interpretation: what does the policy BELIEVE? ──
        # Group active features by category to derive a belief summary.
        cat_activation = {}     # category → total activation
        cmd_features = []       # action-command neurons
        track_features = []     # state-tracking neurons
        for nid, lbl, act, info in thoughts:
            cat = info.get("category", "unknown")
            cat_activation[cat] = cat_activation.get(cat, 0.0) + act
            lbl_lower = lbl.lower()
            if any(kw in lbl_lower for kw in ["cmd", "close", "action"]):
                cmd_features.append(f"{lbl}={act:.1f}")
            else:
                track_features.append(f"{lbl}={act:.1f}")

        # Dominant belief from strongest *phase-specific* category.
        # Always-on categories (context, multi_phase, transition) fire
        # throughout the task and drown out the actual action signal.
        _ALWAYS_ON = {"context", "multi_phase", "transition"}
        specific_cats = {c: v for c, v in cat_activation.items()
                         if c not in _ALWAYS_ON}
        if specific_cats:
            dom_cat = max(specific_cats, key=specific_cats.get)
            belief_text = _CATEGORY_BELIEF.get(dom_cat, f"in {dom_cat} state")
        elif cat_activation:
            # Only background neurons active — nothing phase-specific
            dom_cat = max(cat_activation, key=cat_activation.get)
            belief_text = "only background tracking \u2014 no clear action"
        else:
            belief_text = "no active features \u2014 no belief"

        # Unexpected features: active but not labelled for this phase
        unexpected = []
        if not is_unknown:
            for nid, lbl, act, info in thoughts:
                if json_phase not in info.get("active_phases", []):
                    cat = info.get("category", "?")
                    unexpected.append(f"#{nid} {lbl}={act:.1f} [{cat}]")

        # Missing features: labelled for this phase but silent
        missing = []
        if not is_unknown:
            for i, nid_raw in enumerate(show_nids):
                nid = int(nid_raw)
                info = neuron_full_info.get(nid, {})
                if json_phase in info.get("active_phases", []):
                    act = test_at_t[t, i]
                    exp = gold_at_t[t, i]
                    if act < exp * 0.2 and exp > 0.5:
                        lbl = info.get("label", f"#{nid}")
                        missing.append(f"#{nid} {lbl} (exp={exp:.1f})")

        # ── Format narration lines ─────────────────────────────────
        if is_unknown:
            conf_word = "UNKNOWN"; conf_col = "#ff1744"
        elif is_anom:
            conf_word = "ANOMALOUS"; conf_col = "#FF6D00"
        elif conf > 0.35:
            conf_word = "CLEAR"; conf_col = "#66BB6A"
        elif conf > 0.25:
            conf_word = "likely"; conf_col = "#81C784"
        elif conf > 0.20:
            conf_word = "uncertain"; conf_col = "#FFA726"
        else:
            conf_word = "CONFUSED"; conf_col = "#FF7043"

        if is_unknown:
            narr_phase = (f"\u2718 UNKNOWN STATE  \u2014  "
                          f"vote_strength={v_str:.2f} < threshold={unknown_threshold:.2f}")
            phase_col = "#ff1744"
        elif is_anom:
            narr_phase = (f"\u26a0 {phase_name} \u2014 ANOMALOUS  "
                          f"(anomaly={anom_score:.1f})  "
                          f"\u2014  Policy believes: {belief_text}")
            phase_col = "#FF6D00"
        else:
            narr_phase = (f"Phase: {phase_name} ({conf_word}, {conf*100:.0f}%)  "
                          f"\u2014  Policy believes: {belief_text}")
            phase_col = "#42A5F5"

        # Line 2: Grouped features — Commands vs Tracking
        cmd_str = "  ".join(cmd_features[:4]) if cmd_features else "(none)"
        trk_str = "  ".join(track_features[:4]) if track_features else "(none)"
        if is_unknown and not thoughts:
            narr_think = "Features: (SILENT \u2014 no features active, policy has no representation)"
        elif is_unknown:
            top_n = thoughts[:6]
            thought_strs = [f"#{nid} {lbl}={act:.1f}" for nid, lbl, act, _ in top_n]
            narr_think = "Features: " + "  |  ".join(thought_strs) + "  [NONE MATCH]"
        else:
            narr_think = (f"Commands: {cmd_str}   |   "
                          f"Tracking: {trk_str}   |   "
                          f"Gripper: {grip_txt.replace('GRIPPER: ', '')}")

        if is_unknown:
            narr_alert = (f"\u26a0 FAILURE: vote_strength={v_str:.2f} — "
                          f"neurons not matching ANY known task pattern")
            alert_col = "#ff1744"        
        elif is_anom:
            narr_alert = (f"\u26a0 ANOMALOUS: pattern deviates from golden demos "
                          f"(z={anom_score:.1f}) \u2014 possible failed action")
            alert_col = "#FF6D00"        
        elif unexpected:
            _unexp_str = " | ".join(unexpected[:3])
            narr_alert = f"\u26a0 Unexpected: {_unexp_str}"
            alert_col = "#FFA726"
        elif missing:
            _miss_str = " | ".join(missing[:3])
            narr_alert = f"\u26a0 Missing: {_miss_str}"
            alert_col = "#FF7043"
        else:
            narr_alert = f"\u2713 All expected features present \u2014 clean {phase_name} state"
            alert_col = "#66BB6A"

        ax_narr.text(0.01, 0.88, narr_phase, transform=ax_narr.transAxes,
                     fontsize=10, color=phase_col, fontweight="bold", va="top",
                     fontfamily="monospace")
        ax_narr.text(0.01, 0.58, narr_think, transform=ax_narr.transAxes,
                     fontsize=7.5, color="#ccc", va="top", fontfamily="monospace")
        ax_narr.text(0.01, 0.28, narr_alert, transform=ax_narr.transAxes,
                     fontsize=8, color=alert_col, va="top", fontfamily="monospace",
                     fontweight="bold")
        if unexpected and missing:
            _miss_extra = " | ".join(missing[:2])
            narr_extra = f"   + Missing: {_miss_extra}"
            ax_narr.text(0.01, 0.05, narr_extra,
                         transform=ax_narr.transAxes,
                         fontsize=6.5, color="#999", va="top", fontfamily="monospace")

        # ── BOTTOM: Phase Confidence Timeline ────────────────────────
        ax_time = fig.add_subplot(gs[2, :])
        ax_time.set_facecolor("#111")
        frames_arr = np.arange(T)

        ax_time.fill_between(frames_arr[:t+1], phase_confidence[:t+1],
                             alpha=0.25, color="#42A5F5")
        ax_time.plot(frames_arr[:t+1], phase_confidence[:t+1],
                     color="#64B5F6", linewidth=1.2)
        ax_time.axhline(0.25, color="#FFA726", linestyle="--", linewidth=0.7, alpha=0.7)
        ax_time.axhline(0.35, color="#66BB6A", linestyle="--", linewidth=0.7, alpha=0.7)
        ax_time.axvline(t, color="white", linewidth=1.5, alpha=0.9)
        ax_time.plot(t, conf, "o", color="white", markersize=6, zorder=10)

        ax_time.set_xlim(0, T - 1)
        ax_time.set_ylim(0, min(max(phase_confidence.max() * 1.2, 0.5), 1.0))
        ax_time.set_xlabel("Frame", fontsize=7, color="#888")
        ax_time.set_ylabel("Phase Confidence", fontsize=7, color="#888")
        ax_time.tick_params(labelsize=5, colors="#666")
        for spine in ax_time.spines.values():
            spine.set_edgecolor("#333")

        # Vote strength track (shows absolute signal — UNKNOWN when low)
        ax_time.fill_between(frames_arr[:t+1], vote_strength[:t+1],
                             alpha=0.12, color="#EF5350")
        ax_time.plot(frames_arr[:t+1], vote_strength[:t+1],
                     color="#EF9A9A", linewidth=0.8, linestyle="--")
        ax_time.axhline(unknown_threshold, color="#ff1744", linestyle=":",
                        linewidth=1.0, alpha=0.8)
        ax_time.text(T - 1, unknown_threshold, " UNKNOWN",
                     fontsize=5, color="#ff1744", va="bottom", ha="right")

        # Anomaly score track (golden deviation, scaled to [0, 1])
        scaled_anom = np.clip(anomaly_scores[:t+1] / 5.0, 0, 1.0)
        ax_time.plot(frames_arr[:t+1], scaled_anom,
                     color="#FF6D00", linewidth=0.8, alpha=0.6)
        scaled_thresh = anomaly_threshold / 5.0
        ax_time.axhline(scaled_thresh, color="#FF6D00", linestyle=":",
                        linewidth=0.8, alpha=0.6)
        ax_time.text(T - 1, scaled_thresh, " ANOMALY",
                     fontsize=5, color="#FF6D00", va="top", ha="right")

        # Anomaly regions (orange shading where pattern deviates)
        for astart, aend in anomaly_runs:
            if astart <= t:
                ae = min(aend, t + 1)
                ax_time.axvspan(astart, ae, alpha=0.18,
                                color="#FF6D00", zorder=0)

        # Score label
        if is_unknown:
            status = "UNKNOWN"; s_col = "#ff1744"
        elif is_anom:
            status = "ANOMALOUS"; s_col = "#FF6D00"
        elif conf > 0.35:
            status = "CLEAR"; s_col = "#66BB6A"
        elif conf > 0.25:
            status = "LIKELY"; s_col = "#81C784"
        elif conf > 0.20:
            status = "UNSURE"; s_col = "#FFA726"
        else:
            status = "CONFUSED"; s_col = "#FF7043"

        ax_time.text(min(t + 2, T - 5), conf + 0.01, f"conf={conf:.0%}",
                     fontsize=7, color=s_col, va="bottom",
                     fontweight="bold", clip_on=True)

        # Phase-colored regions from detected phases (what the policy thinks)
        y_top = min(max(phase_confidence.max() * 1.15, 0.45), 0.98)
        for fstart, fend, rpname in phase_runs:
            ax_time.axvspan(fstart, fend, alpha=0.15,
                            color=_PHASE_COLOR_MAP.get(rpname, "#333"))
            mid = (fstart + fend) / 2
            ax_time.text(mid, y_top, rpname, ha="center", fontsize=5,
                         color="#888", clip_on=True)

        # ── Title ───────────────────────────────────────────────────
        if is_unknown:
            title_col = "#ff1744"
            title_str = (f"Rollout Analysis  --  Frame {t+1}/{T}  --  "
                         f"*** UNKNOWN STATE ***  --  vote_str={v_str:.2f}")
        elif is_anom:
            title_col = "#FF6D00"
            title_str = (f"Rollout Analysis  --  Frame {t+1}/{T}  --  "
                         f"\u26a0 ANOMALOUS: {phase_name}  --  "
                         f"anomaly={anom_score:.1f}  --  pattern mismatch!")
        else:
            title_col = "white"
            title_str = (f"Rollout Analysis  --  Frame {t+1}/{T}  --  "
                         f"Policy thinks: {phase_name}  --  confidence={conf:.0%}  --  {status}")
        fig.suptitle(title_str, fontsize=11, color=title_col, y=0.97)

        # ── Rasterize ──────────────────────────────────────────────
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        buf = buf[:, :, :3].copy()
        frame_images.append(buf)
        plt.close(fig)

        if (t + 1) % 20 == 0 or t == T - 1:
            print(f"  Rendered {t+1}/{T} frames", flush=True)

    # ── Encode with ffmpeg ──────────────────────────────────────────
    H, W, _ = frame_images[0].shape
    stem = pathlib.Path(recording_path).stem
    out_path = output_dir / f"{stem}_analysis.mp4"
    print(f"\nEncoding video: {W}x{H} @ {fps}fps …")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
        "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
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
        print(f"\nVideo saved: {out_path}")
        print(f"   {T} frames, {dur:.1f}s @ {fps}fps")
        print(f"   Play with: xdg-open {out_path}")

    # ── Print summary stats ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Rollout Analysis Summary  (SAE Feature Extraction)")
    print(f"{'='*60}")
    print(f"  Total frames:         {T}")
    print(f"  Steps recorded:       {int(steps[0])} \u2192 {int(steps[-1])}")
    print(f"  Mean confidence:      {phase_confidence.mean():.3f}")
    print(f"  Min vote strength:    {vote_strength.min():.3f} at frame {int(vote_strength.argmin()) + 1}")
    print(f"  Unknown threshold:    {unknown_threshold:.3f} (golden-calibrated)")
    print(f"  Anomaly threshold:    {anomaly_threshold:.1f} (mean z-score)")
    n_unknown_total = sum(1 for dp in detected_phases if dp == "UNKNOWN")
    n_anom_total = int(is_anomalous.sum())
    n_problem_total = n_unknown_total + n_anom_total
    print(f"  UNKNOWN frames:       {n_unknown_total} / {T}"
          f" ({n_unknown_total/T*100:.0f}%)")
    print(f"  ANOMALOUS frames:     {n_anom_total} / {T}"
          f" ({n_anom_total/T*100:.0f}%)")
    print(f"  PROBLEM frames total: {n_problem_total} / {T}"
          f" ({n_problem_total/T*100:.0f}%)")

    # Per-phase breakdown
    print(f"\n  Per-phase feature analysis:")
    for pname in _PHASE_ORDER + ["UNKNOWN"]:
        mask = np.array([dp == pname for dp in detected_phases])
        if mask.sum() > 0:
            avg_conf = phase_confidence[mask].mean()
            min_conf = phase_confidence[mask].min()
            avg_vstr = vote_strength[mask].mean()
            avg_anom = anomaly_scores[mask].mean()
            n_anom_in_phase = int(is_anomalous[mask].sum())
            tag = "  *** FAILURE" if pname == "UNKNOWN" else ""
            if n_anom_in_phase > 0:
                tag += f"  ({n_anom_in_phase} ANOMALOUS)"
            print(f"    {pname:15s}  {mask.sum():3d} frames  "
                  f"avg_conf={avg_conf:.2f}  min_conf={min_conf:.2f}  "
                  f"avg_vote_str={avg_vstr:.2f}  avg_anomaly={avg_anom:.1f}{tag}")

    # UNKNOWN frame analysis
    unknown_mask = np.array([dp == "UNKNOWN" for dp in detected_phases])
    n_unknown = int(unknown_mask.sum())
    if n_unknown > 0:
        print(f"\n  \u26a0 FAILURE DETECTION: {n_unknown} UNKNOWN frames ({n_unknown/T*100:.0f}%)")
        # Find contiguous unknown runs
        unknown_runs = []
        in_run = False
        for tt in range(T):
            if detected_phases[tt] == "UNKNOWN" and not in_run:
                run_start = tt
                in_run = True
            elif detected_phases[tt] != "UNKNOWN" and in_run:
                unknown_runs.append((run_start, tt))
                in_run = False
        if in_run:
            unknown_runs.append((run_start, T))
        for rs, re in unknown_runs[:5]:
            dur = re - rs
            print(f"    frames {rs+1}-{re}: {dur} frames, "
                  f"vote_strength={vote_strength[rs:re].mean():.3f}")
    else:
        print(f"\n  \u2713 No UNKNOWN frames \u2014 policy stayed in recognizable states")

    # ANOMALY analysis
    if n_anom_total > 0:
        print(f"\n  \u26a0 ANOMALY DETECTION: {n_anom_total} anomalous frames ({n_anom_total/T*100:.0f}%)")
        print(f"    Pattern matches a phase but deviates from golden demos.")
        print(f"    Likely indicates failed actions (e.g., missed grasp, wrong trajectory).")
        # Find contiguous anomaly runs
        anom_runs_summary = []
        in_run = False
        for tt in range(T):
            if is_anomalous[tt] and not in_run:
                run_start = tt
                in_run = True
            elif not is_anomalous[tt] and in_run:
                anom_runs_summary.append((run_start, tt))
                in_run = False
        if in_run:
            anom_runs_summary.append((run_start, T))
        for rs, re in anom_runs_summary[:5]:
            dur = re - rs
            avg_a = anomaly_scores[rs:re].mean()
            phase_in_run = detected_phases[rs]
            print(f"    frames {rs+1}-{re}: {dur} frames, "
                  f"phase={phase_in_run}, avg_anomaly={avg_a:.1f}")
    else:
        print(f"\n  \u2713 No anomalous frames \u2014 activations match golden demos")

    # Most confused moment (lowest vote strength)
    worst_t = int(vote_strength.argmin())
    worst_phase = detected_phases[worst_t]
    worst_conf = phase_confidence[worst_t]
    worst_vs = vote_strength[worst_t]
    print(f"\n  Weakest moment: frame {worst_t + 1} \u2014 {worst_phase}")
    print(f"  \u2192 vote_strength = {worst_vs:.3f} (threshold = {unknown_threshold:.3f})")
    print(f"  \u2192 confidence = {worst_conf:.3f}")

    # What the policy was thinking at the most confused moment
    print(f"  \u2192 Active SAE features at that frame:")
    json_phase_worst = _DISPLAY_TO_JSON.get(worst_phase, worst_phase)
    for i in np.argsort(test_at_t[worst_t])[::-1][:8]:
        nid = int(show_nids[i])
        act = test_at_t[worst_t, i]
        if act < 0.01:
            continue
        gold = gold_at_t[worst_t, i]
        info = neuron_full_info.get(nid, {})
        lbl = info.get("label", f"#{nid}")
        expected_here = "YES" if json_phase_worst in info.get("active_phases", []) else "NO"
        print(f"      #{nid} {lbl}: firing={act:.2f}  golden={gold:.2f}"
              f"  expected_in_{worst_phase}={expected_here}")

    # Phase vote breakdown at confused moment
    _pnames = [pn for _, _, pn, _ in PHASES]
    print(f"  \u2192 Phase votes at frame {worst_t + 1}:")
    for pi, pn in enumerate(_pnames):
        v = phase_votes[worst_t, pi]
        marker = " \u25c4" if pn == worst_phase else ""
        print(f"      {pn:15s}  vote={v:.2f}{marker}")

    # ── Phase transition analysis (detect hallucination) ────────────
    # If the policy skips or rushes through a critical phase, it may be
    # hallucinating (e.g., thinks it grasped but didn't).
    print(f"\n  Phase transition analysis:")
    phase_durations = {}
    for fstart, fend, rpname in phase_runs:
        dur = fend - fstart
        if rpname not in phase_durations:
            phase_durations[rpname] = []
        phase_durations[rpname].append((fstart, fend, dur))

    # Expected minimum durations (frames) based on task physics
    _MIN_PHASE_FRAMES = {
        "INIT": 2, "REACHING": 5, "DESCEND+GRASP": 8,
        "LIFT+TILT": 5, "POURING": 8, "RETURNING": 5,
    }

    hallucination_flags = []
    for pname in _PHASE_ORDER:
        runs = phase_durations.get(pname, [])
        total_frames = sum(d for _, _, d in runs)
        n_runs = len(runs)
        min_expected = _MIN_PHASE_FRAMES.get(pname, 3)
        flag = ""
        if total_frames == 0:
            flag = " \u26a0 MISSING (skipped entirely!)"
            hallucination_flags.append(f"{pname} was SKIPPED")
        elif total_frames < min_expected:
            flag = f" \u26a0 SUSPICIOUSLY SHORT (min expected ~{min_expected})"
            hallucination_flags.append(f"{pname} too short ({total_frames}f)")
        elif n_runs > 3:
            flag = f" \u26a0 FRAGMENTED ({n_runs} separate runs)"
        print(f"    {pname:15s}  {total_frames:3d} total frames  "
              f"({n_runs} {'run' if n_runs == 1 else 'runs'}){flag}")

    # Check if phase order makes physical sense
    observed_order = []
    for _, _, rpname in phase_runs:
        if rpname != "UNKNOWN" and (not observed_order or observed_order[-1] != rpname):
            observed_order.append(rpname)

    expected_subsequence = _PHASE_ORDER  # physical order
    # Check for backward jumps (e.g., POURING → REACHING = hallucination)
    backward_jumps = []
    for i in range(1, len(observed_order)):
        curr_idx = _PHASE_ORDER.index(observed_order[i]) if observed_order[i] in _PHASE_ORDER else -1
        prev_idx = _PHASE_ORDER.index(observed_order[i-1]) if observed_order[i-1] in _PHASE_ORDER else -1
        if curr_idx >= 0 and prev_idx >= 0 and curr_idx < prev_idx - 1:
            backward_jumps.append(f"{observed_order[i-1]} \u2192 {observed_order[i]}")

    seq_str = " \u2192 ".join(observed_order)
    print(f"\n    Observed phase sequence: {seq_str}")
    if backward_jumps:
        bj_str = ", ".join(backward_jumps)
        print(f"    \u26a0 BACKWARD JUMPS: {bj_str} (unusual regression)")
        bj_str2 = ", ".join(backward_jumps)
        hallucination_flags.append(f"backward: {bj_str2}")

    # Gripper analysis from action vector
    grip_actions = actions[:, -1] if actions.shape[1] >= 7 else np.zeros(T)
    grip_close_frames = np.sum(grip_actions > 0.3)
    grip_open_frames = np.sum(grip_actions < -0.3)
    print(f"\n    Gripper commands: {grip_close_frames} closing, "
          f"{grip_open_frames} opening, {T - grip_close_frames - grip_open_frames} neutral")

    # Check: did gripper actually close during DESCEND+GRASP?
    grasp_mask = np.array([dp == "DESCEND+GRASP" for dp in detected_phases])
    if grasp_mask.sum() > 0:
        grasp_grip = grip_actions[grasp_mask]
        max_close = grasp_grip.max()
        print(f"    Gripper during DESCEND+GRASP: max_close_cmd={max_close:.2f}")
        if max_close < 0.3:
            print(f"    \u26a0 Gripper NEVER closed during grasp phase!")
            hallucination_flags.append("gripper didn't close during grasp")
    else:
        print(f"    \u26a0 No DESCEND+GRASP detected at all!")

    if hallucination_flags:
        print(f"\n  \u26a0\u26a0\u26a0 HALLUCINATION INDICATORS: {len(hallucination_flags)}")
        for hf in hallucination_flags:
            print(f"      \u2022 {hf}")
        print(f"    The policy may be acting on incorrect internal beliefs.")
        print(f"    Compare camera view with detected phases to verify.")
    else:
        print(f"\n  \u2713 Phase transitions look physically plausible")

    return str(out_path)


def main():
    ap = argparse.ArgumentParser(
        description="Analyze a real-robot rollout recording and produce a diagnostic video"
    )
    ap.add_argument("--recording", type=str, required=True,
                    help="Path to rollout .npz file from franka_flow_rollout_cereal.py")
    ap.add_argument("--golden", type=str,
                    default="/home/franka_deoxys/fr3/golden_pattern/golden_pattern.npz",
                    help="Path to golden_pattern.npz")
    ap.add_argument("--neuron_labels", type=str,
                    default="/home/franka_deoxys/fr3/neuron_phase_labels.json",
                    help="Path to neuron_phase_labels.json")
    ap.add_argument("--output", type=str, default="rollout_analysis",
                    help="Output directory for video")
    ap.add_argument("--fps", type=int, default=10,
                    help="Video framerate")
    args = ap.parse_args()

    render_video(
        recording_path=args.recording,
        golden_path=args.golden,
        label_path=args.neuron_labels,
        output_dir=args.output,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
