#!/usr/bin/env python3
"""
Extensive phase-aware neuron analysis for SAE interpretability.

Instead of correlating each neuron globally, we:
1. Segment the activation profile into task phases
2. Compute per-phase correlations with state/action
3. Identify each neuron's ROLE in each phase (not just best global match)
4. Cluster neurons by temporal profile similarity
5. Detect neurons that encode transitions between phases
6. Output corrected neuron labels for the video mode

Usage:
    python analyze_neuron_phases.py \
        --golden golden_pattern/golden_pattern.npz \
        --zarr /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr
"""

import argparse
import json
import numpy as np
import zarr
from collections import defaultdict

# ─── Layout ────────────────────────────────────────────────────────────────
STATE_NAMES = {
    0: "q0_shoulder", 1: "q1_shoulder", 2: "q2_elbow", 3: "q3_elbow",
    4: "q4_wrist", 5: "q5_wrist", 6: "q6_wrist",
    7: "ee_x", 8: "ee_y", 9: "ee_z",
    10: "rot00", 11: "rot01", 12: "rot02",
    13: "rot10", 14: "rot11", 15: "rot12",
    16: "rot20", 17: "rot21", 18: "rot22",
    19: "grip_L", 20: "grip_R",
}

ACTION_NAMES = {
    0: "dx", 1: "dy", 2: "dz",
    3: "d_roll", 4: "d_pitch", 5: "d_yaw", 6: "grip_cmd",
}

# Semantic groups for state dims
STATE_GROUPS = {
    "joint": [0, 1, 2, 3, 4, 5, 6],
    "ee_pos": [7, 8, 9],
    "ee_rot": [10, 11, 12, 13, 14, 15, 16, 17, 18],
    "gripper": [19, 20],
}

ACTION_GROUPS = {
    "translation": [0, 1, 2],
    "rotation": [3, 4, 5],
    "gripper": [6],
}

# Task phases (percentage of trajectory)
PHASES = [
    (0,  8,  "INIT",          "stationary at start"),
    (8,  22, "REACHING",      "moving toward cereal box"),
    (22, 38, "DESCEND_GRASP", "lowering hand and grasping"),
    (38, 55, "LIFT_TILT",     "lifting box and tilting"),
    (55, 80, "POURING",       "approaching red plate and tilting"),
    (80, 99, "RETURNING",     "shaking cereal out, finishing task"),
]


def safe_corr(a, b):
    """Pearson correlation that handles constant arrays."""
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    return 0.0 if np.isnan(c) else c


def compute_phase_correlations(mean_pat, avg_state, avg_action, top_nids, n_bins):
    """
    For each neuron × phase, compute correlation with every state and action dim.
    Returns: dict[nid] → list of phase_info dicts
    """
    results = {}
    
    for nid in top_nids:
        neuron_profile = mean_pat[:, nid]
        phase_info_list = []
        
        for p_start, p_end, p_name, p_desc in PHASES:
            si = int(p_start / 100 * n_bins)
            ei = int(p_end / 100 * n_bins)
            if ei <= si + 2:
                continue
            
            seg = neuron_profile[si:ei]
            
            # Phase-local statistics
            seg_mean = float(np.mean(seg))
            seg_max = float(np.max(seg))
            seg_std = float(np.std(seg))
            
            # Trend within phase (is it rising, falling, flat?)
            if len(seg) >= 3:
                trend = float(np.polyfit(np.arange(len(seg)), seg, 1)[0])
            else:
                trend = 0.0
            
            # Correlations with each state dim in this phase window
            state_corrs = {}
            for d in range(avg_state.shape[1]):
                state_seg = avg_state[si:ei, d]
                r = safe_corr(seg, state_seg)
                state_corrs[d] = r
            
            # Correlations with each action dim
            action_corrs = {}
            for d in range(avg_action.shape[1]):
                action_seg = avg_action[si:ei, d]
                r = safe_corr(seg, action_seg)
                action_corrs[d] = r
            
            # Best correlated state/action
            best_s_dim = max(state_corrs, key=lambda d: abs(state_corrs[d]))
            best_a_dim = max(action_corrs, key=lambda d: abs(action_corrs[d]))
            
            # Top 3 state correlations
            sorted_s = sorted(state_corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
            sorted_a = sorted(action_corrs.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
            
            phase_info_list.append({
                "phase": p_name,
                "phase_desc": p_desc,
                "range": (p_start, p_end),
                "activation_mean": seg_mean,
                "activation_max": seg_max,
                "activation_std": seg_std,
                "trend": trend,  # positive = rising, negative = falling
                "best_state_dim": best_s_dim,
                "best_state_corr": state_corrs[best_s_dim],
                "best_action_dim": best_a_dim, 
                "best_action_corr": action_corrs[best_a_dim],
                "top3_state": [(d, r) for d, r in sorted_s],
                "top3_action": [(d, r) for d, r in sorted_a],
            })
        
        results[int(nid)] = phase_info_list
    
    return results


def classify_neuron_by_phases(nid, phase_infos, mean_pat, n_bins):
    """
    Determine a neuron's primary role based on WHEN and HOW it activates.
    
    Returns:
        label (str): human-readable label
        category (str): category for coloring
        explanation (str): detailed explanation
        active_phases (list): which phases the neuron is most active in
    """
    profile = mean_pat[:, nid]
    total_activation = np.sum(profile)
    
    # Find in which phases this neuron concentrates its activation
    phase_activations = []
    for pi in phase_infos:
        si = int(pi["range"][0] / 100 * n_bins)
        ei = int(pi["range"][1] / 100 * n_bins)
        phase_act = np.sum(profile[si:ei])
        frac = phase_act / max(total_activation, 1e-8)
        phase_activations.append((pi["phase"], frac, pi))
    
    # Sort by activation fraction
    phase_activations.sort(key=lambda x: x[1], reverse=True)
    
    # Primary and secondary phases
    primary_phase = phase_activations[0][0]
    primary_frac = phase_activations[0][1]
    primary_info = phase_activations[0][2]
    
    secondary_phase = phase_activations[1][0] if len(phase_activations) > 1 else None
    secondary_frac = phase_activations[1][1] if len(phase_activations) > 1 else 0
    secondary_info = phase_activations[1][2] if len(phase_activations) > 1 else None
    
    # Determine if neuron is phase-specific or broadly active
    is_specific = primary_frac > 0.4  # >40% in one phase = specific
    is_broad = primary_frac < 0.25    # <25% in any phase = broadly active
    is_transition = (secondary_frac > 0.3 and primary_frac < 0.45)  # spans 2 phases
    
    # Peak location
    peak_bin = np.argmax(profile)
    peak_pct = peak_bin / n_bins * 100
    
    # Activation onset and offset (where it crosses 20% of max)
    threshold = 0.2 * np.max(profile)
    onset = 0
    offset = n_bins - 1
    for i in range(n_bins):
        if profile[i] > threshold:
            onset = i
            break
    for i in range(n_bins - 1, -1, -1):
        if profile[i] > threshold:
            offset = i
            break
    onset_pct = onset / n_bins * 100
    offset_pct = offset / n_bins * 100
    active_span = offset_pct - onset_pct
    
    # ── Classification Logic ──────────────────────────────────────────
    
    # 1) Broadly active neurons (context/global neurons)
    if is_broad and active_span > 60:
        # Check if it tracks one thing consistently
        # Use global correlation as it's broadly active
        best_s = max(primary_info["top3_state"], key=lambda x: abs(x[1]))
        if abs(best_s[1]) > 0.7:
            sname = STATE_NAMES.get(best_s[0], f"s{best_s[0]}")
            return (
                f"global {sname} track",
                "context",
                f"Active {onset_pct:.0f}-{offset_pct:.0f}%, broadly tracks {sname} (r={best_s[1]:.2f})",
                [p[0] for p in phase_activations if p[1] > 0.1]
            )
        else:
            return (
                "global context",
                "context",
                f"Active {onset_pct:.0f}-{offset_pct:.0f}%, no strong single-dim correlation",
                [p[0] for p in phase_activations if p[1] > 0.1]
            )
    
    # 2) Transition neurons (active across 2 adjacent phases)
    if is_transition:
        p1_info = primary_info
        p2_info = secondary_info
        # What changes during this transition?
        best_s = max(p1_info["top3_state"] + p2_info["top3_state"], key=lambda x: abs(x[1]))
        best_a = max(p1_info["top3_action"] + p2_info["top3_action"], key=lambda x: abs(x[1]))
        
        sname = STATE_NAMES.get(best_s[0], f"s{best_s[0]}")
        aname = ACTION_NAMES.get(best_a[0], f"a{best_a[0]}")
        
        if abs(best_a[1]) > abs(best_s[1]) and abs(best_a[1]) > 0.5:
            return (
                f"{primary_phase}→{secondary_phase} {aname}",
                "transition",
                f"Transition {primary_phase}→{secondary_phase}, corr with {aname} (r={best_a[1]:.2f})",
                [primary_phase, secondary_phase]
            )
        elif abs(best_s[1]) > 0.5:
            return (
                f"{primary_phase}→{secondary_phase} {sname}",
                "transition",
                f"Transition {primary_phase}→{secondary_phase}, tracks {sname} (r={best_s[1]:.2f})",
                [primary_phase, secondary_phase]
            )
        else:
            return (
                f"{primary_phase}→{secondary_phase}",
                "transition",
                f"Transition neuron between {primary_phase} and {secondary_phase}",
                [primary_phase, secondary_phase]
            )
    
    # 3) Phase-specific neurons
    if is_specific:
        pi = primary_info
        
        best_s_dim = pi["best_state_dim"]
        best_s_r = pi["best_state_corr"]
        best_a_dim = pi["best_action_dim"]
        best_a_r = pi["best_action_corr"]
        
        sname = STATE_NAMES.get(best_s_dim, f"s{best_s_dim}")
        aname = ACTION_NAMES.get(best_a_dim, f"a{best_a_dim}")
        trend = pi["trend"]
        
        # Determine what's happening in this specific phase
        phase = primary_phase
        
        # Use PHASE-SPECIFIC semantics
        if phase == "INIT":
            if abs(best_s_r) > 0.5:
                return (f"init {sname}", "init", f"Init phase, tracks {sname} (r={best_s_r:.2f})", ["INIT"])
            return ("init posture", "init", "Active during initialization", ["INIT"])
        
        elif phase == "REACHING":
            if best_s_dim in (7, 8, 9) and abs(best_s_r) > 0.5:
                direction = "approach" if best_s_r < 0 else "retreat"
                return (f"reaching {sname}", "reaching", 
                        f"Reaching: {direction} motion in {sname} (r={best_s_r:.2f})", ["REACHING"])
            if abs(best_a_r) > 0.5:
                return (f"reach cmd {aname}", "reaching",
                        f"Reaching: action {aname} (r={best_a_r:.2f})", ["REACHING"])
            return ("reaching", "reaching", "Active during reaching phase", ["REACHING"])
        
        elif phase == "DESCEND_GRASP":
            if best_s_dim in (19, 20) and abs(best_s_r) > 0.4:
                return ("grasp close", "grasping",
                        f"Grasp phase: correlates with {sname} (r={best_s_r:.2f})", ["DESCEND_GRASP"])
            if best_s_dim == 9 and abs(best_s_r) > 0.5:
                return ("descend z", "grasping",
                        f"Descending: ee_z (r={best_s_r:.2f})", ["DESCEND_GRASP"])
            if abs(best_a_r) > 0.5 and best_a_dim == 6:
                return ("grip action", "grasping",
                        f"Grip command (r={best_a_r:.2f})", ["DESCEND_GRASP"])
            if abs(best_a_r) > 0.5:
                return (f"grasp {aname}", "grasping",
                        f"Grasp phase: {aname} (r={best_a_r:.2f})", ["DESCEND_GRASP"])
            return ("descend+grasp", "grasping", "Active during descend/grasp", ["DESCEND_GRASP"])
        
        elif phase == "LIFT_TILT":
            # This is the critical phase that was getting mislabeled!
            # Check for multiple simultaneous correlations
            top_s = sorted(pi["top3_state"], key=lambda x: abs(x[1]), reverse=True)
            top_a = sorted(pi["top3_action"], key=lambda x: abs(x[1]), reverse=True)
            
            # Is it tracking lift (ee_z up)?
            z_corr = 0
            for d, r in pi["top3_state"]:
                if d == 9:
                    z_corr = r
            
            # Is it tracking tilt (rotation)?
            rot_corr_max = 0
            rot_dim = -1
            for d, r in pi["top3_state"]:
                if 10 <= d <= 18 and abs(r) > abs(rot_corr_max):
                    rot_corr_max = r
                    rot_dim = d
            
            if abs(z_corr) > 0.5 and abs(rot_corr_max) > 0.5:
                return ("lift+tilt", "manipulation",
                        f"Lift+Tilt: ee_z(r={z_corr:.2f}) + rot(r={rot_corr_max:.2f})", ["LIFT_TILT"])
            elif abs(z_corr) > 0.5:
                direction = "lifting" if z_corr > 0 else "lowering"
                return (f"{direction}", "manipulation",
                        f"Lift phase: ee_z (r={z_corr:.2f})", ["LIFT_TILT"])
            elif abs(rot_corr_max) > 0.5:
                return ("tilt orient", "manipulation",
                        f"Tilt: rotation dim {rot_dim} (r={rot_corr_max:.2f})", ["LIFT_TILT"])
            elif abs(best_a_r) > 0.4:
                return (f"lift cmd {aname}", "manipulation",
                        f"Lift phase: action {aname} (r={best_a_r:.2f})", ["LIFT_TILT"])
            return ("lift+tilt", "manipulation", "Active during lift/tilt", ["LIFT_TILT"])
        
        elif phase == "POURING":
            # Also critical — was being mislabeled as "wrist orient"
            top_s = sorted(pi["top3_state"], key=lambda x: abs(x[1]), reverse=True)
            
            # Check for grip maintenance
            grip_corr = 0
            for d, r in pi["top3_state"]:
                if d in (19, 20):
                    grip_corr = max(abs(r), abs(grip_corr))
            
            # Check for rotation (pouring angle)
            pour_rot_corr = 0
            pour_rot_dim = -1
            for d, r in pi["top3_state"]:
                if 10 <= d <= 18 and abs(r) > abs(pour_rot_corr):
                    pour_rot_corr = r
                    pour_rot_dim = d
            
            # Check for position stability/movement
            pos_corr = 0
            pos_dim = -1
            for d, r in pi["top3_state"]:
                if 7 <= d <= 9 and abs(r) > abs(pos_corr):
                    pos_corr = r
                    pos_dim = d
            
            if abs(pour_rot_corr) > 0.5:
                return ("pour angle", "pouring",
                        f"Pour: tracking pour angle rot{pour_rot_dim-10} (r={pour_rot_corr:.2f})", ["POURING"])
            elif abs(pos_corr) > 0.5:
                pname = STATE_NAMES.get(pos_dim, f"s{pos_dim}")
                return (f"pour position {pname}", "pouring",
                        f"Pour: tracking position {pname} (r={pos_corr:.2f})", ["POURING"])
            elif grip_corr > 0.4:
                return ("grip hold", "pouring",
                        f"Pour: maintaining grip (r={grip_corr:.2f})", ["POURING"])
            elif abs(best_a_r) > 0.4:
                return (f"pour cmd {aname}", "pouring",
                        f"Pour: action {aname} (r={best_a_r:.2f})", ["POURING"])
            return ("pouring", "pouring", "Active during pouring", ["POURING"])
        
        elif phase == "RETURNING":
            if best_s_dim in (7, 8, 9) and abs(best_s_r) > 0.5:
                return (f"shake {sname}", "returning",
                        f"Shaking/finish: tracking {sname} (r={best_s_r:.2f})", ["RETURNING"])
            if abs(best_a_r) > 0.5:
                return (f"shake cmd {aname}", "returning",
                        f"Shaking/finish: action {aname} (r={best_a_r:.2f})", ["RETURNING"])
            return ("shaking+finish", "returning", "Active during shaking/finishing", ["RETURNING"])
    
    # 4) Multi-phase neurons (active in multiple phases but not truly broad)
    active_phases = [p[0] for p in phase_activations if p[1] > 0.15]
    
    # Find dominant correlation across active phases
    all_s_corrs = defaultdict(list)
    all_a_corrs = defaultdict(list)
    for _, frac, pi in phase_activations:
        if frac > 0.15:
            for d, r in pi["top3_state"]:
                all_s_corrs[d].append(r)
            for d, r in pi["top3_action"]:
                all_a_corrs[d].append(r)
    
    # Best avg correlation across active phases
    best_s_avg = 0
    best_s_dim_multi = 0
    for d, rs in all_s_corrs.items():
        avg_r = np.mean([abs(r) for r in rs])
        if avg_r > best_s_avg:
            best_s_avg = avg_r
            best_s_dim_multi = d
    
    best_a_avg = 0
    best_a_dim_multi = 0
    for d, rs in all_a_corrs.items():
        avg_r = np.mean([abs(r) for r in rs])
        if avg_r > best_a_avg:
            best_a_avg = avg_r
            best_a_dim_multi = d
    
    sname = STATE_NAMES.get(best_s_dim_multi, f"s{best_s_dim_multi}")
    aname = ACTION_NAMES.get(best_a_dim_multi, f"a{best_a_dim_multi}")
    
    phases_str = "+".join(active_phases[:2])
    
    if best_s_avg > 0.5:
        return (f"{phases_str} {sname}", "multi_phase",
                f"Multi-phase ({phases_str}): tracks {sname} (avg|r|={best_s_avg:.2f})",
                active_phases)
    elif best_a_avg > 0.5:
        return (f"{phases_str} {aname}", "multi_phase",
                f"Multi-phase ({phases_str}): tracks {aname} (avg|r|={best_a_avg:.2f})",
                active_phases)
    else:
        return (f"{phases_str} mixed", "multi_phase",
                f"Multi-phase ({phases_str}): mixed signal",
                active_phases)


def cluster_neurons_by_profile(mean_pat, top_nids, n_bins):
    """
    Cluster neurons based on temporal activation profile similarity using correlation distance.
    """
    profiles = []
    for nid in top_nids:
        p = mean_pat[:, nid]
        # Normalize to unit variance
        if np.std(p) > 1e-8:
            p = (p - np.mean(p)) / np.std(p)
        profiles.append(p)
    profiles = np.array(profiles)
    
    n = len(top_nids)
    # Correlation distance matrix
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            r = safe_corr(profiles[i], profiles[j])
            d = 1 - r  # correlation distance
            dist_matrix[i, j] = d
            dist_matrix[j, i] = d
    
    # Simple agglomerative clustering (no scipy needed)
    # Assign each neuron to a cluster based on its most similar neighbor
    threshold = 0.3  # correlation > 0.7 = same cluster
    
    clusters = list(range(n))  # initially each in own cluster
    
    for i in range(n):
        for j in range(i + 1, n):
            if dist_matrix[i, j] < threshold:
                # Merge clusters
                old_cluster = clusters[j]
                new_cluster = clusters[i]
                for k in range(n):
                    if clusters[k] == old_cluster:
                        clusters[k] = new_cluster
    
    # Build cluster groups
    cluster_groups = defaultdict(list)
    for idx, cl in enumerate(clusters):
        cluster_groups[cl].append(int(top_nids[idx]))
    
    return dict(cluster_groups)


def compute_episode_variance(mean_pat, std_pat, top_nids, n_bins):
    """
    Compute how variable each neuron is across episodes, per phase.
    High variance = less reliable as an interpretive signal.
    """
    results = {}
    for nid in top_nids:
        profile_mean = mean_pat[:, nid]
        profile_std = std_pat[:, nid]
        
        phase_reliability = {}
        for p_start, p_end, p_name, _ in PHASES:
            si = int(p_start / 100 * n_bins)
            ei = int(p_end / 100 * n_bins)
            seg_mean = profile_mean[si:ei]
            seg_std = profile_std[si:ei]
            
            # Coefficient of variation (lower = more reliable)
            cv = np.mean(seg_std) / (np.mean(seg_mean) + 1e-8)
            phase_reliability[p_name] = float(cv)
        
        results[int(nid)] = phase_reliability
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", required=True)
    parser.add_argument("--zarr", required=True)
    parser.add_argument("--top_n", type=int, default=32)
    parser.add_argument("--output", default="neuron_phase_labels.json")
    args = parser.parse_args()

    print("=" * 70)
    print("EXTENSIVE PHASE-AWARE NEURON ANALYSIS")
    print("=" * 70)
    
    # Load golden pattern
    gp = np.load(args.golden)
    mean_pat = gp["mean"]
    std_pat  = gp["std"]
    top_nids = gp["top_neuron_ids"][:args.top_n]
    n_bins   = int(gp["n_bins"])
    
    # Load state/action data
    z = zarr.open(args.zarr, mode="r")
    states  = z["data"]["state"][:]
    actions = z["data"]["action"][:]
    ep_ends = z["meta"]["episode_ends"][:]
    ep_starts = np.concatenate([[0], ep_ends[:-1]])
    n_eps = len(ep_ends)
    
    print(f"\nData: {n_eps} episodes, state={states.shape[1]}d, action={actions.shape[1]}d")
    print(f"Golden pattern: {n_bins} bins, analyzing top {len(top_nids)} neurons")
    print(f"Neurons: {list(top_nids)}")
    
    # Resample state/action
    state_bins  = np.zeros((n_eps, n_bins, states.shape[1]))
    action_bins = np.zeros((n_eps, n_bins, actions.shape[1]))
    for ep in range(n_eps):
        s, e = int(ep_starts[ep]), int(ep_ends[ep])
        Tep = e - s
        src = np.linspace(0, 1, Tep)
        dst = np.linspace(0, 1, n_bins)
        for d in range(states.shape[1]):
            state_bins[ep, :, d] = np.interp(dst, src, states[s:e, d])
        for d in range(actions.shape[1]):
            action_bins[ep, :, d] = np.interp(dst, src, actions[s:e, d])
    avg_state  = state_bins.mean(axis=0)  # (n_bins, 21)
    avg_action = action_bins.mean(axis=0)  # (n_bins, 7)
    
    # ── 1) Phase-specific correlations ────────────────────────────────
    print("\n" + "─" * 60)
    print("1. PHASE-SPECIFIC CORRELATIONS")
    print("─" * 60)
    
    phase_corrs = compute_phase_correlations(mean_pat, avg_state, avg_action, top_nids, n_bins)
    
    # ── 2) Phase-aware classification ──────────────────────────────────
    print("\n" + "─" * 60)
    print("2. PHASE-AWARE NEURON CLASSIFICATION")
    print("─" * 60)
    
    neuron_labels = {}
    
    for nid in top_nids:
        label, category, explanation, active_phases = classify_neuron_by_phases(
            nid, phase_corrs[int(nid)], mean_pat, n_bins
        )
        neuron_labels[int(nid)] = {
            "label": label,
            "category": category,
            "explanation": explanation,
            "active_phases": active_phases,
        }
        print(f"\n  Neuron #{nid:4d}:")
        print(f"    Label:    {label}")
        print(f"    Category: {category}")
        print(f"    Active:   {', '.join(active_phases)}")
        print(f"    Detail:   {explanation}")
    
    # ── 3) Temporal profile clustering ─────────────────────────────────
    print("\n" + "─" * 60)
    print("3. TEMPORAL PROFILE CLUSTERS")
    print("─" * 60)
    
    clusters = cluster_neurons_by_profile(mean_pat, top_nids, n_bins)
    
    cluster_info = {}
    for cl_id, members in sorted(clusters.items()):
        if len(members) < 2:
            continue
        # Determine cluster role based on member labels
        member_labels = [neuron_labels[m]["label"] for m in members if m in neuron_labels]
        member_cats = [neuron_labels[m]["category"] for m in members if m in neuron_labels]
        dominant_cat = max(set(member_cats), key=member_cats.count) if member_cats else "unknown"
        
        cluster_info[cl_id] = {
            "members": members,
            "dominant_category": dominant_cat,
            "labels": member_labels,
        }
        print(f"\n  Cluster {cl_id} ({dominant_cat}):")
        for m in members:
            lbl = neuron_labels.get(m, {}).get("label", "?")
            print(f"    #{m}: {lbl}")
    
    # ── 4) Per-phase reliability ───────────────────────────────────────
    print("\n" + "─" * 60)
    print("4. PER-PHASE RELIABILITY (lower CoV = more reliable)")
    print("─" * 60)
    
    reliability = compute_episode_variance(mean_pat, std_pat, top_nids, n_bins)
    
    # Find which neurons are unreliable in which phases
    unreliable = []
    for nid in top_nids:
        rel = reliability[int(nid)]
        for phase, cv in rel.items():
            if cv > 2.0:  # Very high variance
                unreliable.append((int(nid), phase, cv))
    
    if unreliable:
        print("\n  ⚠ High-variance neurons (CoV > 2.0):")
        for nid, phase, cv in sorted(unreliable, key=lambda x: x[2], reverse=True):
            lbl = neuron_labels.get(nid, {}).get("label", "?")
            print(f"    #{nid} ({lbl}) in {phase}: CoV={cv:.2f}")
    else:
        print("  ✓ All neurons have reasonable reliability across phases.")
    
    # ── 5) Phase-by-phase detailed breakdown ──────────────────────────
    print("\n" + "─" * 60)
    print("5. PHASE-BY-PHASE NEURON ACTIVITY SUMMARY")
    print("─" * 60)
    
    for p_start, p_end, p_name, p_desc in PHASES:
        print(f"\n  ={'='*50}")
        print(f"  {p_name} ({p_start}%-{p_end}%): {p_desc}")
        print(f"  ={'='*50}")
        
        # Find neurons most active in this phase
        phase_acts = []
        for nid in top_nids:
            profile = mean_pat[:, nid]
            si = int(p_start / 100 * n_bins)
            ei = int(p_end / 100 * n_bins)
            act = np.mean(profile[si:ei])
            phase_acts.append((int(nid), act))
        
        phase_acts.sort(key=lambda x: x[1], reverse=True)
        
        top_5 = phase_acts[:5]
        for rank, (nid, act) in enumerate(top_5, 1):
            info = neuron_labels.get(nid, {})
            lbl = info.get("label", "?")
            cat = info.get("category", "?")
            expl = info.get("explanation", "")
            
            # Get phase-specific correlation info
            pinfo = None
            for pi in phase_corrs.get(nid, []):
                if pi["phase"] == p_name:
                    pinfo = pi
                    break
            
            s_detail = ""
            a_detail = ""
            if pinfo:
                for d, r in pinfo["top3_state"]:
                    if abs(r) > 0.3:
                        s_detail += f"  {STATE_NAMES.get(d, f's{d}')}(r={r:.2f})"
                for d, r in pinfo["top3_action"]:
                    if abs(r) > 0.3:
                        a_detail += f"  {ACTION_NAMES.get(d, f'a{d}')}(r={r:.2f})"
            
            print(f"    #{rank} Neuron #{nid}: act={act:.3f}  [{cat}] {lbl}")
            if s_detail:
                print(f"       State corr:{s_detail}")
            if a_detail:
                print(f"       Action corr:{a_detail}")
    
    # ── 6) Identify problematic mid/late phase labels ─────────────────
    print("\n" + "─" * 60)
    print("6. LABEL QUALITY CHECK — EARLY vs LATE PHASES")
    print("─" * 60)
    
    early_phases = {"INIT", "REACHING", "DESCEND_GRASP"}
    late_phases = {"LIFT_TILT", "POURING", "RETURNING"}
    
    early_neurons = []
    late_neurons = []
    for nid in top_nids:
        info = neuron_labels.get(int(nid), {})
        aps = set(info.get("active_phases", []))
        if aps & early_phases and not (aps & late_phases):
            early_neurons.append(int(nid))
        elif aps & late_phases and not (aps & early_phases):
            late_neurons.append(int(nid))
    
    print(f"\n  Early-only neurons ({len(early_neurons)}): {early_neurons}")
    print(f"  Late-only neurons ({len(late_neurons)}): {late_neurons}")
    print(f"  Mixed neurons: {[int(n) for n in top_nids if int(n) not in early_neurons and int(n) not in late_neurons]}")
    
    # For late neurons, print detailed phase correlations
    print(f"\n  Detailed late-phase neuron analysis:")
    for nid in late_neurons:
        info = neuron_labels.get(nid, {})
        print(f"\n    #{nid}: {info.get('label', '?')} [{info.get('category', '?')}]")
        for pi in phase_corrs.get(nid, []):
            phase = pi["phase"]
            if phase in late_phases:
                print(f"      {phase}: mean_act={pi['activation_mean']:.3f}, trend={pi['trend']:.4f}")
                for d, r in pi["top3_state"]:
                    print(f"        State: {STATE_NAMES.get(d, f's{d}')} r={r:.3f}")
                for d, r in pi["top3_action"]:
                    print(f"        Action: {ACTION_NAMES.get(d, f'a{d}')} r={r:.3f}")
    
    # ── 7) Save results ───────────────────────────────────────────────
    output = {
        "top_neuron_ids": [int(n) for n in top_nids],
        "neuron_labels": {str(k): v for k, v in neuron_labels.items()},
        "clusters": {str(k): v for k, v in cluster_info.items()},
        "reliability": {str(k): v for k, v in reliability.items()},
        "phases": [{"start": s, "end": e, "name": n, "desc": d} for s, e, n, d in PHASES],
    }
    
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Results saved to {args.output}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
