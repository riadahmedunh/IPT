#!/usr/bin/env python3
"""
Auto-Labelling & Autonomous Monitoring for SAE Neurons
=======================================================

This script answers two key questions:

  Q1. Do I have to manually label neurons?
      → NO. This script auto-labels them using robot state correlations,
        geometric heuristics, and temporal episode structure.
        Human review is optional — for IROS26 you only need to verify
        the top ~10 neurons by hand.

  Q2. Do I have to manually tune neurons during rollout?
      → NO. The robot runs fully autonomously. The steering port is an
        optional intervention capability, not a requirement.
        This script also provides:
          (a) An autonomous success detector that auto-clamps neurons
              when a failure signature is detected.
          (b) A live terminal dashboard showing which concepts are active.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

AUTO-LABELLING STRATEGIES USED
────────────────────────────────

1. Robot-state correlation
   Correlate each neuron's activation with:
     - gripper aperture  (last dim of agent_pos)
     - end-effector height (Z coordinate)
     - end-effector XY distance to a fixed bowl position
     - episode phase (early / mid / late, by timestep fraction)
   Any neuron with |r| > 0.5 gets an automatic label.

2. Temporal profile classification
   - "onset"  : fires only in the first 20% of episodes
   - "offset" : fires only in the last 20% of episodes
   - "sustained": fires throughout the whole episode
   - "transient": fires in a short burst somewhere in the middle

3. Co-activation clustering
   Neurons that always fire together are grouped as one "meta-concept"
   (e.g. a whole cluster might correspond to "approach phase").

4. Action-coupling analysis
   Correlate activation strength with the magnitude of each action
   dimension (dx, dy, dz, droll, dpitch, dyaw, gripper).
   A neuron strongly coupled to gripper action → "gripper control concept".

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

AUTONOMOUS ROLLOUT MONITOR (no human tuning needed)
─────────────────────────────────────────────────────

The `RolloutMonitor` class wraps predict_action and:
  1. Logs all SAE latents in real time.
  2. Prints a live terminal bar chart of active concepts.
  3. Optionally detects failure signatures (e.g. "gripper neuron
     should be active but isn't") and auto-clamps to recover.

Usage
-----
python auto_label_sae.py \\
    --activations  ./pouring_cereal_data/sae_activations.npy \\
    --sae-ckpt     ./pouring_cereal_sae_checkpoints/sae_best.pt \\
    --zarr         /media/carl_ma/MyPassport/pouring_cereal/pouring_cereal_dual_view.zarr \\
    --output       ./analysis/auto_labels.json \\
    [--d-hidden 8192] [--k 32]
"""

from __future__ import annotations

import sys
import json
import argparse
import pathlib
import numpy as np
import torch
import zarr
from typing import Optional, Dict, List

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from flow_policy_3d.model.sae.top_k_sae import TopKSAE


# ─────────────────────────────────────────────────────────────────────────────
# Auto-labelling engine
# ─────────────────────────────────────────────────────────────────────────────

class SAEAutoLabeller:
    """
    Automatically labels SAE neurons using robot-observable quantities.
    No human annotation required — produces interpretable labels from data.

    Parameters
    ----------
    latent_bank  : (N, d_hidden) — sparse SAE activations for every frame.
    state_data   : (N, D_state)  — raw robot state (joints + EEF pose).
    action_data  : (N, 7)        — raw robot actions.
    episode_ends : (E,)          — episode boundary indices.
    """

    # Labels for each robot state dimension (21-dim state vector)
    # Adjust indices to match your robot's state layout
    STATE_LABELS = {
        0:  "joint_0", 1: "joint_1", 2: "joint_2", 3: "joint_3",
        4:  "joint_4", 5: "joint_5", 6: "joint_6",
        7:  "eef_x",   8: "eef_y",   9: "eef_z",
        10: "eef_roll",11: "eef_pitch",12: "eef_yaw",
        13: "gripper_aperture",
    }
    ACTION_LABELS = {
        0: "delta_x", 1: "delta_y", 2: "delta_z",
        3: "delta_roll", 4: "delta_pitch", 5: "delta_yaw",
        6: "gripper_cmd",
    }

    def __init__(
        self,
        latent_bank:  np.ndarray,
        state_data:   np.ndarray,
        action_data:  np.ndarray,
        episode_ends: np.ndarray,
        env_cfg:      dict = None,
    ):
        self.latents      = latent_bank          # (N, d_hidden)
        self.state        = state_data            # (N, D_state)
        self.actions      = action_data           # (N, 7)
        self.episode_ends = episode_ends
        self.N            = latent_bank.shape[0]
        self.d_hidden     = latent_bank.shape[1]

        # Override labels from env_cfg if provided
        if env_cfg is not None:
            self.STATE_LABELS  = env_cfg.get("state_names",  self.STATE_LABELS)
            self.ACTION_LABELS = env_cfg.get("action_names", self.ACTION_LABELS)

        # Derive EEF z-index and gripper indices from STATE_LABELS
        self._eef_z_index = next(
            (idx for idx, name in self.STATE_LABELS.items()
             if "eef_z" in str(name) or "hand_z" in str(name)),
            None
        )
        self._gripper_indices = [
            idx for idx, name in self.STATE_LABELS.items()
            if "gripper" in str(name)
        ]

        # Build episode-phase array: 0.0 = episode start, 1.0 = episode end
        self.phase = self._compute_episode_phase()

        # Active mask: (N, d_hidden) bool
        self.active = latent_bank > 0

    # ──────────────────────────────────────────────────────────────────────
    # Helper
    # ──────────────────────────────────────────────────────────────────────

    def _compute_episode_phase(self) -> np.ndarray:
        """For each frame, compute its fractional position within its episode (0→1)."""
        phase = np.zeros(self.N, dtype=np.float32)
        prev = 0
        for end in self.episode_ends:
            ep_len = end - prev
            if ep_len > 0:
                phase[prev:end] = np.linspace(0.0, 1.0, ep_len)
            prev = end
        return phase

    def _pearson_r(self, a: np.ndarray, b: np.ndarray) -> float:
        """Fast Pearson correlation between two 1-D arrays."""
        a = a - a.mean()
        b = b - b.mean()
        denom = np.std(a) * np.std(b) * len(a)
        if denom < 1e-10:
            return 0.0
        return float(np.dot(a, b) / denom)

    # ──────────────────────────────────────────────────────────────────────
    # Strategy 1: Robot-state correlation
    # ──────────────────────────────────────────────────────────────────────

    def state_correlations(
        self, neuron_id: int, threshold: float = 0.35
    ) -> List[dict]:
        """
        Find robot state dimensions that correlate with neuron activation.
        Returns list of {'dim': name, 'r': correlation, 'direction': +/-}.
        """
        act = self.latents[:, neuron_id]              # (N,)
        corrs = []
        D = min(self.state.shape[1], max(self.STATE_LABELS.keys()) + 1)
        for dim in range(D):
            r = self._pearson_r(act, self.state[:, dim])
            if abs(r) >= threshold:
                label = self.STATE_LABELS.get(dim, f"state_dim_{dim}")
                corrs.append({
                    "dim":       label,
                    "r":         round(r, 3),
                    "direction": "positive" if r > 0 else "negative",
                })
        # Also correlate with episode phase
        r_phase = self._pearson_r(act, self.phase)
        if abs(r_phase) >= threshold:
            corrs.append({
                "dim":       "episode_phase",
                "r":         round(r_phase, 3),
                "direction": "positive" if r_phase > 0 else "negative",
            })
        return sorted(corrs, key=lambda x: -abs(x["r"]))

    def action_correlations(
        self, neuron_id: int, threshold: float = 0.30
    ) -> List[dict]:
        """Find action dimensions driven by this neuron."""
        act = self.latents[:, neuron_id]
        corrs = []
        for dim in range(self.actions.shape[1]):
            r = self._pearson_r(act, self.actions[:, dim])
            if abs(r) >= threshold:
                label = self.ACTION_LABELS.get(dim, f"action_dim_{dim}")
                corrs.append({
                    "dim":       label,
                    "r":         round(r, 3),
                    "direction": "positive" if r > 0 else "negative",
                })
        return sorted(corrs, key=lambda x: -abs(x["r"]))

    # ──────────────────────────────────────────────────────────────────────
    # Strategy 2: Temporal profile
    # ──────────────────────────────────────────────────────────────────────

    def temporal_profile(self, neuron_id: int) -> str:
        """
        Classify when in an episode this neuron fires.
        Returns one of: 'onset', 'offset', 'sustained', 'transient', 'sparse'.
        """
        act = self.active[:, neuron_id]               # (N,) bool
        if act.sum() < 10:
            return "sparse"                            # fires rarely

        # Mean phase when this neuron fires
        firing_phases = self.phase[act]
        mean_phase    = firing_phases.mean()
        std_phase     = firing_phases.std()

        if mean_phase < 0.25 and std_phase < 0.20:
            return "onset"       # fires at the beginning of episodes
        elif mean_phase > 0.75 and std_phase < 0.20:
            return "offset"      # fires at the end of episodes
        elif std_phase > 0.35:
            return "sustained"   # fires throughout
        else:
            return "transient"   # fires in a focused mid-episode burst

    # ──────────────────────────────────────────────────────────────────────
    # Strategy 3: Geometric label from EEF position
    # ──────────────────────────────────────────────────────────────────────

    def geometric_label(self, neuron_id: int) -> Optional[str]:
        """
        Heuristic geometric labels based on EEF position when neuron fires.
        Uses env_config eef_z_index and gripper_indices (falls back to robosuite defaults).
        """
        eef_z_idx   = self._eef_z_index
        grip_idx    = self._gripper_indices[0] if self._gripper_indices else None

        if eef_z_idx is None or self.state.shape[1] <= eef_z_idx:
            return None

        act = self.active[:, neuron_id]
        if act.sum() < 5:
            return None

        eef_z_all    = self.state[:, eef_z_idx]
        eef_z_firing = self.state[act, eef_z_idx]

        z_mean_firing = eef_z_firing.mean()
        z_mean_all    = eef_z_all.mean()
        z_std_all     = eef_z_all.std()

        if z_mean_firing > z_mean_all + 0.8 * z_std_all:
            return "eef_high"
        elif z_mean_firing < z_mean_all - 0.8 * z_std_all:
            return "eef_low"

        # Gripper aperture
        if grip_idx is not None and self.state.shape[1] > grip_idx:
            grip_firing = self.state[act, grip_idx].mean()
            grip_all    = self.state[:, grip_idx].mean()
            grip_std    = self.state[:, grip_idx].std()
            if grip_firing > grip_all + 0.8 * grip_std:
                return "gripper_open"
            elif grip_firing < grip_all - 0.8 * grip_std:
                return "gripper_closed"

        return None

    # ──────────────────────────────────────────────────────────────────────
    # Master labeller
    # ──────────────────────────────────────────────────────────────────────

    def auto_label(self, neuron_id: int) -> dict:
        """
        Produce a complete automatic label record for one neuron.
        """
        state_corr  = self.state_correlations(neuron_id)
        action_corr = self.action_correlations(neuron_id)
        temp        = self.temporal_profile(neuron_id)
        geom        = self.geometric_label(neuron_id)

        firing_rate = float(self.active[:, neuron_id].mean())
        mean_act    = float(self.latents[:, neuron_id][self.active[:, neuron_id]].mean()
                            if self.active[:, neuron_id].any() else 0.0)

        # ── Compose a human-readable auto-label ──────────────────────────
        parts = []
        if geom:
            parts.append(geom)
        if temp in ("onset", "offset"):
            parts.append(temp)
        if state_corr:
            top_state = state_corr[0]
            parts.append(f"{top_state['direction']}_{top_state['dim']}")
        if action_corr:
            top_act = action_corr[0]
            parts.append(f"drives_{top_act['dim']}")
        if not parts:
            if firing_rate > 0.5:
                parts.append("global_context")
            elif firing_rate < 0.05:
                parts.append("rare_event")
            else:
                parts.append("unlabelled")

        auto_label_str = " | ".join(parts)

        # ── Confidence: how many independent signals agree ─────────────
        n_signals  = (len(state_corr) > 0) + (len(action_corr) > 0) + (geom is not None)
        confidence = ["low", "medium", "high"][min(n_signals, 2)]

        return {
            "neuron_id":        neuron_id,
            "auto_label":       auto_label_str,
            "confidence":       confidence,
            "temporal_profile": temp,
            "geometric_label":  geom,
            "firing_rate":      round(firing_rate, 4),
            "mean_activation":  round(mean_act, 4),
            "state_correlations":  state_corr[:3],   # top-3
            "action_correlations": action_corr[:3],
            # ── Human can override this field manually ──
            "human_label":      None,
            "verified_causal":  False,
        }

    def label_top_neurons(self, top_n: int = 100) -> List[dict]:
        """Label the top-N neurons by firing rate. Returns sorted list."""
        firing_rates = self.active.mean(axis=0)              # (d_hidden,)
        top_ids      = np.argsort(firing_rates)[::-1][:top_n]
        print(f"\n🏷️  Auto-labelling top {top_n} neurons …")
        results = []
        for i, nid in enumerate(top_ids):
            record = self.auto_label(int(nid))
            results.append(record)
            if (i + 1) % 20 == 0:
                print(f"  [{i+1:3d}/{top_n}] done")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Rollout Monitor — autonomous, no human tuning required
# ─────────────────────────────────────────────────────────────────────────────

class RolloutMonitor:
    """
    Wraps a `RealRobotFlowPolicy` to provide:

    1. Real-time terminal dashboard of active concepts.
    2. Passive logging of all SAE latents during a rollout.
    3. Optional autonomous failure-recovery via concept clamping.

    ── IMPORTANT ──
    The robot runs FULLY AUTONOMOUSLY without this monitor.
    This class is purely for observability and optional recovery.
    You do NOT need to manually tune neurons during deployment.

    Parameters
    ----------
    policy          : RealRobotFlowPolicy with use_sae=True.
    labels          : dict mapping neuron_id → label string (from auto_labels.json).
    auto_steer      : If True, automatically clamp neurons when failure
                      signatures are detected. Default False.
    failure_rules   : List of dicts defining failure signatures and corrections.
                      Example:
                        [{"watch": 247, "threshold": 0.1,
                          "meaning": "box_tilting not firing",
                          "fix": {247: 2.5}}]
    """

    def __init__(
        self,
        policy,
        labels:        Dict[int, str] = None,
        auto_steer:    bool = False,
        failure_rules: List[dict] = None,
    ):
        self.policy        = policy
        self.labels        = labels or {}
        self.auto_steer    = auto_steer
        self.failure_rules = failure_rules or []
        self.history       = []             # list of latent dicts per timestep

    def _check_failure_signatures(
        self, latents: torch.Tensor
    ) -> Optional[torch.Tensor]:
        """
        Inspect active concepts. If a failure signature is detected,
        return an auto-correction steer_mask; otherwise return None.

        This runs ~microseconds — negligible inference overhead.
        """
        if not self.auto_steer or not self.failure_rules:
            return None

        device = latents.device
        mask   = torch.full((self.policy.sae.d_hidden,), float('nan'), device=device)
        any_triggered = False

        for rule in self.failure_rules:
            watch_id   = rule["watch"]
            threshold  = rule["threshold"]
            fix        = rule["fix"]               # dict {neuron_id: value}
            act_val    = float(latents[0, watch_id]) if latents.dim() > 1 else float(latents[watch_id])

            if act_val < threshold:
                print(f"  ⚠️  [{rule['meaning']}] auto-correcting …")
                for nid, val in fix.items():
                    mask[nid] = val
                any_triggered = True

        return mask if any_triggered else None

    def _print_dashboard(self, latents: torch.Tensor, step: int):
        """Print a compact terminal bar chart of the top active concepts."""
        lat_np = latents.squeeze(0).cpu().numpy() if latents.dim() > 1 else latents.cpu().numpy()
        top_k_idx = np.argsort(lat_np)[::-1][:8]          # top-8 for display

        print(f"\n  ─── Step {step:3d} active concepts ───────────────────")
        for nid in top_k_idx:
            if lat_np[nid] < 0.01:
                break
            label   = self.labels.get(int(nid), f"neuron_{nid}")
            bar_len = int(lat_np[nid] / max(lat_np[top_k_idx[0]], 1e-6) * 20)
            bar     = "█" * bar_len + "░" * (20 - bar_len)
            print(f"  #{nid:4d} [{bar}] {lat_np[nid]:.3f}  {label}")
        print()

    def step(
        self,
        obs_dict:       dict,
        step_idx:       int = 0,
        show_dashboard: bool = True,
    ) -> dict:
        """
        Single predict_action call with full monitoring.

        Returns the standard result dict (same as policy.predict_action).
        Use this as a drop-in replacement during evaluation/deployment.
        """
        # ── First pass: get latents without any steering ──────────────────
        result = self.policy.predict_action(obs_dict)
        latents = result.get('sae_latents')

        if latents is None:
            # SAE not active — pure passthrough
            return result

        # ── Dashboard ─────────────────────────────────────────────────────
        if show_dashboard:
            self._print_dashboard(latents, step_idx)

        # ── Log ───────────────────────────────────────────────────────────
        lat_np = latents.squeeze(0).cpu().numpy()
        active_ids  = np.where(lat_np > 0)[0].tolist()
        active_vals = lat_np[active_ids].tolist()
        self.history.append({
            "step":        step_idx,
            "active_ids":  active_ids,
            "active_vals": [round(v, 4) for v in active_vals],
        })

        # ── Auto-steer (optional failure recovery) ────────────────────────
        correction_mask = self._check_failure_signatures(latents)
        if correction_mask is not None:
            result = self.policy.predict_action(obs_dict, steer_mask=correction_mask)
            print("  🔧 Auto-corrected action applied.")

        return result

    def save_log(self, path: str):
        """Save the full rollout concept log to JSON."""
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"📋 Rollout log saved → {path}")

    def print_rollout_summary(self):
        """Print which concepts were active across the whole rollout."""
        if not self.history:
            return
        from collections import Counter
        counter = Counter()
        for step in self.history:
            for nid in step['active_ids']:
                counter[nid] += 1
        total = len(self.history)
        print(f"\n📊 Rollout Concept Summary ({total} steps)")
        print(f"{'Rank':>4}  {'Neuron':>8}  {'Label':30}  {'Fire%':>7}")
        print("─" * 60)
        for rank, (nid, count) in enumerate(counter.most_common(15), 1):
            label = self.labels.get(nid, f"neuron_{nid}")
            print(f"  {rank:2d}.  #{nid:5d}  {label:30}  {count/total*100:6.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Auto-label SAE neurons (no human annotation needed)")
    parser.add_argument("--activations", type=str, required=True,
                        help="sae_activations.npy from extract_sae_activations.py")
    parser.add_argument("--sae-ckpt",   type=str, required=True,
                        help="sae_best.pt from train_sae.py")
    parser.add_argument("--zarr",       type=str, required=True,
                        help="Path to dataset .zarr")
    parser.add_argument("--output",     type=str, default="./analysis/auto_labels.json")
    parser.add_argument("--env-type",   type=str, default=None,
                        help="Environment type: metaworld, adroit, robosuite. "
                             "Auto-detected from zarr if not specified.")
    parser.add_argument("--d-hidden",   type=int, default=8192)
    parser.add_argument("--k",          type=int, default=32)
    parser.add_argument("--top-neurons",type=int, default=200)
    parser.add_argument("--device",     type=str, default="cuda")
    args = parser.parse_args()

    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load activations ──────────────────────────────────────────────────
    print(f"📂 Loading activations …")
    raw_acts = np.load(args.activations).astype(np.float32)
    d_in     = raw_acts.shape[1]
    print(f"   Shape: {raw_acts.shape}")

    # ── Build SAE latent bank ─────────────────────────────────────────────
    print(f"🧠 Computing SAE latent bank …")
    ckpt = torch.load(args.sae_ckpt, map_location="cpu", weights_only=False)
    sae  = TopKSAE(d_in=d_in, d_hidden=args.d_hidden, k=args.k)
    sd   = ckpt.get("sae_state_dict", ckpt.get("state_dict", ckpt))
    sae.load_state_dict(sd)
    sae  = sae.to(device).eval()

    batch_size  = 1024
    latent_bank = np.zeros((len(raw_acts), args.d_hidden), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(raw_acts), batch_size):
            e   = min(s + batch_size, len(raw_acts))
            x   = torch.from_numpy(raw_acts[s:e]).to(device)
            lat, _ = sae.encode(x)
            latent_bank[s:e] = lat.cpu().numpy()
    print(f"   Latent bank shape: {latent_bank.shape}")
    sparsity = (latent_bank > 0).mean()
    print(f"   Actual sparsity  : {sparsity*100:.2f}% active per frame")

    # ── Load state + action + episode_ends from zarr using env_config keys ───
    from env_config import detect_env_from_zarr, get_env_config, load_zarr_data
    env_type = args.env_type or detect_env_from_zarr(args.zarr)
    env_cfg  = get_env_config(env_type)
    print(f"🌍 Env type: {env_type} — {env_cfg['description']}")

    print(f"📁 Loading zarr …")
    zarr_data   = load_zarr_data(args.zarr, env_cfg)
    state_data  = zarr_data["state"]
    action_data = zarr_data["action"]
    episode_ends = zarr_data["episode_ends"]
    print(f"   State  : {state_data.shape}")
    print(f"   Actions: {action_data.shape}")

    # ── Auto-label ───────────────────────────────────────────────────────────
    labeller = SAEAutoLabeller(
        latent_bank  = latent_bank,
        state_data   = state_data,
        action_data  = action_data,
        episode_ends = episode_ends,
        env_cfg      = env_cfg,
    )
    labels = labeller.label_top_neurons(top_n=args.top_neurons)

    # ── Print summary ─────────────────────────────────────────────────────
    print(f"\n{'#':>5}  {'Neuron':>7}  {'Conf':8}  {'Fire%':>6}  {'Label'}")
    print("─" * 75)
    for i, rec in enumerate(labels[:30]):
        print(f"  {i+1:3d}.  #{rec['neuron_id']:5d}  {rec['confidence']:8}  "
              f"{rec['firing_rate']*100:5.1f}%   {rec['auto_label']}")

    # ── Save ──────────────────────────────────────────────────────────────
    # Build flat label dict for easy use in RolloutMonitor
    label_dict = {rec["neuron_id"]: rec["auto_label"] for rec in labels}

    output = {
        "metadata": {
            "n_neurons_labelled": len(labels),
            "d_hidden":           args.d_hidden,
            "k":                  args.k,
            "n_frames":           len(raw_acts),
            "note": (
                "auto_label is generated automatically from state correlations, "
                "temporal profiles, and geometric heuristics. "
                "Set 'human_label' to override for any neuron you inspect manually."
            ),
        },
        "label_dict": label_dict,
        "neurons":    labels,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n✅ Auto-labels saved → {out_path}")
    print(f"\n💡 Usage in rollout (NO manual tuning needed):")
    print(f"   from auto_label_sae import RolloutMonitor")
    print(f"   import json")
    print(f"   labels = json.load(open('{out_path}'))['label_dict']")
    print(f"   labels = {{int(k): v for k, v in labels.items()}}")
    print(f"   monitor = RolloutMonitor(policy, labels=labels)")
    print(f"   result  = monitor.step(obs_dict, step_idx=t)  # prints live dashboard")
    print(f"   monitor.print_rollout_summary()               # after rollout")


if __name__ == "__main__":
    main()
