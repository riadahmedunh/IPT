#!/usr/bin/env python3
"""
env_config.py — Environment Configuration Registry
====================================================

Central registry that maps environment types to all environment-specific
metadata needed by the IPT (Interpretable Policy Thinking) pipeline.

Supported environments:
  - metaworld   : MetaWorld tasks (Sawyer arm, single-view PC, 4-dim state/action)
  - adroit      : Adroit Hand tasks (ShadowHand, single-view PC, 24-dim state/action)
  - robosuite   : Robosuite tasks (Franka/Panda, dual-view PC, 21-dim state, 7-dim action)

Usage
-----
    from env_config import get_env_config, detect_env_from_zarr

    # Auto-detect from zarr
    env_type = detect_env_from_zarr("zarr/metaworld_door-open-v3.zarr")

    # Get full config
    cfg = get_env_config(env_type)
    state_names = cfg["state_names"]
    action_names = cfg["action_names"]
"""

from __future__ import annotations
import zarr
import numpy as np
from typing import Optional


# ═════════════════════════════════════════════════════════════════════════════
# Environment Configurations
# ═════════════════════════════════════════════════════════════════════════════

_METAWORLD_CONFIG = {
    "env_family": "metaworld",
    "description": "MetaWorld Sawyer arm — single-view point cloud, 4-dim state/action",

    # ── Zarr key mapping ────────────────────────────────────────────────────
    "zarr_keys": {
        "point_cloud":             "point_cloud",       # (T, N, 6)
        "eye_in_hand_point_cloud": None,                 # single-view — no second camera
        "state":                   "agent_pos",          # (T, D_state)
        "action":                  "action",             # (T, D_action)
    },
    "n_views": 1,

    # ── State dimension labels ──────────────────────────────────────────────
    # MetaWorld agent_pos = hand_pos[3] + gripper[1] = 4 dims
    "state_names": {
        0: "hand_x", 1: "hand_y", 2: "hand_z",
        3: "gripper",
    },
    "state_groups": {
        "position": [0, 1, 2],
        "gripper":  [3],
    },

    # ── Action dimension labels ─────────────────────────────────────────────
    # MetaWorld action = delta-xyz[3] + gripper_cmd[1] = 4 dims
    "action_names": {
        0: "dx", 1: "dy", 2: "dz",
        3: "gripper_cmd",
    },
    "action_groups": {
        "translation": [0, 1, 2],
        "gripper":     [3],
    },

    # ── EEF position indices within state vector ────────────────────────────
    "eef_pos_indices": [0, 1, 2],   # hand_x, hand_y, hand_z
    "eef_z_index":     2,            # hand_z
    "gripper_indices": [3],          # gripper aperture
    "gripper_cmd_action_index": 3,   # action dim for gripper command

    # ── Neural voting: action labels for thinking narration ─────────────────
    # Maps action_dim → (positive_description, negative_description)
    "action_vote_labels": {
        0: ("Moving right/forward", "Moving left/back"),
        1: ("Moving forward", "Moving backward"),
        2: ("Raising arm", "Lowering arm"),
        3: ("Closing gripper", "Opening gripper"),
    },

    # ── Neural voting: state labels for thinking narration ──────────────────
    # Maps state_dim → (positive_description, negative_description)
    "state_vote_labels": {
        0: ("Hand far right", "Hand far left"),
        1: ("Hand forward", "Hand backward"),
        2: ("Hand high", "Hand low"),
        3: ("Gripper open", "Gripper closed"),
    },

    # ── Category deduplication for neural voting ────────────────────────────
    "vote_categories": {
        "Closing gripper": "grip", "Opening gripper": "grip",
        "Gripper open": "grip", "Gripper closed": "grip",
        "Raising arm": "vertical", "Lowering arm": "vertical",
        "Hand high": "vertical", "Hand low": "vertical",
        "Moving forward": "lateral", "Moving backward": "lateral",
        "Hand forward": "lateral", "Hand backward": "lateral",
        "Moving right/forward": "forward", "Moving left/back": "forward",
        "Hand far right": "forward", "Hand far left": "forward",
    },

    # ── Infer-intent signal description helpers ─────────────────────────────
    # Used by extract_thinking.py _infer_intent().
    # Each entry: signal_name → {pos, neg, threshold, category}
    # 'category' is used for deduplication: only the strongest signal per
    # category appears in the final label.
    "intent_signals": {
        # Gripper command (action dim 3)
        "gripper_cmd": {"pos": "grip closing",      "neg": "grip opening",
                        "threshold": 0.15, "category": "gripper"},
        # Gripper aperture (state dim 3) — MetaWorld uses 'gripper'
        "gripper":     {"pos": "gripper open",       "neg": "gripper closed",
                        "threshold": 0.15, "category": "gripper"},
        # Vertical motion command (dz)
        "dz":          {"pos": "lifting arm",        "neg": "lowering arm",
                        "threshold": 0.15, "category": "vertical"},
        # Vertical position state (hand_z)
        "hand_z":      {"pos": "arm elevated",       "neg": "arm lowered",
                        "threshold": 0.20, "category": "vertical"},
        # Lateral X motion command (dx)
        "dx":          {"pos": "moving right",       "neg": "moving left",
                        "threshold": 0.20, "category": "lateral_x"},
        # Lateral X position state (hand_x)
        "hand_x":      {"pos": "positioned right",   "neg": "positioned left",
                        "threshold": 0.25, "category": "lateral_x"},
        # Depth Y motion command (dy)
        "dy":          {"pos": "approaching",        "neg": "retreating",
                        "threshold": 0.20, "category": "lateral_y"},
        # Depth Y position state (hand_y)
        "hand_y":      {"pos": "positioned forward", "neg": "positioned back",
                        "threshold": 0.25, "category": "lateral_y"},
    },
}


_ADROIT_CONFIG = {
    "env_family": "adroit",
    "description": "Adroit ShadowHand — single-view point cloud, 24-dim state/action",

    "zarr_keys": {
        "point_cloud":             "point_cloud",
        "eye_in_hand_point_cloud": None,
        "state":                   "agent_pos",
        "action":                  "action",
    },
    "n_views": 1,

    # 24 DOF hand joints
    "state_names": {i: f"joint_{i}" for i in range(24)},
    "state_groups": {
        "thumb":  [0, 1, 2, 3, 4],
        "index":  [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring":   [13, 14, 15, 16],
        "pinky":  [17, 18, 19, 20],
        "wrist":  [21, 22, 23],
    },

    "action_names": {i: f"torque_{i}" for i in range(24)},
    "action_groups": {
        "thumb":  [0, 1, 2, 3, 4],
        "index":  [5, 6, 7, 8],
        "middle": [9, 10, 11, 12],
        "ring":   [13, 14, 15, 16],
        "pinky":  [17, 18, 19, 20],
        "wrist":  [21, 22, 23],
    },

    "eef_pos_indices":          [],     # no EEF for dexterous hand
    "eef_z_index":              None,
    "gripper_indices":          [],     # no simple gripper — use empty list, not None
    "gripper_cmd_action_index": None,

    "action_vote_labels": {i: (f"joint_{i} (+)", f"joint_{i} (-)") for i in range(24)},
    "state_vote_labels":  {i: (f"joint_{i} extended", f"joint_{i} flexed") for i in range(24)},

    "vote_categories": {},   # no dedup for 24-DOF hand

    "intent_signals": {
        f"torque_{i}": {"pos": f"j{i}↑", "neg": f"j{i}↓", "threshold": 0.15}
        for i in range(24)
    },
}
# Add state-side intent signals for adroit
_ADROIT_CONFIG["intent_signals"].update({
    f"joint_{i}": {"pos": f"j{i} ext", "neg": f"j{i} flex", "threshold": 0.15}
    for i in range(24)
})


_ROBOSUITE_CONFIG = {
    "env_family": "robosuite",
    "description": "Robosuite Franka/Panda — dual-view point cloud, 21-dim state, 7-dim action",

    "zarr_keys": {
        "point_cloud":             "agentview_point_cloud",
        "eye_in_hand_point_cloud": "eye_in_hand_point_cloud",
        "state":                   "state",
        "action":                  "action",
    },
    "n_views": 2,

    "state_names": {
        0: "joint_0", 1: "joint_1", 2: "joint_2", 3: "joint_3",
        4: "joint_4", 5: "joint_5", 6: "joint_6",
        7: "eef_x",   8: "eef_y",   9: "eef_z",
        10: "rot_00", 11: "rot_01", 12: "rot_02",
        13: "rot_10", 14: "rot_11", 15: "rot_12",
        16: "rot_20", 17: "rot_21", 18: "rot_22",
        19: "gripper_L", 20: "gripper_R",
    },
    "state_groups": {
        "joints":   list(range(0, 7)),
        "position": [7, 8, 9],
        "rotation": list(range(10, 19)),
        "gripper":  [19, 20],
    },

    "action_names": {
        0: "dx", 1: "dy", 2: "dz",
        3: "d_roll", 4: "d_pitch", 5: "d_yaw", 6: "gripper_cmd",
    },
    "action_groups": {
        "translation": [0, 1, 2],
        "rotation":    [3, 4, 5],
        "gripper":     [6],
    },

    "eef_pos_indices": [7, 8, 9],
    "eef_z_index":     9,
    "gripper_indices": [19, 20],
    "gripper_cmd_action_index": 6,

    "action_vote_labels": {
        0: ("Reaching forward", "Pulling back"),
        1: ("Moving toward target", "Moving toward object"),
        2: ("Raising arm", "Lowering arm"),
        3: ("Adjusting wrist", "Adjusting wrist"),
        4: ("Adjusting wrist", "Adjusting wrist"),
        5: ("Adjusting wrist", "Adjusting wrist"),
        6: ("Closing gripper", "Opening gripper"),
    },
    "state_vote_labels": {
        7:  ("Arm extended forward", "Arm pulled back"),
        8:  ("Near target area", "Near pickup area"),
        9:  ("Arm raised", "Arm lowered"),
        19: ("Gripper open", "Gripper closed"),
        20: ("Gripper open", "Gripper closed"),
    },

    "vote_categories": {
        "Closing gripper": "grip", "Opening gripper": "grip",
        "Gripper open": "grip", "Gripper closed": "grip",
        "Raising arm": "vertical", "Lowering arm": "vertical",
        "Arm raised": "vertical", "Arm lowered": "vertical",
        "Moving toward target": "lateral", "Moving toward object": "lateral",
        "Near target area": "lateral", "Near pickup area": "lateral",
        "Reaching forward": "forward", "Pulling back": "forward",
        "Arm extended forward": "forward", "Arm pulled back": "forward",
        "Adjusting wrist": "wrist",
    },

    "intent_signals": {
        "gripper_cmd": {"pos": "grip closing", "neg": "grip opening", "threshold": 0.15},
        "gripper_L":   {"pos": "gripper open",  "neg": "gripper closed", "threshold": 0.15},
        "gripper_R":   {"pos": "gripper open",  "neg": "gripper closed", "threshold": 0.15},
        "dz":          {"pos": "moving up",     "neg": "moving down",    "threshold": 0.15},
        "eef_z":       {"pos": "arm high",      "neg": "arm low",        "threshold": 0.15},
        "dx":          {"pos": "dx↑",           "neg": "dx↓",            "threshold": 0.15},
        "dy":          {"pos": "dy↑",           "neg": "dy↓",            "threshold": 0.15},
        "eef_x":       {"pos": "eef_x high",    "neg": "eef_x low",      "threshold": 0.15},
        "eef_y":       {"pos": "eef_y high",    "neg": "eef_y low",      "threshold": 0.15},
        "d_roll":      {"pos": "d_roll↑",       "neg": "d_roll↓",        "threshold": 0.15},
        "d_pitch":     {"pos": "d_pitch↑",      "neg": "d_pitch↓",       "threshold": 0.15},
        "d_yaw":       {"pos": "d_yaw↑",        "neg": "d_yaw↓",         "threshold": 0.15},
    },
}


# ═════════════════════════════════════════════════════════════════════════════
# Registry
# ═════════════════════════════════════════════════════════════════════════════

_ENV_CONFIGS = {
    "metaworld":  _METAWORLD_CONFIG,
    "adroit":     _ADROIT_CONFIG,
    "robosuite":  _ROBOSUITE_CONFIG,
}


def get_env_config(env_type: str) -> dict:
    """
    Get the full environment configuration for the given env_type.

    Parameters
    ----------
    env_type : str
        One of "metaworld", "adroit", "robosuite".

    Returns
    -------
    dict with all environment-specific metadata.
    """
    key = env_type.lower().strip()
    # Fuzzy match: "metaworld_door_open_v3" → "metaworld"
    for prefix in _ENV_CONFIGS:
        if key.startswith(prefix):
            return _ENV_CONFIGS[prefix]
    if key in _ENV_CONFIGS:
        return _ENV_CONFIGS[key]
    raise ValueError(
        f"Unknown env_type '{env_type}'. "
        f"Supported: {list(_ENV_CONFIGS.keys())}"
    )


def detect_env_from_zarr(zarr_path: str) -> str:
    """
    Auto-detect environment type from zarr dataset structure.

    Detection logic:
    - Has 'agentview_point_cloud' + 'eye_in_hand_point_cloud' + 'state' → robosuite
    - Has 'point_cloud' + 'agent_pos':
        - state dim == 4  → metaworld
        - state dim == 24 → adroit
        - Otherwise        → metaworld (default for simulation)
    """
    z = zarr.open(zarr_path, mode="r")
    data_keys = list(z["data"].keys())

    # Check for robosuite dual-view
    if "agentview_point_cloud" in data_keys and "eye_in_hand_point_cloud" in data_keys:
        return "robosuite"

    # Single-view environments
    if "point_cloud" in data_keys:
        # Distinguish by state dimension
        state_key = "agent_pos" if "agent_pos" in data_keys else "state"
        state_shape = z["data"][state_key].shape
        state_dim = state_shape[-1] if len(state_shape) > 1 else state_shape[0]

        if state_dim <= 10:
            return "metaworld"
        elif state_dim >= 20:
            return "adroit"
        else:
            return "metaworld"  # default

    raise ValueError(
        f"Cannot auto-detect env type from zarr at '{zarr_path}'. "
        f"Found data keys: {data_keys}. "
        f"Please specify --env-type explicitly."
    )


def get_zarr_key(env_cfg: dict, logical_key: str) -> Optional[str]:
    """
    Get the actual zarr data key for a logical key.

    Parameters
    ----------
    env_cfg : dict from get_env_config()
    logical_key : one of "point_cloud", "eye_in_hand_point_cloud", "state", "action"

    Returns
    -------
    str or None if the key doesn't exist for this environment.
    """
    return env_cfg["zarr_keys"].get(logical_key)


def is_dual_view(env_cfg: dict) -> bool:
    """Whether this environment has two camera views."""
    return env_cfg["n_views"] == 2


def has_gripper(env_cfg: dict) -> bool:
    """Whether this environment has a gripper."""
    return env_cfg["gripper_cmd_action_index"] is not None


def has_eef(env_cfg: dict) -> bool:
    """Whether this environment has end-effector position in state."""
    return env_cfg["eef_pos_indices"] is not None


# ═════════════════════════════════════════════════════════════════════════════
# Convenience: load zarr data using env config
# ═════════════════════════════════════════════════════════════════════════════

def load_zarr_data(zarr_path: str, env_cfg: dict) -> dict:
    """
    Load all data arrays from zarr using the env config key mapping.

    Returns dict with logical keys:
        "point_cloud":             np.ndarray (T, N, C) or None
        "eye_in_hand_point_cloud": np.ndarray (T, N, C) or None
        "state":                   np.ndarray (T, D_state)
        "action":                  np.ndarray (T, D_action)
        "episode_ends":            np.ndarray (E,)
    """
    z = zarr.open(zarr_path, mode="r")
    result = {}

    for logical_key in ["point_cloud", "eye_in_hand_point_cloud", "state", "action"]:
        actual_key = get_zarr_key(env_cfg, logical_key)
        if actual_key is not None and actual_key in z["data"]:
            result[logical_key] = np.array(z["data"][actual_key][:], dtype=np.float32)
        else:
            result[logical_key] = None

    result["episode_ends"] = z["meta"]["episode_ends"][:]
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        zarr_path = sys.argv[1]
        env_type = detect_env_from_zarr(zarr_path)
        cfg = get_env_config(env_type)
        print(f"Detected: {env_type}")
        print(f"Description: {cfg['description']}")
        print(f"N views: {cfg['n_views']}")
        print(f"State names: {cfg['state_names']}")
        print(f"Action names: {cfg['action_names']}")
    else:
        print("Usage: python env_config.py <zarr_path>")
        print(f"Supported environments: {list(_ENV_CONFIGS.keys())}")
