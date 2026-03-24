#!/usr/bin/env python3
"""
train_real_robot_flowpolicy_dual_view.py — Compatibility Shim
=============================================================

This shim unifies the IPT pipeline (originally written for Robosuite/dual-view)
with the single-view training code in IPT_3d/policy/train_cfm_flowpolicy.py.

All IPT scripts at the project root import from this file:

    from train_real_robot_flowpolicy_dual_view import (
        RealRobotFlowPolicy,
        RealRobotDataset,
        create_config,
    )

What this shim does
-------------------
1. Adds the correct ``IPT_3d/policy`` directory to sys.path so that
   ``flow_policy_3d`` and ``train_cfm_flowpolicy`` are importable from
   any working directory.
2. Re-exports ``RealRobotFlowPolicy`` and ``RealRobotDataset`` from
   ``train_cfm_flowpolicy`` (the single-view simulation training module).
3. Provides ``create_config(zarr_path, env_type)`` that auto-detects the
   environment from the zarr layout and returns a minimal OmegaConf config
   with the correct shape_meta, policy hyperparameters, and dataset path.

Supported environments (via env_config.py)
------------------------------------------
  metaworld   — Sawyer arm, single-view PC, 4-dim state/action
  adroit      — ShadowHand, single-view PC, 24-dim state/action
  robosuite   — Franka/Panda, single-view PC (agentview only), 21-dim state, 7-dim action
"""

from __future__ import annotations

import os
import sys
import pathlib

# ── Set up sys.path before any project imports ─────────────────────────────
ROOT        = pathlib.Path(__file__).parent
POLICY_ROOT = ROOT / "IPT_3d" / "policy"

for _p in (str(ROOT), str(POLICY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Import from the project training module ─────────────────────────────────
# train_cfm_flowpolicy lives in IPT_3d/policy/.  It tries to chdir to
# 'FlowPolicy/FlowPolicy' at import time but only does so if that directory
# exists (which it won't on most machines) — so the import is safe.
_cwd_before = os.getcwd()
os.chdir(str(POLICY_ROOT))        # match where train_cfm_flowpolicy expects to run
try:
    from train_cfm_flowpolicy import RealRobotFlowPolicy, RealRobotDataset  # noqa: E402
finally:
    os.chdir(_cwd_before)


# ─────────────────────────────────────────────────────────────────────────────
# create_config
# ─────────────────────────────────────────────────────────────────────────────

def create_config(zarr_path: str | None = None,
                  env_type: str | None = None):
    """
    Build a minimal OmegaConf policy config for the given zarr / env_type.

    Auto-detects ``env_type`` from the zarr layout when not provided.
    Falls back to "metaworld" if neither zarr_path nor env_type is given.

    Returns
    -------
    OmegaConf config with the following top-level keys:

        env_type            — detected / requested env family
        shape_meta          — {obs: {point_cloud, agent_pos}, action}
        horizon / n_obs_steps / n_action_steps / obs_as_global_cond
        policy              — full policy kwargs (passes to RealRobotFlowPolicy)
        task.dataset        — includes zarr_path (settable after the fact)

    Callers that need to override action_dim (e.g. extract_sae_activations.py)
    can mutate ``cfg.policy.shape_meta["action"]["shape"]`` and
    ``cfg.shape_meta["action"]["shape"]`` directly — OmegaConf supports this.
    """
    from omegaconf import OmegaConf
    from env_config import detect_env_from_zarr, get_env_config

    # ── Detect env ─────────────────────────────────────────────────────
    if env_type is None:
        if zarr_path is not None:
            env_type = detect_env_from_zarr(zarr_path)
        else:
            env_type = "metaworld"

    env_cfg = get_env_config(env_type)

    # ── Infer dimensions from env_config ───────────────────────────────
    state_dim  = max(env_cfg["state_names"].keys()) + 1
    action_dim = max(env_cfg["action_names"].keys()) + 1
    pc_shape   = [1024, 6]   # standard single-view point cloud shape

    # ── Per-env temporal settings ──────────────────────────────────────
    # Must match the values used during policy training.
    _ENV_TEMPORAL = {
        "metaworld": {"n_obs_steps": 2, "n_action_steps": 8},
        "adroit":    {"n_obs_steps": 8, "n_action_steps": 8},
        "robosuite": {"n_obs_steps": 2, "n_action_steps": 8},
    }
    temporal = _ENV_TEMPORAL.get(env_type, _ENV_TEMPORAL["metaworld"])
    n_obs_steps    = temporal["n_obs_steps"]
    n_action_steps = temporal["n_action_steps"]

    # ── Shape meta ─────────────────────────────────────────────────────
    shape_meta = {
        "obs": {
            "point_cloud": {"shape": list(pc_shape)},
            "agent_pos":   {"shape": [state_dim]},
        },
        "action": {"shape": [action_dim]},
    }

    # ── Policy config — mirrors training YAML configs ──────────────
    policy_cfg = {
        "_target_": "train_cfm_flowpolicy.RealRobotFlowPolicy",
        "shape_meta": shape_meta,
        "horizon": 16,
        "n_obs_steps": n_obs_steps,
        "n_action_steps": n_action_steps,
        "obs_as_global_cond": True,
        "use_action_mse": True,
        "condition_type": "film",
        "use_down_condition": True,
        "use_mid_condition": True,
        "use_up_condition": True,
        "diffusion_step_embed_dim": 128,
        "down_dims": [256, 512, 1024],
        "encoder_output_dim": 64,
        "kernel_size": 5,
        "n_groups": 8,
        "use_pc_color": True,
        "pointnet_type": "mlp",
        "pointcloud_encoder_cfg": {
            "in_channels": 6,
            "out_channels": 64,
            "use_layernorm": True,
        },
        "Conditional_ConsistencyFM": {
            "eps": 5e-3,
            "num_segments": 3,
            "boundary": 1,
            "delta": 7e-1,
            "alpha": 0.8,
            "num_inference_step": 30,
        },
        "eta": 0.05,
        "log_dir": None,
        # SAE fields — disabled by default; override if needed
        "use_sae": False,
        "sae_d_hidden": 8192,
        "sae_k": 32,
        "sae_rec_loss_weight": 0.1,
        "sae_aux_loss_weight": 0.3,
        "sae_checkpoint": None,
        "sae_dead_neuron_threshold": 500,
    }

    # ── Dataset config ─────────────────────────────────────────────────
    dataset_cfg = {
        "_target_": "train_cfm_flowpolicy.RealRobotDataset",
        "zarr_path": zarr_path or "",
        "horizon": 16,
        "n_obs_steps": n_obs_steps,
        "n_action_steps": n_action_steps,
        "train": True,
    }

    # ── Assemble full config ────────────────────────────────────────────
    full_cfg = OmegaConf.create({
        "env_type":           env_type,
        "shape_meta":         shape_meta,
        "horizon":            16,
        "n_obs_steps":        n_obs_steps,
        "n_action_steps":     n_action_steps,
        "obs_as_global_cond": True,
        "policy":             policy_cfg,
        "task": {
            "dataset": dataset_cfg,
        },
    })

    return full_cfg
