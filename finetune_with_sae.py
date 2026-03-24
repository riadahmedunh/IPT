#!/usr/bin/env python3
"""
Stage 2: Integrated Fine-Tuning — Policy + SAE
===============================================

After training the SAE standalone (`train_sae.py`), we "unfreeze" everything
and fine-tune the entire system (DualViewEncoder + TopKSAE + ConditionalUnet1D)
jointly.  The UNet must now learn to work with the *sparse* conceptual
representations produced by the SAE bottleneck.

Why fine-tune?
--------------
After Stage 1, the SAE reconstructs the encoder's outputs but the UNet has
never seen SAE-reconstructed features (which are slightly lossy).  Fine-tuning
adapts the UNet to the new bottleneck and improves task performance.

Training objectives (jointly)
------------------------------
  L_total = L_CFM  +  λ_multi · L_multi_step  +  λ_vel · L_vel_reg
           +  λ_rec  · L_rec   (SAE reconstruction)
           +  λ_aux  · L_aux   (ghost-gradient, prevents dead neurons)

Recommended training schedule
------------------------------
  • Use a lower LR than Stage 0 (e.g. 1e-4 instead of 5e-4).
  • Warm-start from the Stage-0 policy checkpoint.
  • Warm-start SAE from the Stage-1 SAE checkpoint.
  • Run until val loss matches or beats Stage-0 baseline.

Usage
-----
python finetune_with_sae.py \\
    --policy-checkpoint  /path/to/policy_stage0.ckpt \\
    --sae-checkpoint     ./sae_checkpoints/sae_best.pt \\
    --zarr               /path/to/dataset.zarr \\
    --output             ./sae_finetuned_checkpoint/ \\
    [--epochs 100] \\
    [--lr 1e-4] \\
    [--batch-size 50] \\
    [--sae-d-hidden 8192] \\
    [--sae-k 32] \\
    [--rec-weight 0.1] \\
    [--aux-weight 0.03]
"""

from __future__ import annotations

import sys
import os
import argparse
import pathlib
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

# ── Point-Cloud pipeline note ────────────────────────────────────────────────
# The dataset uses dual-view 3-D point clouds (AgentView + Eye-in-Hand),
# NOT images.  Each observation batch has keys:
#   'point_cloud'             : (B, n_obs_steps, N_pts, 6)  ← AgentView XYZ+RGB
#   'eye_in_hand_point_cloud' : (B, n_obs_steps, N_pts, 6)  ← Eye-in-Hand XYZ+RGB
#   'agent_pos'               : (B, n_obs_steps, 21)         ← robot state
# Both are processed by separate PointNet encoders inside DualViewFlowPolicyEncoder.
# No image cropping, no 2-D convolutions, no image normalisation is applied.

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "FlowPolicy" / "FlowPolicy"))

from train_real_robot_flowpolicy_dual_view import (
    RealRobotFlowPolicy,
    RealRobotDataset,
    create_config,
)
from flow_policy_3d.model.common.normalizer import LinearNormalizer


# ─────────────────────────────────────────────────────────────────────────────

def load_policy_with_sae(
    policy_ckpt:      str,
    sae_ckpt:         str,
    cfg,
    sae_d_hidden:     int,
    sae_k:            int,
    rec_weight:       float,
    aux_weight:       float,
    sae_dead_threshold: int = 500,
) -> RealRobotFlowPolicy:
    """
    Instantiate RealRobotFlowPolicy with SAE enabled, warm-start both
    from their respective Stage-0 / Stage-1 checkpoints.
    """
    print(f"\n🔧 Building SAE-augmented policy …")

    # Deep-convert the OmegaConf policy config to plain Python dicts/lists.
    # This avoids OmegaConf interpolation artefacts and makes all nested
    # configs (pointcloud_encoder_cfg, Conditional_ConsistencyFM, …) native
    # Python objects that downstream code can freely mutate.
    policy_cfg = OmegaConf.to_container(cfg.policy, resolve=True, throw_on_missing=False)
    policy_cfg.pop("_target_", None)

    # ── IMPORTANT: keep shape_meta as OmegaConf, not plain Python dict ───
    # flowpolicy.py calls:
    #   dict_apply(obs_shape_meta, lambda x: x['shape'])
    # dict_apply recurses into any value that is isinstance(..., dict).
    # After to_container the inner dicts {'shape': [8192,6]} become plain
    # dicts, so dict_apply recurses into them and calls lambda on the list
    # [8192,6] instead of on {'shape': [8192,6]} → TypeError.
    # Wrapping back to OmegaConf.DictConfig (which is NOT a dict subclass)
    # stops the unwanted recursion.
    if "shape_meta" in policy_cfg:
        policy_cfg["shape_meta"] = OmegaConf.create(policy_cfg["shape_meta"])

    # pointnet_extractor.py does `pointcloud_encoder_cfg.in_channels = 6`
    # (attribute-style write) which requires OmegaConf DictConfig, not plain dict.
    if "pointcloud_encoder_cfg" in policy_cfg:
        policy_cfg["pointcloud_encoder_cfg"] = OmegaConf.create(policy_cfg["pointcloud_encoder_cfg"])

    # ── Point-cloud specific: drop image-only parameters ─────────────────
    # crop_shape is used only by the image-based FlowPolicyEncoder
    # (img_crop_shape argument).  DualViewFlowPolicyEncoder ignores it.
    policy_cfg.pop("crop_shape", None)

    # ── SAE settings ──────────────────────────────────────────────────────
    policy_cfg["use_sae"]                    = True
    policy_cfg["sae_d_hidden"]               = sae_d_hidden
    policy_cfg["sae_k"]                      = sae_k
    policy_cfg["sae_rec_loss_weight"]        = rec_weight
    policy_cfg["sae_aux_loss_weight"]        = aux_weight
    policy_cfg["sae_checkpoint"]             = sae_ckpt   # SAE weights loaded inside __init__
    # Lower threshold for Stage 2: ghost-gradient fires after 500 steps, not 10k
    policy_cfg["sae_dead_neuron_threshold"]  = sae_dead_threshold

    # Redirect training logs to the fine-tune output directory
    # (the original log_dir points at the Stage-0 checkpoint folder)
    policy_cfg["log_dir"]                    = None       # disable CSV logging during finetune

    policy = RealRobotFlowPolicy(**policy_cfg)

    # ── Load Stage-0 policy weights (encoder + UNet) ─────────────────────
    print(f"📦 Loading policy checkpoint: {policy_ckpt}")
    ckpt = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
    if "state_dicts" in ckpt:
        state = ckpt["state_dicts"]["model"]
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    # ── Remap obs_encoder key paths ───────────────────────────────────────
    # Stage-0 was trained with DualViewFlowPolicyEncoder as the *direct*
    # obs_encoder, so checkpoint keys look like:
    #   obs_encoder.agentview_encoder.mlp.0.weight
    # After wrapping in SAEWrappedEncoder the model now expects:
    #   obs_encoder.encoder.agentview_encoder.mlp.0.weight
    # Without this remap the encoder starts from random init, the SAE sees
    # a completely different distribution from Stage 1b, and rec≈0.25.
    remapped_state = {}
    for k, v in state.items():
        if k.startswith("obs_encoder.") and not k.startswith("obs_encoder.encoder."):
            # obs_encoder.X  →  obs_encoder.encoder.X
            new_k = "obs_encoder.encoder." + k[len("obs_encoder."):]
            remapped_state[new_k] = v
        else:
            remapped_state[k] = v
    n_remapped = len(remapped_state) - len(
        [k for k in remapped_state if k in state]
    )
    print(f"   🔑 Remapped {sum(1 for k in state if k.startswith('obs_encoder.') and not k.startswith('obs_encoder.encoder.'))} "
          f"obs_encoder keys: obs_encoder.X → obs_encoder.encoder.X")

    # Load with strict=False: some keys may not match (SAE is new)
    missing, unexpected = policy.load_state_dict(remapped_state, strict=False)
    sae_keys = [k for k in missing if "sae" in k]
    non_sae  = [k for k in missing if "sae" not in k]
    print(f"   SAE-related missing keys   : {len(sae_keys)}  (expected — SAE loaded separately)")
    if non_sae:
        print(f"   ⚠️  Non-SAE missing keys    : {non_sae[:10]}")
    if unexpected:
        print(f"   ⚠️  Unexpected keys         : {unexpected[:5]}")
    assert not non_sae, (
        f"Encoder keys failed to load even after remapping!  Missing: {non_sae[:5]}\n"
        "Check that Stage-0 checkpoint contains obs_encoder weights."
    )
    print("   ✅ Policy weights loaded (encoder + UNet).")

    # ── CRITICAL: Reset SAE dead-neuron tracking buffers ──────────────────
    # The Stage-1b checkpoint stores `steps_since_fired` values from the
    # standalone SAE training run.  Neurons that were barely alive at the end
    # of Stage 1b (steps_since_fired ≈ 9800) would cross the dead threshold
    # within the first few hundred Stage-2 batches once the encoder distribution
    # shifts.  Zeroing both buffers gives every neuron a clean start.
    if hasattr(policy, "sae") and policy.sae is not None:
        policy.sae.reset_tracking_buffers()
        print("   🔄 SAE tracking buffers zeroed — clean start for Stage 2")

    return policy


def setup_normalizer(policy: RealRobotFlowPolicy, dataset: RealRobotDataset) -> None:
    """Fit and attach the LinearNormalizer to the policy."""
    normalizer = dataset.get_normalizer()
    policy.set_normalizer(normalizer)
    print("   ✅ Normalizer fitted and attached.")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Stage-2 fine-tuning: Policy + SAE")
    parser.add_argument("--policy-checkpoint", type=str, required=True)
    parser.add_argument("--sae-checkpoint",    type=str, required=True)
    parser.add_argument("--zarr",              type=str, required=True)
    parser.add_argument("--output",            type=str, default="./sae_finetuned_checkpoint/")
    parser.add_argument("--epochs",            type=int,   default=100)
    parser.add_argument("--lr",                type=float, default=1e-4)
    parser.add_argument("--batch-size",        type=int,   default=32)
    parser.add_argument("--sae-d-hidden",      type=int,   default=8192)
    parser.add_argument("--sae-k",             type=int,   default=32)
    parser.add_argument("--rec-weight",           type=float, default=0.1)
    parser.add_argument("--aux-weight",           type=float, default=0.1,
                        help="SAE ghost-gradient weight (higher than Stage-1 to fight dead neurons)")
    # ── Dead-neuron recovery ────────────────────────────────────────────────────
    parser.add_argument("--sae-dead-threshold",   type=int,   default=500,
                        help="Steps without firing before a neuron is declared dead. "
                             "Use 500 for Stage 2 (vs 10000 default in Stage 1) so "
                             "ghost-gradient kicks in much sooner.")
    parser.add_argument("--sae-lr-mult",          type=float, default=5.0,
                        help="SAE LR multiplier relative to base LR. Encoder gets LR/5.")
    parser.add_argument("--reinit-dead-pct",      type=float, default=30.0,
                        help="If dead neurons exceed this %% at epoch end, reinitialise "
                             "them from live input samples. Set 0 to disable.")
    parser.add_argument("--reinit-max-per-call",  type=int,   default=32,
                        help="Max neurons to reinitialise per epoch. Reinitialising too "
                             "many at once causes a rec-loss spike (they flood top-k).")
    parser.add_argument("--reinit-warmup-epochs", type=int,   default=2,
                        help="Don't reinitialise until after this many epochs. Gives the "
                             "SAE time to stabilise before hard reinits are applied.")
    parser.add_argument("--freeze-encoder",        action="store_true", default=True,
                        help="Freeze the PointNet encoder weights during Stage-2 fine-tuning "
                             "(default: True). The encoder is already pretrained; updating it "
                             "shifts the activation distribution the SAE was trained on, "
                             "causing mass neuron death.  Only unfreeze if you explicitly "
                             "want co-adaptation (set --no-freeze-encoder).")
    parser.add_argument("--no-freeze-encoder",     dest="freeze_encoder", action="store_false")
    parser.add_argument("--device",               type=str,   default="cuda")
    parser.add_argument("--checkpoint-every",     type=int,   default=10)
    args = parser.parse_args()

    device  = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"🖥️  Device  : {device}")
    print(f"📁 Output  : {out_dir}")

    # ── Config & Dataset ─────────────────────────────────────────────────────
    cfg = create_config()
    cfg.task.dataset.zarr_path = args.zarr

    print("\n📊 Loading training dataset …")
    train_ds = RealRobotDataset(
        zarr_path    = args.zarr,
        horizon      = cfg.horizon,
        n_obs_steps  = cfg.n_obs_steps,
        n_action_steps = cfg.policy.n_action_steps,
        train        = True,
    )
    val_ds = train_ds.get_validation_dataset()

    train_loader = DataLoader(
        train_ds,
        batch_size   = args.batch_size,
        shuffle      = True,
        num_workers  = 8,
        pin_memory   = True,
        drop_last    = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size   = args.batch_size * 2,
        shuffle      = False,
        num_workers  = 4,
        pin_memory   = True,
    )

    # ── Policy with SAE ───────────────────────────────────────────────────────
    policy = load_policy_with_sae(
        policy_ckpt      = args.policy_checkpoint,
        sae_ckpt         = args.sae_checkpoint,
        cfg              = cfg,
        sae_d_hidden     = args.sae_d_hidden,
        sae_k            = args.sae_k,
        rec_weight       = args.rec_weight,
        aux_weight       = args.aux_weight,
        sae_dead_threshold = args.sae_dead_threshold,
    )
    setup_normalizer(policy, train_ds)
    policy = policy.to(device)
    policy.train()

    # ── Freeze encoder (strongly recommended) ───────────────────────────────────
    # The PointNet encoder produces the activations the SAE was trained to
    # decompose.  Any update to the encoder shifts that distribution → the SAE
    # neurons that fired during Stage 1b stop winning top-k → mass neuron death.
    # Solution: keep the encoder FROZEN so the SAE always sees the same
    # distribution it was trained on.  The UNet and SAE still update freely.
    enc_module  = policy.obs_encoder.encoder if hasattr(policy.obs_encoder, "encoder") \
                  else policy.obs_encoder
    sae_module  = policy.sae
    unet_module = policy.model

    if args.freeze_encoder:
        for p in enc_module.parameters():
            p.requires_grad_(False)
        print("   🧊 Encoder FROZEN — distribution stays fixed for SAE")
    else:
        print("   ⚠️  Encoder UNFROZEN — may cause distribution shift and neuron death")

    enc_ids  = {id(p) for p in enc_module.parameters()}
    sae_ids  = {id(p) for p in sae_module.parameters()}
    unet_ids = {id(p) for p in unet_module.parameters()}

    sae_params   = [p for p in policy.parameters() if id(p) in sae_ids and p.requires_grad]
    unet_params  = [p for p in policy.parameters() if id(p) in unet_ids and p.requires_grad]
    other_params = [p for p in policy.parameters()
                    if id(p) not in enc_ids | sae_ids | unet_ids and p.requires_grad]

    lr_sae  = args.lr * args.sae_lr_mult        # e.g. 5e-4 for lr=1e-4, mult=5
    lr_base = args.lr                            # e.g. 1e-4 for UNet

    param_groups = [
        {"params": unet_params,  "lr": lr_base, "name": "unet"},
        {"params": sae_params,   "lr": lr_sae,  "name": "sae"},
    ]
    if not args.freeze_encoder:
        lr_enc = args.lr / 5.0
        enc_params = [p for p in enc_module.parameters() if p.requires_grad]
        param_groups.append({"params": enc_params, "lr": lr_enc, "name": "encoder"})
        print(f"   • LR  encoder = {lr_enc:.2e}")
    if other_params:
        param_groups.append({"params": other_params, "lr": lr_base, "name": "other"})

    print(f"   • LR  unet    = {lr_base:.2e}")
    print(f"   • LR  SAE     = {lr_sae:.2e}  (×{args.sae_lr_mult})")

    optimiser = torch.optim.AdamW(param_groups, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # ── AMP scaler ───────────────────────────────────────────────────────────
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val   = float("inf")
    history    = []

    print(f"\n🚀 Stage-2 fine-tuning for {args.epochs} epochs …")
    print(f"{'Epoch':>6}  {'Train':>10}  {'Val':>10}  "
          f"{'SAE rec':>10}  {'Dead%':>7}  {'LR':>8}  {'Time':>6}")
    print("─" * 70)

    for epoch in range(args.epochs):
        t0 = time.time()

        # ── Sync epoch/batch counters used by the per-batch print lines ───
        # FlowPolicyWithActionMSE.compute_loss prints
        #   [Epoch {self.current_epoch} | Batch {self.batch_count}]
        # These are never updated from the outside, so without this sync
        # every batch in every epoch would print "[Epoch 0 | Batch N]"
        # where N never resets.
        policy.current_epoch = epoch
        policy.batch_count   = 0

        # ── Train ─────────────────────────────────────────────────────────
        policy.train()
        train_losses = []
        for batch in train_loader:
            batch = {
                "obs": {k: v.to(device, non_blocking=True) for k, v in batch["obs"].items()},
                "action": batch["action"].to(device, non_blocking=True),
            }

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                loss, loss_dict = policy.compute_loss(batch)

            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
            scaler.step(optimiser)
            scaler.update()

            train_losses.append(loss.item())

        train_mean = float(np.mean(train_losses))

        # ── Validate ──────────────────────────────────────────────────────
        policy.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {
                    "obs": {k: v.to(device, non_blocking=True) for k, v in batch["obs"].items()},
                    "action": batch["action"].to(device, non_blocking=True),
                }
                loss, _ = policy.compute_loss(batch)
                val_losses.append(loss.item())
        val_mean = float(np.mean(val_losses))

        scheduler.step()
        elapsed = time.time() - t0
        lr_now  = optimiser.param_groups[0]["lr"]

        sae_stats = policy.sae.get_neuron_stats()
        dead_pct  = sae_stats["pct_dead_neurons"]

        # ── Dead-neuron recovery (reinit from live input samples) ──────────
        reinit_allowed = (epoch >= args.reinit_warmup_epochs)
        if reinit_allowed and args.reinit_dead_pct > 0 and dead_pct > args.reinit_dead_pct:
            policy.train()
            _rb = next(iter(train_loader))
            _nobs = policy.normalizer.normalize(
                {k: v.to(device) for k, v in _rb["obs"].items()}
            )
            if not policy.use_pc_color:
                _nobs["point_cloud"] = _nobs["point_cloud"][..., :3]
                if "eye_in_hand_point_cloud" in _nobs:
                    _nobs["eye_in_hand_point_cloud"] = _nobs["eye_in_hand_point_cloud"][..., :3]
            with torch.no_grad():
                _flat = {k: v[:, :policy.n_obs_steps, ...].reshape(-1, *v.shape[2:])
                         for k, v in _nobs.items()}
                _feats = policy.obs_encoder.encoder(_flat)
            n_reinit = policy.sae.reinit_dead_neurons(_feats, max_reinit=args.reinit_max_per_call)
            if n_reinit:
                print(f"   🔄 Reinitialised {n_reinit} dead neurons (cap={args.reinit_max_per_call})")
            dead_pct = policy.sae.get_neuron_stats()["pct_dead_neurons"]  # re-read

        # Last batch SAE rec loss (from loss_dict)
        sae_rec = loss_dict.get("sae_rec_loss", float("nan"))

        row = {
            "epoch": epoch, "train": train_mean, "val": val_mean,
            "sae_rec": sae_rec, "dead_pct": dead_pct,
        }
        history.append(row)

        print(f"{epoch:>6}  {train_mean:>10.6f}  {val_mean:>10.6f}  "
              f"{sae_rec:>10.6f}  {dead_pct:>6.1f}%  "
              f"{lr_now:>8.2e}  {elapsed:>5.1f}s")

        # ── Save best ─────────────────────────────────────────────────────
        if val_mean < best_val:
            best_val = val_mean
            torch.save({
                "epoch":             epoch,
                "model_state_dict":  policy.state_dict(),
                "sae_state_dict":    policy.sae.state_dict(),
                "best_val_loss":     best_val,
            }, out_dir / "policy_sae_best.ckpt")
            print(f"   💾 New best → {out_dir / 'policy_sae_best.ckpt'}  (val={best_val:.6f})")

        # ── Periodic checkpoint ───────────────────────────────────────────
        if (epoch + 1) % args.checkpoint_every == 0:
            torch.save({
                "epoch":            epoch,
                "model_state_dict": policy.state_dict(),
                "sae_state_dict":   policy.sae.state_dict(),
            }, out_dir / f"policy_sae_epoch{epoch:04d}.ckpt")

    # ── Final save ────────────────────────────────────────────────────────────
    torch.save({
        "epoch":            args.epochs - 1,
        "model_state_dict": policy.state_dict(),
        "sae_state_dict":   policy.sae.state_dict(),
    }, out_dir / "policy_sae_final.ckpt")

    print("\n" + "=" * 70)
    print(f"🏁 Stage-2 complete.  Best val loss: {best_val:.6f}")
    print(f"🧠 SAE dead neurons  : {policy.sae.get_neuron_stats()['pct_dead_neurons']:.1f}%")
    print(f"💾 Checkpoints saved in: {out_dir}")
    print("=" * 70)
    print("\n📌 Next steps:")
    print("   1. Run analyze_sae_features.py to label concepts semantically.")
    print("   2. Use policy.predict_action(obs, steer_mask=...) to steer the robot.")


if __name__ == "__main__":
    main()
