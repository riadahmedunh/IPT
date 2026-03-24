#!/usr/bin/env python3
"""
Stage 1 — Step 2: Train TopKSAE on Frozen Activations
======================================================

Trains the TopKSAE as a standalone module on the pre-extracted encoder
activations produced by `extract_sae_activations.py`.

The policy encoder is **frozen** during this stage — we are only fitting
the SAE to reconstruct the encoder's existing representations.

Training objective
------------------
    L = MSE(x_hat, x)  +  λ_aux · L_aux(x)

where:
  * ``MSE(x_hat, x)``   — reconstruction loss  (main objective).
  * ``L_aux``           — ghost-gradient loss  (prevents dead neurons).

After training, check:
  * Reconstruction loss < 0.01   → SAE faithfully reconstructs features.
  * Dead neurons < 5 %           → Most concepts are utilised.
  * The `analysis/` folder from `analyze_sae_features.py` shows meaningful
    cluster structure per neuron.

Usage
-----
python train_sae.py \\
    --activations ./sae_activations.npy \\
    --output      ./sae_checkpoints/ \\
    [--d-hidden 8192] \\
    [--k 32] \\
    [--lr 2e-4] \\
    [--epochs 50] \\
    [--batch-size 2048] \\
    [--aux-weight 0.03] \\
    [--resume ./sae_checkpoints/sae_best.pt]
"""

from __future__ import annotations

import sys
import json
import argparse
import pathlib
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "IPT_3d" / "policy"))

from flow_policy_3d.model.sae.top_k_sae import TopKSAE


# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    act_path: str,
    batch_size: int,
    val_frac: float = 0.05,
) -> tuple[DataLoader, DataLoader, int]:
    """Load activation .npy and split into train / val DataLoaders."""
    print(f"\n📂 Loading activations: {act_path}")
    activations = np.load(act_path).astype(np.float32)
    print(f"   Shape: {activations.shape}  ({activations.nbytes / 1e6:.1f} MB)")

    d_in = activations.shape[1]
    X    = torch.from_numpy(activations)
    ds   = TensorDataset(X)

    n_val   = max(1, int(len(ds) * val_frac))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(
        ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=2, pin_memory=True,
    )
    print(f"   Train: {n_train} | Val: {n_val} | d_in: {d_in}")
    return train_loader, val_loader, d_in


def train_one_epoch(
    sae:         TopKSAE,
    loader:      DataLoader,
    optimiser:   torch.optim.Optimizer,
    aux_weight:  float,
    device:      torch.device,
) -> dict:
    sae.train()
    total_rec = total_aux = n_batches = 0

    for (x,) in loader:
        x = x.to(device, non_blocking=True)

        x_hat, _ = sae(x)
        rec_loss  = sae.reconstruction_loss(x, x_hat)
        aux_loss  = sae.auxiliary_loss(x)

        loss = rec_loss + aux_weight * aux_loss

        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        # Clip gradients for stability
        nn.utils.clip_grad_norm_(sae.parameters(), max_norm=1.0)
        optimiser.step()

        # Re-normalise decoder columns after every gradient step
        sae._normalize_decoder()

        total_rec += rec_loss.item()
        total_aux += aux_loss.item() if isinstance(aux_loss, torch.Tensor) else aux_loss
        n_batches += 1

    if n_batches == 0:
        return {"rec_loss": 0.0, "aux_loss": 0.0}
    return {
        "rec_loss": total_rec / n_batches,
        "aux_loss": total_aux / n_batches,
    }


@torch.no_grad()
def validate(
    sae:    TopKSAE,
    loader: DataLoader,
    device: torch.device,
) -> dict:
    sae.eval()
    total_rec = n_batches = 0

    for (x,) in loader:
        x = x.to(device, non_blocking=True)
        x_hat, _ = sae(x)
        total_rec += sae.reconstruction_loss(x, x_hat).item()
        n_batches += 1

    stats = sae.get_neuron_stats()
    val_rec = total_rec / n_batches if n_batches > 0 else 0.0
    return {
        "val_rec_loss":         val_rec,
        "dead_neurons_pct":     stats["pct_dead_neurons"],
        "live_neurons":         stats["n_live_neurons"],
    }


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train TopKSAE on frozen activations")
    parser.add_argument("--activations", type=str,   required=True,
                        help="Path to sae_activations.npy (from extract_sae_activations.py)")
    parser.add_argument("--output",      type=str,   default="./sae_checkpoints/",
                        help="Directory to save SAE checkpoints")
    parser.add_argument("--d-hidden",    type=int,   default=8192,
                        help="SAE latent dimension (concept dictionary size)")
    parser.add_argument("--k",           type=int,   default=32,
                        help="Number of active concepts per step (Top-K)")
    parser.add_argument("--epochs",      type=int,   default=1000)
    parser.add_argument("--batch-size",  type=int,   default=2048)
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--aux-weight",  type=float, default=0.03,
                        help="Weight of the ghost-gradient auxiliary loss")
    parser.add_argument("--resume",      type=str,   default=None,
                        help="Resume from an existing SAE checkpoint")
    parser.add_argument("--device",      type=str,   default="cuda")
    args = parser.parse_args()

    device   = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir  = pathlib.Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"🖥️  Device  : {device}")
    print(f"📁 Output  : {out_dir}")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, d_in = build_dataloaders(
        args.activations, args.batch_size
    )

    # ── Model ────────────────────────────────────────────────────────────────
    sae = TopKSAE(d_in=d_in, d_hidden=args.d_hidden, k=args.k).to(device)
    print(f"\n🧠 TopKSAE: d_in={d_in}  d_hidden={args.d_hidden}  k={args.k}")
    n_params = sum(p.numel() for p in sae.parameters())
    print(f"   Parameters: {n_params:,}")

    start_epoch = 0
    best_val    = float("inf")

    if args.resume and pathlib.Path(args.resume).exists():
        print(f"\n🔄 Resuming from: {args.resume}")
        ckpt        = torch.load(args.resume, map_location=device, weights_only=False)
        sae.load_state_dict(ckpt["sae_state_dict"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_val    = ckpt.get("best_val_rec_loss", float("inf"))
        print(f"   Resuming from epoch {start_epoch}  (best val={best_val:.6f})")

    # ── Optimiser ────────────────────────────────────────────────────────────
    optimiser = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # ── History ──────────────────────────────────────────────────────────────
    history = []

    print(f"\n🚀 Training SAE for {args.epochs} epochs …\n")
    print(f"{'Epoch':>6}  {'Train Rec':>10}  {'Train Aux':>10}  "
          f"{'Val Rec':>10}  {'Dead %':>8}  {'LR':>8}  {'Time':>6}")
    print("─" * 68)

    for epoch in range(start_epoch, start_epoch + args.epochs):
        t0 = time.time()

        train_stats = train_one_epoch(sae, train_loader, optimiser, args.aux_weight, device)
        val_stats   = validate(sae, val_loader, device)
        scheduler.step()

        elapsed = time.time() - t0
        lr_now  = optimiser.param_groups[0]["lr"]

        row = {
            "epoch":         epoch,
            "train_rec":     train_stats["rec_loss"],
            "train_aux":     train_stats["aux_loss"],
            "val_rec":       val_stats["val_rec_loss"],
            "dead_pct":      val_stats["dead_neurons_pct"],
            "live_neurons":  val_stats["live_neurons"],
            "lr":            lr_now,
        }
        history.append(row)

        print(f"{epoch:>6}  {row['train_rec']:>10.6f}  {row['train_aux']:>10.6f}  "
              f"{row['val_rec']:>10.6f}  {row['dead_pct']:>7.1f}%  "
              f"{lr_now:>8.2e}  {elapsed:>5.1f}s")

        # ── Checkpoint: best val ──────────────────────────────────────────
        if row["val_rec"] < best_val:
            best_val = row["val_rec"]
            best_path = out_dir / "sae_best.pt"
            torch.save({
                "epoch":             epoch,
                "sae_state_dict":    sae.state_dict(),
                "best_val_rec_loss": best_val,
                "config": {
                    "d_in":     d_in,
                    "d_hidden": args.d_hidden,
                    "k":        args.k,
                },
            }, best_path)
            print(f"   💾 New best saved → {best_path}  (val={best_val:.6f})")

        # ── Checkpoint: every 10 epochs ───────────────────────────────────
        if (epoch + 1) % 10 == 0:
            periodic_path = out_dir / f"sae_epoch{epoch:04d}.pt"
            torch.save({
                "epoch":          epoch,
                "sae_state_dict": sae.state_dict(),
                "config": {
                    "d_in":     d_in,
                    "d_hidden": args.d_hidden,
                    "k":        args.k,
                },
            }, periodic_path)

    # ── Final summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"🏁 Training finished.  Best val rec loss: {best_val:.6f}")
    stats = sae.get_neuron_stats()
    print(f"   Dead neurons : {stats['n_dead_neurons']} / {args.d_hidden}  "
          f"({stats['pct_dead_neurons']:.1f}%)")
    print(f"   Live neurons : {stats['n_live_neurons']}")
    print("=" * 68)

    # Save final checkpoint + training history
    torch.save({
        "epoch":          start_epoch + args.epochs - 1,
        "sae_state_dict": sae.state_dict(),
        "config": {
            "d_in":     d_in,
            "d_hidden": args.d_hidden,
            "k":        args.k,
        },
    }, out_dir / "sae_final.pt")

    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n📋 History saved → {out_dir / 'training_history.json'}")
    print(f"🧠 Final SAE    → {out_dir / 'sae_final.pt'}")
    print(f"🏆 Best SAE     → {out_dir / 'sae_best.pt'}")


if __name__ == "__main__":
    main()
