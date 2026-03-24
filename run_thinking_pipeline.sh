#!/usr/bin/env bash
# run_thinking_pipeline.sh
# ========================
# End-to-end IPT thinking-extraction pipeline for any environment.
#
# Usage:
#   bash run_thinking_pipeline.sh \
#       --zarr     /path/to/dataset.zarr \
#       --ckpt     /path/to/policy.ckpt  \
#       --output   ./analysis_out        \
#       [--env-type metaworld|adroit|robosuite]  \
#       [--d-hidden 8192]  [--sae-k 32]          \
#       [--sae-epochs 50]  [--device cuda]
#
# Steps:
#   1. extract_sae_activations.py  →  activations.npz
#   2. train_sae.py                →  sae_best.pt
#   3. extract_thinking.py         →  thinking_profile.json
#   4. auto_label_sae.py           →  auto_labels.json
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
ZARR=""
CKPT=""
OUTPUT="./analysis_out"
ENV_TYPE=""
D_HIDDEN=8192
SAE_K=32
SAE_EPOCHS=50
DEVICE="cuda"
CONDA_ENV="${CONDA_DEFAULT_ENV:-ipt}"

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --zarr)        ZARR="$2";       shift 2 ;;
        --ckpt)        CKPT="$2";       shift 2 ;;
        --output)      OUTPUT="$2";     shift 2 ;;
        --env-type)    ENV_TYPE="$2";   shift 2 ;;
        --d-hidden)    D_HIDDEN="$2";   shift 2 ;;
        --sae-k)       SAE_K="$2";      shift 2 ;;
        --sae-epochs)  SAE_EPOCHS="$2"; shift 2 ;;
        --device)      DEVICE="$2";     shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Validate required args ────────────────────────────────────────────────────
if [[ -z "$ZARR" || -z "$CKPT" ]]; then
    echo "ERROR: --zarr and --ckpt are required."
    echo "Usage: bash run_thinking_pipeline.sh --zarr <path> --ckpt <path> [options]"
    exit 1
fi

mkdir -p "$OUTPUT"

ENV_FLAG=""
if [[ -n "$ENV_TYPE" ]]; then
    ENV_FLAG="--env-type $ENV_TYPE"
fi

# Verify conda environment
ACTIVE_ENV="${CONDA_DEFAULT_ENV:-base}"
if [[ "$ACTIVE_ENV" != "$CONDA_ENV" ]]; then
    echo "WARNING: expecting conda env '${CONDA_ENV}' but '${ACTIVE_ENV}' is active."
    echo "  Run: conda activate ${CONDA_ENV}"
fi

RUN="python"
cd "$SCRIPT_DIR"

echo "============================================================"
echo " IPT Thinking Pipeline"
echo "   zarr:     $ZARR"
echo "   ckpt:     $CKPT"
echo "   output:   $OUTPUT"
echo "   env-type: ${ENV_TYPE:-auto-detect}"
echo "============================================================"

# ── Step 1: Extract SAE activations ──────────────────────────────────────────
echo ""
echo "[1/4] Extracting SAE activations …"
$RUN extract_sae_activations.py \
    --zarr       "$ZARR" \
    --checkpoint "$CKPT" \
    --output     "$OUTPUT/activations.npy" \
    --device     "$DEVICE" \
    $ENV_FLAG

# ── Step 2: Train SAE ─────────────────────────────────────────────────────────
echo ""
echo "[2/4] Training SAE …"
$RUN train_sae.py \
    --activations "$OUTPUT/activations.npy" \
    --output      "$OUTPUT" \
    --d-hidden    "$D_HIDDEN" \
    --k           "$SAE_K" \
    --epochs      "$SAE_EPOCHS" \
    --device      "$DEVICE"

# ── Step 3: Extract thinking profile ─────────────────────────────────────────
echo ""
echo "[3/4] Extracting thinking profile …"
$RUN extract_thinking.py \
    --activations "$OUTPUT/activations.npy" \
    --sae-ckpt    "$OUTPUT/sae_best.pt" \
    --zarr        "$ZARR" \
    --output      "$OUTPUT/thinking_profile.json" \
    --d-hidden    "$D_HIDDEN" \
    --k           "$SAE_K" \
    --device      "$DEVICE" \
    $ENV_FLAG

# ── Step 4: Auto-label SAE neurons ───────────────────────────────────────────
echo ""
echo "[4/4] Auto-labelling SAE neurons …"
$RUN auto_label_sae.py \
    --activations "$OUTPUT/activations.npy" \
    --sae-ckpt    "$OUTPUT/sae_best.pt" \
    --zarr        "$ZARR" \
    --output      "$OUTPUT/auto_labels.json" \
    --d-hidden    "$D_HIDDEN" \
    --k           "$SAE_K" \
    --device      "$DEVICE" \
    $ENV_FLAG

echo ""
echo "============================================================"
echo " Done.  Outputs:"
echo "   activations:  $OUTPUT/activations.npy"
echo "   SAE weights:  $OUTPUT/sae_best.pt"
echo "   thinking:     $OUTPUT/thinking_profile.json"
echo "   auto-labels:  $OUTPUT/auto_labels.json"
echo "============================================================"
