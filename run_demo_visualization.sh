#!/usr/bin/env bash
# run_demo_visualization.sh
# =========================
# Render a per-frame "thinking strip" video for a single demo episode.
# Requires the full pipeline outputs (SAE weights + thinking profile) from
# run_thinking_pipeline.sh to already exist.
#
# Usage:
#   bash run_demo_visualization.sh \
#       --zarr      /path/to/dataset.zarr \
#       --ckpt      /path/to/policy.ckpt  \
#       --sae-ckpt  /path/to/sae_best.pt  \
#       --thinking  /path/to/thinking_profile.json \
#       [--episode  0]                              \
#       [--output   demo_thinking.mp4]              \
#       [--env-type metaworld|adroit|robosuite]     \
#       [--fps 10]  [--d-hidden 8192]  [--k 32]    \
#       [--device cuda]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
ZARR=""
CKPT=""
SAE_CKPT=""
THINKING=""
EPISODE=0
OUTPUT="demo_thinking.mp4"
ENV_TYPE=""
HDF5=""
FPS=10
D_HIDDEN=8192
K=32
N_FEATURES=32
DEVICE="cuda"
CONDA_ENV="${CONDA_DEFAULT_ENV:-ipt}"

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --zarr)       ZARR="$2";      shift 2 ;;
        --ckpt)       CKPT="$2";      shift 2 ;;
        --sae-ckpt)   SAE_CKPT="$2";  shift 2 ;;
        --thinking)   THINKING="$2";  shift 2 ;;
        --episode)    EPISODE="$2";   shift 2 ;;
        --output)     OUTPUT="$2";    shift 2 ;;
        --env-type)   ENV_TYPE="$2";  shift 2 ;;
        --hdf5)       HDF5="$2";      shift 2 ;;
        --fps)        FPS="$2";       shift 2 ;;
        --d-hidden)   D_HIDDEN="$2";  shift 2 ;;
        --k)          K="$2";         shift 2 ;;
        --n-features) N_FEATURES="$2";shift 2 ;;
        --device)     DEVICE="$2";    shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Validate required args ────────────────────────────────────────────────────
MISSING=()
[[ -z "$ZARR"     ]] && MISSING+=(--zarr)
[[ -z "$CKPT"     ]] && MISSING+=(--ckpt)
[[ -z "$SAE_CKPT" ]] && MISSING+=(--sae-ckpt)
[[ -z "$THINKING" ]] && MISSING+=(--thinking)

if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo "ERROR: Missing required arguments: ${MISSING[*]}"
    echo "Usage: bash run_demo_visualization.sh --zarr <> --ckpt <> --sae-ckpt <> --thinking <> [options]"
    exit 1
fi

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
echo " IPT Demo Thinking Visualization"
echo "   zarr:      $ZARR"
echo "   ckpt:      $CKPT"
echo "   sae-ckpt:  $SAE_CKPT"
echo "   thinking:  $THINKING"
echo "   episode:   $EPISODE"
echo "   output:    $OUTPUT"
echo "   env-type:  ${ENV_TYPE:-auto-detect}"
echo "   hdf5:      ${HDF5:-(none — point cloud fallback)}"
echo "============================================================"
echo ""

HDF5_FLAG=""
if [[ -n "$HDF5" ]]; then
    HDF5_FLAG="--hdf5 $HDF5"
fi

$RUN visualize_demo_thinking.py \
    --zarr       "$ZARR"      \
    --checkpoint "$CKPT"      \
    --sae-ckpt   "$SAE_CKPT"  \
    --thinking   "$THINKING"  \
    --episode    "$EPISODE"   \
    --output     "$OUTPUT"    \
    --fps        "$FPS"       \
    --d-hidden   "$D_HIDDEN"  \
    --k          "$K"         \
    --n-features "$N_FEATURES"\
    --device     "$DEVICE"    \
    $ENV_FLAG                 \
    $HDF5_FLAG

echo ""
echo "Video saved to: $OUTPUT"
