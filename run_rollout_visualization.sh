#!/usr/bin/env bash
# run_rollout_visualization.sh
# ============================
# Run a LIVE rollout in the MetaWorld sim and render a per-frame
# "thinking strip" video using the SAE analysis pipeline outputs.
#
# Usage:
#   bash run_rollout_visualization.sh \
#       --config    IPT_3d/policy/config/metaworld_door_open_v3.yaml \
#       --ckpt      /path/to/policy.ckpt  \
#       --sae-ckpt  /path/to/sae_best.pt  \
#       --thinking  /path/to/thinking_profile.json \
#       [--output   rollout_thinking.mp4]           \
#       [--task     door-open-v3]                   \
#       [--camera   topview]                        \
#       [--seed     0] [--max-steps 200]            \
#       [--render-size 480] [--fps 10]              \
#       [--d-hidden 8192] [--k 32]                  \
#       [--env-type metaworld] [--device cuda]      \
#       [--zarr     path/to/dataset.zarr]           \
#       [--no-live]   # disable live display windows
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── Defaults ──────────────────────────────────────────────────────────────────
CONFIG=""
CKPT=""
SAE_CKPT=""
THINKING=""
OUTPUT="rollout_thinking.mp4"
ENV_TYPE=""
TASK=""
CAMERA=""
SEED=0
MAX_STEPS=200
RENDER_SIZE=480
FPS=10
D_HIDDEN=8192
K=32
N_FEATURES=32
DEVICE="cuda"
NO_LIVE=false
ZARR=""
CONDA_ENV="${CONDA_DEFAULT_ENV:-ipt}"

# ── Parse arguments ───────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)      CONFIG="$2";       shift 2 ;;
        --ckpt)        CKPT="$2";         shift 2 ;;
        --sae-ckpt)    SAE_CKPT="$2";     shift 2 ;;
        --thinking)    THINKING="$2";     shift 2 ;;
        --output)      OUTPUT="$2";       shift 2 ;;
        --env-type)    ENV_TYPE="$2";     shift 2 ;;
        --task)        TASK="$2";         shift 2 ;;
        --camera)      CAMERA="$2";       shift 2 ;;
        --seed)        SEED="$2";         shift 2 ;;
        --max-steps)   MAX_STEPS="$2";    shift 2 ;;
        --render-size) RENDER_SIZE="$2";  shift 2 ;;
        --fps)         FPS="$2";          shift 2 ;;
        --d-hidden)    D_HIDDEN="$2";     shift 2 ;;
        --k)           K="$2";            shift 2 ;;
        --n-features)  N_FEATURES="$2";   shift 2 ;;
        --device)      DEVICE="$2";       shift 2 ;;
        --no-live)     NO_LIVE=true;      shift   ;;
        --zarr)        ZARR="$2";         shift 2 ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

# ── Validate required args ────────────────────────────────────────────────────
MISSING=()
[[ -z "$CONFIG"   ]] && MISSING+=(--config)
[[ -z "$CKPT"     ]] && MISSING+=(--ckpt)
[[ -z "$SAE_CKPT" ]] && MISSING+=(--sae-ckpt)
[[ -z "$THINKING" ]] && MISSING+=(--thinking)

if [[ ${#MISSING[@]} -gt 0 ]]; then
    echo "ERROR: Missing required arguments: ${MISSING[*]}"
    echo "Usage: bash run_rollout_visualization.sh --config <> --ckpt <> --sae-ckpt <> --thinking <> [options]"
    exit 1
fi

# Verify conda environment
ACTIVE_ENV="${CONDA_DEFAULT_ENV:-base}"
if [[ "$ACTIVE_ENV" != "$CONDA_ENV" ]]; then
    echo "WARNING: expecting conda env '${CONDA_ENV}' but '${ACTIVE_ENV}' is active."
    echo "  Run: conda activate ${CONDA_ENV}"
fi

# Build optional flag strings
ENV_FLAG="";     [[ -n "$ENV_TYPE" ]] && ENV_FLAG="--env-type $ENV_TYPE"
TASK_FLAG="";   [[ -n "$TASK"     ]] && TASK_FLAG="--task $TASK"
CAMERA_FLAG=""; [[ -n "$CAMERA"   ]] && CAMERA_FLAG="--camera $CAMERA"
LIVE_FLAG="";   [[ "$NO_LIVE" == "true" ]] && LIVE_FLAG="--no-live"
ZARR_FLAG="";   [[ -n "$ZARR" ]] && ZARR_FLAG="--zarr $ZARR"

RUN="python"
cd "$SCRIPT_DIR"

echo "============================================================"
echo " IPT Rollout Thinking Visualization"
echo "   config:     $CONFIG"
echo "   ckpt:       $CKPT"
echo "   sae-ckpt:   $SAE_CKPT"
echo "   thinking:   $THINKING"
echo "   output:     $OUTPUT"
echo "   task:       ${TASK:-(from config)}"
echo "   camera:     ${CAMERA:-(from config)}"
echo "   seed:       $SEED"
echo "   max-steps:  $MAX_STEPS"
echo "   env-type:   ${ENV_TYPE:-auto-detect}"
echo "   live:       $( [[ '$NO_LIVE' == 'true' ]] && echo 'OFF (--no-live)' || echo 'ON' )"
echo "   zarr:       ${ZARR:-(not provided, will use cached corr if available)}"
echo "============================================================"
echo ""

$RUN visualize_rollout_thinking.py \
    --config      "$CONFIG"     \
    --ckpt        "$CKPT"       \
    --sae-ckpt    "$SAE_CKPT"   \
    --thinking    "$THINKING"   \
    --output      "$OUTPUT"     \
    --seed        "$SEED"       \
    --max-steps   "$MAX_STEPS"  \
    --render-size "$RENDER_SIZE"\
    --fps         "$FPS"        \
    --d-hidden    "$D_HIDDEN"   \
    --k           "$K"          \
    --n-features  "$N_FEATURES" \
    --device      "$DEVICE"     \
    $ENV_FLAG                   \
    $TASK_FLAG                  \
    $CAMERA_FLAG                \
    $LIVE_FLAG                  \
    $ZARR_FLAG

echo ""
echo "Video saved to: $OUTPUT"
