#!/usr/bin/env bash
# ============================================================
# Generate Adroit Hand demonstrations → HDF5 (RGB + point cloud)
# Using VRL3 pre-trained RL expert policies + mj_envs + mujoco-py
# ============================================================
# Prerequisites:
#   See README_DEMOS.md for installation and checkpoint download.
#
# Usage:
#   bash generate_adroit_demos.sh                           # door (default)
#   TASK=hammer bash generate_adroit_demos.sh
#   TASK=pen NUM_DEMOS=50 bash generate_adroit_demos.sh
#
# All tasks: door | hammer | pen | relocate
# ============================================================

# ---- Python interpreter (ipt conda env) --------------------
# Using the absolute path guarantees PYTHONNOUSERSITE=1 behaviour and avoids
# relying on `conda activate` propagating correctly in a subshell.
PYTHON="${PYTHON:-/home/carl_ma/miniconda3/envs/ipt/bin/python}"

# ---- configurable variables --------------------------------

# Task short name (mj_envs): door | hammer | pen | relocate
TASK="${TASK:-door}"

# Root of the third_party folder (copied from DP3 repo)
THIRD_PARTY="${THIRD_PARTY:-/media/carl_ma/MyPassport/Riad/IPT/third_party}"

# Path to the matching VRL3 checkpoint.
# Download from: https://drive.google.com/file/d/1iNkSrLD_N4NrezLx58L1YoBBqYYg-33u/view
# Place as: $THIRD_PARTY/VRL3/ckpts/vrl3_door.pt  (and hammer/pen/relocate)
EXPERT_CKPT="${EXPERT_CKPT:-${THIRD_PARTY}/VRL3/ckpts/vrl3_${TASK}.pt}"

# Path to VRL3/src (needed to unpickle the agent from the .pt file)
VRL3_SRC="${VRL3_SRC:-${THIRD_PARTY}/VRL3/src}"

# Number of *successful* demos to collect
NUM_DEMOS="${NUM_DEMOS:-100}"

# Camera views (space-separated).
# Defaults (per task): door→top  hammer→top  pen→vil_camera  relocate→cam1
# Leave CAMERAS empty to use the task default.
CAMERAS="${CAMERAS:-}"

# Image resolution
IMG_HEIGHT="${IMG_HEIGHT:-84}"
IMG_WIDTH="${IMG_WIDTH:-84}"

# Points per cloud (N in the (N,6) array)
NUM_POINTS="${NUM_POINTS:-1024}"

# Torch device for VRL3 inference
# RTX 5090 (sm_120) requires PyTorch >= 2.7 nightly; use cpu until then
DEVICE="${DEVICE:-cpu}"

# Minimum sub-steps with goal_achieved=True to accept an episode
# Default 10 matches VRL3's own demo generation (sustained success requirement)
MIN_GOAL_ACHIEVED="${MIN_GOAL_ACHIEVED:-10}"

# Output directory
OUTPUT_DIR="${OUTPUT_DIR:-demos/adroit_${TASK}}"

# Safety cap on total rollout attempts
MAX_TRIES="${MAX_TRIES:-5000}"

# Random seed
SEED="${SEED:-42}"

# Optional world-frame point-cloud crop bounds (uncomment to enable):
# CROP_MIN="-10 -10 -0.499"
# CROP_MAX="10 10 10"

# ---- build command -----------------------------------------
CMD="PYTHONNOUSERSITE=1 MUJOCO_PATH=$HOME/.mujoco/mujoco210 MUJOCO_PY_MUJOCO_PATH=$HOME/.mujoco/mujoco210 LD_LIBRARY_PATH=$HOME/.mujoco/mujoco210/bin:\$LD_LIBRARY_PATH \
\"$PYTHON\" generate_adroit_demos.py \
    --task $TASK \
    --expert_ckpt \"$EXPERT_CKPT\" \
    --vrl3_src \"$VRL3_SRC\" \
    --num_demos $NUM_DEMOS \
    --img_height $IMG_HEIGHT \
    --img_width $IMG_WIDTH \
    --num_points $NUM_POINTS \
    --device $DEVICE \
    --min_goal_achieved $MIN_GOAL_ACHIEVED \
    --output_dir \"$OUTPUT_DIR\" \
    --max_tries $MAX_TRIES \
    --seed $SEED"

if [ -n "$CAMERAS" ]; then
    CMD="$CMD --cameras $CAMERAS"
fi

if [ -n "${CROP_MIN+x}" ] && [ -n "${CROP_MAX+x}" ]; then
    CMD="$CMD --crop_min $CROP_MIN --crop_max $CROP_MAX"
fi

# ---- run ---------------------------------------------------
cd "$(dirname "$0")"
echo "=============================================="
echo " Task             : $TASK"
echo " Expert ckpt      : $EXPERT_CKPT"
echo " VRL3 src         : $VRL3_SRC"
[ ! -f "$EXPERT_CKPT" ] && echo "[ERROR] Checkpoint not found: $EXPERT_CKPT" && echo "Download from: https://drive.google.com/file/d/1iNkSrLD_N4NrezLx58L1YoBBqYYg-33u/view" && exit 1
echo " Demos            : $NUM_DEMOS"
echo " Cameras          : ${CAMERAS:-<task default>}"
echo " Resolution       : ${IMG_HEIGHT}x${IMG_WIDTH}"
echo " Num points       : $NUM_POINTS"
echo " Device           : $DEVICE"
echo " Output dir       : $OUTPUT_DIR"
echo " Seed             : $SEED"
echo "=============================================="

eval $CMD
