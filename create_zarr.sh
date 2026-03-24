#!/usr/bin/env bash
# ============================================================
# create_zarr.sh
# Convert an HDF5 demo file to a Zarr store using a YAML config.
#
# Run with defaults:
#   bash create_zarr.sh
#
# Override any variable via env:
#   ENV=adroit_hammer bash create_zarr.sh
#   ENV=adroit TASK=pen HDF5=... bash create_zarr.sh   # resolves config/adroit_pen.yaml
#   ENV=metaworld TASK=drawer-open HDF5=... bash create_zarr.sh
#   ENV=adroit_hammer LIMIT=5 bash create_zarr.sh   # smoke-test with 5 episodes
# ============================================================

PYTHON="/home/carl_ma/miniconda3/envs/ipt/bin/python"

# Root of the IPT project (directory containing this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---- Environment / task ----
# ENV selects the YAML config under config/.
# Supported values: adroit_hammer  adroit_door  adroit_pen  adroit_relocate
#                   adroit  (use with TASK=hammer|door|pen|relocate)
#                   metaworld
#                   dexart_faucet  dexart_bucket  dexart_toilet
#                   robosuite
ENV=${ENV:-"adroit_hammer"}

# ---- Config file ----
# Resolution order:
#   1. Explicit CONFIG env var
#   2. config/${ENV}.yaml              (e.g. ENV=adroit_hammer)
#   3. config/${ENV}_${TASK}.yaml      (e.g. ENV=adroit TASK=pen → adroit_pen.yaml)
if [[ -z "${CONFIG}" ]]; then
    _EXACT="${SCRIPT_DIR}/config/${ENV}.yaml"
    _COMBINED="${SCRIPT_DIR}/config/${ENV}_${TASK}.yaml"
    if [[ -f "${_EXACT}" ]]; then
        CONFIG="${_EXACT}"
    elif [[ -n "${TASK}" && -f "${_COMBINED}" ]]; then
        CONFIG="${_COMBINED}"
    else
        # fall back — let the validator below report the missing file
        CONFIG="${_EXACT}"
    fi
fi

# ---- Input HDF5 demo file ----
# Set HDF5 to the path of your demo file, or let the defaults below resolve it.
# The defaults assume the standard output layout from the demo generation scripts.
if [[ -z "${HDF5}" ]]; then
    # Normalise: adroit+pen → adroit_pen for the lookup below
    _ENV_TASK="${ENV}${TASK:+_${TASK}}"
    case "${_ENV_TASK}" in
        adroit_hammer)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/adroit/demos/adroit_hammer/adroit_hammer_top_100demos.hdf5" ;;
        adroit_door)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/adroit/demos/adroit_door/adroit_door_top_100demos.hdf5" ;;
        adroit_pen)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/adroit/demos/adroit_pen/adroit_pen_vil_camera_100demos.hdf5" ;;
        adroit_relocate)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/adroit/demos/adroit_relocate/adroit_relocate_cam1_100demos.hdf5" ;;
        metaworld*)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/Metaworld/demos/${TASK:-pick-place-v3}/${TASK:-pick-place-v3}_corner3_100demos.hdf5" ;;
        dexart_faucet)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/dexart-release/demos/faucet/faucet_100demos.hdf5" ;;
        dexart_bucket)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/dexart-release/demos/bucket/bucket_100demos.hdf5" ;;
        dexart_toilet)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/dexart-release/demos/toilet/toilet_100demos.hdf5" ;;
        robosuite*)
            HDF5="${SCRIPT_DIR}/IPT_3d/env/robosuite/demos/robosuite_100demos.hdf5" ;;
        *)
            echo "[ERROR] Cannot infer HDF5 path for ENV='${ENV}' TASK='${TASK}'. Set HDF5 explicitly."
            exit 1 ;;
    esac
fi

# ---- Output Zarr store ----
# Name includes task when set (e.g. metaworld_drawer-open-v3.zarr)
_ZARR_SUFFIX="${ENV}${TASK:+_${TASK}}"
OUTPUT=${OUTPUT:-"${SCRIPT_DIR}/zarr/${_ZARR_SUFFIX}.zarr"}

# ---- Optional: override task name (useful for MetaWorld multi-task) ----
TASK=${TASK:-""}

# ---- Optional: limit number of episodes (for quick smoke tests) ----
LIMIT=${LIMIT:-""}

# ============================================================
# Validate inputs
# ============================================================

if [[ ! -f "${CONFIG}" ]]; then
    echo "[ERROR] Config file not found: ${CONFIG}"
    exit 1
fi

if [[ ! -f "${HDF5}" ]]; then
    echo "[ERROR] HDF5 file not found: ${HDF5}"
    echo "        Set HDF5=/path/to/your/file.hdf5 or generate demos first."
    exit 1
fi

# ============================================================
# Run conversion
# ============================================================

echo "ENV:    ${ENV}"
echo "Config: ${CONFIG}"
echo "HDF5:   ${HDF5}"
echo "Output: ${OUTPUT}"
[[ -n "${TASK}"  ]] && echo "Task:   ${TASK}"
[[ -n "${LIMIT}" ]] && echo "Limit:  ${LIMIT} episodes"
echo ""

EXTRA_ARGS=""
[[ -n "${TASK}"  ]] && EXTRA_ARGS="${EXTRA_ARGS} --task ${TASK}"
[[ -n "${LIMIT}" ]] && EXTRA_ARGS="${EXTRA_ARGS} --limit ${LIMIT}"

"${PYTHON}" "${SCRIPT_DIR}/create_zarr.py" \
    --config  "${CONFIG}"  \
    --hdf5    "${HDF5}"    \
    --output  "${OUTPUT}"  \
    ${EXTRA_ARGS}
