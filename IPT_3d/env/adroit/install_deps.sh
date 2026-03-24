#!/usr/bin/env bash
# ============================================================
# Install Adroit demo generation dependencies
# All source code comes from the local third_party/ folder.
# Run once inside the 'ipt' conda environment:
#   conda activate ipt && bash install_deps.sh
# ============================================================
set -e

TP="/media/carl_ma/MyPassport/Riad/IPT/third_party"

# ---- 1. MuJoCo 2.1 library path ------------------------------------
# The binaries are already at ~/.mujoco/mujoco210
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin"
export MUJOCO_PY_MUJOCO_PATH="$HOME/.mujoco/mujoco210"

echo "======================================================"
echo " LD_LIBRARY_PATH set for MuJoCo 2.1"
echo "======================================================"

# ---- 2. Patch cymj.pyx for Cython >= 3 compatibility --------------
# Newer Cython requires 'noexcept' on C callbacks that are assigned
# to 'noexcept nogil' function pointers.
CYMJ="$TP/mujoco-py-2.1.2.14/mujoco_py/cymj.pyx"
sed -i 's/cdef void c_warning_callback(const char \*msg) with gil:/cdef void c_warning_callback(const char *msg) noexcept with gil:/' "$CYMJ"
sed -i 's/cdef void c_error_callback(const char \*msg) with gil:/cdef void c_error_callback(const char *msg) noexcept with gil:/' "$CYMJ"
echo "  cymj.pyx patched for Cython >= 3"

# ---- 3. mujoco-py 2.1 ----------------------------------------------
echo ""
echo "[1/4] Installing mujoco-py 2.1.2.14 ..."
cd "$TP/mujoco-py-2.1.2.14"
pip install -e .

# ---- 3. gym 0.21.0 -------------------------------------------------
echo ""
echo "[2/4] Installing gym 0.21.0 ..."
cd "$TP/gym-0.21.0"
pip install -e .

# ---- 4. mj_envs ----------------------------------------------------
echo ""
echo "[3/4] Installing mj_envs ..."
cd "$TP/rrl-dependencies/mj_envs"
pip install -e .

# ---- 5. mjrl --------------------------------------------------------
echo ""
echo "[4/4] Installing mjrl ..."
cd "$TP/rrl-dependencies/mjrl"
pip install -e .

# ---- 6. Sanity check -----------------------------------------------
echo ""
echo "======================================================"
echo " Verifying installs ..."
echo "======================================================"
python -c "import mujoco_py;       print('  mujoco_py  OK')"
python -c "import gym; print('  gym', gym.__version__, 'OK')"
python -c "import mj_envs;         print('  mj_envs    OK')"
python -c "from mjrl.utils.gym_env import GymEnv; print('  mjrl       OK')"

echo ""
echo "======================================================"
echo " All dependencies installed."
echo ""
echo " NEXT STEP: Download VRL3 checkpoints (one-time):"
echo "   URL: https://drive.google.com/file/d/1iNkSrLD_N4NrezLx58L1YoBBqYYg-33u/view"
echo "   Place files in: $TP/VRL3/ckpts/"
echo "     vrl3_door.pt  vrl3_hammer.pt  vrl3_pen.pt  vrl3_relocate.pt"
echo ""
echo " Then run:"
echo "   bash generate_adroit_demos.sh"
echo "======================================================"
