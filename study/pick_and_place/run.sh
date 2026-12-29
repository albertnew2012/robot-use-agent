#!/usr/bin/env bash
# study/pick_and_place without a debugger: sets the scene up and runs cap_pick_and_place once, start to finish.
#   ./study/pick_and_place/run.sh
# Uses the Python 3.8 of openpi-pytorch's LIBERO, as ./run_libero.sh does; starts the SAM 3 and cuRobo servers itself.
set -e
cd "$(dirname "$0")/../.."
OPENPI="${OPENPI:-$HOME/Desktop/openpi-pytorch}"
unset CUDA_VISIBLE_DEVICES
LIBERO_CONFIG_PATH="$OPENPI/examples/libero/.libero" PYTHONPATH="$OPENPI/third_party/libero" MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID="${SIM_GPU:-1}" exec "$OPENPI/examples/libero/.venv/bin/python" study/pick_and_place/02a_pick_and_place.py
