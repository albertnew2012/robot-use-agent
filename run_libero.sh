#!/usr/bin/env bash
# Starts the LIBERO robot server from openpi-pytorch's simulator venv, rendering on GPU 1.
# Extra arguments go to robot_server.py, e.g. ./run_libero.sh --case ketchup
set -e
OPENPI="${OPENPI:-$HOME/Desktop/openpi-pytorch}"
cd "$(dirname "$0")"
unset CUDA_VISIBLE_DEVICES                     # robosuite's EGL code cannot parse GPU UUIDs
export LIBERO_CONFIG_PATH="$OPENPI/examples/libero/.libero"   # that repo's LIBERO, not ~/.libero
export PYTHONPATH="$OPENPI/third_party/libero" MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="${SIM_GPU:-1}"
exec "$OPENPI/examples/libero/.venv/bin/python" robot/robot_server.py --world libero "$@"
