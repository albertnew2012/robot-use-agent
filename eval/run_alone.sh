#!/usr/bin/env bash
# pi0.5 alone on some cases, in the background-friendly way.  eval/run_alone.sh CASES.json OUT PORT GPU SECONDS CAMERAS CASE...
OPENPI="${OPENPI:-$HOME/Desktop/openpi-pytorch}"; cd "$(dirname "$0")/.."
CASES=$1 OUT=$2 PORT=$3 GPU=$4 SECS=$5 CAMS=$6; shift 6; unset CUDA_VISIBLE_DEVICES
export PYTHONDONTWRITEBYTECODE=1 LIBERO_CONFIG_PATH="$OPENPI/examples/libero/.libero" PYTHONPATH="$OPENPI/third_party/libero"
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=$GPU OMP_NUM_THREADS=2
exec "$OPENPI/examples/libero/.venv/bin/python" eval/alone.py "$CASES" "$OUT" "$PORT" "$SECS" "$CAMS" "$@"
