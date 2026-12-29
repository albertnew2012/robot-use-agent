#!/usr/bin/env bash
# The four steps of study/lying_can, each with the Python it needs.
#   ./study/lying_can/run.sh            all four
#   ./study/lying_can/run.sh 01b        one of them (01a, 01b, 01c, 01d)
# 01a needs the LIBERO simulator (Python 3.8 from openpi-pytorch, as ./run_libero.sh uses it); 01b to 01d run in
# .venv and need only the files that 01a saved in data/lying_can.
set -e
cd "$(dirname "$0")/../.."
OPENPI="${OPENPI:-$HOME/Desktop/openpi-pytorch}"
for STEP in ${@:-01a 01b 01c 01d}; do
  case $STEP in
    01a) unset CUDA_VISIBLE_DEVICES
         LIBERO_CONFIG_PATH="$OPENPI/examples/libero/.libero" PYTHONPATH="$OPENPI/third_party/libero" MUJOCO_GL=egl \
         MUJOCO_EGL_DEVICE_ID="${SIM_GPU:-1}" "$OPENPI/examples/libero/.venv/bin/python" study/lying_can/01a_capture.py ;;
    01b) .venv/bin/python study/lying_can/01b_outline.py ;;
    01c) .venv/bin/python study/lying_can/01c_points.py ;;
    01d) .venv/bin/python study/lying_can/01d_lean.py ;;
    *)   echo "unknown step $STEP"; exit 1 ;;
  esac
done
