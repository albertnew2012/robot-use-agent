#!/usr/bin/env bash
# study/full_pipeline without a debugger: the robot server (03a) in the background, then the agent (03c) to the end.
#   ./study/full_pipeline/run.sh
# The same run as  SIM_ARGS="--cases eval/cases_groot.json --policy groot --policy-port 8005 --cameras --curobo" ./run_case.sh g-t0-e17
# ROBOT_PORT=... uses another port than 8900 for the robot server.
set -e
cd "$(dirname "$0")/../.."
OPENPI="${OPENPI:-$HOME/Desktop/openpi-pytorch}"
mkdir -p tmp runs
unset CUDA_VISIBLE_DEVICES
LIBERO_CONFIG_PATH="$OPENPI/examples/libero/.libero" PYTHONPATH="$OPENPI/third_party/libero" MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID="${SIM_GPU:-1}" "$OPENPI/examples/libero/.venv/bin/python" study/full_pipeline/03a_robot_server.py \
  > tmp/full_pipeline_robot.log 2>&1 &
SIM=$!
trap 'kill $SIM 2>/dev/null' EXIT
echo "robot server starting (pid $SIM), its output: tmp/full_pipeline_robot.log"
.venv/bin/python study/full_pipeline/03c_agent.py
