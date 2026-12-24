#!/usr/bin/env bash
# The toy airplane in Isaac Sim behind the robot server (port 8900 unless --port is given).
#   ./run_plane.sh --seed 5000                         policy: GR00T from robot/groot_server.py on --policy-port (8000)
#   ./run_plane.sh --seed 5000 --policy scripted:0.3   a scripted stand-in that lets go of things now and then
cd "$(dirname "$0")"
OMNI_KIT_ACCEPT_EULA=YES exec ~/isaaclab-env/bin/python robot/robot_server.py --world plane "$@"
