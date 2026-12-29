#!/usr/bin/env bash
# The two helper servers that cap_pick_and_place asks in camera mode. Started once, they stay up between debug
# sessions, which saves about 85 seconds per start (cuRobo alone warms up for 72). 02a uses them if they run.
#   ./study/pick_and_place/helpers.sh start      SAM 3 on port 8020, cuRobo on port 8030; logs in tmp/
#   ./study/pick_and_place/helpers.sh stop
#   ./study/pick_and_place/helpers.sh status
cd "$(dirname "$0")/../.."
mkdir -p tmp
pid_on() { ss -ltnp 2>/dev/null | grep ":$1 " | grep -oP 'pid=\K\d+' | head -1; }
case "$1" in
  start)
    [ -n "$(pid_on 8020)" ] || CUDA_VISIBLE_DEVICES="${GPU:-1}" nohup .venv/bin/python robot/sam3_server.py > tmp/helper_sam3.log 2>&1 &
    [ -n "$(pid_on 8030)" ] || CUDA_VISIBLE_DEVICES="${GPU:-1}" nohup .venv/bin/python robot/curobo_server.py > tmp/helper_curobo.log 2>&1 &
    echo "starting; ready when both ports answer (about 85 s): ./study/pick_and_place/helpers.sh status" ;;
  stop)
    for PORT in 8020 8030; do
      PID=$(pid_on $PORT)
      if [ -n "$PID" ] && grep -qaE "sam3_server|curobo_server" "/proc/$PID/cmdline"; then kill "$PID" && echo "stopped the helper on port $PORT"; fi
    done ;;
  status|"")
    for PORT in 8020 8030; do
      PID=$(pid_on $PORT); if [ -n "$PID" ]; then STATE="running, pid $PID"; else STATE="not running"; fi
      echo "port $PORT: $STATE"
    done ;;
  *) echo "start, stop or status"; exit 1 ;;
esac
