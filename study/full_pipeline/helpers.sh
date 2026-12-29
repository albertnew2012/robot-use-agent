#!/usr/bin/env bash
# The three servers the robot server asks in the full pipeline. They are not debugged. Started once, they stay up
# between debug sessions (GR00T takes about a minute to load, cuRobo about 70 seconds to warm up).
#   ./study/full_pipeline/helpers.sh start     starts those that do not run yet and waits until all three answer
#   ./study/full_pipeline/helpers.sh stop
#   ./study/full_pipeline/helpers.sh status
# port 8005: GR00T N1.7 policy (robot/groot_server.py, Isaac-GR00T's venv)      log: tmp/helper_policy.log
# port 8020: SAM 3 outlines    (robot/sam3_server.py, .venv)                    log: tmp/helper_sam3.log
# port 8030: cuRobo paths      (robot/curobo_server.py, .venv)                  log: tmp/helper_curobo.log
cd "$(dirname "$0")/../.."
mkdir -p tmp
GROOT="${GROOT:-$HOME/Desktop/Isaac-GR00T}"
GPU="${GPU:-1}"
PORTS="8005 8020 8030"
pid_on() { ss -ltnp 2>/dev/null | grep ":$1 " | grep -oP 'pid=\K\d+' | head -1; }
name_of() { case "$1" in 8005) echo policy ;; 8020) echo sam3 ;; 8030) echo curobo ;; esac; }
case "$1" in
  start)
    [ -n "$(pid_on 8005)" ] || CUDA_VISIBLE_DEVICES="$GPU" nohup "$GROOT/.venv/bin/python" robot/groot_server.py --port 8005 > tmp/helper_policy.log 2>&1 &
    [ -n "$(pid_on 8020)" ] || CUDA_VISIBLE_DEVICES="$GPU" nohup .venv/bin/python robot/sam3_server.py > tmp/helper_sam3.log 2>&1 &
    [ -n "$(pid_on 8030)" ] || CUDA_VISIBLE_DEVICES="$GPU" nohup .venv/bin/python robot/curobo_server.py > tmp/helper_curobo.log 2>&1 &
    START=$(date +%s); SAID=""
    while true; do
      WAITING=""
      for PORT in $PORTS; do
        if [ -n "$(pid_on "$PORT")" ]; then
          case "$SAID" in *" $PORT"*) ;; *) echo "helper $(name_of "$PORT"): answers on port $PORT after $(( $(date +%s) - START )) s"; SAID="$SAID $PORT" ;; esac
        else
          WAITING="$WAITING $(name_of "$PORT")"
        fi
      done
      [ -z "$WAITING" ] && break
      if [ $(( $(date +%s) - START )) -gt 300 ]; then
        echo "not up after 300 s:$WAITING; see tmp/helper_<name>.log"; exit 1
      fi
      sleep 2
    done ;;
  stop)
    for PORT in $PORTS; do
      PID=$(pid_on "$PORT")
      if [ -n "$PID" ] && grep -qaE "groot_server|sam3_server|curobo_server" "/proc/$PID/cmdline"; then
        kill "$PID" && echo "stopped helper $(name_of "$PORT") on port $PORT"
      fi
    done ;;
  status|"")
    for PORT in $PORTS; do
      PID=$(pid_on "$PORT"); if [ -n "$PID" ]; then STATE="running, pid $PID"; else STATE="not running"; fi
      echo "helper $(name_of "$PORT"), port $PORT: $STATE"
    done ;;
  *) echo "start, stop or status"; exit 1 ;;
esac
