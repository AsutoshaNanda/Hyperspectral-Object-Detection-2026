#!/usr/bin/env bash
# Mac-side: after both RT-DETR models are fetched (fetch_when_done.sh prints ALL_FETCHED) and the
# Cascade queue has finished, copy Cascade's small result files, then STOP (not destroy) the instance.
# Safety cap: if Cascade is not finished by CAP_UTC, stop anyway (credit protection).
set -uo pipefail
HOST="root@<BOX_IP>"; PORT="<SSH_PORT>"; INSTANCE="<INSTANCE_ID>"
SSH="ssh -p $PORT -o LogLevel=ERROR -o ConnectTimeout=20 $HOST"
FETCH_OUT="$1"                      # output file of fetch_when_done.sh
CAP_UTC=${2:-0700}
DEST="<project-folder>/Submission/FINAL_phase2/cascade"
until grep -q ALL_FETCHED "$FETCH_OUT" 2>/dev/null; do sleep 300; done
echo "[$(date -u +%H:%M)] both RT-DETR models fetched"
while :; do
  $SSH "grep -q CASCADE_QUEUE_DONE /workspace/cascade/queue.log" < /dev/null 2>/dev/null && break
  [ "$(date -u +%H%M)" -ge "$CAP_UTC" ] && { echo "cap reached, cascade unfinished"; break; }
  sleep 300
done
mkdir -p "$DEST"
for f in queue.log ruler.log cascade_holdout_ultra.json cascade_hsi16.py; do
  scp -P $PORT -o LogLevel=ERROR "$HOST:/workspace/cascade/$f" "$DEST/" 2>/dev/null
done
cat "$DEST/queue.log" 2>/dev/null | tail -6
echo "[$(date -u +%H:%M)] stopping instance $INSTANCE (stop, NOT destroy)"
$SSH '/opt/instance-tools/bin/vastai stop instance '"$INSTANCE"' --api-key "$CONTAINER_API_KEY"' < /dev/null 2>&1 | tail -3
sleep 90
$SSH 'echo still-reachable' < /dev/null 2>&1 | tail -1
echo FINALIZE_DONE
