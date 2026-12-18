#!/usr/bin/env bash
# Mac-side watcher: when each run finishes on the vast box, copy its selected checkpoint + metadata
# to Submission/FINAL_phase2/<run>/ and verify the sha256 matches the box copy.
set -uo pipefail
HOST="root@<BOX_IP>"; PORT="<SSH_PORT>"
DEST="<project-folder>/Submission/FINAL_phase2"
SSH="ssh -p $PORT -o LogLevel=ERROR -o ConnectTimeout=20 $HOST"
mark(){ [ "$1" = selftrain_all ] && echo SELFTRAIN_ALL_DONE || echo COMBO_ALL_DONE; }
done_runs=""
while :; do
  for n in selftrain_all combo_all; do
    case " $done_runs " in *" $n "*) continue;; esac
    line=$($SSH "grep -a '$(mark $n)' /workspace/$n/run.log" < /dev/null 2>/dev/null)
    [ -z "$line" ] && continue
    echo "[$(date -u +%H:%M)] $n finished: $line"
    mkdir -p "$DEST/$n"
    ck=$($SSH "python3 -c \"import json;print(json.load(open('/workspace/$n/selection.json'))['selected_checkpoint'])\"" < /dev/null)
    for f in selection.json evaluation.json data_audit.json run_config.json inference_geometry.json split_manifest.json dataset.yaml; do
      scp -P $PORT -o LogLevel=ERROR "$HOST:/workspace/$n/$f" "$DEST/$n/" 2>/dev/null
    done
    scp -P $PORT -o LogLevel=ERROR "$HOST:$ck" "$DEST/$n/best.pt"
    remote=$($SSH "sha256sum '$ck' | cut -c1-64" < /dev/null)
    local_sha=$(shasum -a 256 "$DEST/$n/best.pt" | cut -c1-64)
    if [ "$remote" = "$local_sha" ]; then echo "  $n best.pt copied, sha256 OK $local_sha"; else echo "  $n SHA MISMATCH remote=$remote local=$local_sha"; fi
    done_runs="$done_runs $n"
  done
  case " $done_runs " in *" selftrain_all "*" combo_all "*) echo "ALL_FETCHED"; exit 0;; esac
  sleep 300
done
