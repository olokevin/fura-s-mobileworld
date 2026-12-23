#!/bin/bash
# Merge several single-task FuRA-S runs and evaluate the merged model on every task (greedy).
# Usage: merge_eval.sh <out dir> <gpu> <port> <first container> <n containers> <method> '<opts json>' <run>...
#   run = <name>=<task>=<ES history.jsonl | BP c_s<step>.pt>
#   method = ta | ties | iso_dense | iso_c (ta with unit-retention lam from the runs' Gram) | seed_ties | seed_drop
# Env: REPS (64 episodes per task), TEMP (0), MEM (0.35)
# Example: merge_eval.sh merge/ties20 0 8370 0 16 ties '{"density":0.2}' R=MastodonReplyTask=runs/R/c_s10.pt ...
set -u
. "$(dirname "$0")/lib.sh"
out=$1; gpu=$2; port=$3; c0=$4; nc=$5; method=$6; opts=$7; shift 7
mkdir -p "$out"
src=(); jobs=()
for r in "$@"; do
  IFS== read -r name task path <<< "$r"
  case "$path" in *.pt) src+=(--ckpt "$path");; *) src+=(--history "$path");; esac
  jobs+=("$name=$task:-:${REPS:-64}")
done
srv=$(servers_of "$port")
stop_port "$port"
WORKER=merge_worker.WorkerExtension start_server "$gpu" "$port" "$out/server.log" "${MEM:-0.35}"
must() { "$@" || { echo "failed: $*" >&2; stop_port "$port"; exit 1; }; }  # never evaluate an unmerged model
must $PY "$MWT/methods/merge.py" --servers "$srv" "${src[@]}" init
must $PY "$MWT/methods/merge.py" --servers "$srv" "${src[@]}" analyze --out "$out/analyze.json" > /dev/null
must $PY "$MWT/methods/merge.py" --servers "$srv" "${src[@]}" apply --method "$method" --opts "$opts" \
  --gram "$out/analyze.json" --out "$out/merge.json"
evaluate "$srv" "$(envs_from "$c0" "$nc")" "$out/eval" "${TEMP:-0}" "${jobs[@]}"
stop_port "$port"
