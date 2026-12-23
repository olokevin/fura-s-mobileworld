#!/bin/bash
# Prompt / memory baselines from ACL Appendix D.3:
#   awm          Agent Workflow Memory (external reflector LLM, methods/prompt_icl/memory_methods.py)
#   tfgrpo       Training-Free GRPO (external reflector LLM, methods/prompt_icl/memory_methods.py)
#   consistency  Self-generated consistency guidelines (no external LLM, methods/prompt_icl/consistency.py)
#
# Usage: memory_baselines.sh <method: awm|tfgrpo|consistency> <out dir> <task(s)> <gpu> <first container> <port>...
# Env: BUDGET (480), ROUND (8), TEMP (0.7), EVAL_REPS (16), STOP_AFTER (2), NC (8), MEM (0.35),
#      REFLECT_URL (http://127.0.0.1:8390/v1), REFLECT_NAME (reflect),
#      consistency: SAMPLES (8), EVAL_EVERY (3)
set -u
. "$(dirname "$0")/lib.sh"
method=$1; out=$2; task=$3; gpu=$4; c0=$5; shift 5; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.35}" || { stop_port "${ports[@]}"; exit 1; }; done
srv=$(servers_of "${ports[@]}")
envs=$(envs_from "$c0" "${NC:-8}")
case "$method" in
  awm|tfgrpo)
    "$PY" -u "$ROOT/methods/prompt_icl/memory_methods.py" --method "$method" --task "$task" \
      --temperature "${TEMP:-0.7}" --round "${ROUND:-8}" --budget "${BUDGET:-480}" \
      --eval-reps "${EVAL_REPS:-16}" --stop-after "${STOP_AFTER:-2}" \
      --reflect-url "${REFLECT_URL:-http://127.0.0.1:8390/v1}" --reflect-model "${REFLECT_NAME:-reflect}" \
      --servers "$srv" --envs "$envs" --out "$out"
    ;;
  consistency)
    "$PY" -u "$ROOT/methods/prompt_icl/consistency.py" --task "$task" --samples "${SAMPLES:-8}" \
      --budget "${BUDGET:-480}" --eval-every "${EVAL_EVERY:-3}" --eval-reps "${EVAL_REPS:-8}" \
      --stop-after "${STOP_AFTER:-2}" --servers "$srv" --envs "$envs" --out "$out"
    ;;
  *)
    echo "Unknown method: $method (expected awm | tfgrpo | consistency)" >&2
    stop_port "${ports[@]}"
    exit 2
    ;;
esac
rc=$?
stop_port "${ports[@]}"
exit $rc
