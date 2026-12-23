#!/bin/bash
# GEPA (methods/gepa.py) on several MobileWorld tasks at once: one policy server (MAI-UI-2B, weights fixed) shared by
# all tasks, one reflection LM server, each task on its own containers. Servers are stopped at the end.
# Usage: gepa_tasks.sh <out dir> <policy gpu> <reflection gpu> <task>:<first container>:<n containers>...
# <reflection gpu> = self: the policy model reflects on its own episodes (same server, no second model).
# <reflection gpu> = remote: use a reflection server already listening on 127.0.0.1:$RPORT (served name "reflect").
# Env: BUDGET (480 rollouts), STOP (stop-at, default 0.9), REFLECT_MODEL (Qwen/Qwen3.5-27B-GPTQ-Int4),
#      PPORT (8370), RPORT (8390), RMEM (0.85), RARGS (extra vLLM args of the reflection server), SEED (0)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; pgpu=$2; rgpu=$3; shift 3
pport=${PPORT:-8370}; rport=${RPORT:-8390}
RM="$REFLECT_MODEL"
mkdir -p "$out"
if [ "$rgpu" = remote ]; then stop_port "$pport"; else stop_port "$pport" "$rport"; fi
if [ "$rgpu" = remote ]; then
  # reflection LM already served elsewhere (e.g. tunnelled from another host), OpenAI API at 127.0.0.1:$RPORT/v1,
  # model name "reflect"; it is not started or stopped here
  start_server "$pgpu" "$pport" "$out/policy_server.log" "${PMEM:-0.3}" || exit 1
  rurl=http://127.0.0.1:$rport/v1; rmodel=reflect; rport=
elif [ "$rgpu" = self ]; then
  # reflection prompts are up to ~7k tokens, plus up to 8k generated
  export MAXLEN=32768; start_server "$pgpu" "$pport" "$out/policy_server.log" 0.3 || exit 1
  rurl=http://127.0.0.1:$pport/v1; rmodel="$SERVED_NAME"; rport=
else
start_server "$pgpu" "$pport" "$out/policy_server.log" 0.3 || exit 1
CUDA_VISIBLE_DEVICES=$rgpu nohup "$VLLM_BIN" serve "$RM" --served-model-name reflect \
  --host 127.0.0.1 --port "$rport" --gpu-memory-utilization "${RMEM:-0.85}" --max-model-len 32768 \
  --language-model-only --reasoning-parser qwen3 ${RARGS:---max-num-seqs 4 --enforce-eager} \
  > "$out/reflect_server.log" 2>&1 &
until curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$rport/health" | grep -q 200; do
  grep -q "Engine core initialization failed" "$out/reflect_server.log" && { echo "reflection server failed"; stop_port "$pport"; exit 1; }
  sleep 10
done
rurl=http://127.0.0.1:$rport/v1; rmodel=reflect
fi
pids=()
for spec in "$@"; do
  IFS=: read -r task c0 nc <<< "$spec"
  $PY -u "$MWT/methods/gepa.py" --task "$task" --servers "$(servers_of "$pport")" --envs "$(envs_from "$c0" "$nc")" \
    --reflect-url "$rurl" --reflect-model "$rmodel" --budget "${BUDGET:-480}" \
    --stop-at "${STOP:-0.9}" --seed "${SEED:-0}" --out "$out/$task" > "$out/$task.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"  # not the reflection server, which is also a child of this shell
stop_port "$pport" $rport
echo "$(date) gepa done"
