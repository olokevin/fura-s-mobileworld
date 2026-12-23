#!/bin/bash
# Multi-task ES (methods/es_multitask/es_multitask.py) on 4 MobileWorld tasks (ACL Table 4 & Fig. 3).
# Default: FuRA-S (scope=fura_s_paper), 8 antithetic pairs x 4 tasks x 1 ep = 64 rollouts/gen, 30 gens (1,920 rollouts),
# greedy members & eval (16 ep/task every 5 gens). Set SCOPE=lora for Multi-task LoRA-ES (rank 4).
# Usage: multitask_es.sh <out dir> <agg: mean|ztask_min|ztask_mean|ztask_softmin> <gpu> <first container> <port>...
# Env: TASKS (default: TASKS_E1), SCOPE (fura_s_paper), SIGMA (0.03), KAPPA (1), GENS (30), TAU (1), NC (12), SEED (0), MEM (0.3)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; agg=$2; gpu=$3; c0=$4; shift 4; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.3}" || { stop_port "${ports[@]}"; exit 1; }; done
"$PY" -u "$ROOT/methods/es_multitask/es_multitask.py" \
  --tasks "${TASKS:-$TASKS_E1}" --agg "$agg" --tau "${TAU:-1}" --scope "${SCOPE:-fura_s_paper}" \
  --pairs 8 --episodes-per-task 1 --generations "${GENS:-30}" --sigma "${SIGMA:-0.03}" --kappa "${KAPPA:-1}" \
  --member-temperature 0 --eval-temperature 0 --eval-every 5 --eval-reps 16 \
  --servers "$(servers_of "${ports[@]}")" --envs "$(envs_from "$c0" "${NC:-12}")" --seed "${SEED:-0}" --out "$out"
rc=$?
stop_port "${ports[@]}"
exit $rc
