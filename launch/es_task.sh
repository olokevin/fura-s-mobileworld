#!/bin/bash
# ES over FuRA-S on one MobileWorld task (methods/es_step.py): 8 antithetic pairs x 4 episodes per member, sigma 0.03,
# kappa 1, 15 generations (960 rollouts), greedy members. The servers are stopped at the end.
# Usage: es_task.sh <out dir> <task> <gpu> <first container> <port>... (12 containers split over the ports)
# Env: SCOPE (fura_s_paper | lora | full), SIGMA (0.03), FITNESS (outcome | anchor | dense),
#      MEMT (member temperature, 0), GENS (15), SEED (0), MEM (0.3)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; task=$2; gpu=$3; c0=$4; shift 4; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.3}"; done  # one at a time
"$PY" -u "$MWT/methods/es_step.py" --task "$task" --scope "${SCOPE:-fura_s_paper}" --fitness "${FITNESS:-outcome}" \
  --member-temperature "${MEMT:-0}" --pairs 8 --episodes 4 --generations "${GENS:-15}" --sigma "${SIGMA:-0.03}" \
  --kappa "${KAPPA:-1}" --eval-every 5 --eval-reps 16 \
  --servers "$(servers_of "${ports[@]}")" --envs "$(envs_from "$c0" 12)" --seed "${SEED:-0}" --out "$out"
stop_port "${ports[@]}"
