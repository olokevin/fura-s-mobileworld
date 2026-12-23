#!/bin/bash
# Rollout-efficient Discovery-ES on one MobileWorld task (ACL Appendix D.2 & Table A5: entropic tilt & success likelihood).
#   - Entropic tilt only:            FITNESS=outcome  SELECT=chain
#   - + Success-trajectory likelihood: FITNESS=succlik  SELECT=chain
# Usage: discovery_es.sh <out dir> <task> <gpu> <first container> <port>...
# Env: FITNESS (outcome|succlik), SELECT (chain|puct), BUDGET (960), PAIRS (8), EPISODES (4),
#      SIGMA (0.03), GAMMA (ln 2), BUFFER (8), CONC (8), EVAL_EVERY (2), EVAL_REPS (16),
#      STOP_AFTER (0), INIT (<hist>:<iter>), NC (12), SEED (0), MEM (0.3), EXTRA
set -u
. "$(dirname "$0")/lib.sh"
out=$1; task=$2; gpu=$3; c0=$4; shift 4; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.3}" || { stop_port "${ports[@]}"; exit 1; }; done
"$PY" -u "$ROOT/methods/discovery/discovery_es.py" --task "$task" --select "${SELECT:-chain}" \
  --sigma "${SIGMA:-0.03}" --pairs "${PAIRS:-8}" --episodes "${EPISODES:-4}" \
  --gamma "${GAMMA:-0.6931471805599453}" --c "${C:-1}" --cap "${CAP:-64}" \
  --budget "${BUDGET:-960}" --eval-every "${EVAL_EVERY:-2}" --eval-reps "${EVAL_REPS:-16}" \
  --fitness "${FITNESS:-outcome}" --buffer "${BUFFER:-8}" --concurrency "${CONC:-8}" \
  --stop-after "${STOP_AFTER:-0}" ${INIT:+--init "$INIT"} \
  --servers "$(servers_of "${ports[@]}")" --envs "$(envs_from "$c0" "${NC:-12}")" \
  --seed "${SEED:-0}" --out "$out"
rc=$?
stop_port "${ports[@]}"
exit $rc
