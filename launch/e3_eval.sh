#!/bin/bash
# Evaluate a trained specialist / demo / skill / base model under clean, perturbed (p=0.15), UI-shift,
# or unseen-instance (F01..F16) settings (ACL Table 5 & Table A6, methods/e3/eval_artifact.py).
#
# Usage: e3_eval.sh <out dir> <tasks_csv> <gpu> <first container> <port>...
# Env: ART (required: "--weights HIST:ITER" | "--es-history HIST" | "--demo FILE" | "--skill FILE" | "--base"),
#      UI (none | font | density | dark | font+density+dark | comma list), PERTURB (0.0), REPS (64),
#      REPLAY_REPS (0), SCOPE (fura_s_paper), NC (12), MEM (0.35)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; tasks=$2; gpu=$3; c0=$4; shift 4; ports=("$@")
: "${ART:?Set ART to one of: '--weights HIST:ITER' | '--es-history HIST' | '--demo FILE' | '--skill FILE' | '--base'}"
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.35}" || { stop_port "${ports[@]}"; exit 1; }; done
# shellcheck disable=SC2086
"$PY" -u "$ROOT/methods/e3/eval_artifact.py" $ART --tasks "$tasks" --ui "${UI:-none}" \
  --reps "${REPS:-64}" --replay-reps "${REPLAY_REPS:-0}" --perturb "${PERTURB:-0.0}" \
  --scope "${SCOPE:-fura_s_paper}" --servers "$(servers_of "${ports[@]}")" \
  --envs "$(envs_from "$c0" "${NC:-12}")" --out "$out"
rc=$?
stop_port "${ports[@]}"
exit $rc
