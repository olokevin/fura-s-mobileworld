#!/bin/bash
# Agentic Spectral Inheritance verification (ACL Sec. 3.4 & Table A2).
# Replays a FuRA-S ES history onto spectral_worker.WorkerExtension, computes exact per-projection SVD
# metrics (rho_Sigma, kappa, leading-16 principal angles), and evaluates full / frames_only / spectrum_only.
# Usage: spectral_inheritance.sh <out dir> <name> <history.jsonl> <tasks_csv> <gpu> <first container> <port>...
# Env: REPS (64), MODES (full,frames_only,spectrum_only), NC (12), MEM (0.35)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; name=$2; hist=$3; tasks=$4; gpu=$5; c0=$6; shift 6; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
for p in "${ports[@]}"; do
  WORKER=spectral_worker.WorkerExtension start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.35}" \
    || { stop_port "${ports[@]}"; exit 1; }
done
"$PY" -u "$ROOT/methods/spectral_inheritance.py" \
  --name "$name" --history "$hist" --tasks "$tasks" \
  --reps "${REPS:-64}" --modes "${MODES:-full,frames_only,spectrum_only}" \
  --servers "$(servers_of "${ports[@]}")" --envs "$(envs_from "$c0" "${NC:-12}")" --out "$out"
rc=$?
stop_port "${ports[@]}"
exit $rc
