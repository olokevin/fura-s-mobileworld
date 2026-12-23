#!/bin/bash
# E3 specialist vs. no-external-LLM harness training (ACL Sec. 5.2, Table 5, Table A5).
# Arms:
#   d6         FuRA-S shortest-path elite pre-screening + entropic tilt (methods/e3/d6.py)
#   d6_deploy  D6 with compound UI+perturbation shift & optional warm-start (methods/e3/d6_deploy.py)
#   d6_multi   Multi-instance D6 across comma-separated tasks e.g. F01..F08 (methods/e3/d6_multi_instance.py)
#   p1b        In-context shortest successful demonstration (methods/prompt_icl/traj_demo.py --variant b)
#   skill      Rule-distilled element-anchored skill (methods/e3/skill_method.py)
#
# Usage: e3_train.sh <arm: d6|d6_deploy|d6_multi|p1b|skill> <out dir> <task(s)> <gpu> <first container> <port>...
# Env: PERTURB (0.0), UI (none / font+density+dark), BUDGET (240), EVAL_EVERY (4), EVAL_REPS (16),
#      NC (12), SEED (0), MEM (0.35), EXTRA (d6 defaults to --max-num-batched-tokens 4096),
#      d6*: PAIRS (24), ROLLOUTS (4), ELITE (2), CONC (2), COLD_PAIRS (8), INIT_HIST, EVAL_TASKS
#      p1b/skill: TEMP (0.7), ROUND (8), VERIFY_CLEAN (1), REPLAY_REPS (8), MAX_VERIFY (2)
set -u
. "$(dirname "$0")/lib.sh"
arm=$1; out=$2; task=$3; gpu=$4; c0=$5; shift 5; ports=("$@")
mkdir -p "$out"
stop_port "${ports[@]}"
case "$arm" in
  d6|d6_deploy|d6_multi) export EXTRA="${EXTRA:---max-num-batched-tokens 4096}" ;;
esac
for p in "${ports[@]}"; do start_server "$gpu" "$p" "$out/server_$p.log" "${MEM:-0.35}" || { stop_port "${ports[@]}"; exit 1; }; done
srv=$(servers_of "${ports[@]}")
envs=$(envs_from "$c0" "${NC:-12}")
case "$arm" in
  d6)
    "$PY" -u "$ROOT/methods/e3/d6.py" --task "$task" --perturb "${PERTURB:-0.0}" \
      --budget "${BUDGET:-240}" --eval-every "${EVAL_EVERY:-4}" --eval-reps "${EVAL_REPS:-16}" \
      --pairs "${PAIRS:-24}" --rollouts "${ROLLOUTS:-4}" --elite "${ELITE:-2}" \
      --concurrency "${CONC:-2}" --cold-pairs "${COLD_PAIRS:-8}" \
      --servers "$srv" --envs "$envs" --seed "${SEED:-0}" --out "$out"
    ;;
  d6_deploy)
    "$PY" -u "$ROOT/methods/e3/d6_deploy.py" --task "$task" --perturb "${PERTURB:-0.15}" \
      --ui "${UI:-font+density+dark}" ${INIT_HIST:+--init-history "$INIT_HIST"} \
      --budget "${BUDGET:-240}" --eval-every "${EVAL_EVERY:-4}" --eval-reps "${EVAL_REPS:-16}" \
      --pairs "${PAIRS:-24}" --rollouts "${ROLLOUTS:-4}" --elite "${ELITE:-2}" \
      --concurrency "${CONC:-2}" --cold-pairs "${COLD_PAIRS:-8}" \
      --servers "$srv" --envs "$envs" --seed "${SEED:-0}" --out "$out"
    ;;
  d6_multi)
    "$PY" -u "$ROOT/methods/e3/d6_multi_instance.py" --tasks "$task" ${EVAL_TASKS:+--eval-tasks "$EVAL_TASKS"} \
      --perturb "${PERTURB:-0.0}" ${UI:+--ui "$UI"} \
      --budget "${BUDGET:-320}" --eval-every "${EVAL_EVERY:-8}" --eval-reps "${EVAL_REPS:-4}" \
      --pairs "${PAIRS:-24}" --rollouts "${ROLLOUTS:-8}" \
      --concurrency "${CONC:-2}" --cold-pairs "${COLD_PAIRS:-8}" \
      --servers "$srv" --envs "$envs" --seed "${SEED:-0}" --out "$out"
    ;;
  p1b)
    "$PY" -u "$ROOT/methods/prompt_icl/traj_demo.py" --task "$task" --variant b --stop-after 0 \
      --perturb "${PERTURB:-0.0}" ${UI:+--ui "$UI"} --temperature "${TEMP:-0.7}" --round "${ROUND:-8}" \
      --budget "${BUDGET:-240}" --eval-every "${EVAL_EVERY:-4}" --eval-reps "${EVAL_REPS:-16}" \
      --servers "$srv" --envs "$envs" --out "$out"
    ;;
  skill)
    "$PY" -u "$ROOT/methods/e3/skill_method.py" --task "$task" --perturb "${PERTURB:-0.0}" \
      --temperature "${TEMP:-0.7}" --round "${ROUND:-8}" --budget "${BUDGET:-240}" \
      --eval-every "${EVAL_EVERY:-4}" --eval-reps "${EVAL_REPS:-16}" \
      --verify-clean "${VERIFY_CLEAN:-1}" --replay-reps "${REPLAY_REPS:-8}" --max-verify "${MAX_VERIFY:-2}" \
      --servers "$srv" --envs "$envs" --out "$out"
    ;;
  *)
    echo "Unknown arm: $arm (expected d6 | d6_deploy | d6_multi | p1b | skill)" >&2
    stop_port "${ports[@]}"
    exit 2
    ;;
esac
rc=$?
stop_port "${ports[@]}"
exit $rc
