#!/bin/bash
# Multi-task GRPO over FuRA-S coordinates on 4 MobileWorld tasks (ACL Table 4 & Fig. 3):
#   - KL-GRPO (default): BETA=0.04, LR=5e-4 (methods/grpo/grpo.py)
#   - Unregularized GRPO: BETA=0, LR=2e-3
# Equal rollout budget to multitask_es.sh: 64 rollouts/step (4 tasks x 16 episodes at T=0.7), 30 steps = 1,920 rollouts.
# Usage: grpo_multitask.sh <out dir> <gpu> <port> <first container> [n containers=12]
# Env: TASKS (default: TASKS_E1), BETA (0.04), LR (5e-4), STEPS (30), KL_CLIP (10.0), LOSS_NORM (episode),
#      ADV_NORM (std), SEED (0), MEM (0.3)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; gpu=$2; port=$3; c0=$4; nc=${5:-12}
mkdir -p "$out"
stop_port "$port"
start_server "$gpu" "$port" "$out/server.log" "${MEM:-0.3}" || { stop_port "$port"; exit 1; }
tasks="${TASKS:-$TASKS_E1}"
CUDA_VISIBLE_DEVICES=$gpu "$FPY" -u "$ROOT/methods/grpo/grpo.py" --model "$MODEL" --param fura \
  --lr "${LR:-5e-4}" --kl-beta "${BETA:-0.04}" --kl-clip "${KL_CLIP:-10.0}" \
  --loss-norm "${LOSS_NORM:-episode}" --adv-norm "${ADV_NORM:-std}" \
  --steps "${STEPS:-30}" --rollouts 64 --tasks-per-step 4 --temperature 0.7 \
  --train-tasks "$tasks" --test-tasks "$tasks" --eval-every 5 --eval-reps 16 --train-eval-reps 0 \
  --eval-temperature 0 --skip-eval0 --servers "$(servers_of "$port")" --envs "$(envs_from "$c0" "$nc")" \
  --max-step 30 --seed "${SEED:-0}" --out "$out"
rc=$?
stop_port "$port"
exit $rc
