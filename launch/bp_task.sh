#!/bin/bash
# BP FuRA-S on one MobileWorld task (methods/bp.py --param fura): GRPO-style policy gradient on the block singular values,
# STEPS x 32 rollouts at T = 0.7 (30 x 32 = 960 rollouts = the ES runs' 15 gens x 64), Adam LR, grad clip 1.
# Eval every 10 steps, 16 episodes at T = 0.7 and greedy; c_s<step>.pt saved at each eval (merge input).
# One vLLM server (bp_load_weights) and the trainer share the GPU; the server is stopped at the end.
# Usage: bp_task.sh <out dir> <task> <gpu> <port> <first container> [n containers=12]
# Env: LR (2e-3), STEPS (30), MEM (0.3)
set -u
. "$(dirname "$0")/lib.sh"
out=$1; task=$2; gpu=$3; port=$4; c0=$5; nc=${6:-12}
mkdir -p "$out"
echo "$(date) start $task GPU $gpu port $port containers $c0..$((c0 + nc - 1))"
stop_port "$port"
start_server "$gpu" "$port" "$out/server.log" "${MEM:-0.3}"
CUDA_VISIBLE_DEVICES=$gpu "$FPY" -u "$MWT/methods/bp.py" --model "$MODEL" --param fura \
  --lr "${LR:-2e-3}" --steps "${STEPS:-30}" --rollouts 32 --tasks-per-step 1 --temperature 0.7 \
  --train-tasks "$task" --test-tasks "$task" --eval-every 10 --eval-reps 16 --train-eval-reps 0 \
  --eval-temperature 0.7,0 --skip-eval0 --servers "$(servers_of "$port")" --envs "$(envs_from "$c0" "$nc")" \
  --max-step 30 --out "$out"
stop_port "$port"
echo "$(date) done $task"
