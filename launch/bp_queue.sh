#!/bin/bash
# Worker of a shared single-task BP FuRA-S queue: pop the next task from <queue file> (flock), train it with
# methods/bp.py on <gpu>, repeat until the queue is empty. Several workers (one per GPU, disjoint ports and containers)
# can share one queue file; tasks can be appended to it while the workers run.
# Per task: bp_task.sh settings (32 rollouts per step at T = 0.7, Adam lr 2e-3 on the FuRA-S singular values, episode
# reward = partial credit) for at most STEPS (20) steps; evaluation greedy only (16 episodes at steps 0/10/20, and after
# any step with training success >= STOP_TRAIN, 0.75); c_s<step>.pt at every eval and every 5 steps.
# Training stops as soon as a greedy eval reaches STOP_SUCC (1.0, i.e. 16/16): status "solved".
# A task is dropped early if the base model already solves it greedily (step-0 success >= BASE_MAX, 0.25) or if the
# first NOSIG steps give no sample with nonzero advantage (5).
# Status lines go to <out root>/queue_status.tsv: task, gpu, status (solved / done / base_solves / no_signal / failed),
# time. "done" = reached STEPS without a 16/16 eval.
# Usage: bp_queue.sh <out root> <queue file> <gpu> <port> <first container> [n containers=16]
# Env: MODEL, LR (2e-3), STEPS (20), MEM (0.3), BASE_MAX (0.25), NOSIG (5), STOP_SUCC (1.0), STOP_TRAIN (0.75)
set -u
. "$(dirname "$0")/lib.sh"
root=$1; queue=$2; gpu=$3; port=$4; c0=$5; nc=${6:-16}
export MODEL
mkdir -p "$root"

pop() {  # print and remove the first non-empty, non-comment line of the queue
  (
    flock 9
    local t; t=$(grep -v -e '^\s*#' -e '^\s*$' "$queue" | head -1)
    [ -n "$t" ] && grep -v -x -F "$t" "$queue" > "$queue.tmp" && cat "$queue.tmp" > "$queue" && rm -f "$queue.tmp"
    echo "$t"
  ) 9> "$queue.lock"
}

while task=$(pop) && [ -n "$task" ]; do
  out=$root/$task
  if [ -e "$out/STATUS" ]; then echo "$(date) skip $task ($(cat "$out/STATUS"))"; continue; fi
  mkdir -p "$out"
  echo "$(date) start $task GPU $gpu port $port containers $c0..$((c0 + nc - 1))"
  stop_port "$port"
  if ! start_server "$gpu" "$port" "$out/server.log" "${MEM:-0.3}"; then
    status=failed_server
  else
    CUDA_VISIBLE_DEVICES=$gpu $FPY -u "$MWT/methods/bp.py" --model "$MODEL" --param fura \
      --lr "${LR:-2e-3}" --steps "${STEPS:-20}" --rollouts 32 --tasks-per-step 1 --temperature 0.7 \
      --stop-success "${STOP_SUCC:-1.0}" --stop-eval-train "${STOP_TRAIN:-0.75}" \
      --train-tasks "$task" --test-tasks "$task" --eval-every 10 --eval-reps 16 --train-eval-reps 0 \
      --eval-temperature 0 --save-every 5 --abort-if-base-success "${BASE_MAX:-0.25}" --abort-no-signal "${NOSIG:-5}" \
      --servers "$(servers_of "$port")" --envs "$(envs_from "$c0" "$nc")" --max-step 30 --out "$out" \
      > "$out/train.log" 2>&1
    rc=$?
    status=done
    [ $rc -ne 0 ] && status=failed
    ab=$(grep '"kind": "abort"' "$out/history.jsonl" 2>/dev/null | tail -1 | sed 's/.*"reason": "\([a-z_]*\)".*/\1/')
    [ -n "$ab" ] && status=$ab
  fi
  stop_port "$port"
  echo "$status" > "$out/STATUS"
  printf '%s\t%s\t%s\t%s\n' "$task" "$gpu" "$status" "$(date -Is)" >> "$root/queue_status.tsv"
  echo "$(date) $status $task"
done
echo "$(date) queue empty, worker GPU $gpu exits"
