#!/bin/bash
# Start one ES-enabled MAI-UI-2B server on 127.0.0.1: vllm serve + an ES worker extension, /collective_rpc exposed.
# WORKER=fura_worker.WorkerExtension (ES, BP weight sync) or merge_worker.WorkerExtension (merges).
# Usage: start_es_server.sh <gpu> <port> <log> [gpu_mem]
# Prefix caching must stay off: its KV blocks are keyed by tokens only, so they would survive a weight perturbation.
set -e
. "$(dirname "$0")/lib.sh"
GPU=$1; PORT=$2; LOG=$3; MEM=${4:-0.3}
WORKER=${WORKER:-fura_worker.WorkerExtension}  # superset of param_es_worker (adds fura_s_paper)
DTYPE=${DTYPE:-bfloat16}  # ClawGUI-2B ships bf16 weights but config.json says float32
MAXLEN=${MAXLEN:-16384}   # GUI episode prompts are ~9k tokens (3 screenshots x ~2.5k + text)
CUDA_VISIBLE_DEVICES=$GPU VLLM_SERVER_DEV_MODE=1 PYTHONPATH="$ROOT:$ROOT/workers${PYTHONPATH:+:$PYTHONPATH}" \
  nohup "$VLLM_BIN" serve "$MODEL" \
  --served-model-name "$SERVED_NAME" --host 127.0.0.1 --port "$PORT" --gpu-memory-utilization "$MEM" \
  --dtype "$DTYPE" --max-model-len "$MAXLEN" --limit-mm-per-prompt '{"image":5}' \
  --no-enable-prefix-caching --worker-extension-cls "$WORKER" ${EXTRA:-} > "$LOG" 2>&1 &
echo $!
