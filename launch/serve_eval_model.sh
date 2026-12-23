#!/bin/bash
# Plain vLLM server for evaluating a GUI agent model (no ES worker).
# Usage: serve_eval_model.sh <cuda_idx> <port> <model_path> <served_name> <log> [gpu_mem] [extra vllm args...]
# Defaults follow the GUI-Owl-1.5 model card (max len 32k, longest_edge 3,072,000 px, 5 images per prompt).
set -e
. "$(dirname "$0")/lib.sh"
GPU=$1; PORT=$2; EVAL_MODEL=$3; NAME=$4; LOG=$5; MEM=${6:-0.4}; shift 6 || shift $#
PIXEL_ARGS=${PIXEL_ARGS:-'{"size": {"longest_edge": 3072000, "shortest_edge": 65536}}'}
CUDA_VISIBLE_DEVICES=$GPU nohup "$VLLM_BIN" serve "$EVAL_MODEL" \
  --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" --gpu-memory-utilization "$MEM" \
  --max-model-len 32768 --mm-processor-kwargs "$PIXEL_ARGS" --limit-mm-per-prompt '{"image":5}' "$@" > "$LOG" 2>&1 &
echo $!
