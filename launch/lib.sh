#!/bin/bash
# Shared helpers for all launchers; source this file.
# Override defaults by creating <repo>/config.env (see config.env.example) or via environment variables.
#
# All servers listen on 127.0.0.1 only, and MobileWorld containers publish their backend on
# 127.0.0.1:(BACKEND_BASE + i) only (default BACKEND_BASE=16800).
#
#   ROOT / MWT                               repo root directory
#   PY / FPY                                 MobileWorld venv python / vLLM+FuRA venv python
#   VLLM_BIN                                 path to vllm executable (in vLLM+FuRA venv)
#   MODEL / SERVED_NAME                      policy model HF ID or local path / served API name
#   REFLECT_MODEL                            reflection LM for GEPA
#   BACKEND_BASE                             first MobileWorld container backend port (default 16800)
#   envs_from <first container> <count>      comma-separated container URLs
#   servers_of <port>...                     comma-separated model server URLs
#   start_server <gpu> <port> <log> [mem]    start one ES server (WORKER env selects worker) & wait for /health
#   stop_port <port>...                      stop whatever listens on these ports
#   evaluate <servers> <envs> <out> <temp> <name=task:demo:reps>... [-- eval.py args]

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MWT="$ROOT"

# Load user-local config.env if present (without clobbering already-exported overrides).
if [ -f "${CONFIG_ENV:-$ROOT/config.env}" ]; then
  # shellcheck disable=SC1090
  set -a
  . "${CONFIG_ENV:-$ROOT/config.env}"
  set +a
fi

MW_PY=${MW_PY:-${PY:-python3}}
FURA_PY=${FURA_PY:-${FPY:-python3}}
PY="$MW_PY"
FPY="$FURA_PY"
VLLM_BIN=${VLLM_BIN:-${VLLM:-$(dirname "$FURA_PY")/vllm}}
MODEL=${MODEL:-${MWT_MODEL:-Tongyi-MAI/MAI-UI-2B}}
MWT_MODEL="$MODEL"
SERVED_NAME=${SERVED_NAME:-MAI-UI-2B}
REFLECT_MODEL=${REFLECT_MODEL:-Qwen/Qwen3.5-27B-GPTQ-Int4}
BACKEND_BASE=${BACKEND_BASE:-16800}
MW_BIND_HOST=${MW_BIND_HOST:-127.0.0.1}
MW_CONTAINER_PREFIX=${MW_CONTAINER_PREFIX:-mobile_world_env}
TASKS_E1=${TASKS_E1:-$(cat "$ROOT/tasks/tasks_e1.txt")}

export ROOT MWT MW_PY FURA_PY PY FPY VLLM_BIN MODEL MWT_MODEL SERVED_NAME REFLECT_MODEL BACKEND_BASE MW_BIND_HOST MW_CONTAINER_PREFIX TASKS_E1

envs_from() {
  seq -s, -f "http://localhost:%g" $((BACKEND_BASE + $1)) $((BACKEND_BASE + $1 + $2 - 1))
}

servers_of() {
  local p out=""
  for p in "$@"; do out+="http://127.0.0.1:$p,"; done
  echo "${out%,}"
}

stop_port() {
  local port pid
  for port in "$@"; do
    pid=$(ss -ltnp "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    [ -n "$pid" ] && kill "$pid"
  done
  for port in "$@"; do
    while ss -ltn "sport = :$port" | grep -q LISTEN; do sleep 3; done
  done
}

start_server() {  # start_server <gpu> <port> <log> [mem]
  local pid
  pid=$(bash "$ROOT/launch/start_es_server.sh" "$1" "$2" "$3" "${4:-0.3}")
  until curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$2/health" | grep -q 200; do
    kill -0 "$pid" 2> /dev/null || { echo "server on :$2 failed to start, see $3" >&2; return 1; }
    sleep 5
  done
}

evaluate() {  # evaluate <servers> <envs> <out> <temperature> <job>... [-- extra eval.py args]
  local srv=$1 envs=$2 out=$3 temp=$4 jobs=()
  shift 4
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do jobs+=(--job "$1"); shift; done
  [ "${1:-}" = "--" ] && shift
  echo "$(date) eval $out T=$temp"
  "$PY" -u "$ROOT/methods/eval.py" --servers "$srv" --envs "$envs" --temperature "$temp" --max-step "${MAXSTEP:-30}" \
    --out "$out" "${jobs[@]}" "$@"
}
