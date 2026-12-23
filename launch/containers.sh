#!/bin/bash
# Helper to launch, health-check, list, and remove MobileWorld Docker containers.
# Requires MobileWorld installed in $MW_PY (with patches/mobileworld_aa2ea47.patch applied so
# containers bind backend ports only on $MW_BIND_HOST:($BACKEND_BASE + i)).
#
# Usage:
#   launch/containers.sh up <count> [launch_interval_sec=20] [extra mw env run args...]
#   launch/containers.sh check <first_idx> <count>
#   launch/containers.sh list
#   launch/containers.sh rm [extra mw env rm args...]
set -euo pipefail
. "$(dirname "$0")/lib.sh"

MW_CLI=${MW_CLI:-$(dirname "$MW_PY")/mw}
if [ ! -x "$MW_CLI" ]; then
  MW_CLI=$(command -v mw || true)
fi

cmd=${1:-help}
shift || true

case "$cmd" in
  up)
    count=${1:?usage: containers.sh up <count> [launch_interval_sec=20] [extra args...]}
    interval=${2:-20}
    shift 2 || shift 1
    [ -n "$MW_CLI" ] || { echo "mw CLI not found (expected next to MW_PY=$MW_PY)" >&2; exit 1; }
    echo "Launching $count MobileWorld container(s) (${MW_CONTAINER_PREFIX}_i on ${MW_BIND_HOST}:${BACKEND_BASE}+i, interval=${interval}s)..."
    MW_BIND_HOST="$MW_BIND_HOST" "$MW_CLI" env run --count "$count" --launch-interval "$interval" --name-prefix "$MW_CONTAINER_PREFIX" "$@"
    ;;
  check)
    first=${1:-0}
    count=${2:-1}
    ok=0
    for ((i = first; i < first + count; i++)); do
      port=$((BACKEND_BASE + i))
      code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/health" || true)
      if [ "$code" = "200" ]; then
        echo "  container $i (127.0.0.1:$port): OK"
        ok=$((ok + 1))
      else
        echo "  container $i (127.0.0.1:$port): NOT READY (http=${code:-err})"
      fi
    done
    echo "$ok / $count containers healthy"
    [ "$ok" -eq "$count" ]
    ;;
  list)
    if [ -n "$MW_CLI" ]; then
      "$MW_CLI" env list --name-prefix "$MW_CONTAINER_PREFIX" "$@"
    else
      docker ps --filter "name=${MW_CONTAINER_PREFIX}" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    fi
    ;;
  rm)
    [ -n "$MW_CLI" ] || { echo "mw CLI not found (expected next to MW_PY=$MW_PY)" >&2; exit 1; }
    "$MW_CLI" env rm --name-prefix "$MW_CONTAINER_PREFIX" "$@"
    ;;
  *)
    sed -n '2,11p' "$0"
    exit 1
    ;;
esac
