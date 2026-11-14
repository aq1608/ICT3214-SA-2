#!/usr/bin/env bash
# Start or stop the whole demo: batch pipeline + dashboard + live Bitcoin regtest
# chain + ops agent. bash / WSL / macOS counterpart of scripts/docker.ps1.
#
#   scripts/docker.sh start [--no-explorer] [--no-browser]
#   scripts/docker.sh stop
#
# Starting an attack, status + logs and resetting the chain are on the
# dashboard's "Demo control" page (http://localhost:8501/demo-control).
set -euo pipefail
cd "$(dirname "$0")/.."

cmd="${1:-start}"; shift || true
explorer=1; browser=1
for a in "$@"; do
  case "$a" in
    --no-explorer) explorer=0 ;;
    --no-browser) browser=0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done
ALL=(--profile live --profile explorer)

docker info >/dev/null 2>&1 || { echo "Docker is not running." >&2; exit 1; }

wait_url() {  # url timeout_s
  local end=$((SECONDS + $2))
  while (( SECONDS < end )); do
    curl -fsS -o /dev/null "$1" 2>/dev/null && return 0
    sleep 2
  done
  return 1
}

case "$cmd" in
  start)
    mkdir -p artifacts/live/control artifacts/ops/request   # written by the dashboard's buttons
    rm -f artifacts/ops/last_action.json                    # fresh start: no stale "last action"
    prof=(--profile live)
    if (( explorer )); then
      export BFP_EXPLORER_URL=http://localhost:3002
      prof+=(--profile explorer)
    else
      export BFP_EXPLORER_URL=
    fi
    echo "Building and starting the batch demo, dashboard, live chain and ops agent..."
    docker compose "${prof[@]}" up -d --build --remove-orphans
    printf "Waiting for the dashboard..."
    wait_url http://localhost:8501/_stcore/health 180 || { echo " failed; see: docker compose logs dashboard"; exit 1; }
    echo " ok"
    echo
    echo "Everything is starting."
    echo "  Dashboard    : http://localhost:8501"
    echo "  Demo control : http://localhost:8501/demo-control  (status, logs, Start attack, Reset)"
    echo "  Batch demo   : runs in the background (~5 min); progress on Demo control"
    (( explorer )) && echo "  Explorer     : http://localhost:3002"
    echo "  Stop         : scripts/docker.sh stop"
    if (( browser )); then
      (command -v xdg-open >/dev/null && xdg-open http://localhost:8501/demo-control) ||
      (command -v open >/dev/null && open http://localhost:8501/demo-control) || true
    fi
    ;;
  stop)
    docker compose "${ALL[@]}" down --remove-orphans
    echo "Stopped and removed the containers. The regtest chain is kept for the next start."
    ;;
  *)
    echo "usage: scripts/docker.sh start|stop [--no-explorer] [--no-browser]" >&2; exit 2 ;;
esac
