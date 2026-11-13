#!/usr/bin/env bash
# One-command control for the live Bitcoin regtest demo (docs/LIVE_DEMO.md).
# bash / WSL / macOS counterpart of scripts/live_demo.ps1.
#
#   scripts/live_demo.sh up [--no-explorer] [--with-batch-demo]
#   scripts/live_demo.sh attack | status | logs | stop | reset [--yes]
set -euo pipefail
cd "$(dirname "$0")/.."

cmd="${1:-up}"; shift || true
explorer=1; batch=0; yes=0
for a in "$@"; do
  case "$a" in
    --no-explorer) explorer=0 ;;
    --with-batch-demo) batch=1 ;;
    --yes) yes=1 ;;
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
  up)
    (( batch )) && docker compose run --rm --build demo
    services=(bitcoind simulator monitor dashboard); prof=(--profile live)
    if (( explorer )); then
      export BFP_EXPLORER_URL=http://localhost:3002
      prof+=(--profile explorer); services+=(explorer)
    else
      export BFP_EXPLORER_URL=
    fi
    rm -f artifacts/live/state.json   # readiness check below must see a fresh block
    echo "Building and starting: ${services[*]}"
    docker compose "${prof[@]}" up -d --build --no-deps --force-recreate "${services[@]}"
    printf "Waiting for the dashboard..."
    wait_url http://localhost:8501/_stcore/health 180 && echo " ok" || { echo " failed"; exit 1; }
    printf "Waiting for the first scored block..."
    end=$((SECONDS + 120)); until [[ -f artifacts/live/state.json ]] || (( SECONDS > end )); do sleep 2; done
    [[ -f artifacts/live/state.json ]] && echo " ok" || echo " not yet (scripts/live_demo.sh logs)"
    if (( explorer )); then
      printf "Waiting for the block explorer..."; wait_url http://localhost:3002 120 && echo " ok" || echo " not yet"
    fi
    echo
    echo "Live demo is up."
    echo "  Dashboard : http://localhost:8501  (sidebar: Live demo -> Live chain)"
    (( explorer )) && echo "  Explorer  : http://localhost:3002"
    echo "  Campaign  : scripts/live_demo.sh attack"
    echo "  Stop      : scripts/live_demo.sh stop"
    ;;
  attack) docker compose exec -T simulator python scripts/chain_ctl.py attack ;;
  status) docker compose "${ALL[@]}" ps; docker compose exec -T simulator python scripts/chain_ctl.py status || true ;;
  logs)   docker compose "${ALL[@]}" logs -f --tail 30 simulator monitor ;;
  stop)   docker compose "${ALL[@]}" down
          echo "Stopped and removed the containers. Chain data kept (volume ict3214-sa-2_bitcoind-data)." ;;
  reset)
    if (( ! yes )); then
      read -r -p "Delete the regtest chain volume and start fresh next time? [y/N] " ok
      [[ "$ok" =~ ^[yY] ]] || { echo "Cancelled."; exit 0; }
    fi
    docker compose "${ALL[@]}" down -v
    echo "Removed the containers and the regtest chain." ;;
  *) echo "usage: $0 {up|attack|status|logs|stop|reset} [--no-explorer] [--with-batch-demo] [--yes]" >&2; exit 2 ;;
esac
