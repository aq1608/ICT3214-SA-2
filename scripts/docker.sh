#!/usr/bin/env bash
# Start or stop the whole demo: batch pipeline + dashboard + live Bitcoin regtest
# chain + ops agent. bash / WSL / macOS counterpart of scripts/docker.ps1.
#
#   scripts/docker.sh start [--no-explorer] [--no-browser]
#   scripts/docker.sh stop
#   scripts/docker.sh train-live [campaigns]     (default 20, about 15 minutes)
#
# train-live generates training data and trains the live-chain model: it runs a
# SEPARATE, fast regtest chain (its own compose project "bfp-train", simulator
# seed 7, one block per second, a campaign every 40 blocks like the demo) until
# that many laundering campaigns have
# finished, trains scripts/train_chain_detector.py on the labelled snapshots the
# monitor exported, then removes that chain. The demo chain is not touched; the
# next `start` scores it with the new model. Run it while the demo is stopped
# (both chains use port 18443).
#
# Starting an attack, status + logs and resetting the chain are on the
# dashboard's "Demo control" page (http://localhost:8501/demo-control).
set -euo pipefail
cd "$(dirname "$0")/.."

cmd="${1:-start}"; shift || true
explorer=1; browser=1; campaigns=20
for a in "$@"; do
  case "$a" in
    --no-explorer) explorer=0 ;;
    --no-browser) browser=0 ;;
    [0-9]*) campaigns="$a" ;;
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
  train-live)
    if docker compose --profile live ps --status running -q bitcoind 2>/dev/null | grep -q .; then
      echo "The demo chain is running. Stop it first: scripts/docker.sh stop" >&2; exit 1
    fi
    train_dir=artifacts/live_train
    export BFP_LIVE_DIR="$train_dir" BFP_SEED=7 BFP_BLOCK_INTERVAL=1 BFP_ATTACK_AT=5 \
           BFP_ATTACK_EVERY=40 BFP_CHAIN_MODEL= BFP_FEED_DELAY=0 BFP_EXPLORER_URL=
    T=(-p bfp-train --profile live)
    cleanup() { docker compose "${T[@]}" down -v --remove-orphans >/dev/null 2>&1 || true; }
    trap cleanup EXIT
    cleanup
    rm -rf "$train_dir"; mkdir -p "$train_dir"
    echo "Starting a separate training chain (seed 7, 1 block/s)..."
    docker compose "${T[@]}" up -d --build bitcoind simulator monitor
    echo "Collecting $campaigns finished laundering campaigns (about 45 s each)..."
    end=$((SECONDS + 3600)); done_n=0
    while (( SECONDS < end )); do
      done_n=$(grep -c '"finished_height"' "$train_dir/ground_truth.json" 2>/dev/null || true)
      printf "\r  %s / %s campaigns" "${done_n:-0}" "$campaigns"
      (( ${done_n:-0} >= campaigns )) && break
      sleep 5
    done
    echo
    (( ${done_n:-0} >= campaigns )) || { echo "timed out; see: docker compose -p bfp-train logs" >&2; exit 1; }
    sleep 4    # let the monitor score and export the last blocks
    docker compose "${T[@]}" stop simulator monitor >/dev/null
    docker compose "${T[@]}" run --rm --no-deps demo python scripts/train_chain_detector.py \
      --snapshots "$train_dir/dataset_snapshots.csv" --training-seed 7
    cleanup; trap - EXIT
    rm -rf "$train_dir"
    echo "Trained. Start the demo (scripts/docker.sh start): the monitor now also scores"
    echo "with artifacts/checkpoints/chain_model.pkl. Details: artifacts/results_live/chain_model.json"
    ;;
  *)
    echo "usage: scripts/docker.sh start|stop|train-live [--no-explorer] [--no-browser] [campaigns]" >&2; exit 2 ;;
esac
