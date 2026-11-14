#!/bin/sh
# Demo operations agent (the `ops` service in docker-compose.yml).
#
# The dashboard has NO Docker access. This small sidecar is the only container
# that talks to the Docker socket, and it only ever does three fixed things:
#
#   1. every 2 s: write the state of this compose project's containers to
#      /ops/containers.jsonl and the last 200 log lines of each to /ops/logs/
#   2. on request (/ops/request/reset written by the dashboard's Reset button):
#      remove the live-chain containers (bitcoind, simulator, monitor, explorer),
#      delete the regtest chain volume and clear artifacts/live/, so the next
#      `scripts/docker.ps1 start` begins a fresh chain
#   3. write /ops/agent.json (heartbeat) and /ops/last_action.json (result)
#
# It never runs a command it reads from a file: the request file's name is the
# whole message. Mounts: docker.sock, ./artifacts/ops -> /ops, ./artifacts/live -> /live.
set -u

OPS=/ops
LIVE=/live
LIVE_SERVICES="bitcoind simulator monitor explorer"
mkdir -p "$OPS/logs" "$OPS/request"

now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }

atomic() {  # atomic <path>: stdin -> path (readers never see half a file)
  cat > "$1.tmp" && mv -f "$1.tmp" "$1"
}

project=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$(cat /etc/hostname)" 2>/dev/null)
if [ -z "$project" ]; then
  echo "[ops] cannot find my compose project (is /var/run/docker.sock mounted?)" >&2
  project="unknown"
fi
echo "[ops] watching compose project '$project'"

action() {  # action <name> <status> <detail>
  printf '{"action": "%s", "status": "%s", "detail": "%s", "at": "%s"}\n' \
    "$1" "$2" "$3" "$(now)" | atomic "$OPS/last_action.json"
  echo "[ops] $1: $2 - $3"
}

reset_chain() {
  action reset running "removing live-chain containers and the regtest chain volume"
  removed=""
  for svc in $LIVE_SERVICES; do
    ids=$(docker ps -aq --filter "label=com.docker.compose.project=$project" \
                       --filter "label=com.docker.compose.service=$svc")
    if [ -n "$ids" ]; then
      docker rm -f $ids >/dev/null 2>&1 && removed="$removed $svc"
    fi
  done
  vols=$(docker volume ls -q --filter "label=com.docker.compose.project=$project" \
                             --filter "label=com.docker.compose.volume=bitcoind-data")
  vol_msg="no chain volume found"
  if [ -n "$vols" ]; then
    if docker volume rm $vols >/dev/null 2>&1; then
      vol_msg="deleted volume $vols"
    else
      vol_msg="could NOT delete volume $vols (still in use?)"
    fi
  fi
  # the old chain's outputs (alerts, ground truth, demo feed, datasets) are now meaningless
  rm -f "$LIVE"/*.json "$LIVE"/*.csv "$LIVE"/*.tmp "$LIVE"/control/* 2>/dev/null
  rm -f "$OPS"/logs/bitcoind.log "$OPS"/logs/simulator.log "$OPS"/logs/monitor.log \
        "$OPS"/logs/explorer.log 2>/dev/null
  action reset done "removed:${removed:- nothing}; $vol_msg; cleared artifacts/live. Run the start script for a fresh chain."
}

while true; do
  if [ -f "$OPS/request/reset" ]; then
    rm -f "$OPS/request/reset"
    reset_chain
  fi

  docker ps -a --filter "label=com.docker.compose.project=$project" --format \
    '{"name": "{{.Names}}", "service": "{{.Label "com.docker.compose.service"}}", "state": "{{.State}}", "status": "{{.Status}}", "image": "{{.Image}}"}' \
    | atomic "$OPS/containers.jsonl"

  docker ps -a --filter "label=com.docker.compose.project=$project" \
    --format '{{.Label "com.docker.compose.service"}} {{.Names}}' |
  while read -r svc name; do
    [ -n "$svc" ] || continue
    docker logs --tail 200 --timestamps "$name" 2>&1 | atomic "$OPS/logs/$svc.log"
  done

  printf '{"updated": "%s", "project": "%s"}\n' "$(now)" "$project" | atomic "$OPS/agent.json"
  sleep 2
done
