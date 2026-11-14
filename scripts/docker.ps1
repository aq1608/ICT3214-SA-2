<#
.SYNOPSIS
  Start or stop the whole demo: batch pipeline + dashboard + live Bitcoin regtest chain.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 start
  powershell -ExecutionPolicy Bypass -File scripts\docker.ps1 stop

.DESCRIPTION
  start   build + start everything, wait for the dashboard, open the browser:
            - demo       the Elliptic batch pipeline (runs once in the background, ~5 min)
            - dashboard  http://localhost:8501
            - bitcoind, simulator, monitor (+ explorer)  the live regtest chain
            - ops        status + logs for the dashboard, and the Reset action
  stop    stop AND remove the containers (the regtest chain is kept for next time)

  Everything else is on the dashboard's "Demo control" page: start an attack,
  watch status and logs, reset the chain (fresh chain on the next start).

  -NoExplorer   skip the block explorer (no GitHub build; tx ids are plain text)
  -NoBrowser    do not open the browser after start
#>
param(
    [ValidateSet("start", "stop")]
    [string]$Command = "start",
    [switch]$NoExplorer,
    [switch]$NoBrowser
)

# "Continue", not "Stop": Windows PowerShell 5.1 turns any stderr line from a native
# command (docker writes progress and warnings there) into a terminating error.
# Success is judged by $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)      # repo root: ICT3214-SA-2

$AllProfiles = @("--profile", "live", "--profile", "explorer")

function Invoke-Compose {
    # 2>&1 + ToString: show docker's stderr as plain text, not red ErrorRecords
    & docker compose @args 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "docker compose $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

function Wait-Url([string]$Url, [int]$TimeoutS) {
    $deadline = (Get-Date).AddSeconds($TimeoutS)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 3
            if ($r.StatusCode -eq 200) { return $true }
        } catch { }
        Start-Sleep -Seconds 2
    }
    return $false
}

& docker info 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Docker is not running. Start Docker Desktop and try again." }

switch ($Command) {
    "start" {
        # folders the dashboard's buttons write to (bind-mounted read-write)
        New-Item -ItemType Directory -Force "artifacts\live\control", "artifacts\ops\request" | Out-Null
        # a fresh start: forget the previous session's "last action" banner
        Remove-Item "artifacts\ops\last_action.json" -ErrorAction SilentlyContinue
        $prof = @("--profile", "live")
        if ($NoExplorer) {
            $env:BFP_EXPLORER_URL = ""
        } else {
            $env:BFP_EXPLORER_URL = "http://localhost:3002"
            $prof += @("--profile", "explorer")
        }
        Write-Host "Building and starting the batch demo, dashboard, live chain and ops agent..." -ForegroundColor Cyan
        Invoke-Compose @prof up -d --build --remove-orphans

        Write-Host "Waiting for the dashboard..." -NoNewline
        if (-not (Wait-Url "http://localhost:8501/_stcore/health" 180)) { throw "dashboard did not come up; see: docker compose logs dashboard" }
        Write-Host " ok"

        Write-Host ""
        Write-Host "Everything is starting." -ForegroundColor Green
        Write-Host "  Dashboard    : http://localhost:8501"
        Write-Host "  Demo control : http://localhost:8501/demo-control  (status, logs, Start attack, Reset)"
        Write-Host "  Batch demo   : runs in the background (~5 min); progress on Demo control"
        if (-not $NoExplorer) { Write-Host "  Explorer     : http://localhost:3002" }
        Write-Host "  Stop         : scripts\docker.ps1 stop"
        if (-not $NoBrowser) { Start-Process "http://localhost:8501/demo-control" }
    }
    "stop" {
        Invoke-Compose @AllProfiles down --remove-orphans
        Write-Host "Stopped and removed the containers. The regtest chain is kept for the next start." -ForegroundColor Green
    }
}
