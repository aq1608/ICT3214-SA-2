<#
.SYNOPSIS
  One-command control for the live Bitcoin regtest demo (docs/LIVE_DEMO.md).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\live_demo.ps1 up
  powershell -ExecutionPolicy Bypass -File scripts\live_demo.ps1 attack
  powershell -ExecutionPolicy Bypass -File scripts\live_demo.ps1 stop

.DESCRIPTION
  up      build + start bitcoind, simulator, monitor, dashboard (+ explorer), wait, open browser
  attack  start a laundering campaign on the next block
  status  containers + simulator/monitor one-liner
  logs    follow simulator + monitor logs (Ctrl+C to quit)
  stop    stop AND remove the containers (chain data is kept)
  reset   remove containers AND the regtest chain volume (fresh chain next time)

  -NoExplorer     skip the block explorer (no GitHub build; tx ids are plain text)
  -WithBatchDemo  also run the Elliptic batch demo first (slow; fills the other dashboard pages)
  -NoBrowser      do not open the browser after `up`
  -Yes            do not ask for confirmation on `reset`
#>
param(
    [ValidateSet("up", "attack", "status", "logs", "stop", "reset")]
    [string]$Command = "up",
    [switch]$NoExplorer,
    [switch]$WithBatchDemo,
    [switch]$NoBrowser,
    [switch]$Yes
)

# "Continue", not "Stop": Windows PowerShell 5.1 turns any stderr line from a native
# command (docker writes progress and warnings there) into a terminating error.
# Success is judged by $LASTEXITCODE instead.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)      # repo root: ICT3214-SA-2

$Profiles = @("--profile", "live", "--profile", "explorer")   # every live service, for stop/reset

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
    "up" {
        if ($WithBatchDemo) {
            Write-Host "Running the Elliptic batch demo first (several minutes)..." -ForegroundColor Cyan
            Invoke-Compose run --rm --build demo
        }
        $services = @("bitcoind", "simulator", "monitor", "dashboard")
        $prof = @("--profile", "live")
        if ($NoExplorer) {
            $env:BFP_EXPLORER_URL = ""
        } else {
            $env:BFP_EXPLORER_URL = "http://localhost:3002"
            $prof += @("--profile", "explorer")
            $services += "explorer"
        }
        # drop the previous run's state so the readiness check below waits for a fresh block
        Remove-Item "artifacts\live\state.json" -ErrorAction SilentlyContinue
        Write-Host "Building and starting: $($services -join ', ')" -ForegroundColor Cyan
        Invoke-Compose @prof up -d --build --no-deps --force-recreate @services

        Write-Host "Waiting for the dashboard..." -NoNewline
        if (-not (Wait-Url "http://localhost:8501/_stcore/health" 180)) { throw "dashboard did not come up; see: docker compose logs dashboard" }
        Write-Host " ok"
        Write-Host "Waiting for the first scored block..." -NoNewline
        $state = "artifacts\live\state.json"
        $deadline = (Get-Date).AddSeconds(120)
        while (-not (Test-Path $state) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
        Write-Host $(if (Test-Path $state) { " ok" } else { " not yet (check: scripts\live_demo.ps1 logs)" })
        if (-not $NoExplorer) {
            Write-Host "Waiting for the block explorer..." -NoNewline
            Write-Host $(if (Wait-Url "http://localhost:3002" 120) { " ok" } else { " not yet" })
        }

        Write-Host ""
        Write-Host "Live demo is up." -ForegroundColor Green
        Write-Host "  Dashboard : http://localhost:8501  (sidebar: Live demo -> Live chain)"
        if (-not $NoExplorer) { Write-Host "  Explorer  : http://localhost:3002" }
        Write-Host "  Campaign  : scripts\live_demo.ps1 attack   (first automatic one ~40 s after start)"
        Write-Host "  Stop      : scripts\live_demo.ps1 stop"
        if (-not $NoBrowser) { Start-Process "http://localhost:8501" }
    }
    "attack" {
        Invoke-Compose exec -T simulator python scripts/chain_ctl.py attack
    }
    "status" {
        Invoke-Compose @Profiles ps
        & docker compose exec -T simulator python scripts/chain_ctl.py status 2>&1 | ForEach-Object { "$_" }
    }
    "logs" {
        Invoke-Compose @Profiles logs -f --tail 30 simulator monitor
    }
    "stop" {
        Invoke-Compose @Profiles down
        Write-Host "Stopped and removed the containers. Chain data kept (volume ict3214-sa-2_bitcoind-data)." -ForegroundColor Green
    }
    "reset" {
        if (-not $Yes) {
            $ok = Read-Host "Delete the regtest chain volume and start fresh next time? [y/N]"
            if ($ok -notmatch "^[yY]") { Write-Host "Cancelled."; return }
        }
        Invoke-Compose @Profiles down -v
        Write-Host "Removed the containers and the regtest chain. Next 'up' starts a new chain." -ForegroundColor Green
    }
}
