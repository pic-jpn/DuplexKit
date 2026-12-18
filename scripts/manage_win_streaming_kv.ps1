param(
    [ValidateSet("start", "stop", "status", "restart")]
    [string]$Action = "start",
    [int]$Port = 8080,
    [ValidateSet("4B", "12B")]
    [string]$ModelSize = "4B",
    [int]$CtxSize = 6144
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir
$serverPy = Join-Path $rootDir "duplex_kit\llm\streaming_kv_server.py"
$healthUrl = "http://127.0.0.1:$Port/health"
$logDir = Join-Path $env:LOCALAPPDATA "DuplexKit"
$logOut = Join-Path $logDir "streaming_kv_server.out.log"
$logErr = Join-Path $logDir "streaming_kv_server.err.log"

function Test-StreamingKVHealth {
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        return ($resp.status -eq "ok" -and $resp.mode -eq "streaming_kv")
    } catch {
        return $false
    }
}

function Stop-PortServer {
    $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if ($conns) {
        $pids = $conns | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($pidVal in $pids) {
            Stop-Process -Id $pidVal -Force -ErrorAction SilentlyContinue
        }
        Start-Sleep -Milliseconds 300
    }
}

if ($Action -eq "status") {
    $ok = Test-StreamingKVHealth
    Write-Output ("streaming_kv_server healthy=" + $ok + " port=" + $Port)
    exit ($(if ($ok) { 0 } else { 1 }))
}

if ($Action -eq "stop") {
    Stop-PortServer
    Write-Output "streaming_kv_server stopped."
    exit 0
}

if ($Action -eq "restart") {
    Stop-PortServer
}

if (Test-StreamingKVHealth) {
    Write-Output "streaming_kv_server already healthy on port $Port."
    exit 0
}

# Stop anything else occupying $Port (e.g., llama-server)
Stop-PortServer

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pyArgs = @(
    "`"$serverPy`"",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--model-size", $ModelSize,
    "--n-ctx", "$CtxSize"
)

Start-Process -FilePath "python" -ArgumentList $pyArgs -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr | Out-Null

$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    if (Test-StreamingKVHealth) {
        $ready = $true
        break
    }
    Start-Sleep -Milliseconds 500
}

if (-not $ready) {
    $errTail = if (Test-Path $logErr) { (Get-Content $logErr -Tail 25) -join "`n" } else { "" }
    throw "streaming_kv_server failed to become healthy on port $Port.`n$errTail"
}

Write-Output "streaming_kv_server ready on http://127.0.0.1:$Port (Gemma 4 $ModelSize)"
