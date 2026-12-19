param(
    [ValidateSet("start", "stop", "status", "restart")]
    [string]$Action = "start",
    [int]$Port = 8080,
    [ValidateSet("4B", "12B")]
    [string]$ModelSize = "4B",
    [string]$Model = "",
    [string]$Mmproj = "",
    [switch]$TextOnly = $false,
    [string]$AsrModelDir = "",
    [string]$Profile = "auto",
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
$venvPy = Join-Path $logDir ".venv-web\Scripts\python.exe"
$pyExe = if (Test-Path $venvPy) { $venvPy } else { "python" }

$pyArgs = @(
    "`"$serverPy`"",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--model-size", $ModelSize,
    "--n-ctx", "$CtxSize",
    "--profile", $Profile
)
if (-not [string]::IsNullOrWhiteSpace($Model)) {
    $pyArgs += @("--model", "`"$Model`"")
}
if (-not [string]::IsNullOrWhiteSpace($Mmproj)) {
    $pyArgs += @("--mmproj", "`"$Mmproj`"")
}
if ($TextOnly) {
    $pyArgs += "--text-only"
}
if (-not [string]::IsNullOrWhiteSpace($AsrModelDir)) {
    $pyArgs += @("--asr-model-dir", "`"$AsrModelDir`"")
}

$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:PYTHONPATH = $rootDir
Start-Process -FilePath $pyExe -ArgumentList $pyArgs -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr | Out-Null

$ready = $false
$healthInfo = $null
for ($i = 0; $i -lt 90; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($resp.status -eq "ok" -and $resp.mode -eq "streaming_kv") {
            $ready = $true
            $healthInfo = $resp
            break
        }
    } catch {
    }
    Start-Sleep -Milliseconds 500
}

if (-not $ready) {
    $errTail = if (Test-Path $logErr) { (Get-Content $logErr -Tail 25) -join "`n" } else { "" }
    throw "streaming_kv_server failed to become healthy on port $Port.`n$errTail"
}

$modeInfo = if ($healthInfo) { "model=$($healthInfo.model_name) profile=$($healthInfo.profile) input_mode=$($healthInfo.input_mode)" } else { "Gemma 4 $ModelSize" }
Write-Output "streaming_kv_server ready on http://127.0.0.1:$Port ($modeInfo)"
