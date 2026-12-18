param(
    [ValidateSet("start", "stop", "status", "restart")]
    [string]$Action = "start",
    [int]$Port = 8081,
    [string]$ExePath = "$env:LOCALAPPDATA\DuplexKit\llama-vulkan\llama-server.exe",
    [string]$ModelPath = "$env:LOCALAPPDATA\DuplexKit\models\sarashina2.2-3b-instruct-q4_k_m.gguf"
)

$ErrorActionPreference = "Stop"
$healthUrl = "http://127.0.0.1:$Port/health"
$logDir = Join-Path $env:LOCALAPPDATA "DuplexKit"
$logOut = Join-Path $logDir "turn_gate.out.log"
$logErr = Join-Path $logDir "turn_gate.err.log"

function Test-GateHealth {
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        return ($resp.status -eq "ok")
    } catch {
        return $false
    }
}

function Stop-GateServer {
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
    $ok = Test-GateHealth
    Write-Output ("turn-gate healthy=" + $ok + " port=" + $Port)
    exit ($(if ($ok) { 0 } else { 1 }))
}

if ($Action -eq "stop") {
    Stop-GateServer
    Write-Output "turn-gate stopped (port $Port)."
    exit 0
}

if ($Action -eq "restart") {
    Stop-GateServer
}

if (Test-GateHealth) {
    Write-Output "turn-gate already healthy on port $Port."
    exit 0
}

if (-not (Test-Path $ExePath)) {
    throw "llama-server.exe not found: $ExePath"
}
if (-not (Test-Path $ModelPath)) {
    $wslFallback = "\\wsl.localhost\Ubuntu\home\ayame\llm-cpu\models\sarashina2.2-3b\sarashina2.2-3b-instruct-q4_k_m.gguf"
    if (Test-Path $wslFallback) {
        New-Item -ItemType Directory -Force -Path (Split-Path $ModelPath) | Out-Null
        Copy-Item -Path $wslFallback -Destination $ModelPath -Force
    } else {
        throw "Turn-gate GGUF model not found: $ModelPath"
    }
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$args = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-c", "3072",
    "-np", "3",
    "-ngl", "99",
    "-fa", "on",
    "--cache-reuse", "128"
)

Start-Process -FilePath $ExePath -ArgumentList $args -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr | Out-Null

$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    if (Test-GateHealth) {
        $ready = $true
        break
    }
    Start-Sleep -Milliseconds 300
}
if (-not $ready) {
    Get-Content $logErr -Tail 40 -ErrorAction SilentlyContinue
    throw "Timed out waiting for turn-gate on port $Port"
}

$warmBody = '{"model":"sarashina2.2-3b","messages":[{"role":"user","content":"A"}],"max_tokens":1,"temperature":0.0,"stream":false}'
Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method POST -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($warmBody)) -TimeoutSec 20 | Out-Null
Write-Output "turn-gate READY and WARMED UP on http://127.0.0.1:$Port"
