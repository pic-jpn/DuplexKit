<#
.SYNOPSIS
    Manage the Windows-native ROCm HIP qwentts.cpp streaming TTS server (Qwen3-TTS-0.6B ai_jp).
#>
param(
    [ValidateSet("start", "stop", "restart", "status")]
    [string]$Action = "status",
    [int]$Port = 7861,
    [string]$ModelPath = "D:\src\tts\models\qwen-talker-0.6b-28L-mecari-v8-ja-ai_jp-Q8_0.gguf",
    [string]$CodecPath = "",
    [string]$Lang = "japanese",
    [int]$MaxBatch = 1,
    [string]$RocmBin = "C:\Program Files\AMD\ROCm\7.2\bin"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$QwenDir = Join-Path $RepoRoot "third_party\qwentts.cpp"
$ExeVulkan = Join-Path $QwenDir "build-vulkan\Release\tts-server.exe"
$ExeHip = Join-Path $QwenDir "build-hip\tts-server.exe"
$Exe = if (Test-Path $ExeVulkan) { $ExeVulkan } else { $ExeHip }
if ([string]::IsNullOrWhiteSpace($CodecPath)) {
    $CodecPath = Join-Path $QwenDir "models\qwen-tokenizer-12hz-Q8_0.gguf"
}
$BaseUrl = "http://127.0.0.1:$Port"
$LogDir = Join-Path $env:LOCALAPPDATA "DuplexKit\qwentts"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogOut = Join-Path $LogDir "tts_server_out.log"
$LogErr = Join-Path $LogDir "tts_server_err.log"

function Test-QwenReady {
    try {
        $resp = Invoke-WebRequest -Uri "$BaseUrl/health" -Method Get -TimeoutSec 2 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Stop-QwenServer {
    Get-Process -Name "tts-server" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 300
}

function Invoke-QwenWarmup {
    Write-Host "Warming up qwentts.cpp HIP graph (single bucket 64) on :$Port ..." -ForegroundColor Cyan
    $samples = @(
        "い'ーですね、すてきで'す。",
        "もちろ'んです、な'んでもきいてくださ'いね！"
    )
    foreach ($txt in $samples) {
        $body = (@{
            input = $txt
            voice = "ai_jp"
            response_format = "pcm"
            seed = 42
            max_new_tokens = 128
        } | ConvertTo-Json -Compress)
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($body)
        try {
            $null = Invoke-WebRequest -Uri "$BaseUrl/v1/audio/speech" -Method Post -Body $bytes -ContentType "application/json; charset=utf-8" -TimeoutSec 30 -UseBasicParsing
        } catch {
            Write-Host "[WARN] Warmup request failed: $($_.Exception.Message)" -ForegroundColor Yellow
        }
    }
    Write-Host "[OK] qwentts.cpp warmup complete." -ForegroundColor Green
}

function Start-QwenServer {
    if (-not (Test-Path $Exe)) { throw "tts-server.exe not found: $Exe" }
    if (-not (Test-Path $ModelPath)) { throw "Talker GGUF not found: $ModelPath" }
    if (-not (Test-Path $CodecPath)) { throw "Codec GGUF not found: $CodecPath" }

    if (Test-QwenReady) {
        Write-Host "[OK] qwentts.cpp Server is already READY at $BaseUrl" -ForegroundColor Green
        return
    }

    if (Test-Path $RocmBin) {
        $env:PATH = "$RocmBin;$env:PATH"
    }

    $argsList = @(
        "--model", $ModelPath,
        "--codec", $CodecPath,
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--lang", $Lang,
        "--max-batch", "$MaxBatch",
        "--no-fa"
    )
    Write-Host "Starting qwentts.cpp tts-server.exe on :$Port ..." -ForegroundColor Cyan
    $null = Start-Process -FilePath $Exe -ArgumentList $argsList -WorkingDirectory $QwenDir `
        -RedirectStandardOutput $LogOut -RedirectStandardError $LogErr -WindowStyle Hidden -PassThru

    $ready = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-QwenReady) { $ready = $true; break }
    }
    if (-not $ready) {
        Write-Host "qwentts.cpp failed to start. Recent stderr:" -ForegroundColor Red
        if (Test-Path $LogErr) { Get-Content $LogErr -Tail 30 }
        throw "qwentts.cpp failed to become ready on $BaseUrl"
    }
    Write-Host "[OK] qwentts.cpp Server is READY at $BaseUrl" -ForegroundColor Green
    Invoke-QwenWarmup
}

switch ($Action) {
    "start"   { Start-QwenServer }
    "stop"    { Stop-QwenServer; Write-Host "[OK] qwentts.cpp Server stopped." -ForegroundColor Green }
    "restart" { Stop-QwenServer; Start-QwenServer }
    "status"  {
        if (Test-QwenReady) {
            Write-Host "[OK] qwentts.cpp Server is RUNNING at $BaseUrl" -ForegroundColor Green
        } else {
            Write-Host "[STOPPED] qwentts.cpp Server is not running at $BaseUrl" -ForegroundColor Yellow
        }
    }
}
