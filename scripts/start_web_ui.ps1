<#
.SYNOPSIS
    DuplexKit 動作用 Web UI & 全二重サーバーを一括起動するランチャー.
    既定では Windows ネイティブ構成（LLM + speech.cpp TTS + Windows Python web_server.py）で起動し、
    WSL2 ネットワークホップを排除します。-UseWSL を付けると従来の WSL2 web_server.py で起動します。
    -Mock を付けると軽量モックモード（LLM/TTS外部サーバー不要）で即座に Web UI の動作を確認できます。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -Model "$env:LOCALAPPDATA\DuplexKit\models\Qwen3-8B-Q4_K_M.gguf"
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -TextOnly -ModelSize 12B
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -Mock
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -RefWav "D:\path\to\ref.wav"
#>
param(
    [int]$Port = 8765,
    [ValidateSet("4B", "12B")]
    [string]$ModelSize = "4B",
    [string]$Model = "",
    [string]$Mmproj = "",
    [switch]$TextOnly = $false,
    [string]$AsrModelDir = "",
    [switch]$Mock = $false,
    [string]$RefWav = "",
    [string]$SpeakerId = "spk_bright_assistant",
    [switch]$StreamingKV = $false,
    [switch]$UseWSL = $false,
    [switch]$KeepServicesRunning = $false
)

if (-not [string]::IsNullOrWhiteSpace($Model) -or $TextOnly) {
    $StreamingKV = $true
}

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir
if ([string]::IsNullOrWhiteSpace($RefWav)) {
    $candRef = Join-Path $rootDir "voice\sample_voice.wav"
    if (Test-Path $candRef) { $RefWav = $candRef }
}
$llamaMgr = Join-Path $scriptDir "manage_win_llama_vulkan.ps1"
$streamingKvMgr = Join-Path $scriptDir "manage_win_streaming_kv.ps1"
$ttsMgr = Join-Path $scriptDir "manage_win_speech_cpp.ps1"
$webServerPy = Join-Path $scriptDir "web_server.py"

$winVenvDir = Join-Path $env:LOCALAPPDATA "DuplexKit\.venv-web"
$winVenvPy = Join-Path $winVenvDir "Scripts\python.exe"

function Ensure-WinWebVenv {
    if (Test-Path $winVenvPy) {
        & $winVenvPy -c "import torch, aiohttp, numpy" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return $winVenvPy
        }
    }
    Write-Host "=== Setting up Windows-native Web UI Python venv ($winVenvDir) ===" -ForegroundColor Cyan
    if (-not (Test-Path $winVenvPy)) {
        & python -m venv $winVenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create venv at $winVenvDir" }
    }
    & $winVenvPy -m pip install --upgrade pip
    & $winVenvPy -m pip install aiohttp numpy
    & $winVenvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "Failed to install packages into $winVenvDir" }
    return $winVenvPy
}

function Convert-ToWslPath([string]$Path) {
    if ($Path -match '^([A-Za-z]):[\\/](.*)$') {
        $drv = $Matches[1].ToLower()
        $rest = $Matches[2] -replace '\\', '/'
        return "/mnt/$drv/$rest"
    }
    return $Path
}

$wslRefWav = Convert-ToWslPath $RefWav
$wslWebServerSh = Convert-ToWslPath (Join-Path $scriptDir "run_web_server_wsl.sh")

if (-not $Mock) {
    if ($StreamingKV) {
        $kvArgs = @{
            Action = "restart"
            ModelSize = $ModelSize
        }
        if (-not [string]::IsNullOrWhiteSpace($Model)) { $kvArgs["Model"] = $Model }
        if (-not [string]::IsNullOrWhiteSpace($Mmproj)) { $kvArgs["Mmproj"] = $Mmproj }
        if ($TextOnly) { $kvArgs["TextOnly"] = $true }
        if (-not [string]::IsNullOrWhiteSpace($AsrModelDir)) { $kvArgs["AsrModelDir"] = $AsrModelDir }
        Write-Host "=== [1/2] Starting Windows ROCm Streaming KV Brain Server (:8080) ===" -ForegroundColor Cyan
        & $streamingKvMgr @kvArgs
    } else {
        Write-Host "=== [1/2] Starting Windows ROCm/Vulkan llama-server (Gemma 4 $ModelSize Native Audio: 8080) ===" -ForegroundColor Cyan
        & $llamaMgr -Action restart -EnableAudio -ModelSize $ModelSize
    }

    Write-Host "=== [2/2] Starting Windows Vulkan speech.cpp TTS Server (irodori-tts-v5-pdd2 + w384-48k) ===" -ForegroundColor Cyan
    & $ttsMgr -Action start -RefWav $RefWav
}

try {
    Write-Host "=== Starting DuplexKit Web UI Server on http://127.0.0.1:$Port ===" -ForegroundColor Green
    Write-Host "ブラウザで http://127.0.0.1:$Port を開いてください (終了するには Ctrl+C)。" -ForegroundColor Yellow

    $pyArgs = @("--host", "0.0.0.0", "--port", "$Port", "--speaker-id", $SpeakerId)
    if ($Mock) {
        $pyArgs += "--mock"
    } else {
        $pyArgs += @("--llm-backend", "llama_cpp", "--llm-model", "google/gemma-4-E4B-it")
        if ($StreamingKV) {
            $pyArgs += "--streaming-kv"
        }
    }

    if ($UseWSL) {
        if (-not [string]::IsNullOrWhiteSpace($wslRefWav)) {
            $pyArgs += @("--ref-wav", $wslRefWav)
        }
        wsl -e bash "$wslWebServerSh" @pyArgs
    } else {
        $pyExe = Ensure-WinWebVenv
        if (-not [string]::IsNullOrWhiteSpace($RefWav)) {
            $pyArgs += @("--ref-wav", $RefWav)
        }
        $env:PYTHONPATH = $rootDir
        & $pyExe -u $webServerPy @pyArgs
    }
} finally {
    if (-not $Mock -and -not $KeepServicesRunning) {
        Write-Host "=== Stopping background LLM / TTS servers ===" -ForegroundColor Cyan
        if ($StreamingKV) {
            & $streamingKvMgr -Action stop
        } else {
            & $llamaMgr -Action stop
        }
        & $ttsMgr -Action stop
    }
}
