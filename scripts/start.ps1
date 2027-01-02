<#
.SYNOPSIS
    DuplexKit Reference Implementation Launcher (Windows).
    Starts speech.cpp (:7860) + Standalone Web UI (:3000) + OpenAI-Compatible API Server (:8000),
    waits until all servers are ready, then displays the Web UI URL.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Mock
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Config .\config.toml
#>
param(
    [string]$Config = "",
    [int]$ApiPort = 8000,
    [int]$UiPort = 3000,
    [int]$SpeechPort = 7860,
    [string]$Model = "",
    [string]$RefWav = "",
    [string]$AsrModel = "cohere-transcribe-2.0-nano",
    [switch]$Mock = $false,
    [switch]$KeepServicesRunning = $false
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir
$speechMgr = Join-Path $scriptDir "manage_speech_cpp.ps1"
$qwenTtsMgr = Join-Path $scriptDir "manage_qwentts.ps1"
$cfgPathToCheck = if (-not [string]::IsNullOrWhiteSpace($Config)) { $Config } else { Join-Path $rootDir "config.toml" }
$useQwenTts = $false
if ((Test-Path $cfgPathToCheck) -and (Test-Path $qwenTtsMgr)) {
    $cfgRaw = Get-Content -Path $cfgPathToCheck -Raw -ErrorAction SilentlyContinue
    if ($cfgRaw -match "127\.0\.0\.1:7861" -or $cfgRaw -match "qwen-talker") {
        $useQwenTts = $true
    }
}

$winVenvDir = Join-Path $rootDir ".venv"
$winVenvPy = Join-Path $winVenvDir "Scripts\python.exe"

function Resolve-Python {
    if (Test-Path $winVenvPy) {
        & $winVenvPy -c "import torch, aiohttp, numpy, ddgs, PIL" 2>$null
        if ($LASTEXITCODE -eq 0) { return $winVenvPy }
    }
    & python -c "import torch, aiohttp, numpy, ddgs, PIL" 2>$null
    if ($LASTEXITCODE -eq 0) { return "python" }
    Write-Host "=== Setting up Python venv ($winVenvDir) ===" -ForegroundColor Cyan
    if (-not (Test-Path $winVenvPy)) {
        & python -m venv $winVenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create venv at $winVenvDir" }
    }
    & $winVenvPy -m ensurepip --upgrade | Out-Host
    & $winVenvPy -m pip install "ddgs>=9.5,<10" "pillow>=11" aiohttp numpy pymecari pyopenjtalk-plus | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed to install DuplexKit dependencies" }
    & $winVenvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Failed to install torch" }
    return $winVenvPy
}

$pyExe = Resolve-Python
$env:DUPLEX_ASR_MODEL = $AsrModel
$env:DUPLEX_UI_PORT = "$UiPort"
$env:PYTHONPATH = $rootDir
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

if (-not $Mock) {
    Write-Host "=== [1/3] Starting speech.cpp ASR Server (:$SpeechPort) ===" -ForegroundColor Cyan
    $speechArgs = @{
        Action   = "start"
        Port     = $SpeechPort
        AsrModel = $AsrModel
    }
    if ($useQwenTts) { $speechArgs["AsrOnly"] = $true }
    if (-not [string]::IsNullOrWhiteSpace($RefWav)) { $speechArgs["RefWav"] = $RefWav }
    # Use the project-local speech.cpp cache for the Cohere/Irodori pair.
    # Scope the directory to speech.cpp and respect an explicit model directory.
    $speechModels = Join-Path $rootDir ".cache\speech.cpp\models"
    $useLocalSpeech = -not $env:SPEECH_MODEL_DIR -and $AsrModel -eq "cohere-transcribe-2.0-nano" -and
        (Test-Path "$speechModels\sakasegawa--cohere-transcribe-2.0-nano-GGUF\*\*.gguf") -and
        ($useQwenTts -or (Test-Path "$speechModels\sakasegawa--Irodori-TTS-v5-Small-PDD-2step-GGUF\*\*.gguf"))
    try {
        if ($useLocalSpeech) { $env:SPEECH_MODEL_DIR = $speechModels }
        & $speechMgr @speechArgs
    } finally {
        if ($useLocalSpeech) { $env:SPEECH_MODEL_DIR = $null }
    }
    if ($useQwenTts) {
        Write-Host "=== [1b/3] Starting qwentts.cpp Streaming TTS Server (:7861) ===" -ForegroundColor Cyan
        & $qwenTtsMgr -Action start -Port 7861
    }
}

$uiProc = $null
$srvProc = $null
try {
    Write-Host "=== [2/3] Starting Standalone Web UI (:$UiPort) ===" -ForegroundColor Cyan
    $uiArgs = @("-u", "-m", "ui", "--port", "$UiPort", "--api-url", "http://127.0.0.1:$ApiPort")
    if (-not [string]::IsNullOrWhiteSpace($Config)) { $uiArgs += @("--config", $Config) }
    $uiProc = Start-Process -FilePath $pyExe -ArgumentList $uiArgs -WorkingDirectory $rootDir -WindowStyle Hidden -PassThru

    Write-Host "=== [3/3] Starting DuplexKit API Server (:$ApiPort) and loading model... ===" -ForegroundColor Cyan
    $srvArgs = @("-u", "-m", "server", "--port", "$ApiPort")
    if (-not [string]::IsNullOrWhiteSpace($Config)) { $srvArgs += @("--config", $Config) }
    if (-not [string]::IsNullOrWhiteSpace($Model)) { $srvArgs += @("--model", $Model) }
    if (-not [string]::IsNullOrWhiteSpace($RefWav)) { $srvArgs += @("--ref-wav", $RefWav) }
    if ($Mock) { $srvArgs += "--mock" }
    $srvProc = Start-Process -FilePath $pyExe -ArgumentList $srvArgs -WorkingDirectory $rootDir -NoNewWindow -PassThru

    # Wait until both API (/health) and Web UI (/ui-config.json) are ready
    $apiHealthUrl = "http://127.0.0.1:$ApiPort/health"
    $uiCheckUrl = "http://127.0.0.1:$UiPort/ui-config.json"
    $healthInfo = $null
    $uiReady = $false
    for ($i = 0; $i -lt 240; $i++) {
        if ($srvProc.HasExited) {
            throw "DuplexKit API Server exited unexpectedly (exit code $($srvProc.ExitCode))."
        }
        if ($uiProc.HasExited) {
            throw "DuplexKit Web UI exited unexpectedly (exit code $($uiProc.ExitCode))."
        }
        if ($null -eq $healthInfo) {
            try {
                $resp = Invoke-RestMethod -Uri $apiHealthUrl -TimeoutSec 2
                if ($resp.status -eq "ok") { $healthInfo = $resp }
            } catch {}
        }
        if (-not $uiReady) {
            try {
                $null = Invoke-RestMethod -Uri $uiCheckUrl -TimeoutSec 2
                $uiReady = $true
            } catch {}
        }
        if ($null -ne $healthInfo -and $uiReady) { break }
        Start-Sleep -Milliseconds 500
    }

    if ($null -eq $healthInfo -or -not $uiReady) {
        throw "Timed out waiting for DuplexKit servers to become ready."
    }

    $modelLabel = if ($healthInfo.model) { $healthInfo.model } else { "unknown" }
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  DuplexKit is READY!" -ForegroundColor Green
    Write-Host "  Web UI : http://127.0.0.1:$UiPort" -ForegroundColor Yellow
    Write-Host "  API    : http://127.0.0.1:$ApiPort  (WS: ws://127.0.0.1:$ApiPort/v1/realtime)" -ForegroundColor Cyan
    Write-Host "  Model  : $modelLabel" -ForegroundColor Cyan
    Write-Host "  Press Ctrl+C to stop all servers." -ForegroundColor Gray
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host ""

    while (-not $srvProc.HasExited) {
        Start-Sleep -Milliseconds 300
    }
} finally {
    if ($srvProc -and -not $srvProc.HasExited) {
        Stop-Process -Id $srvProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($uiProc -and -not $uiProc.HasExited) {
        Stop-Process -Id $uiProc.Id -Force -ErrorAction SilentlyContinue
    }
    if (-not $Mock -and -not $KeepServicesRunning) {
        Write-Host "=== Stopping speech.cpp server ===" -ForegroundColor Cyan
        & $speechMgr -Action stop -Port $SpeechPort
        if ($useQwenTts) {
            Write-Host "=== Stopping qwentts.cpp server ===" -ForegroundColor Cyan
            & $qwenTtsMgr -Action stop -Port 7861
        }
    }
}
