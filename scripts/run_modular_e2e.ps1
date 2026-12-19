param(
    [switch]$KeepLlamaRunning = $false,
    [string]$RefWav = "",
    [string]$OutputDir = "",
    [switch]$SkipMock = $false
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputDir = Join-Path $rootDir "eval_outputs\modular_duplex_v1"
}
$llamaMgr = Join-Path $scriptDir "manage_win_llama_vulkan.ps1"
$gateMgr = Join-Path $scriptDir "manage_win_turn_gate.ps1"

$wslRefWav = $RefWav
if ($wslRefWav -match '^([A-Za-z]):[\\/](.*)$') {
    $drv = $Matches[1].ToLower()
    $rest = $Matches[2] -replace '\\', '/'
    $wslRefWav = "/mnt/$drv/$rest"
}
$wslOutputDir = $OutputDir
if ($wslOutputDir -match '^([A-Za-z]):[\\/](.*)$') {
    $drv = $Matches[1].ToLower()
    $rest = $Matches[2] -replace '\\', '/'
    $wslOutputDir = "/mnt/$drv/$rest"
}

Write-Host "=== [Win] Starting & Warming Gemma-4-E4B Vulkan Server (8080) ==="
& $llamaMgr -Action start
Write-Host "=== [Win] Starting & Warming Sarashina-2.2-3B System-1 Turn-Gate (8081) ==="
& $gateMgr -Action start

try {
    Write-Host "=== [WSL] Running Modular E2E Verification ==="
    $skipVal = if ($SkipMock) { "1" } else { "0" }
    $escRef = $wslRefWav -replace "'", "'\\''"
    $escOut = $wslOutputDir -replace "'", "'\\''"
    wsl -e bash -c "bash /home/ayame/run_modular_e2e.sh '$escRef' '$escOut' '$skipVal'"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} finally {
    if (-not $KeepLlamaRunning) {
        & $llamaMgr -Action stop
        & $gateMgr -Action stop
    }
}
