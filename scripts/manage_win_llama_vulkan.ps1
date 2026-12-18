param(
    [ValidateSet("start", "stop", "status", "restart")]
    [string]$Action = "start",
    [int]$Port = 8080,
    [ValidateSet("4B", "12B")]
    [string]$ModelSize = "4B",
    [ValidateSet("ROCm", "Vulkan")]
    [string]$Backend = "ROCm",
    [string]$ExePath = "",
    [string]$ModelPath = "",
    [string]$MmprojPath = "",
    [string]$MtpPath = "",
    [switch]$EnableAudio
)

if (-not $ExePath) {
    $rocmExe = "$env:LOCALAPPDATA\DuplexKit\llama-rocm\llama-server.exe"
    $vulkanExe = "$env:LOCALAPPDATA\DuplexKit\llama-vulkan\llama-server.exe"
    if ($Backend -eq "ROCm" -and (Test-Path $rocmExe)) {
        $ExePath = $rocmExe
    } else {
        $ExePath = $vulkanExe
    }
}

# Ensure AMD HIP SDK bin is on PATH when launching Windows native ROCm llama-server
if ($Backend -eq "ROCm") {
    $hipBin = "C:\Program Files\AMD\ROCm\7.2\bin"
    if ((Test-Path $hipBin) -and ($env:PATH -notlike "*$hipBin*")) {
        $env:PATH = "$hipBin;$env:PATH"
    }
}

if (-not $ModelPath) {
    if ($ModelSize -eq "12B") {
        $ModelPath = "$env:LOCALAPPDATA\DuplexKit\models\gemma-4-12b-it-Q4_K_M.gguf"
    } else {
        $ModelPath = "$env:LOCALAPPDATA\DuplexKit\models\gemma4-e4b-q4_k_m.gguf"
    }
}
if (-not $MtpPath -and $ModelSize -eq "12B") {
    $candMtp = "$env:LOCALAPPDATA\DuplexKit\models\mtp-gemma-4-12B-it-Q4_0.gguf"
    if (Test-Path $candMtp) {
        $MtpPath = $candMtp
    }
}

$ErrorActionPreference = "Stop"
$healthUrl = "http://127.0.0.1:$Port/health"
$logDir = Join-Path $env:LOCALAPPDATA "DuplexKit"
$logOut = Join-Path $logDir "llama_server.out.log"
$logErr = Join-Path $logDir "llama_server.err.log"

function Test-LlamaHealth {
    try {
        $resp = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        return ($resp.status -eq "ok")
    } catch {
        return $false
    }
}

function Stop-LlamaServer {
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
    $ok = Test-LlamaHealth
    Write-Output ("llama-server healthy=" + $ok + " port=" + $Port)
    exit ($(if ($ok) { 0 } else { 1 }))
}

if ($Action -eq "stop") {
    Stop-LlamaServer
    Write-Output "llama-server stopped."
    exit 0
}

if ($Action -eq "restart") {
    Stop-LlamaServer
}

if (Test-LlamaHealth) {
    Write-Output "llama-server already healthy on port $Port."
    exit 0
}

if (-not (Test-Path $ExePath)) {
    throw "llama-server.exe not found: $ExePath"
}
if (-not (Test-Path $ModelPath)) {
    $wslFallback = "\\wsl.localhost\Ubuntu\home\ayame\llm-cpu\models\gemma4-e4b\gemma4-e4b-q4_k_m.gguf"
    if (Test-Path $wslFallback) {
        New-Item -ItemType Directory -Force -Path (Split-Path $ModelPath) | Out-Null
        Copy-Item -Path $wslFallback -Destination $ModelPath -Force
    } else {
        throw "GGUF model not found: $ModelPath"
    }
}

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$args = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-c", "9216",
    "-np", "3",
    "-ngl", "99",
    "-fa", "on",
    "-b", "1024",
    "-ub", "512",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "--reasoning", "off",
    "--cache-reuse", "256"
)
if ($EnableAudio -and -not $MmprojPath) {
    if ($ModelSize -eq "12B") {
        $MmprojPath = "$env:LOCALAPPDATA\DuplexKit\models\mmproj-gemma-4-12b-it-BF16.gguf"
    } else {
        $MmprojPath = "$env:LOCALAPPDATA\DuplexKit\models\mmproj-gemma-4-E4B-it-Q8_0.gguf"
    }
}
if ($MmprojPath) {
    if (-not (Test-Path $MmprojPath)) {
        throw "mmproj file not found: $MmprojPath"
    }
    $args += @("--mmproj", $MmprojPath)
}
if ($MtpPath -and (Test-Path $MtpPath)) {
    $args += @("--spec-type", "draft-mtp", "-md", $MtpPath, "-ngld", "99")
}

Start-Process -FilePath $ExePath -ArgumentList $args -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr | Out-Null

$ready = $false
for ($i = 0; $i -lt 90; $i++) {
    if (Test-LlamaHealth) {
        $ready = $true
        break
    }
    Start-Sleep -Milliseconds 500
}
if (-not $ready) {
    Get-Content $logErr -Tail 40 -ErrorAction SilentlyContinue
    throw "Timed out waiting for llama-server on port $Port"
}

# Warmup GPU pipelines (including 1 tiny silent WAV audio warmup when EnableAudio is set so Turn 1 has zero JIT lag)
$warmBody = '{"model":"gemma4-12b","messages":[{"role":"user","content":"こんにちは"}],"max_tokens":2,"temperature":0.01,"stream":false,"id_slot":0}'
Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method POST -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($warmBody)) -TimeoutSec 20 | Out-Null
if ($MmprojPath) {
    # 0.2s 16kHz mono silent WAV (base64) to compile ROCm/Vulkan audio encoder kernels at boot
    $ms = New-Object System.IO.MemoryStream
    $bw = New-Object System.IO.BinaryWriter($ms)
    $dataLen = 6400
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("RIFF"))
    $bw.Write([int](36 + $dataLen))
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("WAVEfmt "))
    $bw.Write([int]16); $bw.Write([int16]1); $bw.Write([int16]1)
    $bw.Write([int]16000); $bw.Write([int]32000); $bw.Write([int16]2); $bw.Write([int16]16)
    $bw.Write([System.Text.Encoding]::ASCII.GetBytes("data"))
    $bw.Write([int]$dataLen)
    $bw.Write((New-Object byte[] $dataLen))
    $b64 = [Convert]::ToBase64String($ms.ToArray())
    $bw.Dispose(); $ms.Dispose()
    foreach ($slotId in @(0, 1, 2)) {
        $audioWarm = '{"model":"gemma4-12b","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"' + $b64 + '","format":"wav"}}]}],"max_tokens":2,"temperature":0.01,"stream":false,"id_slot":' + $slotId + '}'
        Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" -Method POST -ContentType "application/json; charset=utf-8" -Body ([System.Text.Encoding]::UTF8.GetBytes($audioWarm)) -TimeoutSec 30 | Out-Null
    }
}
Write-Output "llama-server ($Backend, $ModelSize, MTP=$(if($MtpPath){'ON'}else{'OFF'})) READY and WARMED UP on http://127.0.0.1:$Port"
