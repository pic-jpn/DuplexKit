<#
.SYNOPSIS
    Manage the Windows-native Vulkan speech.cpp TTS server (irodori-tts-v5-pdd2 + w384-48k).
    Runs directly on Windows RX 9060 XT (Vulkan) with ~1.6s startup and ~50ms TTFA.

.PARAMETER Action
    Action to perform: start | stop | restart | status | encode-voice | test (default: status)
.PARAMETER Port
    speech.cpp HTTP server port (default: 7860)
.PARAMETER Model
    speech.cpp model name (default: irodori-tts-v5-pdd2)
.PARAMETER CodecDecoder
    Optional distilled codec decoder (default: w384-48k; pass "" for default codec)
.PARAMETER RefWav
    Reference WAV file to encode into a cached .voice.gguf (default: <repo>\voice\sample_voice.wav)
.PARAMETER VoiceName
    Registered voice name in speech serve (default: sample_voice)
#>
param(
    [ValidateSet("start", "stop", "restart", "status", "encode-voice", "test")]
    [string]$Action = "status",
    [int]$Port = 7860,
    [string]$Model = "irodori-tts-v5-pdd2",
    [string]$CodecDecoder = "w384-48k",
    [string]$RefWav = "",
    [string]$VoiceName = "sample_voice",
    [string]$AsrModel = "cohere-transcribe-2.0-nano",
    [string]$AsrLanguage = "ja",
    [switch]$AsrOnly = $false,
    [string]$SpeechDir = "$env:LOCALAPPDATA\DuplexKit\speech-cpp"
)

if ([string]::IsNullOrWhiteSpace($RefWav)) {
    $RefWav = Join-Path (Split-Path -Parent $PSScriptRoot) "voice\sample_voice.wav"
}

$ErrorActionPreference = "Stop"
$Exe = Join-Path $SpeechDir "speech.exe"
$BaseUrl = "http://127.0.0.1:$Port"
$VoicesDir = Join-Path $SpeechDir "voices"
$LogOut = Join-Path $SpeechDir "speech_serve_out.log"
$LogErr = Join-Path $SpeechDir "speech_serve_err.log"

function Test-SpeechReady {
    try {
        $resp = Invoke-RestMethod -Uri "$BaseUrl/v1/models" -Method Get -TimeoutSec 2
        return $resp
    } catch {
        return $null
    }
}

function Ensure-VoiceEncoded([string]$wavPath, [string]$name) {
    if (-not (Test-Path $wavPath)) {
        throw "Reference WAV not found: $wavPath"
    }
    New-Item -ItemType Directory -Force -Path $VoicesDir | Out-Null
    $hash = (Get-FileHash -Path $wavPath -Algorithm SHA256).Hash.Substring(0, 12).ToLower()
    $outVoice = Join-Path $VoicesDir "${name}_${Model}_${hash}.voice.gguf"
    if (-not (Test-Path $outVoice)) {
        Write-Host "Encoding voice '$name' from $wavPath ..." -ForegroundColor Cyan
        & $Exe voice $Model $wavPath $outVoice
        if ($LASTEXITCODE -ne 0) {
            throw "speech voice failed with exit code $LASTEXITCODE"
        }
    }
    return $outVoice
}

function Stop-SpeechServer {
    $owners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($ownerId in $owners) {
        $server = Get-Process -Id $ownerId -ErrorAction SilentlyContinue
        if ($server -and $server.Path -eq $Exe) {
            Stop-Process -InputObject $server -Force
        } elseif ($server) {
            throw "Port $Port is in use by another application."
        }
    }
    Start-Sleep -Milliseconds 300
}

function Test-SpeechAsrMatches($modelsResp, [string]$expectedAsr) {
    if ($null -eq $modelsResp -or $null -eq $modelsResp.data) { return $false }
    $loadedAsr = $null
    foreach ($item in $modelsResp.data) {
        if ($item.speech -and $item.speech.task -eq "recognition") {
            $loadedAsr = [string]$item.id
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($expectedAsr)) {
        return $true
    }
    if ([string]::IsNullOrWhiteSpace($loadedAsr)) {
        return $false
    }
    $normLoaded = ($loadedAsr.ToLower() -replace ':.*$', '')
    $normExpected = ($expectedAsr.ToLower() -replace ':.*$', '')
    return ($normLoaded -eq $normExpected)
}

function Start-SpeechServer {
    if (-not (Test-Path $Exe)) {
        throw "speech.exe not found at $Exe"
    }
    $ready = Test-SpeechReady
    if ($null -ne $ready) {
        if (Test-SpeechAsrMatches -modelsResp $ready -expectedAsr $AsrModel) {
            Write-Host "[OK] speech.cpp Server is already READY at $BaseUrl" -ForegroundColor Green
            return
        }
        Write-Host "Restarting speech.cpp to load ASR model '$AsrModel'..." -ForegroundColor Cyan
        Stop-SpeechServer
    }

    $isLocalGguf = $Model.ToLower().EndsWith(".gguf") -and (Test-Path $Model)
    $quotedModel = if ($Model -match '\s') { "`"$Model`"" } else { $Model }
    $argsList = @("serve")
    if (-not $AsrOnly) {
        if (-not $isLocalGguf) {
            $voiceFile = Ensure-VoiceEncoded -wavPath $RefWav -name $VoiceName
        }
        $argsList += @($quotedModel)
    }
    if (-not [string]::IsNullOrWhiteSpace($AsrModel)) {
        $argsList += @($AsrModel, "--language", $AsrLanguage)
    }
    $argsList += @(
        "--host", "127.0.0.1",
        "--port", "$Port"
    )
    if (-not $AsrOnly) {
        if (-not $isLocalGguf) {
            $argsList += @("--add-voice", "${VoiceName}=${voiceFile}")
            if (-not [string]::IsNullOrWhiteSpace($CodecDecoder)) {
                $argsList += @("--codec-decoder", $CodecDecoder)
            }
        }
    }

    $asrDesc = if ([string]::IsNullOrWhiteSpace($AsrModel)) { "none" } else { $AsrModel }
    if ($AsrOnly) {
        Write-Host "Starting Windows Vulkan speech.cpp (ASR-only: $asrDesc) on $BaseUrl ..." -ForegroundColor Cyan
    } else {
        Write-Host "Starting Windows Vulkan speech.cpp ($Model, decoder=$CodecDecoder, asr=$asrDesc) on $BaseUrl ..." -ForegroundColor Cyan
    }
    $proc = Start-Process -FilePath $Exe -ArgumentList $argsList -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $LogOut -RedirectStandardError $LogErr

    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Date) -lt $deadline) {
        if ($proc.HasExited) {
            Write-Host "speech.cpp exited prematurely (code=$($proc.ExitCode)). stderr:" -ForegroundColor Red
            if (Test-Path $LogErr) { Get-Content $LogErr -Tail 25 }
            exit 1
        }
        $ready = Test-SpeechReady
        if ($null -ne $ready) {
            break
        }
        Start-Sleep -Milliseconds 250
    }
    if ($null -eq $ready) {
        throw "Timed out waiting for speech.cpp server on $BaseUrl"
    }

    if (-not $AsrOnly) {
        # Warmup 1 short utterance so Vulkan pipelines are ready before Turn 1
        try {
            $warmBody = [System.Text.Encoding]::UTF8.GetBytes((@{
                input = "こんにちは、"
                voice = $VoiceName
                response_format = "wav"
                seed = 42
            } | ConvertTo-Json -Compress))
            $null = Invoke-WebRequest -Uri "$BaseUrl/v1/audio/speech" -Method Post -Body $warmBody `
                -ContentType "application/json; charset=utf-8" -UseBasicParsing -TimeoutSec 20
        } catch {
            Write-Warning "Warmup synthesis warning: $_"
        }
        Write-Host "[OK] speech.cpp Server READY and WARMED UP at $BaseUrl (model=$Model, decoder=$CodecDecoder, asr=$asrDesc, voice=$VoiceName)" -ForegroundColor Green
    } else {
        Write-Host "[OK] speech.cpp Server READY (ASR-only: $asrDesc) at $BaseUrl" -ForegroundColor Green
    }
}

switch ($Action) {
    "status" {
        $ready = Test-SpeechReady
        if ($null -ne $ready) {
            Write-Host "[OK] speech.cpp Server is READY at $BaseUrl" -ForegroundColor Green
            $ready | ConvertTo-Json -Depth 4 | Write-Host
        } else {
            Write-Host "[INFO] speech.cpp Server is not running at $BaseUrl" -ForegroundColor Yellow
        }
    }
    "encode-voice" {
        $vf = Ensure-VoiceEncoded -wavPath $RefWav -name $VoiceName
        Write-Host "[OK] Encoded voice ready: $vf" -ForegroundColor Green
    }
    "start" {
        Start-SpeechServer
    }
    "stop" {
        Write-Host "Stopping Windows speech.cpp Server..." -ForegroundColor Cyan
        Stop-SpeechServer
        Write-Host "[OK] Stopped." -ForegroundColor Green
    }
    "restart" {
        Stop-SpeechServer
        Start-SpeechServer
    }
    "test" {
        if ($null -eq (Test-SpeechReady)) {
            Start-SpeechServer
        }
        $outWav = Join-Path $SpeechDir "test_output.wav"
        $body = [System.Text.Encoding]::UTF8.GetBytes((@{
            input = "こんにちは、今日もよろしくお願いします。"
            voice = $VoiceName
            response_format = "wav"
            seed = 123
        } | ConvertTo-Json -Compress))
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        Invoke-WebRequest -Uri "$BaseUrl/v1/audio/speech" -Method Post -Body $body `
            -ContentType "application/json; charset=utf-8" -OutFile $outWav -UseBasicParsing
        $sw.Stop()
        $fi = Get-Item $outWav
        Write-Host ("[OK] Synthesized {0} ({1} bytes) in {2:F1} ms" -f $outWav, $fi.Length, $sw.Elapsed.TotalMilliseconds) -ForegroundColor Green
    }
}
