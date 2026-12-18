<#
.SYNOPSIS
    Manage the local WSL (Ubuntu: /home/ayame/Irodori-TTS-v5) Irodori-TTS server (ROCm GPU + PDD 2-step).
    Runs entirely inside WSL local storage (D:\wsl\Ubuntu) without consuming Google Drive storage.

.PARAMETER Action
    Action to perform: start | stop | status | test | generate-refs | setup-rocm (default: status)
.PARAMETER Port
    Irodori-TTS server port (default: 7860)
.PARAMETER Checkpoint
    Model checkpoint (default: dena-ai/Irodori-TTS-v5-Small-PDD-2step)
#>
param(
    [ValidateSet("start", "stop", "status", "test", "generate-refs", "setup-rocm")]
    [string]$Action = "status",
    [int]$Port = 7860,
    [string]$Checkpoint = "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
    [string]$WslDistro = "Ubuntu",
    [string]$WslUser = "ayame",
    [string]$WslIrodoriDir = "/home/ayame/Irodori-TTS-v5"
)

$ErrorActionPreference = "Stop"
$BaseUrl = "http://127.0.0.1:$Port"

function Test-ServerReady {
    try {
        $resp = Invoke-RestMethod -Uri "$BaseUrl/api/v1/ready" -Method Get -TimeoutSec 3
        return $resp
    } catch {
        return $null
    }
}

switch ($Action) {
    "status" {
        $ready = Test-ServerReady
        if ($null -ne $ready) {
            Write-Host "[OK] WSL Irodori-TTS Server is READY at $BaseUrl" -ForegroundColor Green
            $ready | ConvertTo-Json -Depth 4 | Write-Host
        } else {
            Write-Host "[INFO] WSL Irodori-TTS Server is not running at $BaseUrl" -ForegroundColor Yellow
        }
    }

    "generate-refs" {
        Write-Host "Generating pure VoiceDesign reference voices on ROCm GPU in WSL..." -ForegroundColor Cyan
        $cmd = "export HSA_ENABLE_DXG_DETECTION=1; cd $WslIrodoriDir && .venv/bin/python generate_voicedesign_references.py --force"
        wsl -d $WslDistro -u root -- su - $WslUser -c $cmd
        Write-Host "[OK] VoiceDesign reference voices generated!" -ForegroundColor Green
    }

    "start" {
        $ready = Test-ServerReady
        if ($null -ne $ready) {
            Write-Host "[OK] WSL Irodori-TTS Server is already running at $BaseUrl" -ForegroundColor Green
            $ready | ConvertTo-Json -Depth 4 | Write-Host
            exit 0
        }

        Write-Host "Starting Irodori-TTS Server inside WSL ($WslDistro : $WslIrodoriDir) on port $Port..." -ForegroundColor Cyan
        $cmd = "export HSA_ENABLE_DXG_DETECTION=1; cd $WslIrodoriDir && chmod +x start_universal_moshi_tts.sh && setsid -f ./start_universal_moshi_tts.sh --checkpoint '$Checkpoint' --port $Port </dev/null >/tmp/universal_moshi_irodori_tts.log 2>&1"
        wsl -d $WslDistro -u root -- su - $WslUser -c $cmd

        Write-Host "Waiting for warmup completion ($BaseUrl/api/v1/ready)..." -ForegroundColor Cyan
        $deadline = (Get-Date).AddSeconds(240)
        while ((Get-Date) -lt $deadline) {
            $ready = Test-ServerReady
            if ($null -ne $ready) {
                Write-Host "[OK] WSL Irodori-TTS Server started and warmed up!" -ForegroundColor Green
                $ready | ConvertTo-Json -Depth 4 | Write-Host
                exit 0
            }
            Start-Sleep -Seconds 2
        }
        Write-Error "Timed out waiting for Irodori-TTS server. Check WSL /tmp/universal_moshi_irodori_tts.log"
    }

    "stop" {
        Write-Host "Stopping WSL Irodori-TTS Server..." -ForegroundColor Cyan
        wsl -d $WslDistro -u root -- bash -c "pkill -f '[u]niversal_moshi_tts_server.py|[a]pi_server.py' || true"
        Write-Host "[OK] Stopped." -ForegroundColor Green
    }

    "test" {
        $ready = Test-ServerReady
        if ($null -eq $ready) {
            Write-Host "Server not running; starting first..." -ForegroundColor Yellow
            & $PSCommandPath -Action start -Port $Port -Checkpoint $Checkpoint
        }

        $body = '{"text":"\u3084\u3063\u307b\u30fc\uff01\u3046\u3061\u306f\u30e2\u30b7\u5b50\u3084\u3067\uff01","speaker_id":"spk_kansai_assistant","sample_rate":24000}'
        $outWav = "\\wsl.localhost\$WslDistro\tmp\universal_moshi_tts_test.wav"
        Write-Host "Synthesizing 24kHz test audio via $BaseUrl/tts ..." -ForegroundColor Cyan
        Invoke-WebRequest -Uri "$BaseUrl/tts" -Method Post -Body ([System.Text.Encoding]::UTF8.GetBytes($body)) -ContentType "application/json; charset=utf-8" -OutFile $outWav -UseBasicParsing
        $fileInfo = Get-Item $outWav
        Write-Host "[OK] Synthesized WAV saved in WSL local tmp: $outWav ($($fileInfo.Length) bytes)" -ForegroundColor Green
    }

    "setup-rocm" {
        Write-Host "Syncing Irodori-TTS .venv with PyTorch ROCm backend (--extra rocm) in WSL..." -ForegroundColor Cyan
        wsl -d $WslDistro -u root -- su - $WslUser -c "cd $WslIrodoriDir && uv sync --extra rocm"
        Write-Host "[OK] PyTorch ROCm sync completed in $WslIrodoriDir/.venv" -ForegroundColor Green
    }
}
