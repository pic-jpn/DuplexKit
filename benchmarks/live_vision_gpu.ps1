# Run from the project root with local speech.cpp already listening.
# Pass the PID of the speech server and two non-sensitive test screens.
param(
    [Parameter(Mandatory)][int]$SpeechProcessId,
    [Parameter(Mandatory)][string]$FrameA,
    [Parameter(Mandatory)][string]$FrameB,
    [string]$Output = ".cache\vision-$(Get-Date -Format yyyyMMdd-HHmmss)"
)
$ErrorActionPreference = 'Stop'
$python = (Resolve-Path '.venv\Scripts\python.exe').Path
$env:PYTHONUTF8 = '1'
$root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $root) { throw "Output directory already exists: $root" }
$null = Get-Process -Id $SpeechProcessId
$null = New-Item -ItemType Directory -Path $root
$events = Join-Path $root 'events.jsonl'
$counters = Join-Path $root 'counters.csv'
$pidFile = Join-Path $root 'events.pid'
$names = @('\GPU Engine(*)\Utilization Percentage', '\GPU Process Memory(*)\Dedicated Usage',
           '\GPU Adapter Memory(*)\Dedicated Usage')
'time,compute,graphics,peak,appMiB,totalMiB,speechMiB' | Set-Content $counters -Encoding ascii
$arguments = @('-u','-m','benchmarks.live_vision','--output',('"{0}"' -f $events),
               '--frames',('"{0}"' -f (Resolve-Path $FrameA)),('"{0}"' -f (Resolve-Path $FrameB)))
$worker = Start-Process -FilePath $python -ArgumentList $arguments -PassThru -WindowStyle Hidden -WorkingDirectory $PWD -RedirectStandardOutput "$root\server.log" -RedirectStandardError "$root\server.err"
while (!$worker.HasExited -and ![IO.File]::Exists($pidFile)) { Start-Sleep -Milliseconds 100 }
if ($worker.HasExited) { throw "Check $root\server.err" }
$ids = @([int][IO.File]::ReadAllText($pidFile), $SpeechProcessId)
try {
    Get-Counter -Counter $names -Continuous -SampleInterval 1 -ErrorAction SilentlyContinue | ForEach-Object {
        if ($worker.HasExited) { throw [OperationCanceledException]::new('benchmark complete') }
        if ($_.CounterSamples.Count -gt 0) {
            $ms = [DateTimeOffset]::new($_.Timestamp).ToUnixTimeMilliseconds()
            $engines = @{}
            $dedicated = $total = $speech = 0
            foreach ($sample in $_.CounterSamples) {
                if ($sample.InstanceName -match '^pid_(\d+)_') {
                    $owner = [int]$Matches[1]
                    if ($owner -notin $ids) { continue }
                    if ($sample.InstanceName -match '_eng_(\d+)_engtype_(.+)$') {
                        $engines[$Matches[2]] += $sample.CookedValue
                    } else {
                        $dedicated += $sample.CookedValue
                        if ($owner -eq $SpeechProcessId) { $speech += $sample.CookedValue }
                    }
                } else { $total += $sample.CookedValue }
            }
            $peak = ($engines.Values | Measure-Object -Maximum).Maximum
            $compute = ($engines.Keys | Where-Object {$_ -like 'compute*'} | ForEach-Object {$engines[$_]} | Measure-Object -Maximum).Maximum
            "$ms,$([double]$compute),$([double]$engines['3d']),$([double]$peak),$($dedicated/1MB),$($total/1MB),$($speech/1MB)" | Add-Content $counters -Encoding ascii
        }
    }
} catch [OperationCanceledException] {
    if (!$worker.HasExited) { throw }
}
if (!$worker.HasExited -or $worker.ExitCode -ne 0) { throw "Check $root\server.err" }
& $python -m benchmarks.live_vision_report $events $counters $root
