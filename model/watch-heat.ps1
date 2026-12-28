# Pauses one training run when the laptop stays too hot. Never starts it again.
# The card reports 87 C as its highest working temperature and slows itself down at 89 C.
# HotCpu uses Windows' thermal zone, a rougher reading; the processor's own limit is 100 C.
param([string]$Name, [int]$Hot = 85, [int]$VeryHot = 88, [int]$HotCpu = 97, [int]$HotFor = 120, [int]$Every = 15)
$home2 = if ($env:ART_MODEL_HOME) { $env:ART_MODEL_HOME } else { "$HOME\gan-model" }
$log = "$home2\heat-$Name.log"
function Write-Log($text) { Add-Content $log "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $text" -Encoding utf8 }
$hotSince = $null; $peaks = 0; $lastRead = Get-Date; $lastLog = [datetime]::MinValue
Write-Log "watching $Name, card limit $Hot C for $HotFor s or $VeryHot C twice, zone limit $HotCpu C"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match "--name $Name( |$)") {
    $now = Get-Date; $card = 0; $zone = 0; $why = $null
    if ([int]::TryParse("$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>$null)".Trim(), [ref]$card)) { $lastRead = $now }
    try { $zone = [int](((Get-CimInstance Win32_PerfFormattedData_Counters_ThermalZoneInformation -ErrorAction Stop).Temperature | Measure-Object -Maximum).Maximum - 273.15) } catch {}
    if ($card -ge $Hot -or $zone -ge $HotCpu) { if (-not $hotSince) { $hotSince = $now } } else { $hotSince = $null }
    if ($card -ge $VeryHot) { $peaks++ } else { $peaks = 0 }
    if ($hotSince -and ($now - $hotSince).TotalSeconds -ge $HotFor) { $why = "too hot for $HotFor s" }
    if ($peaks -ge 2) { $why = "card at $card C twice in a row" }
    if (($now - $lastRead).TotalSeconds -ge 300) { $why = "no temperature reading for 5 minutes" }
    if ($why -or ($now - $lastLog).TotalSeconds -ge 60) { Write-Log "card $card C, zone $zone C"; $lastLog = $now }
    if ($why) {
        $result = & "$PSScriptRoot\pause-training.ps1" -Name $Name
        Write-Log "STOPPED: $why. $result"
        exit
    }
    Start-Sleep $Every
}
Write-Log "training is no longer running, watcher ends"
