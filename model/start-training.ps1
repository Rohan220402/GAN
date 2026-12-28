# Runs a training job that keeps going when this window closes. Run it again to resume a stopped job.
# powershell -ExecutionPolicy Bypass -File start-training.ps1 -Name doodle-v2 -Images sets/doodle -Size 512 -Steps 1000
param([string]$Name, [string]$Images, [int]$Size = 768, [int]$Steps = 1500, [string]$Rest = '0')
$home2 = if ($env:ART_MODEL_HOME) { $env:ART_MODEL_HOME } else { "$HOME\gan-model" }
if (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'train\.py') { "A training job is already running."; exit 1 }
$cmd = "cmd /c set PYTHONDONTWRITEBYTECODE=1&& set PYTHONUNBUFFERED=1&& `"$home2\venv\Scripts\python.exe`" train.py --images $Images --name $Name --size $Size --steps $Steps --rest $Rest >> `"$home2\train-$Name.log`" 2>&1"
$hidden = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow = [uint16]0}
$r = Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine = $cmd; CurrentDirectory = $PSScriptRoot; ProcessStartupInformation = $hidden}
if ($r.ReturnValue -ne 0) { "Could not start (code $($r.ReturnValue))."; exit 1 }
"Started. Log: $home2\train-$Name.log"
