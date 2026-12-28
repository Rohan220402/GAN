# Stops a training run. At most the last 50 steps are lost. Start it again with start-training.ps1 and the same options.
param([string]$Name = '\S+')
$jobs = Get-CimInstance Win32_Process | Where-Object { $_.Name -in 'python.exe', 'cmd.exe' -and $_.CommandLine -match "train\.py --images \S+ --name $Name( |$)" }
if (-not $jobs) { "No training is running."; exit }
$jobs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
"Training is paused."
