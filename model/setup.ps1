# Installs everything in ~\gan-model. About 27 GB of downloads. Safe to run again.
$ErrorActionPreference = 'Stop'
$root = if ($env:ART_MODEL_HOME) { $env:ART_MODEL_HOME } else { Join-Path $HOME 'gan-model' }
$py = Join-Path $root 'venv\Scripts\python.exe'
if (-not (Test-Path $py)) { py -3.13 -m venv (Join-Path $root 'venv') }
& $py -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
if ($LASTEXITCODE) { throw 'Package install failed' }
$get = @'
import sys
from huggingface_hub import snapshot_download as get
root = sys.argv[1]
get('black-forest-labs/FLUX.2-klein-base-4B', revision='a3b4f4849157f664bdbc776fd7453c2783562f4d', local_dir=root + '/klein-base-4b', ignore_patterns=['flux-2-*', '*.jpg'])
get('black-forest-labs/FLUX.2-klein-4B', revision='e7b7dc27f91deacad38e78976d1f2b499d76a294', local_dir=root + '/klein-4b', allow_patterns=['transformer/*', 'scheduler/*', 'LICENSE.md'])
'@
$script = Join-Path $root 'download.py'
$get | Out-File $script -Encoding ascii
& $py $script $root
if ($LASTEXITCODE) { throw 'Model download failed' }
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
