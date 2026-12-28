$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot '../results/verify.py'
python $script
exit $LASTEXITCODE

