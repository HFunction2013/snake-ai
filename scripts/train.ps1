# Train a 12x12 snake policy with 4 parallel actors. Extra arguments are passed
# straight to the binary, so later flags override the defaults below.
param([Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest)

Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path "./snake-ai.exe")) {
    & (Join-Path $PSScriptRoot "build.ps1")
}

New-Item -ItemType Directory -Force models, runs | Out-Null
& .\snake-ai.exe train --workers 4 --width 12 --height 12 --steps 250000 `
    --min-replay 3000 --eps-decay 200000 --save models/snake-12.dqn `
    --save-every 25000 --save-replay 0 --log runs/train.csv @Rest
