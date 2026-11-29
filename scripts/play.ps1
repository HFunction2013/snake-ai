# Watch a trained model play. Keys: q = quit, p = pause, r = restart episode.
param([Parameter(ValueFromRemainingArguments = $true)] [string[]]$Rest)

Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path "./snake-ai.exe")) {
    & (Join-Path $PSScriptRoot "build.ps1")
}

$model = if ($env:MODEL) { $env:MODEL } else { "models/snake-12.dqn" }
& .\snake-ai.exe play --model $model --fps 15 --visual @Rest
