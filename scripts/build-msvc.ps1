# Build snake-ai with the MSVC (cl.exe) toolchain on Windows.
#
# Usage:
#   ./scripts/build-msvc.ps1            build snake-ai.exe
#   ./scripts/build-msvc.ps1 -Test      build test_runner.exe and run the unit tests
#
# Requires the "MSVC C++ build tools" (x86/x64) workload installed; the script
# locates vcvars64.bat through vswhere and compiles from inside that environment.
param(
    [switch]$Test
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere not found. Install the MSVC C++ build tools workload."
}
$vsPath = & $vswhere -latest -products * `
    -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
    -property installationPath
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found under $vsPath"
}

$src = Get-ChildItem (Join-Path $root "src\*.c") | ForEach-Object { $_.FullName }
if ($Test) {
    $src = $src | Where-Object { [IO.Path]::GetFileName($_) -ne "main.c" }
    $src += (Join-Path $root "tests\test_main.c")
}
$srcArg = $src -join " "

$binName = if ($Test) { "test_runner.exe" } else { "snake-ai.exe" }
New-Item -ItemType Directory -Force (Join-Path $root "build") | Out-Null

# The MSVC environment only exists inside the cmd that calls vcvars64, so the
# compile must run there; write a small inner batch and execute it.
$batch = Join-Path $root "build\msvc-build.bat"
$lines = @(
    "@echo off",
    "call `"$vcvars`" >nul",
    "cl /O2 /std:c11 /W3 /D_CRT_SECURE_NO_WARNINGS /Isrc /Fobuild\ /Fe$binName $srcArg"
)
Set-Content -Path $batch -Value $lines -Encoding ASCII

Write-Host "Building $binName with MSVC..."
cmd /c $batch
if ($LASTEXITCODE -ne 0) { throw "MSVC build failed (exit $LASTEXITCODE)" }

if ($Test) {
    Write-Host "`nRunning unit tests..."
    & (Join-Path $root "test_runner.exe")
    if ($LASTEXITCODE -ne 0) { throw "unit tests failed (exit $LASTEXITCODE)" }
}
