param(
    [switch]$Native,
    [string]$Compiler = "gcc"
)

Set-Location (Split-Path $PSScriptRoot -Parent)

$extra = @()
if ($Native) { $extra += @("-march=native", "-ffast-math") }

$gccArgs = @(
    "-O3", "-std=c11", "-Wall", "-Wextra", "-D__USE_MINGW_ANSI_STDIO=1",
    "-Isrc"
) + $extra + @((Get-ChildItem src/*.c).FullName, "-o", "snake-ai.exe", "-lm")

& $Compiler @gccArgs
if ($LASTEXITCODE -eq 0) {
    Write-Output "built ./snake-ai.exe"
} else {
    Write-Error "build failed"
    exit 1
}
