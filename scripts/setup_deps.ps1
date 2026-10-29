# Installs Anchora's dependencies with vcpkg (manifest mode) and checks their licenses.
#
# What it does:
#   1. Clones vcpkg from https://github.com/microsoft/vcpkg into $VcpkgRoot if it is missing
#      and runs its bootstrap script (downloads vcpkg.exe).
#   2. Pins the vcpkg registry version in vcpkg.json (builtin-baseline) on first run.
#   3. Builds the packages listed in vcpkg.json into <project>/vcpkg_installed.
#   4. Runs scripts/check_licenses.py on the installed packages.
#
# Usage (PowerShell):  .\scripts\setup_deps.ps1 [-VcpkgRoot D:\vcpkg]
param(
    [string]$VcpkgRoot = "D:\vcpkg",
    [string]$Triplet = "x64-windows"
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot

if (-not (Test-Path "$VcpkgRoot\vcpkg.exe")) {
    if (-not (Test-Path $VcpkgRoot)) {
        git clone https://github.com/microsoft/vcpkg.git $VcpkgRoot
    }
    & "$VcpkgRoot\bootstrap-vcpkg.bat" -disableMetrics
}
$env:VCPKG_ROOT = $VcpkgRoot
$vcpkg = "$VcpkgRoot\vcpkg.exe"

Push-Location $ProjectDir
try {
    $manifest = Get-Content vcpkg.json -Raw
    if ($manifest -notmatch '"builtin-baseline"') {
        & $vcpkg x-update-baseline --add-initial-baseline
    }
    & $vcpkg install --triplet $Triplet
    if ($LASTEXITCODE -ne 0) { throw "vcpkg install failed" }

    python scripts/check_licenses.py --installed "vcpkg_installed\$Triplet" --source .
    if ($LASTEXITCODE -ne 0) { throw "License check failed" }
}
finally {
    Pop-Location
}

Write-Host ""
Write-Host "Dependencies ready. For new terminals set VCPKG_ROOT=$VcpkgRoot, then run .\scripts\build.ps1"
