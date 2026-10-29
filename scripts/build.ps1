# Configures, builds and tests Anchora with MSVC + Ninja from a plain PowerShell window.
# Usage: .\scripts\build.ps1 [-VcpkgRoot D:\vcpkg] [-SkipTests]
param(
    [string]$VcpkgRoot = $(if ($env:VCPKG_ROOT) { $env:VCPKG_ROOT } else { "D:\vcpkg" }),
    [switch]$SkipTests
)
$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot

# Load the MSVC x64 environment (cl, link, the Windows SDK) unless it is already active.
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vsPath = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vsPath) { throw "Visual Studio with the C++ workload was not found" }
    $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
    # vcvars looks up vswhere on PATH and reports on stderr, which PowerShell 5.1 treats as fatal.
    $env:PATH = "$(Split-Path $vswhere);$env:PATH"
    # A VSINSTALLDIR left over from another Visual Studio makes vcvars look in the wrong place.
    Remove-Item Env:VSINSTALLDIR -ErrorAction SilentlyContinue
    # Optional vcvars extensions can fail and return non-zero while the C++ tools are set up
    # fine, so import the environment regardless and check for cl.exe afterwards.
    cmd /c "`"$vcvars`" >nul 2>&1 & set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) }
    }
    # Visual Studio ships CMake and Ninja; put them on PATH if no other copy is installed.
    $vsCmake = Join-Path $vsPath "Common7\IDE\CommonExtensions\Microsoft\CMake"
    $env:PATH = "$vsCmake\CMake\bin;$vsCmake\Ninja;$env:PATH"
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw "vcvars64.bat did not set up cl.exe ($vcvars)" }
}
$env:VCPKG_ROOT = $VcpkgRoot
# From here on failures are detected through exit codes; CMake and MSVC print warnings
# on stderr, which PowerShell 5.1 would otherwise turn into terminating errors.
$ErrorActionPreference = "Continue"

Push-Location $ProjectDir
try {
    cmake --preset windows-msvc
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }
    cmake --build --preset windows-msvc
    if ($LASTEXITCODE -ne 0) { throw "Build failed" }
    if (-not $SkipTests) {
        ctest --preset windows-msvc
        if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
    }
}
finally {
    Pop-Location
}
