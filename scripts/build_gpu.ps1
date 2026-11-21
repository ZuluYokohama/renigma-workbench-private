param([string]$OutputDir = (Join-Path $PSScriptRoot '..\native\build'))

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$out = (New-Item -ItemType Directory -Path $OutputDir -Force).FullName
$nvcc = (Get-Command nvcc -ErrorAction Stop).Source
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $install) { throw 'Visual Studio x64 C++ Build Tools were not found.' }
$vcvars = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
$source = Join-Path $root 'vendor\planar\cuda'
$args = '-O3 -std=c++17 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_75,code=compute_75'
$command = 'call "{0}" && "{1}" {2} "{3}\solver.cu" -o "{4}\solver.exe" && "{1}" {2} "{3}\filter.cu" -lcublas -o "{4}\filter.exe"' -f $vcvars, $nvcc, $args, $source, $out
Push-Location -LiteralPath $out
try {
    & cmd.exe /d /c $command
    if ($LASTEXITCODE -ne 0) { throw "CUDA build exited $LASTEXITCODE" }
} finally {
    Pop-Location
}
