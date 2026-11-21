# Build the PE x64 libraries and executables in native/build.
[CmdletBinding()]
param(
    [string]$BuildDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'native\build'),
    [switch]$UseInstalledTools
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$BuildDir = [IO.Path]::GetFullPath($BuildDir)
. (Join-Path $PSScriptRoot 'native_toolchain.ps1')
# Resolve before vcvars can change PATH. The opt-in requires LLVM 20.1.8 and
# Ninja 1.13.2; default source/release builds retain pinned LLVM 23.1.6.
$tools = Get-NativeToolchain -UseInstalledTools:$UseInstalledTools -ReportPath (Join-Path $root '.cache\ci\toolchain.json')
$cmake = (Get-Command cmake -ErrorAction Stop).Source
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere -PathType Leaf)) { throw 'Visual Studio Build Tools are required for source builds.' }
$vsRoot = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vsRoot) { throw 'Install the Visual Studio x64 C++ Build Tools and Windows SDK before building.' }
$vcvars = Join-Path $vsRoot 'VC\Auxiliary\Build\vcvars64.bat'
if (!(Test-Path -LiteralPath $vcvars -PathType Leaf)) { throw "Missing Visual Studio environment script: $vcvars" }

$tempDir = Join-Path $root 'native\build-temp'
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
$savedEnv = @{}
try {
    foreach ($name in @('TEMP','TMP')) {
        $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name)
        [Environment]::SetEnvironmentVariable($name,$tempDir)
    }
    $command = 'call "{0}" >nul && set' -f $vcvars
    $environment = & cmd.exe /d /c $command
    if ($LASTEXITCODE -ne 0) { throw "Loading the Windows SDK environment failed (exit $LASTEXITCODE)." }
    foreach ($line in $environment) {
        if ($line -match '^([^=]+)=(.*)$') {
            $name,$value = $Matches[1],$Matches[2]
            if (!$savedEnv.ContainsKey($name)) { $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name) }
            [Environment]::SetEnvironmentVariable($name,$value)
        }
    }
    $flags = @(
        '-G','Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        "-DCMAKE_C_COMPILER=$($tools.Clang)",
        "-DCMAKE_LINKER=$($tools.Lld)",
        "-DCMAKE_MAKE_PROGRAM=$($tools.Ninja)"
    )
    & $cmake -S (Join-Path $root 'native') -B $BuildDir @flags
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed (exit $LASTEXITCODE)." }
    & $cmake --build $BuildDir --parallel
    if ($LASTEXITCODE -ne 0) { throw "Native build failed (exit $LASTEXITCODE)." }
    $ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
    & $ctest --test-dir $BuildDir --output-on-failure
    if ($LASTEXITCODE -ne 0) { throw "Native tests failed (exit $LASTEXITCODE)." }
} finally {
    foreach ($name in $savedEnv.Keys) {
        [Environment]::SetEnvironmentVariable($name,$savedEnv[$name])
    }
}
