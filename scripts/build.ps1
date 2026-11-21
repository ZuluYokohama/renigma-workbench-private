param([string]$Python='python', [switch]$Cuda, [switch]$Package, [switch]$SkipTests)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    & "$PSScriptRoot\bootstrap.ps1" -Python $Python
    & "$PSScriptRoot\build_native.ps1"
    if($Cuda){& "$PSScriptRoot\build_gpu.ps1"; & "$PSScriptRoot\stage_cuda.ps1"}
    $pnpm=Get-Command pnpm -ErrorAction Stop
    Push-Location -LiteralPath "$root\frontend"
    try {
        & $pnpm.Source install --frozen-lockfile --store-dir "$root\.cache\pnpm"
        if($LASTEXITCODE -ne 0){throw 'Frontend dependency setup failed.'}
        & $pnpm.Source build
        if($LASTEXITCODE -ne 0){throw 'Frontend build failed.'}
    } finally {Pop-Location}
    if(!$SkipTests){
        & "$root\.venv\Scripts\python.exe" -B -m pytest tests -q --junitxml=evidence/workbench-tests.xml
        if($LASTEXITCODE -ne 0){throw 'Workbench verification failed.'}
    }
    if($Package){& "$PSScriptRoot\build_package.ps1"}
} finally {Pop-Location}
