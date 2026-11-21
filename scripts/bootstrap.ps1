param([string]$Python='python', [switch]$Offline)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$env:TEMP=Join-Path $root '.cache'
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR=Join-Path $env:TEMP 'pip'
[void][IO.Directory]::CreateDirectory($env:TEMP)
if(!(Test-Path -LiteralPath "$root\.venv\Scripts\python.exe")) {
    & $Python -m venv "$root\.venv"
    if($LASTEXITCODE -ne 0){throw 'Python 3.12 is required to create the environment.'}
}
$args=@('-m','pip','install','-r',"$root\requirements.lock.txt")
if($Offline){$args+=@('--no-index','--find-links',"$root\wheelhouse")}
& "$root\.venv\Scripts\python.exe" @args
if($LASTEXITCODE -ne 0){throw 'Dependency installation failed.'}
Write-Output 'Python environment ready. Run scripts/build_native.ps1, scripts/build_gpu.ps1, and the frontend build.'
