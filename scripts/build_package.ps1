param([switch]$SkipFreeze)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$env:TEMP=Join-Path $root '.cache'
$env:TMP=$env:TEMP
Push-Location -LiteralPath $root
try {
    if(!$SkipFreeze){
        & "$root\.venv\Scripts\python.exe" -m PyInstaller --noconfirm --workpath "$root\.cache\freeze" --distpath "$root\dist" scripts/package.spec
        if($LASTEXITCODE -ne 0){throw 'Application freezing failed.'}
        $evidencePath=Join-Path $root 'dist\RenigmaWorkbench\_internal\evidence'
        [void][IO.Directory]::CreateDirectory($evidencePath)
        $validation=Join-Path $evidencePath 'release-validation.json'
        if(Test-Path -LiteralPath $validation){Copy-Item -LiteralPath $validation -Destination (Join-Path $evidencePath 'release-baseline.json') -Force}
        $buildStatus=@{status='unverified_source_build';reason='This executable was rebuilt. The shipped baseline evidence applies to its recorded original binaries; repeat hardware, numerical, GUI, and installer validation for this build.';executable_sha256=(Get-FileHash -LiteralPath "$root\dist\RenigmaWorkbench\RenigmaWorkbench.exe").Hash.ToLower();baseline_report='release-baseline.json'}
        [IO.File]::WriteAllText($validation,($buildStatus|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
    }
    $nsis=(& "$PSScriptRoot\setup_tools.ps1" -InstallerOnly).Nsis
    if(!$nsis){throw 'Portable NSIS 3.13 is required to build the installer.'}
    $payload=& "$root\.venv\Scripts\python.exe" "$PSScriptRoot\stage_installer.py"
    if($LASTEXITCODE -ne 0){throw 'Installer payload staging failed.'}
    & $nsis "/DCPU_PAYLOAD=$payload" /V2 "$root\scripts\installer.nsi"
    if($LASTEXITCODE -ne 0){throw 'Installer compilation failed.'}
    & "$root\.venv\Scripts\python.exe" scripts/release.py
    if($LASTEXITCODE -ne 0){throw 'Release packaging failed.'}
}finally{Pop-Location}
