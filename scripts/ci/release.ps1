[CmdletBinding()]
param(
    [string]$Python='python',
    [string]$JovinPython=$env:JOVIN_PYTHON,
    [string]$NativeImage=$env:JOVIN_NATIVE_IMAGE
)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if(!(Test-Path -LiteralPath $JovinPython -PathType Leaf)){throw 'JOVIN_PYTHON must identify the external Jovin interpreter.'}
if($NativeImage -notmatch '^sha256:[0-9a-f]{64}$' -and $NativeImage -notmatch '@sha256:[0-9a-f]{64}$'){throw 'JOVIN_NATIVE_IMAGE must be an immutable image digest.'}
if($env:GITHUB_ACTIONS -eq 'true' -and ($env:GITHUB_EVENT_NAME -ne 'workflow_dispatch' -or $env:GITHUB_REF -ne 'refs/heads/main')){throw 'Release execution requires an explicit main-branch dispatch.'}
$identity=if($env:GITHUB_RUN_ID){"$($env:GITHUB_RUN_ID)-$($env:GITHUB_RUN_ATTEMPT)"}else{[guid]::NewGuid().ToString('N')}
$output=Join-Path $root ".cache\ci\release-$identity"
$retained=Join-Path $root "evidence\ci\release-$identity"
if(Test-Path -LiteralPath $output){throw 'A fresh qualification output directory is required.'}
[void][IO.Directory]::CreateDirectory($output)
[void][IO.Directory]::CreateDirectory($retained)
$env:WORKBENCH_REQUIRE_GPU='1'
$env:PYTHONNOUSERSITE='1'
$env:PLAYWRIGHT_BROWSERS_PATH=Join-Path $root '.cache\playwright'
Push-Location -LiteralPath $root
try {
    & "$root\scripts\build.ps1" -Python $Python -Cuda -SkipTests
    $pythonExe=Join-Path $root '.venv\Scripts\python.exe'
    & $pythonExe -B scripts/ci/checks.py --require-gpu --output "$output\checks"
    if($LASTEXITCODE -ne 0){throw 'Current GPU and software regressions failed.'}
    & $pythonExe -m playwright install chromium
    if($LASTEXITCODE -ne 0){throw 'Browser installation failed.'}
    & "$root\scripts\verify_jovin.ps1" -WithAst -WithTrace -JovinPython $JovinPython -NativeImage $NativeImage -OutputDir "$retained\jovin"
    & $JovinPython -B -m verification.hypergraph build --root . --output "$retained\hypergraph.json" --jovin-root "$retained\jovin" --require-jovin
    if($LASTEXITCODE -ne 0){throw 'Jovin-qualified hypergraph construction failed.'}
    & $JovinPython -B -m verification.hypergraph verify --root . --document "$retained\hypergraph.json" --require-jovin
    if($LASTEXITCODE -ne 0){throw 'Jovin-qualified hypergraph verification failed.'}
    Copy-Item -LiteralPath "$retained\hypergraph.json" -Destination "$output\hypergraph.json"
    & $pythonExe -m PyInstaller --noconfirm --workpath "$root\.cache\freeze" --distpath "$root\dist" scripts/package.spec
    if($LASTEXITCODE -ne 0){throw 'Application freezing failed.'}
    $executable=Join-Path $root 'dist\RenigmaWorkbench\RenigmaWorkbench.exe'
    & $pythonExe -B tests/package_smoke.py --exe $executable --output "$output\package"
    if($LASTEXITCODE -ne 0){throw 'Frozen GPU/CPU workflows failed.'}
    & $pythonExe -B tests/package_smoke.py --exe $executable --output "$output\package-cpu" --cpu-only
    if($LASTEXITCODE -ne 0){throw 'Frozen CPU-only workflows failed.'}
    & $pythonExe -B scripts/ci/ui_smoke.py --exe $executable --output "$output\browser" --require-gpu
    if($LASTEXITCODE -ne 0){throw 'Frozen browser qualification failed.'}
    $desktopDirectory=Join-Path $output 'desktop'
    $oldPath=$env:PATH;$oldCuda=$env:CUDA_PATH
    try {
        $env:PATH='C:\Windows\System32;C:\Windows';$env:CUDA_PATH=Join-Path $output 'missing-system-toolkit'
        $desktop=Start-Process -FilePath $executable -ArgumentList @('--smoke-desktop','--data-dir',('"'+$desktopDirectory+'"')) -WindowStyle Hidden -PassThru
        if(!$desktop.WaitForExit(60000)){$desktop.Kill();throw 'Desktop qualification timed out.'}
        if($desktop.ExitCode -ne 0){throw 'Desktop qualification failed.'}
    }finally{$env:PATH=$oldPath;$env:CUDA_PATH=$oldCuda}
    & $pythonExe -B scripts/ci/attest.py --evidence $output --exe $executable
    if($LASTEXITCODE -ne 0){throw 'Fresh release evidence did not qualify.'}
    $nsis=(& "$root\scripts\setup_tools.ps1" -InstallerOnly).Nsis
    $payload=& $pythonExe scripts/stage_installer.py
    if($LASTEXITCODE -ne 0){throw 'Installer staging failed.'}
    & $nsis "/DCPU_PAYLOAD=$payload" /V2 "$root\scripts\installer.nsi"
    if($LASTEXITCODE -ne 0){throw 'Installer compilation failed.'}
    & "$root\tests\installer_smoke.ps1" -Root $root
    Copy-Item -LiteralPath "$root\evidence\installer-smoke.json" -Destination "$output\installer-smoke.json"
    Copy-Item -LiteralPath "$output\checks" -Destination "$retained\checks" -Recurse
    foreach($name in @('package','package-cpu')){
        [void][IO.Directory]::CreateDirectory("$retained\$name")
        Copy-Item -LiteralPath "$output\$name\summary.json" -Destination "$retained\$name\summary.json"
    }
    [void][IO.Directory]::CreateDirectory("$retained\browser")
    Copy-Item -LiteralPath "$output\browser\ui.json","$output\browser\browser.log","$output\browser\service.log" -Destination "$retained\browser"
    Copy-Item -LiteralPath "$output\desktop","$output\release-validation.json","$output\installer-smoke.json" -Destination $retained -Recurse
    & $JovinPython -B -m verification.hypergraph verify --root . --document "$retained\hypergraph.json" --require-jovin
    if($LASTEXITCODE -ne 0){throw 'Source or Jovin evidence changed during packaging.'}
    & $pythonExe -B scripts/release.py
    if($LASTEXITCODE -ne 0){throw 'Release assembly failed.'}
    & $pythonExe -B scripts/verify_release.py
    if($LASTEXITCODE -ne 0){throw 'Release integrity verification failed.'}
    & $pythonExe -B scripts/prepare_github_assets.py --extra "$retained\hypergraph.json" --extra "$retained\release-validation.json" --extra "$retained\installer-smoke.json"
    if($LASTEXITCODE -ne 0){throw 'GitHub asset staging failed.'}
    if($env:GITHUB_OUTPUT){"evidence=$retained" | Out-File -LiteralPath $env:GITHUB_OUTPUT -Encoding utf8 -Append}
    Write-Output "Qualified private release artifacts. Evidence: $output"
}finally{Pop-Location}
