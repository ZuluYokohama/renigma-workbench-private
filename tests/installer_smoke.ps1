param([string]$Root='D:\renigma-workbench')
$ErrorActionPreference='Stop'
$rootPath=(Resolve-Path -LiteralPath $Root).Path.TrimEnd('\')
$install=Join-Path $rootPath '.cache\installed-smoke'
$data=Join-Path $rootPath '.cache\installed-qa-data'
$reportPath=Join-Path $rootPath 'evidence\installer-smoke.json'
$key='HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench'
if(Test-Path -LiteralPath $key){throw 'An existing registered installation must be preserved.'}
if(Test-Path -LiteralPath $install){throw 'The installer test destination already exists.'}
if([IO.Path]::GetFullPath($install) -ne "$rootPath\.cache\installed-smoke"){throw 'Unsafe test destination.'}
$setup=Join-Path $rootPath 'dist\RenigmaWorkbench-0.1.0-Setup.exe'
$stage=Join-Path $rootPath 'dist\RenigmaWorkbench'
$python=Join-Path $rootPath '.venv\Scripts\python.exe'
$report=[ordered]@{performed=$true;scope='same Windows account; developer PATH and system CUDA toolkit hidden for execution';clean_machine=$false;installer_sha256=(Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLower();steps=@();passed=$false}
function Save-Report {$report | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $reportPath -Encoding utf8}
function Step([string]$name) {$report.steps+=@{name=$name;passed=$true};Save-Report;Write-Output "PASS $name"}
function Run-Setup([string[]]$arguments) {
    $process=Start-Process -FilePath $setup -ArgumentList $arguments -WindowStyle Hidden -PassThru -Wait
    if($process.ExitCode -ne 0){throw "Installer exited $($process.ExitCode)"}
}
function Compare-Payload([bool]$gpu) {
    $count=0
    foreach($file in Get-ChildItem -LiteralPath $stage -File -Recurse){
        $relative=$file.FullName.Substring($stage.Length+1)
        if(!$gpu -and $relative.StartsWith('_internal\native\cuda\')){continue}
        $destination=Join-Path $install $relative
        if(!(Test-Path -LiteralPath $destination -PathType Leaf)){throw "Missing installed file: $relative"}
        if((Get-FileHash -LiteralPath $destination).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash){throw "Installed hash mismatch: $relative"}
        $count++
    }
    if(!$gpu -and (Test-Path -LiteralPath (Join-Path $install '_internal\native\cuda'))){throw 'Optional GPU runtime installed without selection.'}
    Write-Output "Verified $count installed file hashes"
}
Save-Report
try {
    Run-Setup @('/S',"/D=$install")
    if((Get-ItemProperty -LiteralPath $key).InstallLocation -ne $install){throw 'InstallLocation differs.'}
    Compare-Payload $false
    Step 'CPU-only installation and full payload hashes'
    New-Item -ItemType Directory -Path $data -Force | Out-Null
    'User results survive upgrades and uninstall.' | Set-Content -LiteralPath (Join-Path $data 'preserve.txt')
    & $python (Join-Path $rootPath 'tests\package_smoke.py') --exe "$install\RenigmaWorkbench.exe" --output "$data\cpu" --cpu-only
    if($LASTEXITCODE -ne 0){throw 'Installed CPU tests failed.'}
    $report['cpu_workflows']=Get-Content -LiteralPath "$data\cpu\summary.json" -Raw | ConvertFrom-Json
    Step 'Twelve CPU workflows without optional GPU runtime'
    $oldPath=$env:PATH;$oldCuda=$env:CUDA_PATH
    try {
        $env:PATH='C:\Windows\System32;C:\Windows';$env:CUDA_PATH='D:\missing-toolkit'
        $desktop=Start-Process -FilePath "$install\RenigmaWorkbench.exe" -ArgumentList @('--smoke-desktop','--data-dir',"$data\desktop") -WindowStyle Hidden -PassThru -Wait
        if($desktop.ExitCode -ne 0){throw "Desktop exited $($desktop.ExitCode)"}
        $proof=Get-Content -LiteralPath "$data\desktop\desktop-smoke.json" -Raw | ConvertFrom-Json
        if(!$proof.passed){throw 'Installed WebView2 proof failed.'}
        $report['desktop']=$proof
    }finally{$env:PATH=$oldPath;$env:CUDA_PATH=$oldCuda}
    Step 'Installed EdgeChromium desktop and local service'
    Run-Setup @('/S','/GPU=1')
    if((Get-ItemProperty -LiteralPath $key).InstallLocation -ne $install){throw 'Upgrade forgot the install location.'}
    Compare-Payload $true
    Step 'Upgrade at remembered location with optional GPU runtime'
    & $python (Join-Path $rootPath 'tests\package_smoke.py') --exe "$install\RenigmaWorkbench.exe" --output "$data\gpu"
    if($LASTEXITCODE -ne 0){throw 'Installed GPU tests failed.'}
    $report['gpu_workflows']=Get-Content -LiteralPath "$data\gpu\summary.json" -Raw | ConvertFrom-Json
    Step 'Twenty installed CPU and dual-GPU workflows'
    Run-Setup @('/S')
    Compare-Payload $false
    Step 'CPU-only upgrade deselected the optional GPU runtime'
    $uninstaller=Join-Path $install 'Uninstall.exe'
    Start-Process -FilePath $uninstaller -ArgumentList '/S' -WindowStyle Hidden -Wait
    $deadline=[DateTime]::UtcNow.AddSeconds(60)
    while((Test-Path -LiteralPath $install) -and [DateTime]::UtcNow -lt $deadline){Start-Sleep -Milliseconds 200}
    if((Test-Path -LiteralPath $install) -or (Test-Path -LiteralPath $key)){throw 'Uninstall left the registered application.'}
    if(!(Test-Path -LiteralPath "$data\preserve.txt")){throw 'Uninstall removed external user data.'}
    Step 'Uninstall removed application and preserved external results'
    $report.passed=$true;Save-Report
}catch{
    $report['error']=$_.Exception.Message;Save-Report;throw
}
