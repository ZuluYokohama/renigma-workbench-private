param([Parameter(Mandatory)][string]$Installer,[Parameter(Mandatory)][string]$ExpectedSha256,[switch]$RequireSignature)
$ErrorActionPreference='Stop'
$installerPath=(Resolve-Path -LiteralPath $Installer).Path
if((Get-FileHash -LiteralPath $installerPath).Hash.ToLower() -ne $ExpectedSha256){throw 'Installer checksum differs from published manifest.'}
$signature=Get-AuthenticodeSignature -LiteralPath $installerPath
if($RequireSignature -and ($signature.Status -ne 'Valid' -or !$signature.TimeStamperCertificate)){throw 'A trusted timestamped signature is required.'}
$root=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$output=Join-Path $root '.cache\clean-install'
$install=Join-Path $output 'app'
$data=Join-Path $output 'results'
$key='HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\RenigmaWorkbench'
if((Test-Path -LiteralPath $install) -or (Test-Path -LiteralPath $key)){throw 'An existing installation must be preserved.'}
[void][IO.Directory]::CreateDirectory($data)
$report=[ordered]@{passed=$false;environment='fresh GitHub-hosted Windows 2022 VM; preinstalled developer tools hidden during app execution';stock_windows=$false;installer_sha256=$ExpectedSha256;signature_status=[string]$signature.Status;require_signature=[bool]$RequireSignature;gpu_tested=$false;steps=@()}
function Save { $report|ConvertTo-Json -Depth 12|Set-Content -LiteralPath "$output\report.json" -Encoding utf8 }
function Step([string]$name){$report.steps+=@{name=$name;passed=$true};Save;Write-Output "PASS $name"}
function Setup([bool]$gpu){
    $arguments=@('/S');if($gpu){$arguments+='/GPU=1'};$arguments+="/D=$install"
    $p=Start-Process -FilePath $installerPath -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
    if($p.ExitCode -ne 0){throw "Installer exited $($p.ExitCode)"}
    if((Get-ItemProperty -LiteralPath $key).InstallLocation -ne $install){throw 'Installer registration differs.'}
}
Save
try{
    Setup $false
    if(Test-Path -LiteralPath "$install\_internal\native\cuda"){throw 'Unselected runtime was installed.'}
    Step 'CPU-only installation on fresh VM'
    & python -B "$root\tests\package_smoke.py" --exe "$install\RenigmaWorkbench.exe" --output "$output\cpu" --cpu-only
    if($LASTEXITCODE -ne 0){throw 'Installed CPU workflows failed.'}
    $report['cpu_workflows']=Get-Content -LiteralPath "$output\cpu\summary.json" -Raw|ConvertFrom-Json
    Step 'Twelve installed CPU workflows with developer PATH and CUDA toolkit hidden'
    $oldPath=$env:PATH;$oldCuda=$env:CUDA_PATH
    try{
        $env:PATH='C:\Windows\System32;C:\Windows';$env:CUDA_PATH="$output\missing-toolkit"
        $p=Start-Process -FilePath "$install\RenigmaWorkbench.exe" -ArgumentList @('--smoke-desktop','--data-dir',"$data\desktop") -WindowStyle Hidden -PassThru
        if(!$p.WaitForExit(90000)){$p.Kill();throw 'Fresh-VM desktop timed out.'}
        if($p.ExitCode -ne 0){throw 'Fresh-VM desktop failed.'}
        $proof=Get-Content -LiteralPath "$data\desktop\desktop-smoke.json" -Raw|ConvertFrom-Json
        if(!$proof.passed){throw 'Fresh-VM WebView2 proof failed.'}
        $report['desktop']=$proof
    }finally{$env:PATH=$oldPath;$env:CUDA_PATH=$oldCuda}
    Step 'Installed WebView2 desktop and local service'
    'preserve user results'|Set-Content -LiteralPath "$data\preserve.txt"
    Setup $true
    if(!(Test-Path -LiteralPath "$install\_internal\native\cuda\EULA.txt")){throw 'Selected runtime is missing.'}
    Step 'Upgrade including optional GPU runtime; no GPU claimed on hosted VM'
    Setup $false
    if(Test-Path -LiteralPath "$install\_internal\native\cuda"){throw 'CPU-only upgrade retained optional runtime.'}
    Step 'CPU-only upgrade removes optional runtime'
    Start-Process -FilePath "$install\Uninstall.exe" -ArgumentList '/S' -WindowStyle Hidden -Wait
    $deadline=[DateTime]::UtcNow.AddSeconds(60)
    while((Test-Path -LiteralPath $install) -and [DateTime]::UtcNow -lt $deadline){Start-Sleep -Milliseconds 200}
    if((Test-Path -LiteralPath $install) -or (Test-Path -LiteralPath $key)){throw 'Uninstall left application or registration.'}
    if(!(Test-Path -LiteralPath "$data\preserve.txt")){throw 'Uninstall removed external results.'}
    Step 'Uninstall and saved-result preservation'
    $report.passed=$true;Save
}catch{$report['error']=$_.Exception.Message;Save;throw}
