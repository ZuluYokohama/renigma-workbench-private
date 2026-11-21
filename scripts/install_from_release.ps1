[CmdletBinding()]
param(
    [string]$Repository='ZuluYokohama/renigma-workbench-private',
    [string]$Tag='v0.1.0-rc.1',
    [string]$DownloadDirectory=(Join-Path ([IO.Path]::GetTempPath()) 'RenigmaDownloads'),
    [switch]$DownloadOnly,
    [switch]$Gpu,
    [switch]$Silent
)
$ErrorActionPreference='Stop'
if($Repository -notmatch '^[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+$'){throw 'Expected OWNER/REPOSITORY.'}
if($Tag -notmatch '^v?[A-Za-z0-9][A-Za-z0-9._-]{0,79}$'){throw 'Invalid release tag.'}
[void](Get-Command gh -ErrorAction Stop)
$repoJson=& gh repo view $Repository --json isPrivate
if($LASTEXITCODE -ne 0){throw 'Authenticate with gh auth login and confirm private repository access.'}
if(!(($repoJson|ConvertFrom-Json).isPrivate)){throw 'This installer helper requires the private release channel.'}
$directory=Join-Path ([IO.Path]::GetFullPath($DownloadDirectory)) ([Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($directory)
& gh release download $Tag --repo $Repository --pattern release-manifest.json --dir $directory
if($LASTEXITCODE -ne 0){throw 'Private release manifest download failed.'}
$manifest=Get-Content -LiteralPath (Join-Path $directory 'release-manifest.json') -Raw | ConvertFrom-Json
if($manifest.private -ne $true){throw 'Expected a private release manifest.'}
$installers=@($manifest.artifacts | Where-Object {$_.file -match '^RenigmaWorkbench-[A-Za-z0-9._-]+-Setup\.exe$'})
if($installers.Count -ne 1){throw 'Expected one installer in the release manifest.'}
$installer=$installers[0]
if($installer.file -match '[/\\:]' -or $installer.sha256 -notmatch '^[a-f0-9]{64}$'){throw 'Invalid installer metadata.'}
& gh release download $Tag --repo $Repository --pattern $installer.file --dir $directory
if($LASTEXITCODE -ne 0){throw 'Private installer download failed.'}
$path=Join-Path $directory $installer.file
if((Get-Item -LiteralPath $path).Length -ne $installer.bytes -or (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower() -ne $installer.sha256){throw 'Installer integrity verification failed.'}
Write-Output "Verified installer: $path"
if(!$DownloadOnly){
    $arguments=@()
    if($Silent){$arguments+='/S'}
    if($Gpu){$arguments+='/GPU=1'}
    $start=@{FilePath=$path;PassThru=$true;Wait=$true}
    if($arguments.Count){$start.ArgumentList=$arguments}
    if($Silent){$start.WindowStyle='Hidden'}
    $process=Start-Process @start
    if($process.ExitCode -ne 0){throw "Installer exited with code $($process.ExitCode)."}
}
