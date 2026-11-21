param([Parameter(Mandatory)][string]$Installer,[Parameter(Mandatory)][string]$Thumbprint,[Parameter(Mandatory)][uri]$TimestampUrl,[switch]$MachineStore)
$ErrorActionPreference='Stop'
if($Thumbprint -notmatch '^[a-fA-F0-9]{40}$'){throw 'A SHA-1 certificate thumbprint is required.'}
if($TimestampUrl.Scheme -notin @('http','https')){throw 'An RFC3161 HTTP(S) timestamp service is required.'}
$store=if($MachineStore){'Cert:\LocalMachine\My'}else{'Cert:\CurrentUser\My'}
$cert=Get-Item -LiteralPath "$store\$Thumbprint" -ErrorAction Stop
if(!$cert.HasPrivateKey -or $cert.NotAfter -le (Get-Date) -or $cert.NotBefore -gt (Get-Date)){throw 'Signing certificate is unavailable or outside its validity period.'}
$usages=@($cert.Extensions|Where-Object {$_.Oid.Value -eq '2.5.29.37'}|ForEach-Object {$_.EnhancedKeyUsages}|ForEach-Object {$_.Value})
if($usages -notcontains '1.3.6.1.5.5.7.3.3'){throw 'Certificate does not permit code signing.'}
$tool=Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\signtool.exe" | Sort-Object FullName -Descending | Select-Object -First 1
if(!$tool){throw 'Windows SDK SignTool is required.'}
$path=(Resolve-Path -LiteralPath $Installer).Path
$before=(Get-FileHash -LiteralPath $path).Hash.ToLower()
$arguments=@('sign','/sha1',$Thumbprint,'/s','My','/fd','SHA256','/tr',$TimestampUrl.AbsoluteUri,'/td','SHA256')
if($MachineStore){$arguments+='/sm'}
$arguments+=$path
& $tool.FullName @arguments
if($LASTEXITCODE -ne 0){throw 'Signing or timestamping failed.'}
& $tool.FullName verify /pa /all /v $path
if($LASTEXITCODE -ne 0){throw 'Authenticode verification failed.'}
$signature=Get-AuthenticodeSignature -LiteralPath $path
if($signature.Status -ne 'Valid' -or !$signature.TimeStamperCertificate -or $signature.SignerCertificate.Thumbprint -ne $Thumbprint){throw 'Expected trusted timestamped signer was not verified.'}
@{signed=$true;unsigned_sha256=$before;signed_sha256=(Get-FileHash -LiteralPath $path).Hash.ToLower();thumbprint=$Thumbprint;subject=$signature.SignerCertificate.Subject;timestamp_subject=$signature.TimeStamperCertificate.Subject;scope='outer installer only; repack manifests and test these exact signed bytes before publication'}|ConvertTo-Json|Set-Content -LiteralPath "$path.authenticode.json" -Encoding utf8
