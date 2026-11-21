$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
$toolkit=Split-Path -Parent (Split-Path -Parent (Get-Command nvcc -ErrorAction Stop).Source)
$destination=Join-Path $root 'native\cuda'
$binaries=Join-Path $destination 'bin\x64'
[void][IO.Directory]::CreateDirectory($binaries)
$files=@('nvrtc64_130_0.dll','nvrtc-builtins64_135.dll','cublasLt64_13.dll','cublas64_13.dll',
         'nvJitLink_130_0.dll','cusparse64_12.dll','cusolver64_12.dll','cudart64_13.dll')
$manifest=@()
foreach($name in $files){
    $source=Join-Path $toolkit "bin\x64\$name"
    $target=Join-Path $binaries $name
    Copy-Item -LiteralPath $source -Destination $target -Force
    $manifest+=@{file="bin/x64/$name";sha256=(Get-FileHash -LiteralPath $target).Hash.ToLowerInvariant();bytes=(Get-Item -LiteralPath $target).Length}
}
$includes=Join-Path $destination 'include'
[void][IO.Directory]::CreateDirectory($includes)
Copy-Item -Path "$toolkit\include\*" -Destination $includes -Recurse -Force
Copy-Item -LiteralPath "$toolkit\EULA.txt" -Destination "$destination\EULA.txt" -Force
[IO.File]::WriteAllText("$destination\runtime-manifest.json",($manifest|ConvertTo-Json -Depth 4),[Text.UTF8Encoding]::new($false))
Write-Output "Staged CUDA runtime under $destination"
