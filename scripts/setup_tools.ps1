# Fetch the pinned Windows x64 compiler and build executor into the workbench.
[CmdletBinding()]
param(
    [string]$ToolRoot = (Join-Path (Split-Path -Parent $PSScriptRoot) 'native\tools'),
    [switch]$InstallerOnly
)

$ErrorActionPreference = 'Stop'
$ToolRoot = [IO.Path]::GetFullPath($ToolRoot)
$clangVersion = '23.1.6'
$clangFolder = "clang+llvm-$clangVersion-x86_64-pc-windows-msvc"
$ninjaVersion = '1.13.2'
$downloadDir = Join-Path $ToolRoot 'downloads'
New-Item -ItemType Directory -Path $ToolRoot,$downloadDir -Force | Out-Null

function Get-PinnedArchive([string]$Name, [string]$Uri, [string]$Sha256) {
    $archive = Join-Path $downloadDir $Name
    if ((Test-Path -LiteralPath $archive -PathType Leaf) -and
        ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -eq $Sha256)) {
        return $archive
    }
    $download = "$archive.download"
    & curl.exe --fail --location --retry 3 --silent --show-error --output $download $Uri
    if ($LASTEXITCODE -ne 0) { throw "Download failed for $Name (exit $LASTEXITCODE)." }
    if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $Sha256) {
        throw "SHA-256 mismatch for $Name."
    }
    Move-Item -LiteralPath $download -Destination $archive -Force
    return $archive
}

if ($InstallerOnly) {
    $nsisVersion = '3.13'
    $nsisRoot = Join-Path $ToolRoot "nsis-$nsisVersion"
    $nsis = Join-Path $nsisRoot 'nsis-bundle\windows\makensis.exe'
    $bundleSha = 'c18e9ad9684cf4c5bbd7b768cbf1b056d40771d7bd9ae1b513346452decf89d2'
    $marker = Join-Path $nsisRoot 'archive-sha256.txt'
    $stub = Join-Path $nsisRoot 'nsis-bundle\windows\Stubs\zlib-x86-unicode'
    $invoker = Join-Path $nsisRoot 'nsis-bundle\makensis.ps1'
    if (!(Test-Path -LiteralPath $nsis -PathType Leaf) -or !(Test-Path -LiteralPath $stub -PathType Leaf) -or !(Test-Path -LiteralPath $invoker -PathType Leaf) -or
        !(Test-Path -LiteralPath $marker -PathType Leaf) -or
        ((Get-Content -LiteralPath $marker -Raw).Trim() -ne $bundleSha)) {
        $nsisSource = @{
            Name = "nsis-bundle-$nsisVersion.tar.gz"
            Uri = "https://github.com/electron-userland/electron-builder-binaries/releases/download/nsis%402.0.4/nsis-bundle-$nsisVersion.tar.gz"
            Sha256 = $bundleSha
        }
        $nsisArchive = Get-PinnedArchive @nsisSource
        New-Item -ItemType Directory -Path $nsisRoot -Force | Out-Null
        & tar.exe -xf $nsisArchive -C $nsisRoot
        if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $nsis -PathType Leaf)) {
            throw "Portable NSIS extraction failed (exit $LASTEXITCODE)."
        }
        [IO.File]::WriteAllText($marker, $bundleSha, [Text.UTF8Encoding]::new($false))
    }
    return [pscustomobject]@{Nsis = $invoker; NsisBinary = $nsis; NsisVersion = $nsisVersion; NsisArchiveSha256 = $bundleSha}
}

$clangRoot = Join-Path $ToolRoot $clangFolder
$clang = Join-Path $clangRoot 'bin\clang-cl.exe'
$lld = Join-Path $clangRoot 'bin\lld-link.exe'
if (!(Test-Path -LiteralPath $clang -PathType Leaf) -or !(Test-Path -LiteralPath $lld -PathType Leaf)) {
    $clangSource = @{
        Name = "$clangFolder.tar.xz"
        Uri = "https://github.com/llvm/llvm-project/releases/download/llvmorg-$clangVersion/clang%2Bllvm-$clangVersion-x86_64-pc-windows-msvc.tar.xz"
        Sha256 = '16af05919cf36958dfb4ddaa4fc4d9d4ff577f5daeb76bc112ea49cd8ced82b2'
    }
    $clangArchive = Get-PinnedArchive @clangSource
    & tar.exe -xf $clangArchive -C $ToolRoot
    if ($LASTEXITCODE -ne 0) { throw "LLVM extraction failed (exit $LASTEXITCODE)." }
}

$ninjaRoot = Join-Path $ToolRoot "ninja-$ninjaVersion"
$ninja = Join-Path $ninjaRoot 'ninja.exe'
if (!(Test-Path -LiteralPath $ninja -PathType Leaf)) {
    $ninjaSource = @{
        Name = "ninja-win-$ninjaVersion.zip"
        Uri = "https://github.com/ninja-build/ninja/releases/download/v$ninjaVersion/ninja-win.zip"
        Sha256 = '07fc8261b42b20e71d1720b39068c2e14ffcee6396b76fb7a795fb460b78dc65'
    }
    $ninjaArchive = Get-PinnedArchive @ninjaSource
    New-Item -ItemType Directory -Path $ninjaRoot -Force | Out-Null
    & tar.exe -xf $ninjaArchive -C $ninjaRoot
    if ($LASTEXITCODE -ne 0) { throw "Ninja extraction failed (exit $LASTEXITCODE)." }
}

foreach ($executable in @($clang,$lld,$ninja)) {
    if (!(Test-Path -LiteralPath $executable -PathType Leaf)) {
        throw "Pinned build tool missing after extraction: $executable"
    }
}

[pscustomobject]@{
    Clang = $clang
    Lld = $lld
    Ninja = $ninja
    ClangVersion = $clangVersion
    NinjaVersion = $ninjaVersion
}
