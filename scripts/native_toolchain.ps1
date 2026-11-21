# Select and identify the executables actually passed to CMake.
function Resolve-NativeApplication([string]$Name) {
    $command = Get-Command -Name $Name -CommandType Application -ErrorAction Stop
    $discovered = (Get-Item -LiteralPath $command.Source -ErrorAction Stop).FullName
    $path = $discovered
    # Chocolatey PATH entries can be shims. Identify and use the real payload,
    # retaining the PATH entry's identity as well as the payload's identity.
    if ($env:ChocolateyInstall -and
        ((Split-Path -Parent $discovered) -eq (Join-Path $env:ChocolateyInstall 'bin'))) {
        $PSNativeCommandUseErrorActionPreference = $false # shim help intentionally exits -1
        $help = (& $discovered --shimgen-help 2>&1) -join "`n"
        if ($help -notmatch "(?m)^\s*Target:\s*'([^']+)'\s*$") {
            throw "Cannot resolve Chocolatey shim target for $discovered."
        }
        $path = (Get-Item -LiteralPath $Matches[1] -ErrorAction Stop).FullName
    }
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing native tool: $path" }
    [pscustomobject]@{Path = $path; DiscoveredPath = $discovered}
}

function Get-NativeToolEvidence($Application, [string]$Pattern, [string]$ExpectedVersion) {
    $PSNativeCommandUseErrorActionPreference = $false # retain failed version-command evidence
    $versionOutput = (& $Application.Path --version 2>&1) -join "`n"
    $exitCode = $LASTEXITCODE
    $version = if ($versionOutput.Trim() -match $Pattern) { $Matches[1] } else { $null }
    [ordered]@{
        path = $Application.Path
        discovered_path = $Application.DiscoveredPath
        sha256 = (Get-FileHash -LiteralPath $Application.Path -Algorithm SHA256).Hash.ToLowerInvariant()
        discovered_sha256 = (Get-FileHash -LiteralPath $Application.DiscoveredPath -Algorithm SHA256).Hash.ToLowerInvariant()
        version = $version
        version_output = $versionOutput
        version_exit_code = $exitCode
        expected_version = $ExpectedVersion
        version_matches = ($exitCode -eq 0 -and $version -ceq $ExpectedVersion)
    }
}

function Write-NativeToolchainReport($Report, [string]$ReportPath) {
    $ReportPath = [IO.Path]::GetFullPath($ReportPath)
    New-Item -ItemType Directory -Path (Split-Path -Parent $ReportPath) -Force | Out-Null
    [IO.File]::WriteAllText($ReportPath, ($Report | ConvertTo-Json -Depth 8) + "`n", [Text.UTF8Encoding]::new($false))
    $summary = @('### Native toolchain', '', "Profile: ``$($Report.profile)``; status: **$($Report.status)**.", '',
        '| Tool | Actual version | Executable used by CMake | Executable SHA-256 |', '|---|---|---|---|')
    foreach ($name in $Report.tools.Keys) {
        $tool = $Report.tools[$name]
        Write-Host "[toolchain] $name $($tool.version): $($tool.path) SHA256=$($tool.sha256)"
        $summary += "| $name | $($tool.version) | ``$($tool.path)`` | ``$($tool.sha256)`` |"
    }
    if ($Report.error) { $summary += @('', "Toolchain selection failed: $($Report.error)") }
    $summary += @('', 'PATH entry identities and full version output are retained in `.cache/ci/toolchain.json`.')
    if ($env:GITHUB_STEP_SUMMARY) { Add-Content -LiteralPath $env:GITHUB_STEP_SUMMARY -Value $summary -Encoding utf8 }
    Write-Host "[toolchain] $($Report.profile): $($Report.status); evidence: $ReportPath"
}

function Get-NativeToolchain([switch]$UseInstalledTools, [Parameter(Mandatory)][string]$ReportPath) {
    $llvmVersion = if ($UseInstalledTools) { '20.1.8' } else { '23.1.6' }
    $report = [ordered]@{
        schema_version = 1
        profile = $(if ($UseInstalledTools) { 'hosted-cpu-installed' } else { 'pinned-source' })
        status = 'resolving'
        generated_at_utc = [DateTime]::UtcNow.ToString('o')
        runner_image = [ordered]@{os = $env:ImageOS; version = $env:ImageVersion}
        tools = [ordered]@{}
        error = $null
    }
    try {
        if ($UseInstalledTools) {
            $applications = @{
                clang = Resolve-NativeApplication 'clang-cl.exe'
                lld = Resolve-NativeApplication 'lld-link.exe'
                ninja = Resolve-NativeApplication 'ninja.exe'
            }
        } else {
            $pinned = & (Join-Path $PSScriptRoot 'setup_tools.ps1')
            $applications = @{}
            foreach ($pair in @(@('clang', $pinned.Clang), @('lld', $pinned.Lld), @('ninja', $pinned.Ninja))) {
                $path = (Get-Item -LiteralPath $pair[1] -ErrorAction Stop).FullName
                $applications[$pair[0]] = [pscustomobject]@{Path = $path; DiscoveredPath = $path}
            }
        }
        $report.tools.clang = Get-NativeToolEvidence $applications.clang '(?m)^clang version (\S+)' $llvmVersion
        $report.tools.lld = Get-NativeToolEvidence $applications.lld '(?m)^LLD (\S+)' $llvmVersion
        $report.tools.ninja = Get-NativeToolEvidence $applications.ninja '\A(\S+)\s*\z' '1.13.2'
        foreach ($name in $report.tools.Keys) {
            $tool = $report.tools[$name]
            if (!$tool.version_matches) {
                throw "$name must report exactly $($tool.expected_version), got '$($tool.version)' (exit $($tool.version_exit_code)) from $($tool.path)."
            }
        }
        $report.status = 'validated'
        [pscustomobject]@{Clang = $applications.clang.Path; Lld = $applications.lld.Path; Ninja = $applications.ninja.Path}
    } catch {
        $report.status = 'failed'
        $report.error = $_.Exception.Message
        throw
    } finally {
        Write-NativeToolchainReport $report $ReportPath
    }
}
