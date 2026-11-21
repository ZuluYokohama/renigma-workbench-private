# Optional source-bound Linux verification using an existing Jovin installation.
[CmdletBinding()]
param(
    [ValidateSet('all','renigma','spatial')][string]$Component = 'all',
    [string]$OutputDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'evidence\jovin'),
    [string]$JovinPython = (Join-Path $env:LOCALAPPDATA 'jovin-harness-dev\venv\Scripts\python.exe'),
    [string]$NativeImage = 'sha256:9e1fa3183ce71070a422e13121a49eab4ada0ce6d0be22a3a57e4439b090ad4a',
    [switch]$WithAst,
    [switch]$WithTrace
)

$ErrorActionPreference = 'Stop'
if($WithTrace){$WithAst=$true}
$root = Split-Path -Parent $PSScriptRoot
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDir)
if (!(Test-Path -LiteralPath $JovinPython -PathType Leaf)) { throw 'Specify the existing external Jovin Python installation.' }
if (Test-Path -LiteralPath $output) { throw 'Use a fresh Jovin output directory.' }
New-Item -ItemType Directory -Path $output | Out-Null

$variants = [ordered]@{
    renigma = @{
        Files = [ordered]@{
            'vendor/renigma/src/renigma_adaptive_v4.c' = 'src/renigma_adaptive_v4.c'
            'vendor/renigma/src/orbitlock_cislunar_v6.c' = 'src/orbitlock_cislunar_v6.c'
            'vendor/renigma/src/veriseam_gate_v3.c' = 'src/veriseam_gate_v3.c'
            'vendor/renigma/include/renigma_adaptive_v4.h' = 'include/renigma_adaptive_v4.h'
            'vendor/renigma/include/orbitlock_cislunar_v6.h' = 'include/orbitlock_cislunar_v6.h'
            'vendor/renigma/include/veriseam_gate_v3.h' = 'include/veriseam_gate_v3.h'
            'vendor/renigma/tests/test_asan_ubsan.c' = 'tests/test_asan_ubsan.c'
            'vendor/renigma/python/renigma_sdk.py' = 'sdk/renigma_sdk.py'
            'vendor/renigma/python/veriseam_sdk.py' = 'sdk/veriseam_sdk.py'
            'vendor/renigma/tests/run_renigma_v4_suite.py' = 'tests/run_renigma_v4_suite.py'
            'native/renigma.def' = 'renigma.def'
            'native/jovin/renigma.CMakeLists.txt' = 'CMakeLists.txt'
            'native/jovin/check_renigma_ffi.py' = 'check_renigma_ffi.py'
        }
        Artifacts = @('build/librenigma.so','build/renigma_sanity')
        Checks = @(
            @{id='renigma_fixture'; argv=@('{project}/build/renigma_sanity'); expected_exit=0}
            @{
                id='renigma_exports'
                argv=@('/usr/local/bin/python','-I','-B','{project}/check_renigma_ffi.py','{project}/build/librenigma.so','{project}/renigma.def')
                expected_exit=0
            }
        )
        NativeGates = @{native_cpu=@('renigma_fixture'); python_ffi=@('renigma_exports')}
    }
    spatial = @{
        Files = [ordered]@{
            'vendor/spatial/src_c/nodal_symplectic_3body.c' = 'src_c/nodal_symplectic_3body.c'
            'vendor/spatial/include/nodal_symplectic_abi.h' = 'include/nodal_symplectic_abi.h'
            'vendor/spatial/include/nodal_platform_clock.h' = 'include/nodal_platform_clock.h'
            'native/spatial/runner.c' = 'driver/runner.c'
            'native/spatial/regression.c' = 'driver/regression.c'
            'native/jovin/spatial.CMakeLists.txt' = 'CMakeLists.txt'
            'native/jovin/check_spatial_cli.py' = 'check_spatial_cli.py'
        }
        Artifacts = @('build/spatial-fixtures','build/spatial-regression','build/spatial-runner')
        Checks = @(
            @{id='spatial_fixtures'; argv=@('{project}/build/spatial-fixtures'); expected_exit=0}
            @{id='spatial_regression'; argv=@('{project}/build/spatial-regression'); expected_exit=0}
            @{
                id='spatial_cli'
                argv=@('/usr/local/bin/python','-I','-B','{project}/check_spatial_cli.py','{project}/build/spatial-runner')
                expected_exit=0
            }
        )
        NativeGates = @{native_cpu=@('spatial_fixtures','spatial_regression'); cli=@('spatial_cli')}
    }
}

function Write-Json([string]$Path, $Value) {
    $json = $Value | ConvertTo-Json -Depth 12
    [IO.File]::WriteAllText($Path,$json+[Environment]::NewLine,[Text.UTF8Encoding]::new($false))
}

function Invoke-Receipt([string]$Directory, [string]$Name, [string[]]$Arguments, [switch]$AllowGateFailure) {
    $receipt = Join-Path $Directory "$Name.json"
    $lines = & $JovinPython -B -m jovin_harness @Arguments 2> (Join-Path $Directory "$Name.stderr.log")
    $exitCode = $LASTEXITCODE
    [IO.File]::WriteAllText($receipt,($lines -join [Environment]::NewLine)+[Environment]::NewLine,[Text.UTF8Encoding]::new($false))
    if ($exitCode -ne 0 -and !($AllowGateFailure -and $exitCode -eq 1)) {
        throw "Jovin $Name failed with exit $exitCode. See $receipt."
    }
    Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
}

$original = @{
    Runtime = $env:JOVIN_HARNESS_RUNTIME
    Image = $env:JOVIN_HARNESS_NATIVE_IMAGE
    Data = $env:JOVIN_HARNESS_DATA_DIR
    Timeout = $env:JOVIN_HARNESS_TIMEOUT_S
}

try {
    $env:JOVIN_HARNESS_RUNTIME = 'podman'
    $env:JOVIN_HARNESS_NATIVE_IMAGE = $NativeImage
    $env:JOVIN_HARNESS_TIMEOUT_S = '30'
    foreach ($name in $variants.Keys) {
        if ($Component -ne 'all' -and $Component -ne $name) { continue }
        $variant = $variants[$name]
        $directory = Join-Path $output $name
        $snapshot = Join-Path $directory 'source'
        New-Item -ItemType Directory -Path (Join-Path $snapshot '.jovin') -Force | Out-Null
        $fileHashes = foreach ($originalPath in $variant.Files.Keys) {
            $sourcePath = Join-Path $root $originalPath
            $relativePath = $variant.Files[$originalPath]
            $copyPath = Join-Path $snapshot $relativePath
            New-Item -ItemType Directory -Path (Split-Path -Parent $copyPath) -Force | Out-Null
            Copy-Item -LiteralPath $sourcePath -Destination $copyPath
            $sourceHash = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash.ToLowerInvariant()
            $copyHash = (Get-FileHash -LiteralPath $copyPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($sourceHash -cne $copyHash) { throw "Source changed while capturing $originalPath." }
            @{original=$originalPath; path=$relativePath; sha256=$copyHash}
        }
        Write-Json (Join-Path $snapshot 'source_hashes.json') @($fileHashes)
        $paths = @($variant.Files.Values)
        $nativePaths = @($paths | Where-Object { $_ -match '\.[ch]$' })
        $pythonPaths = @($paths | Where-Object { $_ -match '\.py$' })
        $buildPaths = @($paths | Where-Object { $_ -notmatch '\.(c|h|py)$' })
        $buildPaths += @('native_plan.json','source_hashes.json')
        if ($WithAst) { $buildPaths += 'native_ast_plan.json' }
        if ($WithTrace) { $buildPaths += 'native_trace_plan.json' }
        $project = [ordered]@{
            format='jovin-harness.project.v1'
            project_id="renigma-workbench-$name-native"
            objective="Bind $name Linux C11 fixture execution to the exact workbench source snapshot."
            exclude=@('.jovin')
            partitions=@(
                @{id='native_c_inputs'; language='cpp'; paths=$nativePaths; depends_on=@()}
                @{id='python_inputs'; language='python'; paths=$pythonPaths; depends_on=@('native_c_inputs')}
                @{id='native_build'; language='build'; paths=$buildPaths; depends_on=@('python_inputs')}
            )
            required_gates=@('inventory') + @($variant.NativeGates.Keys) + $(if($WithAst){@('native_ast')}else{@()}) + $(if($WithTrace){@('process_trace','network_trace')}else{@()})
        }
        $plan = [ordered]@{
            format='jovin-harness.native-plan.v1'
            objective="Compile $name as C11 and run its enrolled fixture and interface checks."
            configure_args=@('-GNinja','-DCMAKE_BUILD_TYPE=Release')
            artifacts=$variant.Artifacts
            checks=$variant.Checks
            gate_checks=$variant.NativeGates
        }
        Write-Json (Join-Path $snapshot '.jovin\project.json') $project
        Write-Json (Join-Path $snapshot 'native_plan.json') $plan
        if ($WithAst) {
            $index=0
            $units=@(foreach($path in $nativePaths){
                if($path -match '\.c$'){@{id="source_$index";path=$path;defines=@();language='cpp'};$index++}
            })
            # Jovin's current compiler frontend exposes C++20. This is an explicit
            # static analysis profile, separate from the executed C11 CMake build.
            $includeDirs=@('include')
            if($name -eq 'spatial'){$includeDirs+='src_c'}
            $astPlan=@{
                format='jovin-harness.native-ast-plan.v2'
                objective='Map declarations, unresolved calls and compiler CFGs in the explicit Linux Clang C++20 profile; native execution remains C11.'
                standard='c++20';include_dirs=$includeDirs;units=$units
            }
            Write-Json (Join-Path $snapshot 'native_ast_plan.json') $astPlan
        }
        if($WithTrace){
            $bindings=if($name -eq 'renigma'){
                @(@{artifact='build/librenigma.so';ast_contexts=@('source_0','source_1','source_2')},
                  @{artifact='build/renigma_sanity';ast_contexts=@('source_3')})
            }else{
                @(@{artifact='build/spatial-fixtures';ast_contexts=@('source_0')},
                  @{artifact='build/spatial-runner';ast_contexts=@('source_1')},
                  @{artifact='build/spatial-regression';ast_contexts=@('source_2')})
            }
            $tracePlan=@{format='jovin-harness.trace-plan.v1';objective='Observe governed native C11 build and checks with source-bound process/socket syscall evidence.';
                scope='native_build_and_checks';native_plan='native_plan.json';ast_plan='native_ast_plan.json';required_events=@('process','network');identity_bindings=$bindings}
            Write-Json (Join-Path $snapshot 'native_trace_plan.json') $tracePlan
        }

        $env:JOVIN_HARNESS_DATA_DIR = Join-Path $directory 'receipts_data'
        $status = Invoke-Receipt $directory native_status @('native','status')
        if (!$status.ready) { throw 'The pinned Jovin native image or Podman is unavailable.' }
        $baseline = Invoke-Receipt $directory baseline @('project','baseline','--root',$snapshot)
        $native = Invoke-Receipt $directory native @('native','check','--root',$snapshot,'--baseline-receipt',$baseline.receipt_id,'--plan','native_plan.json') -AllowGateFailure
        $projectArguments=@('project','check','--root',$snapshot,'--baseline-receipt',$baseline.receipt_id)
        if($WithAst){
            $ast=Invoke-Receipt $directory ast @('ast','check','--root',$snapshot,'--baseline-receipt',$baseline.receipt_id,'--plan','native_ast_plan.json') -AllowGateFailure
            $projectArguments+=@('--ast-receipt',$ast.receipt_id)
        }
        if($WithTrace -and $ast.passed){
            $trace=Invoke-Receipt $directory trace @('trace','check','--root',$snapshot,'--baseline-receipt',$baseline.receipt_id,'--ast-receipt',$ast.receipt_id,'--plan','native_trace_plan.json') -AllowGateFailure
            if($trace.native_receipt_id){$native.receipt_id=$trace.native_receipt_id}
            $projectArguments+=@('--trace-receipt',$trace.receipt_id)
        }
        $projectArguments+=@('--native-receipt',$native.receipt_id)
        $project = Invoke-Receipt $directory project $projectArguments -AllowGateFailure
        $chain = Invoke-Receipt $directory chain @('receipts','verify')
        if (!$native.passed -or !$project.passed -or !$chain.valid) { throw "Jovin did not clear the $name native and receipt gates. See $directory." }
        Write-Output "Verified $name with Jovin receipt $($project.receipt_id) and $($chain.count) chain records."
    }
} finally {
    $env:JOVIN_HARNESS_RUNTIME = $original.Runtime
    $env:JOVIN_HARNESS_NATIVE_IMAGE = $original.Image
    $env:JOVIN_HARNESS_DATA_DIR = $original.Data
    $env:JOVIN_HARNESS_TIMEOUT_S = $original.Timeout
}
