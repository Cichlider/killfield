param([string]$Compiler = 'g++')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $version = & $Compiler -dumpfullversion
    if ($LASTEXITCODE -ne 0 -or $version -notmatch '^16(\.|$)') {
        throw "Expected GCC 16, found '$version'"
    }
    $build = '../build'
    New-Item -ItemType Directory -Force -Path $build | Out-Null
    $flags = @('-std=c++20', '-O3', '-mavx2', '-mfma', '-mbmi2', '-fno-fast-math',
        '-ffp-contract=off', '-DNDEBUG', '-pthread', '-Iinclude')
    $link = @('-static', '-static-libgcc', '-static-libstdc++')
    function Invoke-G4Compiler([string[]]$Options) {
        & $Compiler @Options
        if ($LASTEXITCODE -ne 0) { throw "GCC failed with exit code $LASTEXITCODE" }
    }
    $nn = "$build/g4_nn_kernels.o"
    $api = "$build/g4_vec_env_lib.o"
    Invoke-G4Compiler ($flags + @('-c', 'src/g4_nn_kernels.cpp', '-o', $nn))
    Invoke-G4Compiler ($flags + @('-c', 'src/g4_vec_env_lib.cpp', '-o', $api))
    Invoke-G4Compiler ($flags + $link + @('-shared', $api, $nn, '-o', "$build/tt_vec_env_v4.dll"))
    Invoke-G4Compiler ($flags + $link + @('src/g4_m0_tests.cpp', $api, $nn, '-o', "$build/g4_m0_tests.exe"))
    $targets = [ordered]@{
        'serve-v4-g4' = 'serve_v4_g4'
        'gen-g4-valcal-data' = 'g4_gen_valcal_data'
        'gen-g4-qhead-data' = 'g4_gen_qhead_data'
        'g4_m2h_tests' = 'g4_m2h_tests'
    }
    foreach ($target in $targets.Keys) {
        Invoke-G4Compiler ($flags + $link + @("src/$($targets[$target]).cpp", $nn, '-o', "$build/$target.exe"))
    }
    Write-Output "Built Gen 4 DLL and executables with GCC $version"
} finally {
    Pop-Location
}
