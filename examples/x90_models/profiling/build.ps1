param(
    [Parameter(Mandatory=$true)][ValidateSet('gemma', 'qwen3.5')][string]$Model,
    [Parameter(Mandatory=$true)][string]$SdkNative,
    [Parameter(Mandatory=$true)][string]$Java,
    [Parameter(Mandatory=$true)][string]$SignerJar,
    [Parameter(Mandatory=$true)][string]$ResultDirectory,
    [switch]$EnableDebug,
    [switch]$CleanBuild
)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/native_command.ps1"
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$sdk = (Resolve-Path -LiteralPath $SdkNative).Path
foreach ($path in @($Java, $SignerJar)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing tool: $path" }
}
$out = (Resolve-Path -LiteralPath $ResultDirectory).Path
$mode = if ($EnableDebug) { 'on' } else { 'off' }
$build = Join-Path $PSScriptRoot "build/$mode"
$cmake = "$sdk/build-tools/cmake/bin/cmake.exe"
$configureArgs = @()
# CMake's generated compiler configuration retains the old SDK even when -D
# overrides its cache. Refresh only after a compiler path change so ordinary
# invocations still use the incremental build.
$configChecks = @(
    @{ File = 'CMakeCXXCompiler.cmake'; Pattern = 'set\(CMAKE_CXX_COMPILER "([^"]+)"\)'; Expected = "$sdk/llvm/bin/clang++.exe" },
    # A failed configure may remove the compiler file but leave CMakeSystem.
    @{ File = 'CMakeSystem.cmake'; Pattern = 'include\("([^"]*ohos\.toolchain\.cmake)"\)'; Expected = "$sdk/build/cmake/ohos.toolchain.cmake" }
)
foreach ($check in $configChecks) {
    $expected = [IO.Path]::GetFullPath($check.Expected).Replace('\', '/')
    foreach ($config in @(Get-ChildItem -Path "$build/CMakeFiles/*/$($check.File)" -ErrorAction SilentlyContinue)) {
        $content = Get-Content -LiteralPath $config.FullName -Raw -Encoding UTF8
        if ($content -match $check.Pattern) {
            $cachedPath = [IO.Path]::GetFullPath($Matches[1]).Replace('\', '/')
            if ($cachedPath -ne $expected) {
                $configureArgs = @('--fresh')
                break
            }
        }
    }
}
if ($configureArgs.Count) { Write-Host 'SDK path changed; refreshing the CMake configuration.' }
$total = [Diagnostics.Stopwatch]::StartNew()
$timer = [Diagnostics.Stopwatch]::StartNew()
$cmakeConfigureArgs = @($configureArgs) + @(
    '-S', "$repo/cann_local_lm/engine/ohos", '-B', $build, '-G', 'Ninja',
    "-DCMAKE_TOOLCHAIN_FILE=$sdk/build/cmake/ohos.toolchain.cmake",
    "-DCMAKE_MAKE_PROGRAM=$sdk/build-tools/cmake/bin/ninja.exe",
    "-DOHOS_SDK_NATIVE=$sdk", '-DOHOS_ARCH=arm64-v8a', '-DOHOS_PLATFORM=OHOS',
    '-DCMAKE_BUILD_TYPE=Release', "-DCANN_LM_DEBUG=$([int]$EnableDebug.IsPresent)",
    "-D_NLOHMANN_JSON_INCLUDE_DIR=$repo/executorch_npu/third_party/nlohmann_json/include"
)
Invoke-LoggedNativeCommand -FilePath $cmake -ArgumentList $cmakeConfigureArgs `
    -LogPath "$out/configure.log" -FailureMessage 'Engine configure failed'
$configureSeconds = $timer.Elapsed.TotalSeconds
$timer.Restart()
$buildArgs = @('--build', $build, '--target', 'cann_lm_engine', '-j', '8')
if ($CleanBuild) { $buildArgs += '--clean-first' }
Invoke-LoggedNativeCommand -FilePath $cmake -ArgumentList $buildArgs `
    -LogPath "$out/engine-build.log" -FailureMessage 'Engine build failed'
$engineSeconds = $timer.Elapsed.TotalSeconds
$buildKind = if ($CleanBuild) { 'clean' } else { 'incremental; first run compiles all sources' }
Write-Host ('Engine compile+link: {0:F3} s ({1}; CANN_LM_DEBUG={2})' -f $engineSeconds, $buildKind, [int]$EnableDebug.IsPresent)
$timer.Restart()
$runnerArgs = @(
    '--target=aarch64-linux-ohos', "--sysroot=$sdk/sysroot",
    '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIE', '-pie',
    "-I$repo/cann_local_lm/engine", "-I$repo/executorch_npu/third_party/nlohmann_json/include",
    "$PSScriptRoot/profile_dialogue.cpp", "-L$build", '-lcann_lm_engine', '-o', "$out/profile-dialogue.unsigned"
)
Invoke-LoggedNativeCommand -FilePath "$sdk/llvm/bin/clang++.exe" -ArgumentList $runnerArgs `
    -LogPath "$out/runner-build.log" -FailureMessage 'Runner build failed'
$runnerSeconds = $timer.Elapsed.TotalSeconds
$timer.Restart()
foreach ($entry in @(@("$out/profile-dialogue.unsigned", 'profile-dialogue'), @("$build/libcann_lm_engine.so", 'libcann_lm_engine.so'))) {
    $signArgs = @('-jar', $SignerJar, 'sign', '-inFile', $entry[0], '-outFile', "$out/$($entry[1])", '-selfSign', '1')
    Invoke-LoggedNativeCommand -FilePath $Java -ArgumentList $signArgs `
        -LogPath "$out/sign-$($entry[1]).log" -FailureMessage "Signing failed: $($entry[1])"
}
$signSeconds = $timer.Elapsed.TotalSeconds
$info = [ordered]@{
    model = $Model; debug = $EnableDebug.IsPresent; build_type = 'Release'; build_kind = $buildKind
    configure_s = $configureSeconds; engine_compile_link_s = $engineSeconds
    runner_compile_link_s = $runnerSeconds; sign_s = $signSeconds; host_build_total_s = $total.Elapsed.TotalSeconds
    engine_sha256 = (Get-FileHash -LiteralPath "$out/libcann_lm_engine.so" -Algorithm SHA256).Hash.ToLowerInvariant()
    runner_sha256 = (Get-FileHash -LiteralPath "$out/profile-dialogue" -Algorithm SHA256).Hash.ToLowerInvariant()
}
[IO.File]::WriteAllText("$out/build.json", ($info | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
Write-Host ('Configure: {0:F3} s; runner: {1:F3} s; signing: {2:F3} s; host build total: {3:F3} s' -f $configureSeconds, $runnerSeconds, $signSeconds, $info.host_build_total_s)
