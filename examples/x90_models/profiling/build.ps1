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
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$sdk = (Resolve-Path -LiteralPath $SdkNative).Path
foreach ($path in @($Java, $SignerJar)) {
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing tool: $path" }
}
$out = (Resolve-Path -LiteralPath $ResultDirectory).Path
$mode = if ($EnableDebug) { 'on' } else { 'off' }
$build = Join-Path $PSScriptRoot "build/$mode"
$cmake = "$sdk/build-tools/cmake/bin/cmake.exe"
$total = [Diagnostics.Stopwatch]::StartNew()
$timer = [Diagnostics.Stopwatch]::StartNew()
& $cmake -S "$repo/cann_local_lm/engine/ohos" -B $build -G Ninja `
    "-DCMAKE_TOOLCHAIN_FILE=$sdk/build/cmake/ohos.toolchain.cmake" `
    "-DCMAKE_MAKE_PROGRAM=$sdk/build-tools/cmake/bin/ninja.exe" `
    "-DOHOS_SDK_NATIVE=$sdk" -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS `
    -DCMAKE_BUILD_TYPE=Release "-DCANN_LM_DEBUG=$([int]$EnableDebug.IsPresent)" `
    "-D_NLOHMANN_JSON_INCLUDE_DIR=$repo/executorch_npu/third_party/nlohmann_json/include" `
    *> "$out/configure.log"
if ($LASTEXITCODE) { throw "Engine configure failed: $out/configure.log" }
$configureSeconds = $timer.Elapsed.TotalSeconds
$timer.Restart()
$buildArgs = @('--build', $build, '--target', 'cann_lm_engine', '-j', '8')
if ($CleanBuild) { $buildArgs += '--clean-first' }
& $cmake @buildArgs *> "$out/engine-build.log"
if ($LASTEXITCODE) { throw "Engine build failed: $out/engine-build.log" }
$engineSeconds = $timer.Elapsed.TotalSeconds
$buildKind = if ($CleanBuild) { 'clean' } else { 'incremental; first run compiles all sources' }
Write-Host ('Engine compile+link: {0:F3} s ({1}; CANN_LM_DEBUG={2})' -f $engineSeconds, $buildKind, [int]$EnableDebug.IsPresent)
$timer.Restart()
& "$sdk/llvm/bin/clang++.exe" --target=aarch64-linux-ohos "--sysroot=$sdk/sysroot" `
    -std=c++17 -O2 -Wall -Wextra -Werror -fPIE -pie "-I$repo/cann_local_lm/engine" "-I$repo/executorch_npu/third_party/nlohmann_json/include" `
    "$PSScriptRoot/profile_dialogue.cpp" "-L$build" -lcann_lm_engine -o "$out/profile-dialogue.unsigned" `
    *> "$out/runner-build.log"
if ($LASTEXITCODE) { throw "Runner build failed: $out/runner-build.log" }
$runnerSeconds = $timer.Elapsed.TotalSeconds
$timer.Restart()
foreach ($entry in @(@("$out/profile-dialogue.unsigned", 'profile-dialogue'), @("$build/libcann_lm_engine.so", 'libcann_lm_engine.so'))) {
    & $Java -jar $SignerJar sign -inFile $entry[0] -outFile "$out/$($entry[1])" -selfSign 1 `
        *> "$out/sign-$($entry[1]).log"
    if ($LASTEXITCODE) { throw "Signing failed: $($entry[1]); see $out" }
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
