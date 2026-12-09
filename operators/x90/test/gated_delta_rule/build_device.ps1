param(
    [Parameter(Mandatory=$true)][string]$SdkNative,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$Java,
    [string]$SignerJar,
    [switch]$EnableDebug
)
$ErrorActionPreference = 'Stop'
if ([bool]$Java -ne [bool]$SignerJar) { throw 'Supply both Java and SignerJar, or neither.' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../../..')).Path
$sdk = (Resolve-Path -LiteralPath $SdkNative).Path
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$out = (Resolve-Path -LiteralPath $OutputDirectory).Path
$binary = Join-Path $out 'run_gdn'
& "$sdk/llvm/bin/clang++.exe" --target=aarch64-linux-ohos "--sysroot=$sdk/sysroot" `
    "-DCANN_LM_DEBUG=$([int]$EnableDebug.IsPresent)" -std=c++17 -O2 -Wall -Wextra -Werror -fPIE -pie -static-libstdc++ `
    "-I$repo/cann_local_lm/engine/external_cann" "$PSScriptRoot/run_gdn.cpp" -ldl -o $binary
if ($LASTEXITCODE) { throw 'GDN runner compilation failed' }
if ($SignerJar) {
    & $Java -jar $SignerJar sign -inFile $binary -outFile "$binary.signed" -selfSign 1
    if ($LASTEXITCODE) { throw 'GDN runner signing failed' }
    Move-Item -LiteralPath "$binary.signed" -Destination $binary -Force
}
Copy-Item -LiteralPath "$PSScriptRoot/run_gdn.sh" -Destination $out -Force
Copy-Item -LiteralPath "$PSScriptRoot/run_suite.sh" -Destination $out -Force
Write-Output "Runner prepared: $binary. Add GDN OMCs and generated cases before deploying."
