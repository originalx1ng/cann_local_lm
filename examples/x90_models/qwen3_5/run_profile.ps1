param(
    [switch]$EnableDebug,
    [switch]$CleanBuild,
    [ValidateSet('smoke', 'dialogue')][string]$Suite = 'smoke',
    [ValidateRange(1, 128)][int]$MaxTokens = 24,
    [ValidateSet(250, 500, 1000)][int]$IntervalMs = 250,
    [string]$Target,
    [string]$DeviceModelDir = '/storage/media/100/local/files/Docs/Documents/Qwen35-CANN-X90-Native-20261130',
    [string]$WorkspaceRoot,
    [string]$SdkNative,
    [string]$Java,
    [string]$SignerJar,
    [string]$Python,
    [string]$Hdc,
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
if (!$WorkspaceRoot) { $WorkspaceRoot = Split-Path $repo -Parent }
if (!$SdkNative) { $SdkNative = Join-Path $WorkspaceRoot 'sdk/native' }
if (!$SignerJar) { $SignerJar = Join-Path $WorkspaceRoot 'Gemma4-X90/engine-build/binary-sign-tool.jar' }
if (!$Python) {
    $Python = Join-Path $WorkspaceRoot '.venv/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if (!$Hdc) {
    $tool = Get-Command hdc -ErrorAction SilentlyContinue
    $Hdc = if ($tool) { $tool.Source } else { 'A:/tools/hdc/hdc.exe' }
}
if (!$Java) {
    $tool = Get-Command java -ErrorAction SilentlyContinue
    $Java = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin/java.exe' }
            elseif ($tool) { $tool.Source }
            else { 'C:/Program Files/JetBrains/PyCharm 2026.2.4/jbr/bin/java.exe' }
}
$job = '{0}-{1}ms-{2}-{3}' -f $Suite, $IntervalMs, (Get-Date -Format yyyyMMdd-HHmmss), ([guid]::NewGuid().ToString('N').Substring(0,6))
$result = Join-Path $PSScriptRoot "perf/results/$job"
New-Item -ItemType Directory -Path $result | Out-Null
Write-Host "Results: $result"
& "$PSScriptRoot/perf/build.ps1" -EnableDebug:$EnableDebug -CleanBuild:$CleanBuild `
    -SdkNative $SdkNative -Java $Java -SignerJar $SignerJar -ResultDirectory $result
if (!$BuildOnly) {
    $captureArgs = @('-X', 'utf8', "$PSScriptRoot/perf/capture.py", '--out', $result,
        '--suite', $Suite, '--max-tokens', $MaxTokens, '--interval-ms', $IntervalMs,
        '--hdc', $Hdc, '--model-dir', $DeviceModelDir)
    if ($EnableDebug) { $captureArgs += '--debug' }
    if ($Target) { $captureArgs += @('--target', $Target) }
    & $Python @captureArgs
    if ($LASTEXITCODE) { throw "Device profiling failed. Evidence retained at $result" }
}
