param(
    [Parameter(Mandatory=$true)][ValidateSet('gemma', 'qwen3.5')][string]$Model,
    [switch]$EnableDebug,
    [switch]$CleanBuild,
    [ValidateSet('smoke', 'dialogue')][string]$Suite = 'smoke',
    [ValidateRange(1, 128)][int]$MaxTokens = 24,
    [ValidateSet(250, 500, 1000)][int]$IntervalMs = 250,
    [string]$Target,
    [string]$DeviceModelDir,
    [string]$ResultsRoot,
    [string]$WorkspaceRoot,
    [string]$SdkNative,
    [string]$Java,
    [string]$SignerJar,
    [string]$Python,
    [string]$Hdc,
    [switch]$BuildOnly
)
$ErrorActionPreference = 'Stop'
$Model = $Model.ToLowerInvariant()
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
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
$job = '{0}-debug{1}-{2}-{3}' -f $Suite, [int]$EnableDebug.IsPresent, (Get-Date -Format yyyyMMdd-HHmmss), ([guid]::NewGuid().ToString('N').Substring(0,6))
if (!$ResultsRoot) { $ResultsRoot = Join-Path $PSScriptRoot 'profiling/results' }
$result = Join-Path $ResultsRoot "$Model/$job"
$profiles = Get-Content -LiteralPath "$PSScriptRoot/profiling/models.json" -Raw | ConvertFrom-Json
if (!$DeviceModelDir) { $DeviceModelDir = $profiles.$Model.device_model_dir }
Write-Host "Model: $($profiles.$Model.label); debug=$([int]$EnableDebug.IsPresent); suite=$Suite"
New-Item -ItemType Directory -Path (Split-Path $result -Parent) -Force | Out-Null
New-Item -ItemType Directory -Path $result | Out-Null
Write-Host "Results: $result"
& "$PSScriptRoot/profiling/build.ps1" -EnableDebug:$EnableDebug -CleanBuild:$CleanBuild `
    -SdkNative $SdkNative -Java $Java -SignerJar $SignerJar -ResultDirectory $result -Model $Model
if (!$BuildOnly) {
    $captureArgs = @('-X', 'utf8', "$PSScriptRoot/profiling/capture.py", '--out', $result,
        '--model', $Model, '--suite', $Suite, '--max-tokens', $MaxTokens, '--interval-ms', $IntervalMs,
        '--hdc', $Hdc, '--model-dir', $DeviceModelDir)
    if ($EnableDebug) { $captureArgs += '--debug' }
    if ($Target) { $captureArgs += @('--target', $Target) }
    & $Python @captureArgs
    if ($LASTEXITCODE) { throw "Device profiling failed. Evidence retained at $result" }
}
