[CmdletBinding(DefaultParameterSetName='Run', PositionalBinding=$false)]
param(
    [Parameter(Mandatory=$true, ParameterSetName='Run')]
    [Parameter(ParameterSetName='Help')]
    [Parameter(ParameterSetName='LongHelp')]
    [ValidateSet('gemma', 'qwen3.5')][string]$Model,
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
    [switch]$BuildOnly,
    [switch]$CheckOnly,
    [Parameter(Mandatory=$true, ParameterSetName='Help')]
    [Alias('h')][switch]$Help,
    # PowerShell treats --help as a positional token rather than a switch.
    [Parameter(Mandatory=$true, ParameterSetName='LongHelp', Position=0)]
    [ValidateSet('--help')][string]$LongHelp
)
if ($PSCmdlet.ParameterSetName -in @('Help', 'LongHelp')) {
    # Read UTF-8 explicitly so Chinese help also works in Windows PowerShell 5.1.
    Get-Content -LiteralPath (Join-Path $PSScriptRoot 'profiling/help.txt') -Raw -Encoding UTF8
    return
}
$ErrorActionPreference = 'Stop'
$Model = $Model.ToLowerInvariant()
$repo = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
if (!$WorkspaceRoot) { $WorkspaceRoot = Split-Path $repo -Parent }
# Machine-specific paths stay in the ignored tools/local directory. Explicit
# command-line arguments and environment variables continue to take precedence.
$localToolsFile = Join-Path $PSScriptRoot 'tools/local/profile-tools.json'
$localTools = if (Test-Path -LiteralPath $localToolsFile -PathType Leaf) {
    Get-Content -LiteralPath $localToolsFile -Raw -Encoding UTF8 | ConvertFrom-Json
} else { @{} }
function Resolve-LocalToolPath([string]$ToolPath) {
    if ([IO.Path]::IsPathRooted($ToolPath)) { return $ToolPath }
    return [IO.Path]::GetFullPath((Join-Path (Split-Path $localToolsFile -Parent) $ToolPath))
}
if (!$SdkNative) {
    $SdkNative = if ($env:CANN_LM_SDK_NATIVE) { $env:CANN_LM_SDK_NATIVE }
                 elseif ($localTools.sdk_native) { Resolve-LocalToolPath $localTools.sdk_native }
                 elseif (Test-Path -LiteralPath "$WorkspaceRoot/sdk/native") { "$WorkspaceRoot/sdk/native" }
                 elseif (Test-Path -LiteralPath "$WorkspaceRoot/build-client/sdk/native") { "$WorkspaceRoot/build-client/sdk/native" }
                 else { Join-Path $PSScriptRoot 'tools/local/sdk/native' }
}
if (!$SignerJar) { $SignerJar = Join-Path $PSScriptRoot 'tools/local/binary-sign-tool.jar' }
if (!$Python) {
    $Python = Join-Path $WorkspaceRoot '.venv/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
if (!$Hdc) {
    $tool = Get-Command hdc -ErrorAction SilentlyContinue
    $Hdc = if ($tool) { $tool.Source } else { Join-Path $PSScriptRoot 'tools/local/hdc/hdc.exe' }
}
if (!$Java) {
    $tool = Get-Command java -ErrorAction SilentlyContinue
    $Java = if ($env:JAVA_HOME) { Join-Path $env:JAVA_HOME 'bin/java.exe' }
            elseif ($localTools.java) { Resolve-LocalToolPath $localTools.java }
            elseif ($tool) { $tool.Source }
            else { Join-Path $PSScriptRoot 'tools/local/jdk/bin/java.exe' }
}
$job = '{0}-debug{1}-{2}-{3}' -f $Suite, [int]$EnableDebug.IsPresent, (Get-Date -Format yyyyMMdd-HHmmss), ([guid]::NewGuid().ToString('N').Substring(0,6))
$modelFolder = @{ 'gemma' = 'gemma4'; 'qwen3.5' = 'qwen3_5' }[$Model]
if (!$ResultsRoot) {
    $ResultsRoot = Join-Path $PSScriptRoot "$modelFolder/output/trace"
    $result = Join-Path $ResultsRoot $job
} else {
    # Preserve the existing custom-root contract: <root>/<model>/<job>.
    $result = Join-Path $ResultsRoot "$Model/$job"
}
$result = [IO.Path]::GetFullPath($result)
$profiles = Get-Content -LiteralPath "$PSScriptRoot/profiling/models.json" -Raw | ConvertFrom-Json
if (!$DeviceModelDir) { $DeviceModelDir = $profiles.$Model.device_model_dir }
Write-Host "Model: $($profiles.$Model.label); debug=$([int]$EnableDebug.IsPresent); suite=$Suite"
$required = [ordered]@{
    'SDK CMake' = "$SdkNative/build-tools/cmake/bin/cmake.exe"
    'SDK Ninja' = "$SdkNative/build-tools/cmake/bin/ninja.exe"
    'SDK compiler' = "$SdkNative/llvm/bin/clang++.exe"
    'SDK toolchain' = "$SdkNative/build/cmake/ohos.toolchain.cmake"
    'Java' = $Java
    'binary-sign-tool.jar' = $SignerJar
    'Python' = $Python
}
if (!$BuildOnly) { $required['HDC'] = $Hdc }
$missing = @($required.GetEnumerator() | Where-Object { !(Test-Path -LiteralPath $_.Value -PathType Leaf) })
if ($missing.Count) {
    $detail = ($missing | ForEach-Object { "$($_.Key): $($_.Value)" }) -join "`n"
    throw "Missing dependencies:`n$detail`nSee $PSScriptRoot/tools/README.md; use -SdkNative, -Java, -SignerJar, -Python or -Hdc to override."
}
if ($CheckOnly) {
    [ordered]@{ model=$Model; results=$result; sdk_native=$SdkNative; signer_jar=$SignerJar;
        java=$Java; python=$Python; hdc=$Hdc; device_model_dir=$DeviceModelDir } | ConvertTo-Json
    return
}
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
