param(
    [string]$Source = "$PSScriptRoot/local/signer-source",
    [string]$OutputJar = "$PSScriptRoot/local/binary-sign-tool.jar",
    [string]$Maven = 'mvn'
)
$ErrorActionPreference = 'Stop'
$revision = '540275bb129b757d20eaccbf66fa52dbb6f4d61a'
if (Test-Path -LiteralPath $OutputJar) { throw 'Output JAR already exists. Use another -OutputJar to compare a rebuilt version.' }
if (!(Test-Path -LiteralPath $Source)) {
    New-Item -ItemType Directory -Path (Split-Path $Source -Parent) -Force | Out-Null
    & git clone https://gitcode.com/openharmony/developtools_hapsigner.git $Source
    if ($LASTEXITCODE) { throw 'Signer source clone failed.' }
    & git -C $Source checkout --detach $revision
    if ($LASTEXITCODE) { throw 'Cannot check out the pinned signer source.' }
}
$head = & git -C $Source rev-parse HEAD
if ($LASTEXITCODE -or $head -ne $revision) { throw "Signer source must be at $revision; existing source was not modified." }
$dirty = & git -C $Source status --porcelain --untracked-files=no
if ($LASTEXITCODE -or $dirty) { throw 'Signer source has tracked modifications; use a clean checkout.' }
$javaProject = Join-Path $Source 'binary_sign_tool/java'
Push-Location $javaProject
try {
    & $Maven package
    if ($LASTEXITCODE) { throw 'Signer Maven build failed.' }
} finally { Pop-Location }
$jar = Join-Path $javaProject 'build/libs/binary-sign-tool.jar'
if (!(Test-Path -LiteralPath $jar)) { throw "Built JAR not found: $jar" }
New-Item -ItemType Directory -Path (Split-Path $OutputJar -Parent) -Force | Out-Null
Copy-Item -LiteralPath $jar -Destination $OutputJar
[ordered]@{ source='https://gitcode.com/openharmony/developtools_hapsigner.git'; revision=$revision;
    sha256=(Get-FileHash -LiteralPath $OutputJar -Algorithm SHA256).Hash.ToLowerInvariant() } |
    ConvertTo-Json | Set-Content -LiteralPath "$OutputJar.source.json" -Encoding utf8
Write-Host "Built signer: $OutputJar"
