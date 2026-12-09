param(
    [string]$Ova = "$PSScriptRoot/local/ubuntu-verified.ova",
    [Parameter(Mandatory=$true)][string]$Sha256,
    [string]$OvfTool = 'C:/Program Files (x86)/VMware/VMware Workstation/OVFTool/ovftool.exe',
    [string]$DiskManager = 'C:/Program Files (x86)/VMware/VMware Workstation/vmware-vdiskmanager.exe',
    [string]$Python,
    [ValidateRange(2048, 131072)][int]$MemoryMB = 9216,
    [ValidateRange(1, 64)][int]$Cpus = 6,
    [ValidateRange(80, 2048)][int]$DiskGB = 160
)
$ErrorActionPreference = 'Stop'
if (!$Python) { $Python = (Get-Command python -ErrorAction Stop).Source }
$vmx = Join-Path $PSScriptRoot 'local/ubuntu/build.vmx'
if (Test-Path -LiteralPath (Split-Path $vmx -Parent)) { throw 'local/ubuntu already exists; this command creates a NEW VM only.' }
if (!(Test-Path -LiteralPath $OvfTool)) { throw 'VMware OVF Tool is missing; pass -OvfTool.' }
if (!(Test-Path -LiteralPath $DiskManager)) { throw 'VMware Virtual Disk Manager is missing; pass -DiskManager.' }
if ($Sha256 -notmatch '^[0-9a-fA-F]{64}$') { throw 'Expected a 64-character SHA-256.' }
if ((Get-FileHash -LiteralPath $Ova -Algorithm SHA256).Hash -ne $Sha256) { throw 'OVA SHA-256 mismatch.' }
& $Python -c 'import pycdlib'
if ($LASTEXITCODE) { throw 'Install vm/requirements.txt into the selected Python environment.' }
$auth = Join-Path $PSScriptRoot 'local/auth'
New-Item -ItemType Directory -Path $auth -Force | Out-Null
$key = Join-Path $auth 'ubuntu_ed25519'
if (!(Test-Path -LiteralPath $key)) {
    $start = [Diagnostics.ProcessStartInfo]::new((Get-Command ssh-keygen -ErrorAction Stop).Source)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    foreach ($argument in @('-q', '-t', 'ed25519', '-N', '', '-f', $key)) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    $process.WaitForExit()
    if ($process.ExitCode) { throw 'SSH key generation failed.' }
}
Copy-Item -LiteralPath "$key.pub" -Destination "$PSScriptRoot/local/ubuntu_ed25519.pub"
& $OvfTool --name=build $Ova $vmx
if ($LASTEXITCODE) { throw 'OVA import failed.' }
$diskNames = @([regex]::Matches((Get-Content -LiteralPath $vmx -Raw), '(?im)^\s*\w+\d+:\d+\.fileName\s*=\s*"([^"\r\n]+\.vmdk)"') | ForEach-Object { $_.Groups[1].Value })
if ($diskNames.Count -ne 1) { throw 'Expected one virtual disk in the imported OVA.' }
$vmDir = [IO.Path]::GetFullPath((Split-Path $vmx -Parent))
$disk = [IO.Path]::GetFullPath((Join-Path $vmDir $diskNames[0]))
if (!$disk.StartsWith($vmDir + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) { throw 'Disk path escapes the newly imported VM directory.' }
& $DiskManager -x "${DiskGB}GB" $disk
if ($LASTEXITCODE) { throw 'Disk expansion failed.' }
& $Python "$PSScriptRoot/prepare.py" --vmx $vmx --initialize --memory-mb $MemoryMB --cpus $Cpus
if ($LASTEXITCODE) { throw 'Guest configuration failed.' }
Write-Host "Created: $vmx"
Write-Host 'Open it with VMware, power it on, then use vm/connect.ps1. No VM files will be committed.'
