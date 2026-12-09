param(
    [Parameter(Position = 0)]
    [string]$Command,
    [string]$Python,
    [string]$Vmx = "$PSScriptRoot/local/ubuntu/build.vmx",
    [string]$Identity = "$PSScriptRoot/local/auth/ubuntu_ed25519"
)

$ErrorActionPreference = 'Stop'
$knownHosts = (Join-Path $PSScriptRoot 'local/auth/known_hosts').Replace('\', '/')
if (!$Python) {
    $Python = Join-Path $PSScriptRoot '../../../../.venv/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $Python)) { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$Python = (Resolve-Path -LiteralPath $Python).Path
$Vmx = (Resolve-Path -LiteralPath $Vmx).Path
$proxy = Join-Path $PSScriptRoot 'ssh-vmware.py'
$sshArgs = @(
    '-i', $identity,
    '-o', "ProxyCommand=`"$Python`" `"$proxy`" --vmx `"$Vmx`"",
    '-o', "UserKnownHostsFile=`"$knownHosts`"",
    '-o', 'StrictHostKeyChecking=accept-new',
    '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes',
    '-o', 'ConnectTimeout=10', 'ubuntu@cann-build-vmware'
)
if ($Command) {
    $sshArgs += $Command
}
& ssh.exe @sshArgs
exit $LASTEXITCODE
