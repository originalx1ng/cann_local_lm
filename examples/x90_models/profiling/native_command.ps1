function Invoke-LoggedNativeCommand {
    param(
        [Parameter(Mandatory=$true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [Parameter(Mandatory=$true)][string]$LogPath,
        [Parameter(Mandatory=$true)][string]$FailureMessage
    )
    # Windows PowerShell 5.1 wraps redirected stderr in ErrorRecord objects.
    # Keep warnings in the log, but judge native tool failure by its exit code.
    # These preferences are local to the function, not the calling script.
    $ErrorActionPreference = 'Continue'
    $PSNativeCommandUseErrorActionPreference = $false
    # Native programs update the global automatic variable; a local variable
    # would shadow that result and could conceal a launch failure.
    $global:LASTEXITCODE = $null
    $savedEncoding = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        & $FilePath @ArgumentList 2>&1 |
            ForEach-Object { $_.ToString() } |
            Out-File -LiteralPath $LogPath -Encoding utf8 -ErrorAction Stop
        $nativeExitCode = $global:LASTEXITCODE
    } finally {
        [Console]::OutputEncoding = $savedEncoding
    }
    if ($null -eq $nativeExitCode) {
        throw "$FailureMessage (tool did not return an exit code): $LogPath"
    }
    if ($nativeExitCode -ne 0) {
        throw "$FailureMessage (exit code $nativeExitCode): $LogPath"
    }
}
