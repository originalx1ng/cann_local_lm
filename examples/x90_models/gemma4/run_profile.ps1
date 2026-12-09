# Compatibility shortcut; behavior comes from the shared launcher.
& (Get-Process -Id $PID).Path -NoProfile -File "$PSScriptRoot/../run_profile.ps1" -Model gemma @args
exit $LASTEXITCODE
