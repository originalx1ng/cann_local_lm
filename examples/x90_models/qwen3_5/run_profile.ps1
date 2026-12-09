# Compatibility shortcut; all options and behavior come from the shared launcher.
& (Get-Process -Id $PID).Path -NoProfile -File "$PSScriptRoot/../run_profile.ps1" -Model qwen3.5 @args
exit $LASTEXITCODE
