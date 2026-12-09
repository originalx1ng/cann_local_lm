@echo off
setlocal
python "%~dp0ask.py" %*
exit /b %errorlevel%
