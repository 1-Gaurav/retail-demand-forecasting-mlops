@echo off
setlocal
if not defined MLOPS_RAY_WORKERS set "MLOPS_RAY_WORKERS=2"
call "%~dp0start.bat" %*
exit /b %ERRORLEVEL%
