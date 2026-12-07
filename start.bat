@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "launcher_node="
for %%P in (node.exe) do if not "%%~$PATH:P"=="" set "launcher_node=%%~$PATH:P"
for /d %%D in (.launcher\node-v*-win-x64 .launcher\runtime\node-v*-win-x64) do if not defined launcher_node if exist "%%D\node.exe" set "launcher_node=%%D\node.exe"
if not defined launcher_node if exist "%ProgramFiles%\nodejs\node.exe" set "launcher_node=%ProgramFiles%\nodejs\node.exe"
if not defined launcher_node if exist "%LOCALAPPDATA%\Programs\NodeJS\node.exe" set "launcher_node=%LOCALAPPDATA%\Programs\NodeJS\node.exe"
if not defined launcher_node (
    echo Node.js 22.12 or later is required to run the Control Center.
    popd
    exit /b 1
)
"%launcher_node%" launcher\cli.mjs %*
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" if "%~1"=="" if not "%MLOPS_LAUNCHER_NO_BROWSER%"=="1" pause
exit /b %result%
