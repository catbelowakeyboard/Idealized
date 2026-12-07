@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Idealized: OARHT with model-viewer style maps (smooth filled contours, contour lines, wind barbs).
rem Opens http://127.0.0.1:8860/ in the browser; sets itself up (Setup.cmd) on the first start.
set "SELF=%~f0"
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PS%" set "PS=powershell"
rem --- Windows line endings: a .cmd saved with Unix ones (some downloads and editors do it) loses its labels
rem     ("The system cannot find the batch label specified"), so convert it and run it again
"%PS%" -NoProfile -Command "$t=[IO.File]::ReadAllText($env:SELF); $n=[string][char]13+[char]10; if ($t.Replace($n,'').Contains([string][char]10)) { [IO.File]::WriteAllText($env:SELF, $t.Replace($n,[string][char]10).Replace([string][char]10,$n)); exit 3 }" >nul 2>nul & if errorlevel 3 if not errorlevel 4 (endlocal & call "%~f0" %* & exit /b)

rem --- colours (Windows 10 1511 and later; set NO_COLOR to turn them off)
set "ESC=" & set "R=" & set "W=" & set "L=" & set "G=" & set "BLD=" & set "IT=" & set "RED=" & set "YEL="
if not defined NO_COLOR for /f "tokens=4,6 delims=[]. " %%a in ('ver') do if %%a GEQ 10 if %%b GEQ 10586 for /f %%e in ('echo prompt $E^| cmd') do set "ESC=%%e"
if defined ESC (
  set "R=%ESC%[0m" & set "W=%ESC%[97m" & set "L=%ESC%[37m" & set "G=%ESC%[90m" & set "BLD=%ESC%[1m" & set "IT=%ESC%[3m"
  set "RED=%ESC%[91m" & set "YEL=%ESC%[93m"
)
set "PORT=8860"
set "STEPS=2"
set "PYTHONUTF8=1"
set "SB_DIR=%~dp0"
title Idealized
call :banner "an idealized WRF viewer  -  http://127.0.0.1:%PORT%/"

if "%SB_DIR:~0,2%"=="\\" goto :unc
cd /d "%SB_DIR%" || goto :unc
if not exist "arhtmodelviewer\__init__.py" goto :notunpacked
if not exist "Setup.cmd" goto :notunpacked

rem already running (a second copy cannot take the port): just open it
netstat -ano -p tcp 2>nul | findstr /r /c:":%PORT% .*LISTENING" >nul && goto :running

call :step 1 "Runtime"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%SB_DIR%runtime-link.ps1" -Project "%SB_DIR%." >nul 2>nul
if exist "runtime\venv\Scripts\python.exe" goto :checkpkgs
call :say "First start: setting up (once) ..."
call "%SB_DIR%Setup.cmd" /auto || exit /b 1
goto :pkgsok
:checkpkgs
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%SB_DIR%runtime-link.ps1" -Project "%SB_DIR%." -Check >nul 2>nul
if not errorlevel 1 goto :pkgsok
call :say "This version changed some packages: updating them ..."
call "%SB_DIR%Setup.cmd" /auto || exit /b 1
:pkgsok
if not exist "runtime\venv\Scripts\python.exe" goto :novenv
call :ok "ready"

call :step 2 "Starting the server"
call :say "The browser opens by itself. Keep this window open: closing it stops Idealized."
echo.
"runtime\venv\Scripts\python.exe" -m oarht serve %PORT% %*
if errorlevel 1 goto :crashed
echo.
call :say "Idealized stopped."
pause
exit /b 0

:running
call :ok "Idealized is already running: opening it in the browser."
start "" "http://127.0.0.1:%PORT%/"
ping -n 4 127.0.0.1 >nul
exit /b 0

:crashed
echo.
call :err "The server stopped with an error (see above)."
call :say "Crash reports are kept in the crash-reports folder. Start Idealized.cmd again;"
call :say "if it keeps happening, run Setup.cmd once more to repair the packages."
echo.
pause
exit /b 1

:novenv
call :err "The runtime is missing (runtime\venv): run Setup.cmd and read its messages."
pause
exit /b 1

:unc
call :err "This folder is on a network share. Copy it to a local disk, for example C:\Idealized."
pause
exit /b 1

:notunpacked
call :err "Idealized has to be unpacked first (some of its files are missing here)."
call :say "Right-click the zip, Extract All..., then run Idealized.cmd from the extracted folder."
pause
exit /b 1

rem ------------------------------------------------------------------ the look
:banner
echo.
echo %W%%BLD%       ____    __           ___                __%R%
echo %W%%BLD%      /  _/___/ /__  ____ _/ (_)___  ___  ____/ /%R%
echo %L%%BLD%      / // __  / _ \/ __ `/ / /_  / / _ \/ __  /%R%
echo %L%    _/ // /_/ /  __/ /_/ / / / / /_/  __/ /_/ /%R%
echo %G%   /___/\__,_/\___/\__,_/_/_/ /___/\___/\__,_/%R%
echo %G%   %IT%%~1%R%
echo %G%   ------------------------------------------------%R%
exit /b 0

:step
echo.
echo %G%  [%~1/%STEPS%]%R% %W%%BLD%%~2%R%
exit /b 0

:say
echo %G%        %~1%R%
exit /b 0

:ok
echo %W%     ok %R%%G%%~1%R%
exit /b 0

:warn
echo %YEL%     !  %~1%R%
exit /b 0

:err
echo %RED%     x  %~1%R%
exit /b 0
