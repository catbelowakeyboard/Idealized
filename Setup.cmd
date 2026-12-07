@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Idealized (a fork of OARHT), first run on a new PC.  Checks the folder and the graphics card, finds Python 3.13
rem (or puts its own copy in runtime\python: NuGet's official package, nothing installed into Windows) and
rem builds the venv at the versions in constraints.txt in Idealized's own runtime (this folder's "runtime", or
rem IDEALIZED_RUNTIME; not OARHT's shared one):
rem   - with an NVIDIA card: ArWen's GPU core, CuPy and CUDA 12 (requirements.txt, about 3 GB), then a GPU test;
rem   - without one (AMD, Intel, no graphics card), or "Setup.cmd cpu": ArWen on the processor
rem     (requirements-cpu.txt, about 0.4 GB), then a CPU test.
rem Then the Thompson microphysics lookup tables (~650 MB, GPU only: the CPU backend runs without them);
rem "Setup.cmd tempo" also gets TEMPO's (~930 MB).  Running it again only fetches what is missing.
rem "Idealized.cmd" runs this by itself on the first start ("Setup.cmd /auto": no banner, no pause at the end).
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
set "PYTHONUTF8=1"
set "PYVER=3.13.5"
set "SB_DIR=%~dp0"
set "STEPS=5"
set "AUTO="
if /i "%~1"=="/auto" set "AUTO=1"
if not defined AUTO title Idealized setup
if not defined AUTO call :banner "setup"

rem ================================================================== 1. the folder
call :step 1 "Checking the folder"
rem a network folder (\\server\share): cmd cannot cd into it, and the packages do not install there
if "%SB_DIR:~0,2%"=="\\" goto :unc
cd /d "%SB_DIR%" || goto :unc
rem unpacked? (a .cmd opened inside the zip runs alone from a temp folder)
if not exist "arhtmodelviewer\__init__.py" goto :notunpacked
if not exist "requirements.txt" goto :notunpacked
if not exist "syscheck.ps1" goto :notunpacked
if not exist "runtime-link.ps1" goto :notunpacked
rem writable? (Program Files, a read-only or synced folder)
type nul > "%SB_DIR%.setup-write-test" 2>nul || goto :readonly
del "%SB_DIR%.setup-write-test" >nul 2>nul
rem a short folder: the CUDA packages and ArWen's own data nest ~140-150 characters deep and Windows stops at 260
"%PS%" -NoProfile -Command "exit $env:SB_DIR.Length"
if errorlevel 101 goto :toolong
rem files from a downloaded zip carry Windows' "downloaded" mark (SmartScreen asks about every launcher)
"%PS%" -NoProfile -Command "Get-ChildItem -LiteralPath $env:SB_DIR -File | Unblock-File" >nul 2>nul
echo %W%     ok %R%%G%"%SB_DIR%"%R%

rem ================================================================== 2. this PC
call :step 2 "Checking this PC"
set "BACKEND=cuda"
set "ASKED="
if /i "%~1"=="cpu" set "ASKED=1"
if /i "%~2"=="cpu" set "ASKED=1"
set "TEMPO="
if /i "%~1"=="tempo" set "TEMPO=--tempo"
if /i "%~2"=="tempo" set "TEMPO=--tempo"
if defined ASKED set "BACKEND=cpu"
rem the minimum PC (syscheck.ps1): Windows, 8 GB of memory and an NVIDIA GTX 10 series or newer with 4 GB;
rem without one, the CPU backend on 4+ cores with AVX2 and 16 GB (exit 2); else it stops here (exit 1)
set "CHK="
if defined ASKED set "CHK=-Cpu"
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%SB_DIR%syscheck.ps1" %CHK%
if errorlevel 2 set "BACKEND=cpu"
if errorlevel 2 goto :pcdone
if errorlevel 1 goto :rejected
if "%BACKEND%"=="cpu" goto :pcdone
where nvidia-smi >nul 2>nul || set "BACKEND=cpu"
if "%BACKEND%"=="cpu" goto :pcdone
set "DRV="
for /f "tokens=1 delims=." %%a in ('nvidia-smi --query-gpu^=driver_version --format^=csv^,noheader 2^>nul') do if not defined DRV set "DRV=%%a"
if not defined DRV set "BACKEND=cpu"
if "%BACKEND%"=="cpu" goto :pcdone
if %DRV% LSS 528 call :warn "Your NVIDIA driver (%DRV%) may be older than 527.41, the minimum for CUDA 12: if the GPU test fails, update it."
:pcdone
if "%BACKEND%"=="cuda" call :ok "NVIDIA GPU: the model runs on the graphics card"
if "%BACKEND%"=="cpu" call :ok "the model runs on the processor (CPU backend)"

rem ================================================================== 3. the runtime
call :step 3 "Idealized's own runtime"
rem its own (runtime-link.ps1): this folder's "runtime", or IDEALIZED_RUNTIME (a junction made to it); a
rem "runtime" left linked to OARHT's shared one is unlinked, never deleted
set "RT="
for /f "usebackq delims=" %%r in (`""%PS%" -NoProfile -ExecutionPolicy Bypass -File "%SB_DIR%runtime-link.ps1" -Project "%SB_DIR%.""`) do set "RT=%%r"
if not defined RT goto :rtfail
if not exist "%RT%\" goto :rtfail
"%PS%" -NoProfile -Command "exit $env:RT.Length"
if errorlevel 93 goto :toolongrt
set "VPY=%RT%\venv\Scripts\python.exe"
rem room on its disk: ~5 GB for the GPU packages and tables, ~1 GB for the CPU ones or an update
set "NEED=5"
if "%BACKEND%"=="cpu" set "NEED=2"
if exist "%VPY%" set "NEED=1"
"%PS%" -NoProfile -Command "try { exit [int][math]::Min(250, [math]::Floor([IO.DriveInfo]::new([IO.Path]::GetPathRoot($env:RT)).AvailableFreeSpace / 1GB)) } catch { exit 255 }"
set "FREE=%errorlevel%"
if %FREE% LSS %NEED% goto :nospace
rem the internet (PyPI): needed for a first install, an update only when something changed
set "OFFLINE="
"%PS%" -NoProfile -Command "$ProgressPreference='SilentlyContinue'; try { [Net.ServicePointManager]::SecurityProtocol='Tls12'; $null = Invoke-WebRequest -UseBasicParsing -Method Head -TimeoutSec 20 'https://pypi.org/simple/pip/'; exit 0 } catch { exit 1 }"
if errorlevel 1 set "OFFLINE=1"
if defined OFFLINE if not exist "%VPY%" goto :offline
if defined OFFLINE call :warn "pypi.org cannot be reached: checking the installed packages without downloading"
echo %G%        "%RT%"%R%
if %FREE% LSS 250 call :ok "%FREE% GB free"
if %FREE% GEQ 250 call :ok "250+ GB free"
if exist "%VPY%" (
  call :say "Already installed: only what this version changed is downloaded."
) else if "%BACKEND%"=="cuda" (
  call :say "First-time setup: about 3.7 GB (ArWen, CuPy, CUDA 12, microphysics tables), 5-25 minutes."
) else (
  call :say "First-time setup: about 0.4 GB (ArWen and a C++ compiler), 3-10 minutes."
  call :say "The CPU backend works but is much slower than an NVIDIA card: use 2-3 km grids (5-12 km on 4-6 cores)."
  if not defined ASKED if exist "%SystemRoot%\System32\amdhip64*.dll" call :say "An AMD graphics card was found: CuPy has no ROCm build for Windows (see docs\AMD.md: WSL2 or Linux)."
)

rem ================================================================== 4. Python 3.13
call :step 4 "Python %PYVER:~0,4%"
if exist "%VPY%" goto :haveenv
rem the PC's own Python 3.13, else the viewer's own copy in runtime\python
set "PY="
if exist "%RT%\python\tools\python.exe" set "PY="%RT%\python\tools\python.exe""
if not defined PY where py >nul 2>nul && py -3.13 -c "pass" >nul 2>nul && set "PY=py -3.13"
if not defined PY python -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 13))" >nul 2>nul && set "PY=python"
if defined PY goto :havepy
call :say "Downloading Python %PYVER% (14 MB, NuGet's python package) into runtime\python ..."
if not exist "%RT%\cache" mkdir "%RT%\cache"
set "TRY=0"
:pyget
set /a TRY+=1
"%PS%" -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; $z=(Join-Path $env:RT 'cache\python.zip'); Invoke-WebRequest -UseBasicParsing ('https://api.nuget.org/v3-flatcontainer/python/' + $env:PYVER + '/python.' + $env:PYVER + '.nupkg') -OutFile $z; Expand-Archive -Force $z (Join-Path $env:RT 'python'); Remove-Item $z"
if exist "%RT%\python\tools\python.exe" goto :pygot
if %TRY% GEQ 3 goto :fail
call :warn "The download failed: trying again in 5 seconds (%TRY%/3) ..."
ping -n 6 127.0.0.1 >nul
goto :pyget
:pygot
set "PY="%RT%\python\tools\python.exe""
:havepy
rem the venv is made at the runtime's real path, so it never depends on one version's folder
call :say "Creating runtime\venv ..."
%PY% -m venv "%RT%\venv" || goto :fail
if not exist "%VPY%" goto :fail
:haveenv
"%VPY%" -c "import sys; raise SystemExit(sys.version_info[:2] != (3, 13))" || goto :badvenv
call :ok "runtime\venv"

rem ================================================================== 5. the packages and a test
rem pip's download cache stays in the runtime (shared by every version), not in the user profile
set "PIP_CACHE_DIR=%RT%\cache\pip"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if not defined OFFLINE "%VPY%" -m pip install -q --upgrade pip || call :warn "pip could not update itself: going on with the one there"
if "%BACKEND%"=="cpu" goto :installcpu
call :step 5 "ArWen (gpuwm), CuPy and CUDA 12"
call :pip -r requirements.txt -c constraints.txt || goto :fail
call :say "Testing the GPU ..."
"%VPY%" -c "import warnings; warnings.filterwarnings('ignore', message='CUDA path'); import cupy as cp; x = cp.arange(1000000, dtype=cp.float32); assert float((x * 2).sum()) > 0; print('        GPU OK:', cp.cuda.runtime.getDeviceProperties(0)['name'].decode())" || goto :gpufail
rem microphysics lookup tables into runtime\tables (gpuwm checks each file's SHA-256); without them runs still
rem work, on the built-in core with Milbrandt-Yau
call :say "The microphysics lookup tables (Thompson, about 650 MB) ..."
set "TABLESFAILED="
"%VPY%" -m arhtmodelviewer.tables %TEMPO% || set "TABLESFAILED=1"
if defined TABLESFAILED call :warn "The tables did not all download (see above). The viewer works without them: run Setup.cmd again later."
goto :done

:installcpu
call :step 5 "ArWen (gpuwm) and the C++ compiler"
call :pip -r requirements-cpu.txt -c constraints.txt || goto :fail
call :say "Testing the CPU backend (compiles a first kernel) ..."
set "ARHTMODELVIEWER_BACKEND=cpu"
"%VPY%" -m arhtmodelviewer.cpu.selftest || goto :cpufail

:done
rem the packages this version needs are in: the launcher runs setup again only when a version changes them
"%PS%" -NoProfile -ExecutionPolicy Bypass -File "%SB_DIR%runtime-link.ps1" -Project "%SB_DIR%." -Stamp
echo.
echo %W%%BLD%   Setup finished.%R%
if "%BACKEND%"=="cpu" call :say "The first run compiles the model for this processor (a few minutes, once)."
if defined AUTO exit /b 0
call :say "Start it with Idealized.cmd"
echo.
pause
exit /b 0

rem pip install with its arguments, once more after a pause if it fails (a dropped connection, a busy mirror)
:pip
"%VPY%" -m pip install --retries 5 --timeout 60 %* && exit /b 0
if defined OFFLINE exit /b 1
call :warn "pip failed: trying once more in 10 seconds ..."
ping -n 11 127.0.0.1 >nul
"%VPY%" -m pip install --retries 5 --timeout 60 %*
exit /b

rem ------------------------------------------------------------------ what went wrong
:unc
call :err "This folder is on a network share:"
echo %G%        "%SB_DIR%"%R%
call :say "Copy the folder to a local disk, for example C:\Idealized, and run it there."
goto :fail

:notunpacked
call :err "Idealized has to be unpacked first (some of its files are missing here)."
call :say "Right-click the zip, Extract All..., then run Idealized.cmd from the extracted folder."
goto :fail

:readonly
call :err "This folder cannot be written to:"
echo %G%        "%SB_DIR%"%R%
call :say "Move it somewhere of your own, for example C:\Idealized (not Program Files), and run it again."
goto :fail

:rejected
call :say "Nothing was downloaded or installed."
goto :fail

:toolong
call :err "This folder's path is too long for the packages (Windows stops at 260 characters):"
echo %G%        "%SB_DIR%"%R%
call :say "Move the folder somewhere shorter, for example C:\Idealized, and run it again."
goto :fail

:rtfail
call :err "runtime-link.ps1 could not set up the runtime folder (see its message above): nothing was downloaded."
call :say "Run Setup.cmd again. If it keeps failing, set IDEALIZED_RUNTIME to a short folder, e.g. C:\Idealized-runtime."
goto :fail

:toolongrt
call :err "The runtime's path is too long for the packages (Windows stops at 260 characters):"
echo %G%        "%RT%"%R%
call :say "Set IDEALIZED_RUNTIME to a short folder, for example C:\Idealized-runtime, and run it again."
goto :fail

:nospace
call :err "Not enough room on the runtime's disk: %FREE% GB free, about %NEED% GB needed."
echo %G%        "%RT%"%R%
call :say "Free some space, or set IDEALIZED_RUNTIME to a folder on a disk with room, and run it again."
goto :fail

:offline
call :err "The internet (pypi.org) cannot be reached, and the first setup has to download the packages."
call :say "Check the connection, a proxy or a firewall (pypi.org, files.pythonhosted.org), then run it again."
goto :fail

:badvenv
call :err "runtime\venv is not a Python 3.13 one (a broken or older install)."
call :say "Delete the folder below and run Setup.cmd again:"
echo %G%        "%RT%\venv"%R%
goto :fail

:gpufail
call :err "The GPU test failed (see above)."
call :say "Update the NVIDIA driver from https://www.nvidia.com/drivers, restart the PC and run Setup.cmd again."
call :say "Or run the model on the processor: delete runtime\venv and run Setup.cmd cpu"
goto :fail

:cpufail
call :err "The CPU backend test failed (see above)."
goto :fail

:fail
echo.
echo %RED%%BLD%   Setup did not finish%R%%G% (see the messages above).%R%
echo.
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
