@echo off
rem FS Text-based Editor for DaVinci Resolve - Windows installer. Right-click > Run as administrator.
setlocal
set "HERE=%~dp0"
set "DATA=%USERPROFILE%\.resolve-text-edit"
set "DEST=%PROGRAMDATA%\Blackmagic Design\DaVinci Resolve\Support\Workflow Integration Plugins\TextEdit"

rem Find the plugin files, in case this script was saved outside the TextEdit folder.
if not exist "%HERE%server\requirements.txt" if exist "%HERE%TextEdit\server\requirements.txt" set "HERE=%HERE%TextEdit\"
if not exist "%HERE%server\requirements.txt" if exist "%HERE%TextEdit\TextEdit\server\requirements.txt" set "HERE=%HERE%TextEdit\TextEdit\"
if not exist "%HERE%server\requirements.txt" (
  echo Can't find the plugin files next to this installer.
  echo Put install_windows.bat inside the TextEdit folder ^(the one containing main.js,
  echo server and web^) and run it from there.
  pause & exit /b 1
)

rem The speech engine only has builds for Python 3.9 to 3.13, so look for one of those.
set "PY="
for %%V in (3.12 3.11 3.13 3.10 3.9) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY goto :needpy

%PY% -c "import struct, platform, sys; sys.exit(0 if struct.calcsize('P') == 8 and platform.machine().upper() in ('AMD64', 'X86_64') else 1)" >nul 2>nul
if errorlevel 1 goto :arch

for /f "delims=" %%P in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%P"
echo Using Python %PYVER%

rem Stop a FS Text-based Editor helper that's still running, or Windows won't let us replace its files.
for /f "tokens=5" %%P in ('netstat -ano -p tcp ^| findstr /r /c:":47615 .*:0 "') do taskkill /PID %%P /T /F >nul 2>nul

rem The Python environment is kept between installs and only changed when it needs to be (see
rem server\setup_env.py): an update with nothing new to install downloads nothing. To rebuild it
rem from scratch anyway, run:  install_windows.bat fresh
if not exist "%DATA%" mkdir "%DATA%"
%PY% "%HERE%server\setup_env.py" "%DATA%" %1 || goto :fail

echo 3/3  Copying the plugin into Resolve
robocopy "%HERE%." "%DEST%" /E /XD tests __pycache__ /XF *.bat *.command /NFL /NDL /NJH /NJS >nul
if %ERRORLEVEL% GEQ 8 (
  echo Couldn't copy to %DEST%
  echo Right-click this file and choose "Run as administrator".
  pause & exit /b 1
)

echo.
echo Done. Restart DaVinci Resolve, then open Workspace ^> Workflow Integrations ^> FS Text-based Editor.
echo Also check Preferences ^> System ^> General ^> External scripting using = Local.
pause
exit /b 0

:needpy
echo.
echo FS Text-based Editor needs Python 3.12 (3.9 to 3.13 also work). Newer versions aren't supported
echo by the speech engine yet.
echo.
echo Install Python 3.12 from https://www.python.org/downloads/windows/
echo  - choose "Windows installer (64-bit)" under a 3.12 release
echo  - it installs alongside your current Python, nothing gets replaced
echo Then run this installer again.
pause
exit /b 1

:arch
echo.
echo The Python found is not 64-bit Intel/AMD (x64). The speech engine needs x64 Python.
echo Install the "Windows installer (64-bit)" of Python 3.12 from
echo https://www.python.org/downloads/windows/ and run this again.
pause
exit /b 1

:fail
echo.
echo Setup failed. See the messages above.
pause
exit /b 1
