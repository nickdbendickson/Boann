@echo off
rem Reruns the Boann benchmarks on Windows and checks every result.
rem   RUN_WINDOWS.bat              all cases (or just double-click it)
rem   RUN_WINDOWS.bat --quick      short cases only
rem Other options go straight to verify.py. "set PY=C:\path\to\python.exe" picks the Python.
rem NOPAUSE=1 closes the window at the end.
setlocal EnableExtensions DisableDelayedExpansion
set "KIT=%~dp0"
set "TRY=%PY%"
set "PY="
if defined TRY call :check "%TRY%"
for %%R in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\miniforge3" "%ProgramData%\anaconda3") do (
  call :check "%%~R\envs\ndqgis\python.exe"
  call :check "%%~R\python.exe"
)
for /f "delims=" %%P in ('where python.exe 2^>nul') do call :check "%%P"
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do call :check "%%D\python.exe"
for /d %%D in ("%ProgramFiles%\Python3*") do call :check "%%D\python.exe"
for /d %%Q in ("%ProgramFiles%\QGIS*" "C:\OSGeo4W*") do for /d %%D in ("%%~Q\apps\Python3*") do call :check "%%D\python.exe"
if not defined PY (
  echo No Python 3.9 or later with numpy was found. Set PY to one and run this again, for example:
  echo   set PY=C:\path\to\python.exe
  if not defined NOPAUSE pause
  exit /b 1
)
echo Python: %PY%
where g++ >nul 2>nul || if exist "C:\ds\tools\mingw64\bin\g++.exe" set "PATH=%PATH%;C:\ds\tools\mingw64\bin"
where g++ >nul 2>nul || echo Note: no g++ compiler found. That is fine on a graphics card; --backend cpu needs one.
set PYTHONUTF8=1
"%PY%" -u "%KIT%verify.py" %*
set RC=%ERRORLEVEL%
if not defined NOPAUSE pause
exit /b %RC%

:check
if defined PY exit /b 0
if not exist "%~1" exit /b 0
"%~1" -c "import sys, numpy; sys.exit(sys.version_info < (3, 9))" >nul 2>nul && set "PY=%~1"
exit /b 0
