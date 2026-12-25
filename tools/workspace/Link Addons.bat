@echo off
setlocal EnableDelayedExpansion
rem ---------------------------------------------------------------------------------------------
rem  Link Addons: makes Blender load every addon in this folder straight from its project.
rem  Double-click      : links every addon found in the folders next to this file.
rem  Drop a folder on it: links only that project.
rem  Works for every installed Blender 4.0 or newer, needs no admin rights, safe to run again.
rem  A link is a directory junction in  %APPDATA%\Blender Foundation\Blender\<version>\scripts\addons
rem ---------------------------------------------------------------------------------------------
set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"
set "ROOT=%APPDATA%\Blender Foundation\Blender"
if not exist "%ROOT%" (
  echo No Blender user folder at "%ROOT%". Start Blender once, close it, and run this again.
  pause
  exit /b 1
)
set COUNT=0
if not "%~1"=="" goto dropped
for /d %%P in ("%HERE%\*") do call :project "%%P"
goto done

:dropped
if "%~1"=="" goto done
call :project "%~1"
shift
goto dropped

:project
rem A project is either the addon itself, or a folder holding the addon package one level down.
if exist "%~1\__init__.py" (
  call :addon "%~1"
  exit /b
)
set FOUND=0
for /d %%A in ("%~1\*") do if exist "%%A\__init__.py" if /i not "%%~nxA"=="tests" call :addon "%%A"
if "%FOUND%"=="0" echo [none] no addon package in %~nx1
exit /b

:addon
set FOUND=1
set "SRC=%~f1"
set "NAME=%~nx1"
for /d %%V in ("%ROOT%\*") do call :one "%%V"
exit /b

:one
set "VER=%~nx1"
for /f "tokens=1 delims=." %%M in ("%VER%") do set "MAJ=%%M"
echo %MAJ%| findstr /r "^[0-9][0-9]*$" >nul || exit /b
if %MAJ% LSS 4 exit /b
set "ADD=%~1\scripts\addons"
if not exist "%ADD%" mkdir "%ADD%"
set "LINK=%ADD%\%NAME%"
rem rmdir without /s only removes a link or an empty folder, never real files
if exist "%LINK%" rmdir "%LINK%" 2>nul
if exist "%LINK%" (
  echo [skip] Blender %VER%: a real folder named %NAME% is already installed there. Remove it in Blender first.
  exit /b
)
mklink /J "%LINK%" "%SRC%" >nul 2>nul
if errorlevel 1 (
  echo [fail] Blender %VER%: %NAME%
) else (
  echo [ok]   Blender %VER%: %NAME%   from   %SRC%
  set /a COUNT+=1
)
exit /b

:done
echo.
echo %COUNT% link(s) in place. New addons: tick them once in Blender, Edit ^> Preferences ^> Add-ons.
echo After changing code, restart Blender to load it.
pause
exit /b 0
