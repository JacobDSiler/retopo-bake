@echo off
setlocal EnableDelayedExpansion
rem ---------------------------------------------------------------------------------------------
rem  Unlink Addons: removes the links made by "Link Addons.bat". Project files are never touched.
rem  Double-click unlinks everything in this folder; drop a project folder on it to unlink just that one.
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
set "LINK=%~1\scripts\addons\%NAME%"
if not exist "%LINK%" exit /b
rem rmdir without /s only removes a link or an empty folder, never real files
rmdir "%LINK%" 2>nul
if exist "%LINK%" (
  echo [kept]    Blender %~nx1: %NAME% is a real install, not a link
) else (
  echo [removed] Blender %~nx1: %NAME%
  set /a COUNT+=1
)
exit /b

:done
echo.
echo %COUNT% link(s) removed.
pause
exit /b 0
