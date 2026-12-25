@echo off
setlocal EnableDelayedExpansion
rem ---------------------------------------------------------------------------------------------
rem  Live dev link: makes Blender load the addon straight from this repo.
rem  Creates a directory junction (no admin rights needed) named "retopo_bake" inside
rem  %APPDATA%\Blender Foundation\Blender\<version>\scripts\addons  for EVERY installed Blender >= 4.0,
rem  pointing at <repo>\retopo_bake.  Edit files in the repo, restart Blender, done.
rem  Safe to re-run. Remove the links with tools\unlink-dev.bat.
rem ---------------------------------------------------------------------------------------------
set "SRC=%~dp0..\retopo_bake"
for %%I in ("%SRC%") do set "SRC=%%~fI"
if not exist "%SRC%\__init__.py" (
  echo Cannot find the addon at "%SRC%"
  pause & exit /b 1
)
set "ROOT=%APPDATA%\Blender Foundation\Blender"
if not exist "%ROOT%" (
  echo No Blender user folder at "%ROOT%". Start Blender once first.
  pause & exit /b 1
)
set COUNT=0
for /d %%V in ("%ROOT%\*") do (
  set "VER=%%~nxV"
  for /f "tokens=1 delims=." %%M in ("!VER!") do (
    if %%M GEQ 4 (
      set "ADD=%%V\scripts\addons"
      if not exist "!ADD!" mkdir "!ADD!"
      set "LINK=!ADD!\retopo_bake"
      if exist "!LINK!" rmdir "!LINK!" 2>nul
      if exist "!LINK!" (
        echo [skip] !LINK! exists and is a real folder, not a link. Move it away and re-run.
      ) else (
        mklink /J "!LINK!" "%SRC%" >nul && (echo [ok]   Blender !VER!  ^>  !LINK! & set /a COUNT+=1) || echo [fail] !LINK!
      )
    )
  )
)
echo.
echo %COUNT% link(s) created. Enable "Retopo ^& Bake" in Preferences ^> Add-ons (it stays enabled after restarts).
pause
