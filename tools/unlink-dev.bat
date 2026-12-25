@echo off
setlocal EnableDelayedExpansion
rem Removes the junctions made by link-dev.bat (the repo files are NOT touched).
set "ROOT=%APPDATA%\Blender Foundation\Blender"
for /d %%V in ("%ROOT%\*") do (
  set "LINK=%%V\scripts\addons\retopo_bake"
  if exist "!LINK!" rmdir "!LINK!" 2>nul && echo [removed] !LINK!
)
pause
