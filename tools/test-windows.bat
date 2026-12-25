@echo off
rem Headless smoke test on Windows.  Usage:  tools\test-windows.bat "C:\Program Files\Blender Foundation\Blender 4.0\blender.exe"
set "BL=%~1"
if "%BL%"=="" set "BL=C:\Program Files\Blender Foundation\Blender 4.0\blender.exe"
set "MODEL=%~dp0..\test-models\morna-high.glb"
set "OUTDIR=%TEMP%\retopo_bake_test"
"%BL%" -b --python "%~dp0..\tests\t_addon_bg.py"
