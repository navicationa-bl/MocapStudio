@echo off
rem Komut satiri: yakala.cmd video.mp4 -o klasor --hedef unity
setlocal
set PYTHONPATH=%~dp0
set PYTHONNOUSERSITE=1
"%~dp0python\python.exe" -X utf8 -m mocapstudio yakala %*
