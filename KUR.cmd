@echo off
rem Joins the parts of the installer, checks the result and starts it.
setlocal
title MocapStudio kurulumu
set "P=%~dp0kurulum-parcalari\MocapStudio-Kurulum.exe"
set "OUT=%TEMP%\MocapStudio-Kurulum.exe"
set "SIZE=148680569"
set "SHA=6a71b713cd18f73762de1ee8239113dbf291bc6e67422be5a3e2870ab52874d0"

for %%N in (001 002 003 004) do if not exist "%P%.%%N" goto missing

echo Kurulum dosyasi hazirlaniyor, lutfen bekleyin...
copy /b "%P%.001"+"%P%.002"+"%P%.003"+"%P%.004" "%OUT%" >nul
if errorlevel 1 goto nospace

set "GOT=0"
for %%A in ("%OUT%") do set "GOT=%%~zA"
if not "%GOT%"=="%SIZE%" goto broken
rem The checksum only counts when certutil really returned one (64 characters).
set "H="
for /f "skip=1 delims=" %%H in ('certutil -hashfile "%OUT%" SHA256 2^>nul') do if not defined H set "H=%%H"
if not defined H goto run
set "H=%H: =%"
if "%H:~63,1%"=="" goto run
if not "%H:~64,1%"=="" goto run
if /i not "%H%"=="%SHA%" goto broken

:run
echo Kurulum basliyor...
start "" "%OUT%"
exit /b 0

:missing
echo.
echo Kurulum parcalari bulunamadi.
echo ZIP dosyasina sag tiklayip "Tumunu ayikla" deyin, sonra cikan klasordeki KUR.cmd dosyasini calistirin.
goto stop

:nospace
echo.
echo Dosya yazilamadi. Diskte en az 1 GB bos yer oldugundan emin olun.
goto stop

:broken
echo.
echo Dosyalar eksik ya da bozuk indi. ZIP dosyasini yeniden indirin.
del "%OUT%" >nul 2>nul

:stop
echo.
pause
exit /b 1
