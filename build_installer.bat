@echo off
setlocal
cd /d "%~dp0"

echo Building InvenLens onedir distribution and Windows installer...
python build.py --clean-build --installer %*
if errorlevel 1 (
    echo.
    echo InvenLens build or installer compilation failed.
    pause
    exit /b 1
)

echo.
echo Installer created in dist\installer
pause
