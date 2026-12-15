@echo off
setlocal
cd /d "%~dp0"

echo Building ModelChat onedir distribution and Windows installer...
python build.py --clean-build --installer %*
if errorlevel 1 (
    echo.
    echo ModelChat build or installer compilation failed.
    pause
    exit /b 1
)

echo.
echo Installer created in dist\installer
pause
