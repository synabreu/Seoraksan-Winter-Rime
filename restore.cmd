@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
    python src\archive.py restore
) else (
    py -3 src\archive.py restore
)
if errorlevel 1 (
    echo Check for Python 3.10+ and whether build\original.mp4 already exists.
) else (
    echo Saved build\original.mp4
)
pause
