@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
 start "Skin Studio" http://localhost:8765
 py -3 -m http.server 8765 --bind 127.0.0.1
) else (
 start "Skin Studio" http://localhost:8765
 python -m http.server 8765 --bind 127.0.0.1
)
pause
