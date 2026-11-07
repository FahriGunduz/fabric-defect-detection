@echo off
rem Kumas Hata Tespiti - test arayuzunu baslatir (http://127.0.0.1:8765)
rem Bu pencere acik kaldigi surece arayuz calisir. Kapatmak icin pencereyi kapatin.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist outputs\logs mkdir outputs\logs
echo.
echo   Kumas Hata Tespiti arayuzu calisiyor:  http://127.0.0.1:8765
echo   Bu pencereyi KAPATMAYIN - kapatirsaniz arayuz durur.
echo   Kayit dosyasi: outputs\logs\app_server.log
echo.
start "" http://127.0.0.1:8765
".venv\Scripts\python.exe" src\app\server.py >> outputs\logs\app_server.log 2>&1
echo.
echo   Arayuz durdu (cikis kodu %ERRORLEVEL%). Ayrintilar: outputs\logs\app_server.log
pause
