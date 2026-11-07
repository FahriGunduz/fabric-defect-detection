@echo off
rem FABRIC AI - Kumas Hatasi Tespit Platformu (http://127.0.0.1:8770)
rem Bu pencere acik kaldigi surece platform calisir. Kapatmak icin pencereyi kapatin.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist outputs\logs mkdir outputs\logs

if not exist webapp\frontend\dist\index.html (
  echo   Arayuz ilk kez hazirlaniyor, bu birkac dakika surebilir...
  pushd webapp\frontend
  if not exist node_modules call npm install
  call npm run build
  popd
)
if not exist webapp\frontend\dist\index.html (
  echo.
  echo   HATA: Arayuz derlenemedi. Node.js kurulu oldugundan emin olun: https://nodejs.org
  pause
  exit /b 1
)

echo.
echo   FABRIC AI calisiyor:  http://127.0.0.1:8770
echo   Bu pencereyi KAPATMAYIN - kapatirsaniz platform durur.
echo   Kayit dosyasi: outputs\logs\fabric_ai.log
echo.
start "" http://127.0.0.1:8770
".venv\Scripts\python.exe" webapp\backend\main.py --preload >> outputs\logs\fabric_ai.log 2>&1
echo.
echo   Platform durdu (cikis kodu %ERRORLEVEL%). Ayrintilar: outputs\logs\fabric_ai.log
pause
