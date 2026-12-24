@echo off
chcp 65001 >nul
title QNS Sugarcane AI Demo — Offline Server (Port 8765)
cd /d "%~dp0"

set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:128

echo ============================================================
echo   QNS AN KHE — AI PHAN TICH TAP CHAT MIA (OFFLINE DEMO)
echo   Engine: Ensemble 370M (SegFormer-B4 + DINOv2-Large)
echo ============================================================
echo.

netstat -ano | findstr ":8765 " | findstr "LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] Server da dang chay san tren cong 8765!
    echo      Dang mo trinh duyet tai http://127.0.0.1:8765 ...
    start "" "http://127.0.0.1:8765"
    pause
    exit /b 0
)

echo [1/2] Dang khoi dong server AI cuc bo (100%% Offline)...
start "" /b cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8765"
python "%~dp0server.py"
pause
