@echo off
setlocal EnableExtensions

REM Qwen3.6-35B-A3B MoE - max context profile (128K)
REM GPU: RTX 5070 Ti 16GB | RAM: 32GB
REM Slower than start_server.bat; use if OOM try -c 98304

set "LLAMA_DIR=I:\llama"
set "MODEL_FILE=I:\model\qwen3.6\Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
set "HOST=127.0.0.1"
set "PORT=8080"

if not exist "%LLAMA_DIR%\llama-server.exe" (
    echo [ERROR] llama-server.exe not found in %LLAMA_DIR%
    pause
    exit /b 1
)

if not exist "%MODEL_FILE%" (
    echo [ERROR] model file not found:
    echo   %MODEL_FILE%
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Qwen3.6 MoE  max context mode  128K
echo ============================================
echo   Model : %MODEL_FILE%
echo   URL   : http://%HOST%:%PORT%
echo   Ctx   : 131072 tokens
echo   MoE   : ncmoe 20
echo   KV    : q4_0 + CPU offload
echo   Loading may take a while...
echo   Press Ctrl+C to stop
echo ============================================
echo.

cd /d "%LLAMA_DIR%"

REM NOTE: --dev CUDA0 is not supported by this llama-server build; GPU is auto-detected.
"%LLAMA_DIR%\llama-server.exe" -m "%MODEL_FILE%" --host %HOST% --port %PORT% --fit on -fitt 768 -fitc 16384 -fa on -ncmoe 20 --no-mmap -c 131072 -np 1 -ctxcp 16 -ctk q4_0 -ctv q4_0 -cram 1024 --ui-mcp-proxy --reasoning off --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0

if errorlevel 1 (
    echo.
    echo [ERROR] llama-server exited with code %ERRORLEVEL%
    echo If OOM, use start_server.bat instead (64K).
    pause
)

endlocal
