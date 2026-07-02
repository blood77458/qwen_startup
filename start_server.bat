@echo off
setlocal EnableExtensions

REM Qwen3.6-35B-A3B MoE - balanced profile (64K context)
REM GPU: RTX 5070 Ti 16GB | RAM: 32GB
REM For 128K context use start_server_maxctx.bat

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
echo   Qwen3.6 MoE  balanced mode  64K context
echo ============================================
echo   Model : %MODEL_FILE%
echo   URL   : http://%HOST%:%PORT%
echo   Ctx   : 65536 tokens
echo   MoE   : ncmoe 18
echo   KV    : q4_0
echo   Press Ctrl+C to stop
echo ============================================
echo.

cd /d "%LLAMA_DIR%"

REM NOTE: --dev CUDA0 is not supported by this llama-server build; GPU is auto-detected.
"%LLAMA_DIR%\llama-server.exe" -m "%MODEL_FILE%" --host %HOST% --port %PORT% --fit on -fitt 1024 -fitc 8192 -fa on -ncmoe 18 --no-mmap -c 65536 -np 1 -ctxcp 32 -ctk q4_0 -ctv q4_0 -cram 2048 --ui-mcp-proxy --reasoning off --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0

if errorlevel 1 (
    echo.
    echo [ERROR] llama-server exited with code %ERRORLEVEL%
    pause
)

endlocal
