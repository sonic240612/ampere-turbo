@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

if not defined MODELS set "MODELS=%ROOT%\models"
if not defined MMPROJ_DIR set "MMPROJ_DIR=%ROOT%\mmproj"
if not defined MODEL set "MODEL=ud"
if not defined CTX set "CTX=262144"
if not defined REASONING_BUDGET set "REASONING_BUDGET=-1"
if not defined HOST set "HOST=127.0.0.1"
if not defined PORT set "PORT=8080"

if not defined LLAMA_BIN (
  if exist "%ROOT%\llama.cpp\build-z7\bin\llama-server.exe" (
    set "LLAMA_BIN=%ROOT%\llama.cpp\build-z7\bin\llama-server.exe"
  ) else if exist "%ROOT%\llama.cpp\build\bin\Release\llama-server.exe" (
    set "LLAMA_BIN=%ROOT%\llama.cpp\build\bin\Release\llama-server.exe"
  ) else (
    set "LLAMA_BIN=%ROOT%\llama.cpp\build\bin\llama-server.exe"
  )
)
if not exist "%LLAMA_BIN%" (
  echo ERROR: llama-server.exe not found at "%LLAMA_BIN%". Run build-ninja.bat first.
  exit /b 1
)

if defined CUDA_PATH (
  if exist "%CUDA_PATH%\bin\x64" (
    set "PATH=%CUDA_PATH%\bin\x64;%CUDA_PATH%\bin;%PATH%"
  ) else if exist "%CUDA_PATH%\bin" (
    set "PATH=%CUDA_PATH%\bin;%PATH%"
  )
)

if /i "%MODEL%"=="int4" (
  set "MODEL_FILE=%MODELS%\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  set "DRAFT_FILE=%MODELS%\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  if not defined MMPROJ set "MMPROJ=%MMPROJ_DIR%\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
  set "ALIAS=muse-glimmer-1.5-ampere-turbo"
) else if /i "%MODEL%"=="ud" (
  set "MODEL_FILE=%MODELS%\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
  set "DRAFT_FILE=%MODELS%\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
  if not defined MMPROJ set "MMPROJ=%MMPROJ_DIR%\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
  set "ALIAS=muse-glimmer-1.5-ampere-turbo-ud"
) else if /i "%MODEL%"=="iq3_xxs" (
  set "MODEL_FILE=%MODELS%\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
  set "DRAFT_FILE=%MODELS%\dflash-Muse-Glimmer-1.5-30B-GSQ-Q4_K.gguf"
  if not defined MMPROJ set "MMPROJ=%MMPROJ_DIR%\mmproj-Muse-Glimmer-1.5-30B-GSQ-Q8_0.gguf"
  if not defined LORA set "LORA=%ROOT%\lora\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-OpenUncensored-LoRA.gguf"
  set "ALIAS=muse-glimmer-1.5-ampere-turbo-iq3-xxs"
) else (
  echo ERROR: Unknown MODEL "%MODEL%". Use MODEL=ud, MODEL=int4, or MODEL=iq3_xxs.
  exit /b 1
)

if not exist "%MODEL_FILE%" (
  echo ERROR: Model file not found: "%MODEL_FILE%"
  echo        Set MODELS=^<path^> or place the GGUF files in "%ROOT%\models".
  exit /b 1
)
if not exist "%DRAFT_FILE%" (
  echo ERROR: Drafter file not found: "%DRAFT_FILE%"
  exit /b 1
)

REM --- glimmer-turbo decode engine (DFlash-2 tree + L2 prefetch + Q4_U/Q4_US) ---
if not defined SPEC_TREE_N set "SPEC_TREE_N=32"
if not defined SPEC_TREE_GROW set "SPEC_TREE_GROW=0.01,0.25,0.5"
if not defined GGML_CUDA_U4_PREFETCH set "GGML_CUDA_U4_PREFETCH=2048"

REM --- Amperite-ported sm_86 prefill engine (shared-mem W4A4/W4A8 + large ubatch) ---
if not defined AMPERE_PREFILL_BITS set "AMPERE_PREFILL_BITS=4"
if not defined AMPERE_PREFILL_MIN_N set "AMPERE_PREFILL_MIN_N=64"
if not defined LLAMA_ARG_BATCH set "LLAMA_ARG_BATCH=2048"
if not defined LLAMA_ARG_UBATCH set "LLAMA_ARG_UBATCH=1024"
if not defined IMAGE_MAX_TOKENS set "IMAGE_MAX_TOKENS=4096"
if not defined VIDEO_FPS set "VIDEO_FPS=2.0"

set "MMPROJ_ARG="
if defined MMPROJ if exist "%MMPROJ%" set MMPROJ_ARG=--mmproj "%MMPROJ%" --image-max-tokens %IMAGE_MAX_TOKENS% --video-fps %VIDEO_FPS%
if defined MMPROJ if exist "%MMPROJ%" if defined VIDEO_FFMPEG_DIR set MMPROJ_ARG=%MMPROJ_ARG% --video-ffmpeg-dir "%VIDEO_FFMPEG_DIR%"
if defined MMPROJ if exist "%MMPROJ%" if defined MEDIA_PATH set MMPROJ_ARG=%MMPROJ_ARG% --media-path "%MEDIA_PATH%"

set "LORA_ARG="
if defined LORA if exist "%LORA%" set LORA_ARG=--lora "%LORA%"

"%LLAMA_BIN%" ^
  -m "%MODEL_FILE%" ^
  --model-draft "%DRAFT_FILE%" ^
  %MMPROJ_ARG% ^
  %LORA_ARG% ^
  -ngl 999 -ngld 999 -fa on -np 1 -c %CTX% -b %LLAMA_ARG_BATCH% -ub %LLAMA_ARG_UBATCH% -ctk q8_0 -ctv q8_0 ^
  -n -1 --no-context-shift --ctx-checkpoints 32 --cache-idle-slots ^
  --reasoning-budget %REASONING_BUDGET% ^
  --reasoning-budget-message "I have enough information; answer now." ^
  --spec-type draft-dflash --spec-draft-n-max 15 ^
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 ^
  --alias %ALIAS% ^
  --host %HOST% --port %PORT% %*
