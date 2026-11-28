@echo off
REM ===================================================================
REM  D2C Fashion Workbench - launcher
REM  First run : creates .venv, installs core deps + spaCy model.
REM  Then      : installs the embedding / RAG stack (pages 4-6) once.
REM  Later runs: just starts Streamlit.
REM
REM  Force a full reinstall:  rmdir /s /q .venv  then run this again.
REM ===================================================================
setlocal
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
    echo [setup] creating virtual environment in %VENV% ...
    python -m venv "%VENV%" || goto :error
)

"%PY%" -m pip install --upgrade pip >nul 2>&1

if not exist "%VENV%\.installed" (
    echo [setup] installing core dependencies ...
    "%PY%" -m pip install -r requirements.txt   || goto :error
    echo [setup] downloading spaCy English model ...
    "%PY%" -m spacy download en_core_web_sm     || goto :error
    echo installed> "%VENV%\.installed"
)

if not exist "%VENV%\.extras" (
    echo [setup] installing embedding / RAG stack for pages 4-6 ...
    echo         ^(large - torch is ~200 MB, first run takes a while^)
    "%PY%" -m pip install sentence-transformers torch chromadb umap-learn opencv-python-headless google-genai kaleido || goto :error
    echo installed> "%VENV%\.extras"
    echo [setup] optional: video transcription on page 4 also needs
    echo         "%PY%" -m pip install openai-whisper   ^(plus ffmpeg on PATH^)
)

echo [check] verifying key imports ...
"%PY%" -c "import streamlit, pandas, sklearn, sentence_transformers, chromadb; print('  ok: core + embeddings')" || goto :error

echo [run] starting Streamlit - press Ctrl+C to stop
"%PY%" -m streamlit run app.py
goto :eof

:error
echo.
echo [error] setup failed - see the messages above.
exit /b 1
