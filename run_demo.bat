@echo off
REM DCAR-RAG demo: first run sets everything up (about 15-30 minutes), later runs just start the app.
cd /d "%~dp0"

where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama is not installed. Install it from https://ollama.com/download, then run this file again.
  pause
  exit /b 1
)

if not exist .venv (
  echo Creating a Python environment...
  python -m venv .venv || (echo Python 3.11 or newer is required: https://www.python.org/downloads/ & pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements-demo.txt || (echo Package installation failed. & pause & exit /b 1)
)

echo Making sure the Llama 3.2 3B model is downloaded (about 2 GB, first time only)...
ollama pull llama3.2:3b

echo Starting the app. It opens in your browser at http://localhost:8501
echo The first question also downloads two small models (about 1 GB) and can take several minutes.
.venv\Scripts\python -m streamlit run app\streamlit_app.py
pause
