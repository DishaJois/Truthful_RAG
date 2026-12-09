# Running the DCAR-RAG demo on your own computer

DCAR-RAG answers drug-interaction questions with a local AI model and checks every claim it makes against
DDInter and openFDA evidence. The app answers one question with eight different configurations side by side
and rates each answer. Everything runs on your computer; no data leaves it.

*Academic prototype, not medical advice.*

## What you need

- **Windows 10 or 11** (macOS/Linux work too; see the end of this file)
- **8 GB of RAM or more**, and about **6 GB of free disk space**
- **Python 3.11 or newer**: https://www.python.org/downloads/ (tick *Add python.exe to PATH* during install)
- **Ollama**, which runs the language model locally: https://ollama.com/download
- An internet connection the first time, to download packages and models (about 4 GB in total)

## Steps (Windows)

1. Install Python and Ollama (links above). Restart the computer after installing Ollama.
2. Unzip `DCAR-RAG_demo.zip` somewhere with a short path, for example `C:\DCAR-RAG`.
3. Double-click **`run_demo.bat`** in the unzipped folder.
   - The first run creates a Python environment, installs packages and downloads the model. It takes
     15-30 minutes. Later runs start in a minute.
4. The app opens in your browser at **http://localhost:8501**. Pick a question in the sidebar (the default,
   MH08, is the best example) and click **Compare configurations**.

## What to expect

- On a laptop CPU one comparison takes **several minutes** (cards appear as each configuration finishes).
  Untick configurations in the sidebar to go faster.
- The first question also downloads two small models (about 1 GB), so it is the slowest.
- To stop the app, close the black command window.

## macOS / Linux

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-demo.txt
ollama pull llama3.2:3b
python -m streamlit run app/streamlit_app.py
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Ollama is not installed` | Install Ollama, restart, run `run_demo.bat` again |
| `Pipeline error: ... connection refused` | Ollama is not running: open the Ollama app from the Start menu |
| Very slow or the computer freezes | Close other programs; the app needs about 4 GB of free RAM |
| Package installation fails | Install Python 3.12 and delete the `.venv` folder, then run again |

## Data licence

DDInter 2.0 data is licensed CC BY-NC-SA 4.0; the passages and knowledge graph in `data/` derive from it and
carry the same licence. Non-commercial use only. openFDA data is public domain.
