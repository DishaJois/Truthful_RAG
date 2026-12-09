# Running DCAR-RAG with Qwen 7B on the college GPU system

Everything needed is in this repository on the **`gpu-run`** branch: the code, the evaluation questions,
and the large data files (split into parts in this folder). You do not need the laptop.

The pipeline is unchanged; only the generator LLM changes (Llama 3.2 3B → Qwen2.5 7B Instruct). The same
model also labels claims in the verifier. Results go to `results/runs/corrected_qwen2.5-7b/`.

**Time:** setup about 30–45 min (mostly downloads), run about 1–3 h on a GPU.

**Needs:** an NVIDIA GPU with at least 8 GB memory, Python 3.10 or newer, git, internet access
(GitHub, ollama.com, huggingface.co), about 15 GB of free disk.

---

## Step 1. Check the machine

Linux:
```bash
nvidia-smi                 # shows the GPU and driver; if this fails, ask the lab admin
python3 --version          # 3.10 or newer
git --version
df -h .                    # at least 15 GB free
```
Windows (PowerShell): same commands, with `python` instead of `python3`.

## Step 2. Get the code and data

```bash
git clone -b gpu-run https://github.com/DishaJois/Truthful_RAG.git
cd Truthful_RAG
```
If the repository is private, git asks for your GitHub username and a **personal access token** as the password
(GitHub → Settings → Developer settings → Personal access tokens → Generate, with `repo` scope).

The clone downloads about 500 MB. Then rebuild the data files:
```bash
python3 gpu_run/restore_data.py
```
It must end with `Done. Data is in place.`

## Step 3. Python environment

Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-demo.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```
Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-demo.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

If it prints `CUDA: False`, install the GPU build of PyTorch and check again:
```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu121
```
(Use `cu118` instead of `cu121` if `nvidia-smi` shows a CUDA version below 12.)

## Step 4. Ollama and Qwen

Linux:
```bash
curl -fsSL https://ollama.com/install.sh | sh      # needs sudo; without sudo, ask the lab admin
```
Windows: download and install from https://ollama.com/download.

Then:
```bash
ollama pull qwen2.5:7b                             # about 4.7 GB
ollama run qwen2.5:7b "Reply with OK"              # should print OK
nvidia-smi                                         # ollama should now show GPU memory in use
```
If `ollama` says it cannot connect, start the server in another terminal with `ollama serve`.

## Step 5. Quick check (2 minutes)

Linux:
```bash
export TRUTHFULRAG_MODEL=qwen2.5:7b
export TRUTHFULRAG_NLI_DEVICE=cuda
python -c "from src.pipeline.compare import compare_question; r=list(compare_question('Can I take warfarin with aspirin?', configs=('A','D'))); print([(x['config'], x['answer'][:80]) for x in r])"
```
Windows (PowerShell): replace the two `export` lines with
```powershell
$env:TRUTHFULRAG_MODEL="qwen2.5:7b"; $env:TRUTHFULRAG_NLI_DEVICE="cuda"
```
The first time, it also downloads two small Hugging Face models (MiniLM and DeBERTa NLI, about 0.8 GB).
You should see two answers, one for A and one for D.

## Step 6. Full run

On a shared Linux server, start a `tmux` session first so the run survives if you log out:
```bash
tmux new -s qwen          # later: detach with Ctrl+B then D, re-attach with: tmux attach -t qwen
```
Then (with the venv active and the two variables set as in Step 5):
```bash
python -u -m src.evaluation.run_corrected 2>&1 | tee -a run_qwen.log
```
It prints one line per question, `12/128 q072 (heldout) 35s`, up to `128/128`.
If it stops for any reason, run the same command again: it continues where it left off.

## Step 6b. Verifier accuracy with Qwen (about 10 min)

Qwen also labels claims in the verifier, so re-measure the verifier on the 40 gold claims
(with Llama it was 0.850 cross-validated):
```bash
python -m src.verification.cv_verifier --out results/runs/corrected_qwen2.5-7b/verifier_cv_qwen.txt
```

## Step 7. Summary

```bash
python -m src.evaluation.run_corrected --summarize
```
(Same two variables set, so it reads the Qwen folder.) This writes
`results/runs/corrected_qwen2.5-7b/summary.md`.

## Step 8. Save the results back to GitHub

```bash
git add -f results/runs/corrected_qwen2.5-7b run_qwen.log
git commit -m "results: corrected evaluation with qwen2.5:7b"
git push origin gpu-run
```
If push is not possible there, copy the folder `results/runs/corrected_qwen2.5-7b/` to a pen drive or Google Drive.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `restore_data.py`: part is corrupt | `git checkout -- gpu_run/` then run it again; if still failing, re-clone |
| `CUDA: False` | Step 3, GPU build of PyTorch |
| `ollama: connection refused` | run `ollama serve` in another terminal |
| Each question takes minutes, not seconds | Ollama is on CPU: check `nvidia-smi` while it runs; `ollama ps` shows `100% GPU` when correct |
| `ModuleNotFoundError: src` | run commands from the `Truthful_RAG` folder (repository root) |
| Hugging Face download blocked | the college proxy: `export HTTPS_PROXY=http://<proxy>:<port>` (ask the lab admin) |
| GPU has under 8 GB | use `qwen2.5:7b-instruct-q3_K_M`, set `TRUTHFULRAG_MODEL` to that name, and say so in the paper |

## What to expect

You get the **same experiment**, not the same numbers. Questions, configurations (A–E, ablations), thresholds
and scoring are identical, so the Qwen results sit directly next to the Llama ones in one table. The answers
themselves come from a different model, so accuracy, abstention and hallucination rates will differ. That
difference is the finding. Compare against the corrected Llama run (`results/runs/corrected/`), not the older
figures in the paper.

## What is held fixed

Same retrieval (FAISS + BM25), knowledge graph, verifier prompts, thresholds (τ = 0.30, θ = 0.49), NLI model
and questions (68 held-out + 60 hard). The thresholds were tuned with Llama 3.2 3B and are **not** retuned for
Qwen, so this is an honest test of whether the method transfers to another generator.
