# Detached, self-restarting driver for the held-out ablation.
# Order: most important configs first. Completed configs are skipped; a
# crashed config resumes from its last logged question.
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Lenovo\OneDrive\Desktop\Truthful_RAG\.worktrees\ablation'
$log = 'results\runs\ablation_run.log'
$configs = @('E-PG', 'D', 'E', 'C', 'D-NLI', 'E-NLI')
for ($attempt = 1; $attempt -le 8; $attempt++) {
    "[driver] attempt $attempt started $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
    & 'C:\Users\Lenovo\AppData\Local\Programs\Ollama\ollama.exe' ps *>> $log   # wakes the Ollama server if it stopped
    & python -m src.evaluation.run_ablation --configs @configs *>> $log
    if ($LASTEXITCODE -eq 0) { break }
    "[driver] attempt $attempt exited with code $LASTEXITCODE; restarting in 30 s" | Out-File $log -Append -Encoding utf8
    Start-Sleep -Seconds 30
}
& python -m src.evaluation.run_ablation --summarize *>> $log
"[driver] ALL DONE $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
