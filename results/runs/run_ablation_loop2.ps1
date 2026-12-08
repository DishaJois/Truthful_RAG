# Driver v2: D (resume) -> derive E -> D-NLI -> derive E-NLI -> C, then summary.
# Waits until no earlier ablation worker/orchestrator is running.
$ErrorActionPreference = 'Continue'
Set-Location 'C:\Users\Lenovo\OneDrive\Desktop\Truthful_RAG\.worktrees\ablation'
$log = 'results\runs\ablation_run2.log'
function Write-Log($m) { [IO.File]::AppendAllText((Resolve-Path '.').Path + '\' + $log, "$m`r`n") }
Write-Log "[driver2] waiting for previous run to stop $(Get-Date -Format s)"
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'run_ablation' }) { Start-Sleep -Seconds 2 }
$configs = 'D D-NLI C'
for ($attempt = 1; $attempt -le 8; $attempt++) {
    Write-Log "[driver2] attempt $attempt started $(Get-Date -Format s)"
    & 'C:\Users\Lenovo\AppData\Local\Programs\Ollama\ollama.exe' ps | Out-Null
    cmd /c "python -m src.evaluation.run_ablation --configs $configs >> $log 2>&1"
    if ($LASTEXITCODE -eq 0) { break }
    Write-Log "[driver2] attempt $attempt exited with code $LASTEXITCODE; restarting in 30 s"
    Start-Sleep -Seconds 30
}
cmd /c "python -m src.evaluation.run_ablation --summarize >> $log 2>&1"
Write-Log "[driver2] ALL DONE $(Get-Date -Format s)"
