<#
.SYNOPSIS
  One-command, local-only update of Project 3 from new races loaded by Project 1.
  Route: OpenF1 -> Project 1 loader -> copy f1.db -> build_dataset -> tune -> evaluate -> export -> pytest -> commit (no push).
#>
param(
    [int]$Limit = 3,
    [int]$Trials = 30,
    [switch]$Force,
    [switch]$SkipGit
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$Py3 = Join-Path $Root ".venv\Scripts\python.exe"
$P1Dir = if ($env:PROJECT1_DIR) { $env:PROJECT1_DIR } else { "C:\Users\Fakhar abbas\OneDrive\Desktop\f1-strategy-lab" }
$P1Py = if ($env:PROJECT1_PYTHON) { $env:PROJECT1_PYTHON } else { Join-Path $P1Dir "venv\Scripts\python.exe" }
$P1Db = if ($env:PROJECT1_DB) { $env:PROJECT1_DB } else { Join-Path $P1Dir "data\f1.db" }
$P1Env = Join-Path $P1Dir ".env"
$MaxReg = if ($env:MAX_REGRESSION) { [double]$env:MAX_REGRESSION } else { 0.05 }

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$DateStr = Get-Date -Format "yyyy-MM-dd"
$LogsDir = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
$LogFile = Join-Path $LogsDir "update_$Stamp.log"

Start-Transcript -Path $LogFile -Force | Out-Null
$BackupPublic = Join-Path $Root "outputs\public_data_backup_$Stamp"

function Fail-Step([string]$Msg) {
    Write-Host "ERROR: $Msg" -ForegroundColor Red
    if (Test-Path $BackupPublic) {
        $PubData = Join-Path $Root "public\data"
        if (Test-Path $PubData) { Remove-Item -Recurse -Force $PubData }
        Move-Item -Force $BackupPublic $PubData
        Write-Host "Restored previous public\data."
    }
    try { Stop-Transcript | Out-Null } catch {}
    exit 1
}

try {
    Write-Host "=== [a] Checking Project 1 paths ==="
    $missing = @()
    if (-not (Test-Path $P1Py))  { $missing += "PROJECT1_PYTHON: $P1Py" }
    if (-not (Test-Path $P1Db))  { $missing += "PROJECT1_DB: $P1Db" }
    if (-not (Test-Path $P1Env)) { $missing += "Project 1 .env: $P1Env" }
    if ($missing.Count -gt 0) {
        Fail-Step ("Missing required Project 1 files:`n  - " + ($missing -join "`n  - "))
    }

    Write-Host "=== [b] Counting Race sessions ==="
    $P3Db = Join-Path $Root "data\f1.db"
    $P3RacesBefore = [int](& $Py3 -m src.db_stats $P3Db)
    $P1RacesBefore = [int](& $Py3 -m src.db_stats $P1Db)
    Write-Host "Project 3 data\f1.db races: $P3RacesBefore"
    Write-Host "Project 1 f1.db races:      $P1RacesBefore"

    # Snapshot previous stats & MAE before overwriting
    $PrevRows = 0
    if (Test-Path (Join-Path $Root "data\build_stats.json")) {
        $bs = Get-Content (Join-Path $Root "data\build_stats.json") -Raw | ConvertFrom-Json
        $PrevRows = [int]$bs.final_rows
    }
    $OldTestMae = $null
    if (Test-Path (Join-Path $Root "outputs\test_results.json")) {
        $tr = Get-Content (Join-Path $Root "outputs\test_results.json") -Raw | ConvertFrom-Json
        $OldTestMae = [double]$tr.test_mae
    }

    Write-Host "=== [c] Running Project 1 loader (limit=$Limit) ==="
    Push-Location $P1Dir
    try {
        & $P1Py "pipeline/run.py" "--limit" "$Limit"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "WARNING: Project 1 loader exited with code $LASTEXITCODE. Checking database integrity..."
        }
    } catch {
        Write-Host "WARNING: Project 1 loader failed: $($_.Exception.Message)"
    } finally {
        Pop-Location
    }

    $P1RacesAfter = [int](& $Py3 -m src.db_stats $P1Db)
    if ($P1RacesAfter -lt $P1RacesBefore) {
        Fail-Step "Project 1 DB lost races ($P1RacesAfter < $P1RacesBefore). Aborting."
    }

    Write-Host "=== [d] Checking for new races ==="
    Write-Host "Project 1 f1.db races now: $P1RacesAfter (Project 3 has: $P3RacesBefore)"
    if (($P1RacesAfter -le $P3RacesBefore) -and (-not $Force)) {
        Write-Host "No new races found ($P1RacesAfter <= $P3RacesBefore). Stopping without retraining (use -Force to override)."
        try { Stop-Transcript | Out-Null } catch {}
        exit 0
    }

    Write-Host "=== [e] Backing up data\f1.db and copying Project 1 DB ==="
    $BackupDir = Join-Path $Root "data\backup"
    New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
    if (Test-Path $P3Db) {
        $DbBackup = Join-Path $BackupDir "f1_$Stamp.db"
        Copy-Item -Force $P3Db $DbBackup
        $oldSize = (Get-Item $DbBackup).Length
        Write-Host "Backed up old f1.db ($oldSize bytes) -> $DbBackup"
    }
    Copy-Item -Force $P1Db $P3Db
    $newSize = (Get-Item $P3Db).Length
    Write-Host "Copied Project 1 f1.db ($newSize bytes) -> $P3Db"

    # Backup current public\data before modifying it
    $PubData = Join-Path $Root "public\data"
    if (Test-Path $PubData) {
        Copy-Item -Recurse -Force $PubData $BackupPublic
    }

    Write-Host "=== [f] Rebuilding lap_table.csv ==="
    & $Py3 -m src.build_dataset
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.build_dataset failed." }

    Write-Host "=== [g] Tuning ($Trials trials) ==="
    & $Py3 -m src.tune --trials $Trials
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.tune failed." }

    Write-Host "=== [h] Evaluating on held-out test set ==="
    & $Py3 -m src.evaluate
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.evaluate failed." }

    Write-Host "=== [i] Exporting dashboard JSONs & code map ==="
    & $Py3 -m src.export_results
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.export_results failed." }
    & $Py3 -m src.export_model_js
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.export_model_js failed." }
    & $Py3 -m src.build_code_map
    if ($LASTEXITCODE -ne 0) { Fail-Step "src.build_code_map failed." }

    Write-Host "=== [j] Running pytest ==="
    & $Py3 -m pytest -v
    if ($LASTEXITCODE -ne 0) { Fail-Step "pytest failed." }

    Write-Host "=== [k] Checking test MAE regression (max $MaxReg) ==="
    $NewTr = Get-Content (Join-Path $Root "outputs\test_results.json") -Raw | ConvertFrom-Json
    $NewTestMae = [double]$NewTr.test_mae
    if ($null -ne $OldTestMae -and $OldTestMae -gt 0) {
        $LimitMae = $OldTestMae * (1.0 + $MaxReg)
        if ($NewTestMae -gt $LimitMae) {
            Fail-Step ("Test MAE regressed: new=$NewTestMae > limit=$LimitMae (old=$OldTestMae, max_regression=$MaxReg). Keeping old public\data.")
        }
    }

    # Regression check passed; remove public\data backup
    if (Test-Path $BackupPublic) { Remove-Item -Recurse -Force $BackupPublic }

    $NewBs = Get-Content (Join-Path $Root "data\build_stats.json") -Raw | ConvertFrom-Json
    $NewTu = Get-Content (Join-Path $Root "outputs\tuning_summary.json") -Raw | ConvertFrom-Json

    Write-Host "=== [l] Update Summary ==="
    Write-Host ("{0,-24} {1}" -f "Races (before -> after):", "$P3RacesBefore -> $($NewBs.races)")
    Write-Host ("{0,-24} {1}" -f "Rows  (before -> after):", "$PrevRows -> $($NewBs.final_rows)")
    Write-Host ("{0,-24} {1}" -f "Baseline Test MAE:", "$($NewTr.baseline_test_mae) s")
    Write-Host ("{0,-24} {1}" -f "Test MAE (old -> new):", "$OldTestMae -> $NewTestMae s")
    Write-Host ("{0,-24} {1}" -f "Best Run ID:", "$($NewTr.best_run_id)")
    Write-Host ("{0,-24} {1}" -f "Overfitting Epoch:", "$($NewTu.overfitting_epoch)")
    Write-Host ("{0,-24} {1}" -f "Pytest:", "PASSED")
    git status --short

    if (-not $SkipGit) {
        Write-Host "=== [m] Committing locally (no push) ==="
        git add data/lap_table_schema.md data/build_stats.json public/data/
        git commit -m "Update dataset and model ($DateStr, $($NewBs.races) races)"
        Write-Host "Committed locally. Check the summary above and run 'git push' yourself when ready."
    }
}
finally {
    try { Stop-Transcript | Out-Null } catch {}
}
