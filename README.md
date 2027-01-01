# F1 Tyre Degradation Lab: PyTorch + Optuna + MLflow

Predicting fuel-adjusted Formula 1 lap time delta (`delta_s`, seconds vs. each driver's race median) on clean dry race laps using a configurable PyTorch MLP, Optuna hyperparameter tuning, and MLflow 3.x SQLite tracking, paired with a self-explaining dark dashboard.

## How Projects 1 & 2 Fed This

- **Project 1 (ETL / EDA):** Established the validated SQLite store (`data/f1.db`), the fuel-burn assumption (`0.03 s/lap`), the `1.07x` slow-lap filter, and the dark dashboard design language.
- **Project 2 (scikit-learn):** Established whole-race `GroupShuffleSplit` (`session_key`) to prevent race-level data leakage and the train-only `ColumnTransformer` preprocessing pipeline.
- **Project 3 (This Repo):** Replaces scikit-learn estimators with a PyTorch `TyreMLP` trained with `HuberLoss(delta=1.0)`, `ReduceLROnPlateau`, and early stopping; adds Bayesian hyperparameter tuning with Optuna (`TPESampler` + `MedianPruner`), full nested MLflow 3.x tracking, a single-use test-set guard, and an AST-backed hover/pin explanation system.

## Folder Structure

```text
pytorch_project/
├── AGENTS.md
├── README.md
├── requirements.txt
├── data/
│   ├── f1.db                     # Local validated OpenF1 SQLite DB (gitignored)
│   ├── lap_table.csv             # Cleaned dry-race lap table (gitignored)
│   ├── lap_table_schema.md       # Schema & cleaning accounting
│   └── build_stats.json          # Row counts & target summary
├── src/
│   ├── config.py                 # Paths, seeds, cleaning rules, search space, MLflow URI
│   ├── build_dataset.py          # ETL from data/f1.db -> data/lap_table.csv
│   ├── data.py                   # Whole-race GroupShuffleSplit, train-only preprocessor, DataLoaders
│   ├── model.py                  # TyreMLP (1-3 hidden layers) + trace_batch()
│   ├── train.py                  # HuberLoss, explicit train loop, eval/no_grad, early stopping
│   ├── tune.py                   # Optuna 30-trial study + MLflow nested runs + ablation
│   ├── evaluate.py               # Single-use held-out test evaluation ('final_test')
│   ├── predict.py                # Load best MLflow model + preprocessor, validate & score 1 lap
│   ├── explain.py                # Glossary keyed by data-ref id -> symbol name
│   ├── build_code_map.py         # AST parser generating public/data/code_map.json
│   ├── export_results.py         # Export MLflow runs, curves & viva Q&A to public/data/*.json
│   └── server.py                 # Stdlib HTTP server (no-cache) + /api/status + /api/predict
├── public/
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── data/*.json               # Static dashboard data + AST code_map.json
└── tests/
    └── test_pipeline.py          # 19 pytest checks (shapes, leakage, guard, validation, API)
```

## Windows Setup (PowerShell)

```powershell
C:\pytorch_project\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Exact Run Order

```powershell
# 1. Build cleaned dry-race dataset from data/f1.db
C:\pytorch_project\.venv\Scripts\python.exe -m src.build_dataset

# 2. Run 30-trial Optuna tuning + MLflow logging + overfitting ablation
C:\pytorch_project\.venv\Scripts\python.exe -m src.tune --trials 30

# 3. Evaluate best model on held-out TEST races (single-use guard enforced)
C:\pytorch_project\.venv\Scripts\python.exe -m src.evaluate

# 4. Export static JSONs & regenerate AST code map for the dashboard
C:\pytorch_project\.venv\Scripts\python.exe -m src.export_results

# 5. Export model weights & preprocessor for in-browser prediction (Vercel/static)
C:\pytorch_project\.venv\Scripts\python.exe -m src.export_model_js

# 6. Start the dashboard & prediction API
C:\pytorch_project\.venv\Scripts\python.exe -m src.server

# 7. Start the MLflow UI (separate terminal)
C:\pytorch_project\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db
```

## Results

| Metric | Mean Baseline | Best `TyreMLP` (Trial 25) | Improvement |
|---|---:|---:|---:|
| Validation MAE (`9,477` laps, 10 races) | `0.6536 s` | `0.5923 s` | `9.38%` |
| **Test MAE (`11,081` laps, 11 races)** | **`0.6019 s`** | **`0.5175 s`** | **`14.02%`** |
| Test RMSE | `0.8801 s` | `0.8128 s` | `7.65%` |

- **Best MLflow Run ID:** `9292ebedb64443d993582a822337a415` (`lr=0.000837`, `n_layers=1`, `units=32`, `dropout=0.1239`, `weight_decay=5.90e-5`, `batch_size=256`, `Adam`)
- **Single-use `final_test` Run ID:** `70c36824a164476389771b962a454d49`

## Overfitting Findings

- **First overfitting epoch (winning trial):** Epoch `3` (first epoch where `val_loss` rose while `train_loss` fell).
- **35-epoch regularisation ablation:**
  - **With regularisation** (`dropout=0.1239`, `weight_decay=5.90e-5`): `best_val_mae = 0.6026 s`, `generalization_gap (final_val - final_train) = 0.0285`, overfit epoch `3`.
  - **Without regularisation** (`dropout=0.0`, `weight_decay=0.0`): `best_val_mae = 0.6064 s`, `generalization_gap = 0.0469`, overfit epoch `3`.
- **Conclusion:** Removing dropout and weight decay both worsens validation MAE (`0.6064 s` vs `0.6026 s`) and widens the train-validation generalization gap (`0.0469` vs `0.0285`) as the network memorizes training-race noise. Early stopping (`patience=8`) combined with moderate dropout and `ReduceLROnPlateau` prevents late-epoch drift and recovers the lowest-MAE weights.

## Limitations

- **Confounded signals:** Tyre degradation is mixed with the assumed `0.03 s/lap` fuel-burn correction and natural track evolution (rubbering-in makes the circuit faster over a race).
- **Unmodeled race events:** Traffic, DRS trains, minor off-track excursions, and virtual/safety-car laps that stay below `1.07x` of a driver's median pace remain in the training data as irreducible noise.
- **Static weather station:** One weather sensor per circuit (~1 sample/min); 18 early laps lacked a prior sample and were median-imputed on train.

## How to Update (Local-Only)

Project 3 never calls OpenF1 directly. New races are pulled through Project 1's loader:

```text
OpenF1 ─▶ Project 1 loader ─▶ Project 1 f1.db ─▶ copy to data/f1.db
  ─▶ build_dataset ─▶ tune (30) ─▶ evaluate (1x) ─▶ export + pytest ─▶ local git commit
```

```powershell
# Run full local update (stops cleanly if no new races; backs up f1.db & public/data)
powershell -ExecutionPolicy Bypass -File scripts\update_all.ps1

# Optional flags: -Limit 5 -Trials 30 -Force
```
## Project Update
Documentation updated successfully.

