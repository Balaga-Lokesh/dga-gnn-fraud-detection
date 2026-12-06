@echo off
REM Live run of every model we trained on S-FFSD (credit cards), then one summary table.
REM Usage (project root, venv active):
REM     scripts\run_live_sffsd.bat          seed 0 only     (about 6-8 minutes)
REM     scripts\run_live_sffsd.bat all      seeds 0-4       (about 30-40 minutes, same protocol as the report)
REM GTAN and RGTAN are published results (not our code), so they are cited, not run.
REM Runs are saved as experiments\sffsd_live_* so they never mix with the report's runs.

REM Between steps the script pauses so the GPU can cool (30 s for seed 0, 90 s for all seeds).
set SEEDS=0
set COOL=30
if /I "%1"=="all" (
    set SEEDS=0 1 2 3 4
    set COOL=90
)
echo ============================================================
echo  S-FFSD live run, seeds: %SEEDS%
echo ============================================================

echo.
echo [1/4] Baselines: Random forest, MLP, GCN, GraphSAGE
python src/baselines.py --dataset sffsd --models rf mlp gcn sage --seeds %SEEDS% --tag live

echo.
echo Cooling the GPU for %COOL% seconds...
timeout /t %COOL% /nobreak
echo.
echo [2/4] Baseline: MLP + decision-tree binning (k = 4)
python src/baselines.py --dataset sffsd --models mlp --binning dt --k 4 --seeds %SEEDS% --tag live

echo.
echo Cooling the GPU for %COOL% seconds...
timeout /t %COOL% /nobreak
echo.
echo [3/4] DGA-GNN with the starting settings (k = 32, z = 0.025)
python src/train.py --config configs/sffsd.yaml --k 32 --z 0.025 --seeds %SEEDS% --tag live_start

echo.
echo Cooling the GPU for %COOL% seconds...
timeout /t %COOL% /nobreak
echo.
echo [4/4] DGA-GNN tuned on validation (k = 4, z = 0.2), our final model
python src/train.py --config configs/sffsd.yaml --seeds %SEEDS% --tag live_tuned

echo.
echo ============================================================
echo  Summary of the live runs (test set, %%)
echo ============================================================
python src/summarize.py sffsd_live
