@echo off
REM Part B: credit-card fraud on S-FFSD, in sessions so the laptop can cool down in between.
REM Usage (project root, venv active):   scripts\run_part_b.bat 1      (then 2, 3, ...)
REM Finished runs are skipped automatically, so after Ctrl+C just run the same session again.
REM Session 4 runs at the k chosen in session 3 (configs/sffsd.yaml was set to k: 4 after it).
REM Sessions 5 and 6 use configs/sffsd.yaml AFTER it is updated with the k and z chosen from sessions 3-4
REM (chosen on validation AP only, never on test).

set COOL=90
set S=%1
if "%S%"=="" (
    echo Usage: scripts\run_part_b.bat SESSION   where SESSION is 1 to 6
    echo   1 = DGA-GNN, starting config, 5 seeds                      ^(about 30-40 min^)
    echo   2 = baselines: RF, MLP, GCN, GraphSAGE, MLP + binning      ^(about 15-20 min^)
    echo   3 = sweep number of bins k, 3 seeds                         ^(about 60 min^)
    echo   4 = sweep grouping threshold z, 3 seeds                     ^(about 60 min^)
    echo   5 = ablations at the chosen k and z, 5 seeds                ^(about 2 hours, can be split with Ctrl+C^)
    echo   6 = final DGA-GNN at the chosen k and z + MLP with the same binning, 5 seeds ^(about 45 min^)
    exit /b
)
set RUN=python src/train.py --config configs/sffsd.yaml --skip_done

if "%S%"=="1" %RUN% --seeds 0 1 2 3 4
if "%S%"=="2" (
    python src/baselines.py --dataset sffsd --models rf mlp gcn sage --seeds 0 1 2 3 4
    timeout /t %COOL% /nobreak
    python src/baselines.py --dataset sffsd --models mlp --binning dt --k 32 --seeds 0 1 2 3 4
)
if "%S%"=="3" for %%K in (4 8 16 64) do (
    %RUN% --seeds 0 1 2 --k %%K --tag sweep_k%%K
    timeout /t %COOL% /nobreak
)
if "%S%"=="4" for %%Z in (0.05 0.1 0.2 0.4) do (
    REM z = 0.025 at k = 4 is the sweep_k4 run from session 3
    %RUN% --seeds 0 1 2 --z %%Z --tag sweep_z%%Z
    timeout /t %COOL% /nobreak
)
if "%S%"=="5" (
    %RUN% --seeds 0 1 2 3 4 --binning none --tag abl_no_binning
    timeout /t %COOL% /nobreak
    %RUN% --seeds 0 1 2 3 4 --binning quantile --tag abl_equal_bins
    timeout /t %COOL% /nobreak
    %RUN% --seeds 0 1 2 3 4 --grouping none --tag abl_no_grouping
    timeout /t %COOL% /nobreak
    %RUN% --seeds 0 1 2 3 4 --grouping static --tag abl_static_grouping
    timeout /t %COOL% /nobreak
    %RUN% --seeds 0 1 2 3 4 --binning none --grouping none --tag abl_no_binning_no_grouping
)
if "%S%"=="6" (
    %RUN% --seeds 0 1 2 3 4 --tag final
    timeout /t %COOL% /nobreak
    REM fair check: MLP + binning at the same k as the final DGA-GNN (session 2 used k = 32)
    python src/baselines.py --dataset sffsd --models mlp --binning dt --k 4 --seeds 0 1 2 3 4
)

echo.
echo Session %S% finished. Let the laptop rest before the next session.
python src/summarize.py
