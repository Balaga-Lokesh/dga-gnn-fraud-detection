@echo off
REM Finish Part A in short sessions (about 15-25 minutes each) so the laptop can cool down in between.
REM Usage (project root, venv active):   scripts\finish_part_a.bat 1      (then 2, 3, 4, 5 in later sessions)
REM Finished runs are skipped automatically, so if you stop with Ctrl+C just run the same session again.
REM Between runs the script pauses %COOL% seconds to let the GPU cool.

set COOL=90
set S=%1
if "%S%"=="" (
    echo Usage: scripts\finish_part_a.bat SESSION   where SESSION is 1, 2, 3, 4 or 5
    echo   1 = grouping-without-binning test, both datasets   ^(about 15 min^)
    echo   2 = Amazon, number of bins k                        ^(about 20 min^)
    echo   3 = Amazon, grouping threshold z                    ^(about 20 min^)
    echo   4 = YelpChi, number of bins k                       ^(about 25 min^)
    echo   5 = YelpChi, grouping threshold z                   ^(about 25 min^)
    exit /b
)
set RUN=python src/train.py --skip_done

if "%S%"=="1" (
    for %%D in (amazon yelpchi) do (
        %RUN% --config configs/%%D.yaml --seeds 0 1 2 3 4 --binning none --grouping none --tag abl_no_binning_no_grouping
        timeout /t %COOL% /nobreak
    )
)
if "%S%"=="2" for %%K in (2 4 8 16 32) do (
    %RUN% --config configs/amazon.yaml --seeds 0 1 2 --k %%K --tag sweep_k%%K
    timeout /t %COOL% /nobreak
)
if "%S%"=="3" for %%Z in (0.01 0.025 0.05 0.1 0.2) do (
    %RUN% --config configs/amazon.yaml --seeds 0 1 2 --z %%Z --tag sweep_z%%Z
    timeout /t %COOL% /nobreak
)
if "%S%"=="4" for %%K in (2 4 8 16 32) do (
    %RUN% --config configs/yelpchi.yaml --seeds 0 1 2 --k %%K --tag sweep_k%%K
    timeout /t %COOL% /nobreak
)
if "%S%"=="5" for %%Z in (0.01 0.025 0.05 0.1 0.2) do (
    %RUN% --config configs/yelpchi.yaml --seeds 0 1 2 --z %%Z --tag sweep_z%%Z
    timeout /t %COOL% /nobreak
)

echo.
echo Session %S% finished. Let the laptop rest before the next session.
python src/summarize.py
