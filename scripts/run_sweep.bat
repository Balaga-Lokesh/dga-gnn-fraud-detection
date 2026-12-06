@echo off
REM Phase 5b: sensitivity to the number of bins k and the grouping threshold z (paper Figure 3).
REM 3 seeds per setting, about 90 minutes in total. Run from the project root with the venv active.

REM Test: does grouping matter more when there is no binning? (compare with abl_no_binning)
for %%D in (amazon yelpchi) do (
    python src/train.py --config configs/%%D.yaml --seeds 0 1 2 3 4 --binning none --grouping none --tag abl_no_binning_no_grouping
)

for %%D in (amazon yelpchi) do (
    for %%K in (2 4 8 16 32) do (
        python src/train.py --config configs/%%D.yaml --seeds 0 1 2 --k %%K --tag sweep_k%%K
    )
    for %%Z in (0.01 0.025 0.05 0.1 0.2) do (
        python src/train.py --config configs/%%D.yaml --seeds 0 1 2 --z %%Z --tag sweep_z%%Z
    )
)

python src/summarize.py
