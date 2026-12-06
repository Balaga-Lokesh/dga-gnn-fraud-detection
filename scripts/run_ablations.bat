@echo off
REM Phase 5: ablations of DGA-GNN (paper Table 3) + MLP-with-binning on YelpChi.
REM Run from the project root with the venv active:   scripts\run_ablations.bat
REM About 1 hour in total. Each run saves to experiments\ as usual.

python src/baselines.py --dataset yelpchi --models mlp --binning dt --k 32 --seeds 0 1 2 3 4

for %%D in (amazon yelpchi) do (
    python src/train.py --config configs/%%D.yaml --seeds 0 1 2 3 4 --binning none     --tag abl_no_binning
    python src/train.py --config configs/%%D.yaml --seeds 0 1 2 3 4 --binning quantile --tag abl_equal_bins
    python src/train.py --config configs/%%D.yaml --seeds 0 1 2 3 4 --grouping none    --tag abl_no_grouping
    python src/train.py --config configs/%%D.yaml --seeds 0 1 2 3 4 --grouping static  --tag abl_static_grouping
)

python src/summarize.py
