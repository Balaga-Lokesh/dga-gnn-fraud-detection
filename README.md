# Financial Fraud Detection with GNNs: a study of DGA-GNN

IOE414 Deep Learning minor project, IIIT Kottayam. B. Lokesh (2023BCS0141). Guide: Dr Balasubramanian P.

Re-implementation of **DGA-GNN: Dynamic Grouping Aggregation GNN for Fraud Detection** (Duan et al., AAAI 2024)
in plain PyTorch (no DGL), applied to credit-card fraud and served as a web app.

| Part | What | Where |
|---|---|---|
| A | Reproduce DGA-GNN on Amazon and YelpChi (review fraud), with baselines, ablations and sweeps | `src/`, `configs/amazon.yaml`, `configs/yelpchi.yaml` |
| B | Credit-card fraud on S-FFSD (77,881 payments), compared with GTAN and RGTAN | `src/data_sffsd.py`, `configs/sffsd.yaml` |
| C | Review app: FastAPI + React, a review queue, explained scores, scoring of new payments | `app/` |

## Results (test set, %, mean ± std over 5 seeds)

**Part A.** Checkpoints chosen on validation nodes only.

| Dataset | AUC | AP | Paper (AUC / AP) |
|---|---|---|---|
| Amazon | 98.10 ± 0.26 | 92.05 ± 0.31 | 98.39 / 92.97 |
| YelpChi | 97.74 ± 0.07 | 91.85 ± 0.43 | 97.95 / 92.80 |

**Part B.** S-FFSD, GTAN's test split (5,929 payments).

| Model | AUC | AP |
|---|---|---|
| GTAN (published) | 82.86 | 65.85 |
| RGTAN (published) | 84.61 | 69.39 |
| Random forest | 85.32 ± 0.03 | 67.14 ± 0.05 |
| MLP | 85.16 ± 0.24 | 68.31 ± 0.27 |
| MLP + binning (k = 4) | 86.22 ± 0.09 | 69.43 ± 0.16 |
| GCN | 86.94 ± 0.24 | 70.77 ± 0.31 |
| GraphSAGE | 87.19 ± 0.35 | 71.08 ± 0.39 |
| DGA-GNN, starting settings (k = 32, z = 0.025) | 87.79 ± 0.51 | 71.64 ± 0.48 |
| **DGA-GNN, tuned on validation (k = 4, z = 0.2)** | **90.46 ± 0.28** | **75.30 ± 0.48** |

## Layout
```
src/data.py          Amazon / YelpChi .mat -> graph + 40/20/40 split -> datasets/processed/*.pt
src/data_sffsd.py    S-FFSD.csv -> 121 features, 4 relations, GTAN's split -> datasets/processed/sffsd.pt
src/binning.py       decision-tree binning (Algorithm 1) + quantile / none ablations
src/model.py         DGA-GNN: intra-group (SAGE-mean) + inter-group attention + grouping buffer
src/train.py         training loop, feedback dynamic grouping, early stopping, metrics
src/baselines.py     random forest, MLP (optionally binned), GCN, GraphSAGE
src/metrics.py       AUC, AP, macro-F1, G-mean
src/summarize.py     results table over experiments/
src/serving.py       scoring engine behind the app (export, check, score new payments)
src/smoke_test.py    tiny synthetic test, run first
configs/*.yaml       hyper-parameters
scripts/             batch files for every experiment session; verify_sffsd.py re-checks the final models
experiments/         one folder per run: config.json, per-epoch history, results.json
results/             S-FFSD test results and predictions as CSV
app/                 FastAPI server (api/) and React site (web/)
```

## Setup (one time)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python src/smoke_test.py
```

## Data (not in this repository; download from the original authors)
Put these files in `datasets/raw/`:
- `YelpChi.mat`, `Amazon.mat`: CARE-GNN repo, https://github.com/YingtongDou/CARE-GNN/tree/master/data
- `S-FFSD.csv`: GTAN / AI4Risk repo, https://github.com/AI4Risk/antifraud (`data/S-FFSD.zip`)

Processing runs automatically the first time you train (or run `python src/data.py`, `python src/data_sffsd.py`).

## Run
```bash
# Part A
python src/train.py --config configs/amazon.yaml  --seeds 0 1 2 3 4
python src/train.py --config configs/yelpchi.yaml --seeds 0 1 2 3 4
python src/train.py --config configs/amazon.yaml --grouping none --tag abl_no_grouping   # an ablation
# Part B
python src/train.py --config configs/sffsd.yaml --seeds 0 1 2 3 4 --tag final
python src/baselines.py --dataset sffsd --models rf mlp gcn sage --seeds 0 1 2 3 4
scripts\run_live_sffsd.bat all          # every S-FFSD model, then one summary table
python scripts/verify_sffsd.py          # reload the saved final models and recompute the test metrics
python src/summarize.py
```
Any config value can be overridden on the command line, for example `--k 8 --z 0.1`.

## App (Part C)
```bash
python src/serving.py --export          # build app/artifacts from the data and the final model
cd app/web && npm install && npm run build && cd ../..
python -m uvicorn app.api.main:app --port 8000     # open http://localhost:8000
```
See `app/README.md` for details.

## Differences from the official code
- Model selection and early stopping use **validation-node loss only**. The official code uses the loss over
  all nodes, which includes test labels (`--leaky_select` reproduces that for comparison; it adds about 0.4 AP).
- Self-loops are dropped from the relation graphs (the released YelpChi/Amazon files contain none).
- Binning uses scikit-learn decision trees directly instead of the `toad` library
  (`max_leaf_nodes=k`, `min_samples_leaf=1%`).
- Plain PyTorch mini-batching instead of DGL + PyTorch Lightning + wandb.
