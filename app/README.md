# Card fraud review app (Part C)

The final S-FFSD DGA-GNN served as a web app: a review queue, a payment view that explains each score,
and a form to score a new payment.

| Folder | What it is |
|---|---|
| `artifacts/` | everything the server needs (model, scaler, bin cut points, labels, payment history); made by `python src/serving.py --export` |
| `api/main.py` | FastAPI server; also serves the built website from `web/dist` |
| `web/` | React + TypeScript site (Vite) |

Run it (project root, venv active):

    cd app/web && npm run build && cd ../..       # only after changing the website
    python -m uvicorn app.api.main:app --port 8000
    # open http://localhost:8000  (API docs at http://localhost:8000/docs)

While editing the website, run the API as above and `npm run dev` in `app/web` (http://localhost:5173, hot reload).

Check the serving engine: `python src/serving.py --check` (re-scores everything; must match the training run).
