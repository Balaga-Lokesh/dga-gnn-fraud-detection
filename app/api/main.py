"""Fraud analyst API: FastAPI around src/serving.py.

    uvicorn app.api.main:app --reload --port 8000      (from the project root, venv active)
    -> http://localhost:8000/docs  for the interactive API docs

If app/web/dist exists (the built React site), it is served at / as well, so one process serves the
whole product. Set ALLOWED_ORIGINS (comma-separated) to let a separately hosted frontend call the API.
"""
import os
import sys
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from serving import FraudScorer, SPLIT_NAMES  # noqa: E402

scorer = FraudScorer(art=os.environ.get('ARTIFACTS', os.path.join(ROOT, 'app', 'artifacts')))
app = FastAPI(title='Card fraud analyst API', version='1.0',
              description='DGA-GNN trained on S-FFSD credit-card payments: scores and explanations.')
app.add_middleware(CORSMiddleware, allow_methods=['GET', 'POST'], allow_headers=['*'],
                   allow_origins=[o for o in os.environ.get('ALLOWED_ORIGINS', 'http://localhost:5173').split(',') if o])

LABELS = {'fraud': 1, 'benign': 0, 'unknown': -1}


class Payment(BaseModel):
    card: str = Field(..., min_length=1, max_length=40, examples=['S10085'])
    merchant: str = Field(..., min_length=1, max_length=40, examples=['T1008'])
    amount: float = Field(..., ge=0, le=1e7, examples=[250.0])
    location: str = Field(..., min_length=1, max_length=40, examples=['L100'])
    type: str = Field(..., min_length=1, max_length=40, examples=['TP105'])


@app.get('/api/health')
def health():
    return {'status': 'ok', 'transactions': scorer.N}


@app.get('/api/summary')
def summary():
    return scorer.summary()


@app.get('/api/score-distribution')
def score_distribution(bins: int = Query(20, ge=5, le=50)):
    """Histogram of model scores on the test payments, split by true label."""
    tst = scorer.split == 2
    edges = np.linspace(0, 1, bins + 1)
    out = {name: np.histogram(scorer.score[tst & (scorer.y == v)], edges)[0].tolist()
           for name, v in (('fraud', 1), ('benign', 0))}
    return {'edges': edges.round(3).tolist(), **out, 'threshold': round(scorer.threshold, 4)}


@app.get('/api/options')
def options():
    """Known merchants, locations and types (for the new-payment form) and a few example cards."""
    df = scorer.df
    top = lambda c: df[c].value_counts().index.tolist()
    return {'merchants': top('Target'), 'locations': top('Location'), 'types': top('Type'),
            'example_cards': df.Source.value_counts().index[:50].tolist()}


@app.get('/api/transactions')
def transactions(sort: Literal['score', 'time', 'amount'] = 'score', order: Literal['asc', 'desc'] = 'desc',
                 flagged: Optional[bool] = None, label: Optional[Literal['fraud', 'benign', 'unknown']] = None,
                 split: Optional[Literal['train', 'validation', 'test', 'unlabelled']] = None,
                 q: Optional[str] = Query(None, max_length=40, description='card, merchant, location or type'),
                 offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=200)):
    df = scorer.df
    keep = np.ones(scorer.N, dtype=bool)
    if flagged is not None:
        keep &= (scorer.score >= scorer.threshold) == flagged
    if label is not None:
        keep &= scorer.y == LABELS[label]
    if split is not None:
        keep &= scorer.split == SPLIT_NAMES.index(split)
    if q:
        q = q.strip().upper()
        keep &= (df.Source.eq(q) | df.Target.eq(q) | df.Location.eq(q) | df.Type.eq(q)).to_numpy()
    idx = np.where(keep)[0]
    key = {'score': scorer.score, 'time': df.Time.to_numpy(), 'amount': df.Amount.to_numpy()}[sort][idx]
    idx = idx[np.argsort(key, kind='stable')]
    if order == 'desc':
        idx = idx[::-1]
    page = idx[offset:offset + limit]
    rows = [dict(id=int(i), time=int(df.at[i, 'Time']), card=df.at[i, 'Source'], merchant=df.at[i, 'Target'],
                 amount=float(df.at[i, 'Amount']), location=df.at[i, 'Location'], type=df.at[i, 'Type'],
                 score=round(float(scorer.score[i]), 4), flagged=bool(scorer.score[i] >= scorer.threshold),
                 label=scorer._label(i), split=SPLIT_NAMES[scorer.split[i]]) for i in page]
    return {'total': int(len(idx)), 'offset': offset, 'limit': limit, 'items': rows}


@app.get('/api/transactions/{tid}')
def transaction(tid: int):
    try:
        return scorer.transaction(tid)
    except KeyError:
        raise HTTPException(404, f'No transaction {tid}; ids run from 0 to {scorer.N - 1}')


@app.post('/api/score')
def score(p: Payment):
    """Score a new payment made after the stored history. Nothing is stored or retrained."""
    return scorer.score_new(p.card.strip().upper(), p.merchant.strip().upper(), p.amount,
                            p.location.strip().upper(), p.type.strip().upper())


DIST = os.path.join(ROOT, 'app', 'web', 'dist')
if os.path.isdir(DIST):
    app.mount('/assets', StaticFiles(directory=os.path.join(DIST, 'assets')), name='assets')

    @app.get('/{path:path}', include_in_schema=False)
    def spa(path: str):
        f = os.path.realpath(os.path.join(DIST, path))
        inside = f.startswith(os.path.realpath(DIST) + os.sep)   # never serve files outside dist/
        return FileResponse(f if inside and os.path.isfile(f) else os.path.join(DIST, 'index.html'))
