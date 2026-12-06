import { useEffect, useState } from 'react';
import { Distribution, Summary, api, pct } from '../api';

// 5-seed test results on S-FFSD (GTAN's test set), from experiments/ and docs chapter 13.
const RESULTS: { name: string; auc: string; ap: string; kind?: 'ours' | 'published' }[] = [
  { name: 'GTAN (published, AAAI 2023)', auc: '82.86', ap: '65.85', kind: 'published' },
  { name: 'RGTAN (published)', auc: '84.61', ap: '69.39', kind: 'published' },
  { name: 'Random forest', auc: '85.32', ap: '67.14' },
  { name: 'MLP with binned features', auc: '86.22', ap: '69.43' },
  { name: 'GCN', auc: '86.94', ap: '70.77' },
  { name: 'GraphSAGE', auc: '87.19', ap: '71.08' },
  { name: 'DGA-GNN, this model', auc: '90.46', ap: '75.30', kind: 'ours' },
];

export function ModelPage({ summary }: { summary: Summary | null }) {
  const [dist, setDist] = useState<Distribution | null>(null);
  useEffect(() => { api.distribution().then(setDist).catch(() => setDist(null)); }, []);
  return (
    <div className="page">
      <h1>About the model</h1>
      <p className="intro">
        A graph neural network (DGA-GNN, AAAI 2024) trained on S-FFSD, a public, simulated credit-card dataset. Each payment is
        linked to the two previous payments with the same card, merchant, location or type, and is scored from its own
        features plus those links. Payments scoring above the review threshold are sent for review.
      </p>
      <div className="two" style={{ gridTemplateColumns: '1fr 1fr' }}>
        <section>
          <h2>How it compares</h2>
          <p className="muted small" style={{ marginTop: 6 }}>Test payments never seen in training. Mean of 5 training runs; higher is better.</p>
          <table className="results">
            <thead><tr><th>Model</th><th className="num">AUC</th><th className="num">Average precision</th></tr></thead>
            <tbody>
              {RESULTS.map((r) => (
                <tr key={r.name} className={r.kind ?? ''}><td>{r.name}</td><td className="num">{r.auc}</td><td className="num">{r.ap}</td></tr>
              ))}
            </tbody>
          </table>
          {summary && (
            <p className="small muted" style={{ marginTop: 14 }}>
              This app serves one of the 5 runs (seed {summary.model.seed}, chosen by validation score): test AUC {pct(summary.model.test.auc)},
              average precision {pct(summary.model.test.ap)}. Settings: {summary.model.k} bins per feature, grouping threshold {summary.model.z}.
            </p>
          )}
        </section>
        <section>
          <h2>Scores on test payments</h2>
          <p className="muted small" style={{ marginTop: 6 }}>
            Share of each group of test payments in each score range. Fraud should sit to the right of the line, benign to the left.
          </p>
          {dist ? <Histogram d={dist} /> : <p className="muted">Loading…</p>}
        </section>
      </div>
      {summary && (
        <section style={{ marginTop: 34 }}>
          <h2>The data</h2>
          <table className="results" style={{ maxWidth: 620 }}>
            <tbody>
              <tr><td>Payments</td><td className="num">{summary.transactions.toLocaleString('en-IN')}</td></tr>
              <tr><td>Labelled as fraud / total labelled</td><td className="num">{summary.fraud.toLocaleString('en-IN')} / {summary.labelled.toLocaleString('en-IN')}</td></tr>
              <tr><td>Without a label (still used as links)</td><td className="num">{summary.unlabelled.toLocaleString('en-IN')}</td></tr>
              <tr><td>Cards / merchants</td><td className="num">{summary.cards.toLocaleString('en-IN')} / {summary.merchants.toLocaleString('en-IN')}</td></tr>
              <tr><td>Payments above the review threshold ({pct(summary.threshold)})</td><td className="num">{summary.flagged.toLocaleString('en-IN')}</td></tr>
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
}

function Histogram({ d }: { d: Distribution }) {
  const W = 520, H = 230, L = 40, R = 24, B = 34, n = d.fraud.length;
  const tf = d.fraud.reduce((a, b) => a + b, 0) || 1, tb = d.benign.reduce((a, b) => a + b, 0) || 1;
  const f = d.fraud.map((v) => v / tf), b = d.benign.map((v) => v / tb);
  const max = Math.max(...f, ...b);
  const bw = (W - L - R) / n, y = (v: number) => (H - B) - (v / max) * (H - B - 10);
  return (
    <>
      <svg className="hist" viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', marginTop: 10 }} role="img"
           aria-label="Histogram of test scores for fraud and benign payments">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <text x={L + t * (W - L - R)} y={H - 12} fontSize={12} fill="#8C96A9" textAnchor="middle">{pct(t)}</text>
          </g>
        ))}
        {b.map((v, i) => <rect key={`b${i}`} x={L + i * bw + 1} y={y(v)} width={bw / 2 - 1} height={(H - B) - y(v)} fill="#34568F" />)}
        {f.map((v, i) => <rect key={`f${i}`} x={L + i * bw + bw / 2} y={y(v)} width={bw / 2 - 1} height={(H - B) - y(v)} fill="#C62839" />)}
        <line x1={L} x2={W - R} y1={H - B} y2={H - B} stroke="#0F1B35" />
        <line x1={L + d.threshold * (W - L - R)} x2={L + d.threshold * (W - L - R)} y1={6} y2={H - B} stroke="#0F1B35" strokeDasharray="4 4" />
        <text x={L + d.threshold * (W - L - R) + 6} y={18} fontSize={12} fill="#0F1B35">review threshold</text>
        <text x={L - 6} y={H - B} fontSize={12} fill="#8C96A9" textAnchor="end">0</text>
      </svg>
      <div className="legend"><span><i style={{ background: '#C62839' }} />Confirmed fraud</span><span><i style={{ background: '#34568F' }} />Confirmed benign</span></div>
    </>
  );
}
