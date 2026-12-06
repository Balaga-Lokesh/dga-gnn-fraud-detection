import { pct } from '../api';

/** Compact score for table rows: bar, threshold tick, value. */
export function ScoreBar({ score, threshold }: { score: number; threshold: number }) {
  const flag = score >= threshold;
  return (
    <span className={`scorebar${flag ? ' flag' : ''}`} title={`Fraud score ${pct(score)}; review threshold ${pct(threshold)}`}>
      <span className="track">
        <span className="fill" style={{ width: `${score * 100}%` }} />
        <span className="tick" style={{ left: `${threshold * 100}%` }} />
      </span>
      <span className="val">{pct(score)}</span>
    </span>
  );
}

/** Large score with the decision threshold marked on the scale. */
export function BigScore({ score, threshold }: { score: number; threshold: number }) {
  const flag = score >= threshold;
  return (
    <div className={`bigscore${flag ? ' flag' : ''}`}>
      <div className="head">
        <strong>{pct(score)}</strong>
        <span className="muted">fraud score</span>
      </div>
      <div className="track" role="img" aria-label={`Fraud score ${pct(score)}, review threshold ${pct(threshold)}`}>
        <span className="fill" style={{ width: `${score * 100}%` }} />
        <span className="tick" style={{ left: `${threshold * 100}%` }} />
        <span className="ticklabel" style={{ left: `${threshold * 100}%` }}>review threshold {pct(threshold)}</span>
      </div>
    </div>
  );
}
