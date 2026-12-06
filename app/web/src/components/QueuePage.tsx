import { useEffect, useState } from 'react';
import { Explained, Page, api, money } from '../api';
import { LabelTag, PaymentView } from './PaymentView';
import { ScoreBar } from './ScoreBar';

type Sort = 'score' | 'time' | 'amount';
const LIMIT = 50;

/** Review queue: payments on the left (highest risk first), the selected payment on the right. */
export function QueuePage({ selected, onSelect, threshold }: {
  selected: number | null; onSelect: (id: number) => void; threshold: number;
}) {
  const [flaggedOnly, setFlaggedOnly] = useState(true);
  const [label, setLabel] = useState('');
  const [q, setQ] = useState('');
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState<Sort>('score');
  const [order, setOrder] = useState<'asc' | 'desc'>('desc');
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<Page | null>(null);
  const [err, setErr] = useState('');

  useEffect(() => {
    let live = true;
    api.list({ sort, order, flagged: flaggedOnly ? true : undefined, label: label || undefined, q: query || undefined, offset, limit: LIMIT })
      .then((p) => { if (live) { setPage(p); setErr(''); } })
      .catch((e: Error) => live && setErr(e.message));
    return () => { live = false; };
  }, [flaggedOnly, label, query, sort, order, offset]);

  const sortBy = (s: Sort) => {
    if (s === sort) setOrder(order === 'desc' ? 'asc' : 'desc');
    else { setSort(s); setOrder('desc'); }
    setOffset(0);
  };
  const arrow = (s: Sort) => (s === sort ? (order === 'desc' ? ' ▼' : ' ▲') : '');
  const ariaSort = (s: Sort) => (s === sort ? (order === 'desc' ? 'descending' : 'ascending') : 'none');

  return (
    <div className="split">
      <div className="pane list">
        <form className="filters" onSubmit={(e) => { e.preventDefault(); setQuery(q); setOffset(0); }}>
          <div className="seg" role="group" aria-label="Which payments">
            <button type="button" aria-pressed={flaggedOnly} onClick={() => { setFlaggedOnly(true); setOffset(0); }}>Needs review</button>
            <button type="button" aria-pressed={!flaggedOnly} onClick={() => { setFlaggedOnly(false); setOffset(0); }}>All payments</button>
          </div>
          <select className="field" value={label} aria-label="Known label" onChange={(e) => { setLabel(e.target.value); setOffset(0); }}>
            <option value="">Any label</option>
            <option value="fraud">Confirmed fraud</option>
            <option value="benign">Confirmed benign</option>
            <option value="unknown">No label</option>
          </select>
          <input className="field" style={{ width: 210 }} value={q} onChange={(e) => setQ(e.target.value)}
                 placeholder="Card, merchant, location or type" aria-label="Search by card, merchant, location or type" />
          <button className="btn" type="submit">Search</button>
          {page && <span className="count">{page.total.toLocaleString('en-IN')} payments</span>}
        </form>

        {err && <div className="error" style={{ margin: 16 }}>Could not load payments: {err}</div>}
        <table className="queue">
          <thead>
            <tr>
              <th aria-sort={ariaSort('time')}><button onClick={() => sortBy('time')}>Payment{arrow('time')}</button></th>
              <th>Card</th>
              <th>Merchant</th>
              <th className="num" aria-sort={ariaSort('amount')}><button onClick={() => sortBy('amount')}>Amount{arrow('amount')}</button></th>
              <th aria-sort={ariaSort('score')}><button onClick={() => sortBy('score')}>Fraud score{arrow('score')}</button></th>
              <th>Label</th>
            </tr>
          </thead>
          <tbody>
            {page?.items.map((r) => (
              <tr key={r.id} aria-selected={r.id === selected} tabIndex={0}
                  onClick={() => onSelect(r.id)} onKeyDown={(e) => e.key === 'Enter' && onSelect(r.id)}>
                <td>{r.id}</td>
                <td>{r.card}</td>
                <td>{r.merchant}</td>
                <td className="num">{money(r.amount)}</td>
                <td><ScoreBar score={r.score} threshold={threshold} /></td>
                <td><LabelTag label={r.label} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        {page && page.total === 0 && (
          <div className="empty">
            <h2>No payments match</h2>
            <p className="muted">Clear the search or choose “All payments”. Search needs an exact card, merchant, location or type, for example S10085 or T1008.</p>
          </div>
        )}
        {page && page.total > LIMIT && (
          <div className="pager">
            <span className="muted small">{offset + 1}–{Math.min(offset + LIMIT, page.total)} of {page.total.toLocaleString('en-IN')}</span>
            <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - LIMIT))}>Previous</button>
            <button className="btn" disabled={offset + LIMIT >= page.total} onClick={() => setOffset(offset + LIMIT)}>Next</button>
          </div>
        )}
      </div>
      <div className="pane detail"><Detail id={selected} onOpen={onSelect} /></div>
    </div>
  );
}

function Detail({ id, onOpen }: { id: number | null; onOpen: (id: number) => void }) {
  const [p, setP] = useState<Explained | null>(null);
  const [err, setErr] = useState('');
  useEffect(() => {
    if (id === null) return;
    let live = true;
    api.transaction(id).then((x) => { if (live) { setP(x); setErr(''); } }).catch((e: Error) => live && setErr(e.message));
    return () => { live = false; };
  }, [id]);
  if (id === null) {
    return (
      <div className="empty">
        <h2>Select a payment</h2>
        <p className="muted">Choose a payment from the list to see its fraud score and the earlier payments that shaped it. The list starts with the highest scores.</p>
      </div>
    );
  }
  if (err) return <div className="error">Could not load payment {id}: {err}</div>;
  if (!p || p.id !== id) return <p className="muted">Loading payment {id}…</p>;
  return <PaymentView p={p} onOpen={onOpen} />;
}
