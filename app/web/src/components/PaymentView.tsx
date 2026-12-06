import { Explained, Group, RELATION_TEXT, Relation, money, pct } from '../api';
import { BigScore } from './ScoreBar';
import { Trail } from './Trail';

const RELS: Relation[] = ['same_card', 'same_merchant', 'same_location', 'same_type'];
const GROUPS: Group[] = ['all', 'benign-looking', 'fraud-looking'];
const GROUP_TEXT: Record<Group, string> = { all: 'All', 'benign-looking': 'Benign-looking', 'fraud-looking': 'Fraud-looking' };

export function LabelTag({ label }: { label: Explained['label'] }) {
  const text = { fraud: 'Confirmed fraud', benign: 'Confirmed benign', unknown: 'No label' }[label];
  return <span className={`tag ${label}`}>{text}</span>;
}

/** Everything about one payment: score, decision, the payment trail and the attention behind it. */
export function PaymentView({ p, onOpen }: { p: Explained; onOpen?: (id: number) => void }) {
  const maxW = Math.max(...p.attention.map((a) => a.weight));
  const cell = (r: Relation, g: Group) => p.attention.find((a) => a.relation === r && a.group === g);
  const w = (r: Relation, g: Group) => cell(r, g)?.weight ?? 0;
  const empty = (r: Relation, g: Group) => g !== 'all' && cell(r, g)?.payments === 0;
  const anyNeighbour = RELS.some((r) => p.neighbours[r]?.length);
  return (
    <article>
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, flexWrap: 'wrap' }}>
        <h1>{p.id === null ? 'New payment' : `Payment ${p.id}`}</h1>
        <LabelTag label={p.label} />
        {p.id !== null && <span className="muted small">{p.split === 'unlabelled' ? 'not in any data split' : `${p.split} set`}</span>}
      </div>
      <div className="facts">
        <div><span>Amount</span><b>{money(p.amount)}</b></div>
        <div><span>Card</span><b>{p.card}</b></div>
        <div><span>Merchant</span><b>{p.merchant}</b></div>
        <div><span>Location</span><b>{p.location}</b></div>
        <div><span>Type</span><b>{p.type}</b></div>
        <div><span>Position in history</span><b>{p.time.toLocaleString('en-IN')}</b></div>
      </div>

      <BigScore score={p.score} threshold={p.threshold} />
      <div className={`verdict${p.flagged ? ' flag' : ''}`}>
        <b>{p.flagged ? 'Send for review.' : 'No review needed.'}</b>{' '}
        {p.flagged
          ? `The score is above the review threshold of ${pct(p.threshold)}.`
          : `The score is below the review threshold of ${pct(p.threshold)}.`}{' '}
        {p.reason}
      </div>

      <section className="block">
        <h3>Earlier payments the model looked at</h3>
        <p className="muted">
          For each shared detail, the model reads the two payments just before this one. Red circles are payments the model
          currently thinks look fraudulent; a white dot inside marks confirmed fraud. Thicker lanes got more of the model’s attention.
          {onOpen && ' Select a circle to open that payment.'}
        </p>
        <Trail p={p} onOpen={onOpen} />
      </section>

      <section className="block">
        <h3>Where the attention went</h3>
        <p className="muted">
          The model builds 12 summaries (4 shared details, each from all, benign-looking and fraud-looking earlier payments)
          and weighs them. The weights add up to 100%. The “All” summary also contains the payment’s own details, so a shared
          detail can get attention even when no earlier payment shares it.
        </p>
        <table className="attn">
          <thead><tr><th>Shared detail</th>{GROUPS.map((g) => <th key={g}>{GROUP_TEXT[g]}</th>)}<th className="num">Total</th></tr></thead>
          <tbody>
            {RELS.map((r) => (
              <tr key={r}>
                <td>{RELATION_TEXT[r]}</td>
                {GROUPS.map((g) => (
                  <td key={g} className={empty(r, g) ? 'emptycell' : undefined}
                      title={empty(r, g) ? 'No earlier payment is in this group: the summary is empty' : undefined}>
                    <span className={`wbar${g === 'fraud-looking' ? ' fraudish' : ''}`}>
                      <i style={{ width: `${(w(r, g) / maxW) * 70}px` }} />{pct(w(r, g))}{empty(r, g) && '*'}
                    </span>
                  </td>
                ))}
                <td className="num">{pct(p.attention_by_relation[r])}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {p.attention.some((a) => a.group !== 'all' && a.payments === 0) && (
          <p className="muted small" style={{ marginTop: 8 }}>
            * Empty summary: no earlier payment is in this group. The model still gives it weight, because having nothing
            to compare with is itself a signal it has learned to use. Empty summaries are left out of the reason above.
          </p>
        )}
      </section>

      {anyNeighbour && (
        <section className="block">
          <h3>Linked payments</h3>
          <ul className="nbrs">
            {RELS.flatMap((r) => (p.neighbours[r] ?? []).map((n) => (
              <li key={`${r}-${n.id}`}>
                <span className="muted small">{RELATION_TEXT[r]}</span>
                <span>
                  {onOpen ? <button className="link" onClick={() => onOpen(n.id)}>Payment {n.id}</button> : `Payment ${n.id}`}
                  <span className="muted small">{`, ${money(n.amount)} at ${n.merchant}, ${(p.time - n.time).toLocaleString('en-IN')} payments earlier`}</span>
                </span>
                <span className={n.group === 'fraud-looking' ? 'fraud-text' : 'muted'}>{pct(n.score)}</span>
                <LabelTag label={n.label} />
              </li>
            )))}
          </ul>
        </section>
      )}
    </article>
  );
}
