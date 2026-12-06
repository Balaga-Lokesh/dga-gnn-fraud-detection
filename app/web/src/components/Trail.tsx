import { Explained, Neighbour, RELATION_TEXT, Relation, pct } from '../api';

const RELS: Relation[] = ['same_card', 'same_merchant', 'same_location', 'same_type'];
const W = 680, LANE = 82, TOP = 34, X0 = 168, X1 = 612, MAXGAP = 80000;

/** Horizontal position of a payment made `gap` payments before this one (log scale, shared by all lanes). */
const xOf = (gap: number) => X1 - 26 - (Math.log10(Math.max(gap, 1)) / Math.log10(MAXGAP)) * (X1 - 26 - X0 - 20);

/**
 * The payment trail: the earlier payments the model links this one to, one lane per relation.
 * Lane thickness = share of the model's attention on that relation. Node colour = the neighbour's group.
 */
export function Trail({ p, onOpen }: { p: Explained; onOpen?: (id: number) => void }) {
  const H = TOP + RELS.length * LANE + 34;
  const value: Record<Relation, string> = { same_card: p.card, same_merchant: p.merchant, same_location: p.location, same_type: p.type };
  const flag = p.flagged;
  return (
    <svg className="trail" viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Earlier payments linked to this payment">
      <text x={X1 + 8} y={18} fontSize={13} fill="#5A6478" textAnchor="middle">this payment</text>
      <rect x={X1} y={TOP + 14} width={16} height={RELS.length * LANE - 28} rx={8} fill={flag ? '#C62839' : '#0F1B35'} />
      {RELS.map((r, i) => {
        const y = TOP + i * LANE + LANE / 2;
        const w = p.attention_by_relation[r] ?? 0;
        const nbs = p.neighbours[r] ?? [];
        return (
          <g key={r}>
            <text x={0} y={y - 4} fontSize={14.5} fontWeight={600} fill="#0F1B35">{RELATION_TEXT[r]}</text>
            <text x={0} y={y + 14} fontSize={13} fill="#5A6478">{value[r]}, attention {pct(w)}</text>
            <line x1={X0} x2={X1} y1={y} y2={y} stroke="#C9D3E3" strokeWidth={2 + w * 26} strokeLinecap="round" />
            {nbs.length === 0 && (
              <text x={(X0 + X1) / 2} y={y - 12} fontSize={13} fill="#8C96A9" textAnchor="middle">no earlier payment shares this</text>
            )}
            {spread(nbs, p.time).map(({ n, x }, j) => <Node key={n.id} n={n} x={x} y={y} above={j % 2 === 0} onOpen={onOpen} />)}
          </g>
        );
      })}
      {[1, 10, 100, 1000, 10000].map((g) => (
        <g key={g}>
          <line x1={xOf(g)} x2={xOf(g)} y1={H - 30} y2={H - 24} stroke="#8C96A9" />
          <text x={xOf(g)} y={H - 10} fontSize={12} fill="#8C96A9" textAnchor="middle">{g.toLocaleString('en-IN')}</text>
        </g>
      ))}
      <text x={X0 - 8} y={H - 10} fontSize={12} fill="#8C96A9" textAnchor="end">payments earlier</text>
    </svg>
  );
}

/** Most recent first; payments only a few steps apart are pushed left so their circles never overlap. */
function spread(nbs: Neighbour[], now: number) {
  const out: { n: Neighbour; x: number }[] = [];
  [...nbs].sort((a, b) => b.time - a.time).forEach((n, i) => {
    const x = xOf(now - n.time);
    out.push({ n, x: i === 0 ? x : Math.min(x, out[i - 1].x - 28) });
  });
  return out;
}

function Node({ n, x, y, above, onOpen }: { n: Neighbour; x: number; y: number; above: boolean; onOpen?: (id: number) => void }) {
  const fraudish = n.group === 'fraud-looking';
  const open = () => onOpen?.(n.id);
  return (
    <g
      tabIndex={onOpen ? 0 : undefined} role={onOpen ? 'button' : undefined} style={{ cursor: onOpen ? 'pointer' : 'default' }}
      onClick={open} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } }}
      aria-label={`Payment ${n.id}, ${n.group}, score ${pct(n.score)}`}
    >
      <title>{`Payment ${n.id}: ${n.group}, score ${pct(n.score)}, amount ${n.amount}, label ${n.label}`}</title>
      <circle cx={x} cy={y} r={11} fill={fraudish ? '#C62839' : '#FFFFFF'} stroke={fraudish ? '#C62839' : '#34568F'} strokeWidth={2.5} />
      {n.label === 'fraud' && <circle cx={x} cy={y} r={4} fill="#FFFFFF" />}
      <text x={x} y={above ? y - 18 : y + 29} fontSize={12.5} fill={fraudish ? '#C62839' : '#34568F'} textAnchor="middle" fontWeight={600}>
        {pct(n.score)}
      </text>
    </g>
  );
}
