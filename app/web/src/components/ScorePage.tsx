import { FormEvent, useEffect, useState } from 'react';
import { Explained, Options, api } from '../api';
import { PaymentView } from './PaymentView';

/** Score a payment that has not happened in the data yet. Nothing is saved. */
export function ScorePage({ onOpen }: { onOpen: (id: number) => void }) {
  const [opts, setOpts] = useState<Options | null>(null);
  const [form, setForm] = useState({ card: 'S10085', merchant: 'T1008', amount: '250', location: 'L100', type: 'TP105' });
  const [result, setResult] = useState<Explained | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');

  useEffect(() => { api.options().then(setOpts).catch((e: Error) => setErr(e.message)); }, []);

  const set = (k: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [k]: e.target.value });
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const amount = Number(form.amount);
    if (!Number.isFinite(amount) || amount < 0) { setErr('Enter the amount as a number of 0 or more, for example 250.'); return; }
    setBusy(true); setErr('');
    try { setResult(await api.score({ ...form, amount })); }
    catch (x) { setErr((x as Error).message); }
    finally { setBusy(false); }
  };

  return (
    <div className="page">
      <h1>Score a payment</h1>
      <p className="intro">
        Enter a payment as if it happened right now. The model links it to the latest payments with the same card,
        merchant, location and type, computes the same 121 features it was trained on, and scores it. Nothing is saved
        and the model is not retrained.
      </p>
      <div className="two">
        <form className="pay" onSubmit={submit}>
          <label>Card<span>An existing card links to its history; a new one starts without history</span>
            <input className="field" list="cards" value={form.card} onChange={set('card')} required maxLength={40} />
          </label>
          <label>Merchant
            <input className="field" list="merchants" value={form.merchant} onChange={set('merchant')} required maxLength={40} />
          </label>
          <label>Amount
            <input className="field" inputMode="decimal" value={form.amount} onChange={set('amount')} required />
          </label>
          <label>Location
            <input className="field" list="locations" value={form.location} onChange={set('location')} required maxLength={40} />
          </label>
          <label>Type
            <input className="field" list="types" value={form.type} onChange={set('type')} required maxLength={40} />
          </label>
          <button className="btn primary" type="submit" disabled={busy}>{busy ? 'Scoring…' : 'Score payment'}</button>
          {err && <div className="error">{err}</div>}
          <datalist id="cards">{opts?.example_cards.map((v) => <option key={v} value={v} />)}</datalist>
          <datalist id="merchants">{opts?.merchants.map((v) => <option key={v} value={v} />)}</datalist>
          <datalist id="locations">{opts?.locations.map((v) => <option key={v} value={v} />)}</datalist>
          <datalist id="types">{opts?.types.map((v) => <option key={v} value={v} />)}</datalist>
        </form>
        <div>
          {result ? <PaymentView p={result} onOpen={onOpen} /> : (
            <div className="empty" style={{ padding: '10px 0' }}>
              <h2>No payment scored yet</h2>
              <p className="muted">Fill in the form and select “Score payment”. Try the same card with a much larger amount, or a merchant that has recently seen fraud, and compare the scores.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
