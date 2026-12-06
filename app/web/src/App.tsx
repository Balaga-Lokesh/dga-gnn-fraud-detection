import { useEffect, useState } from 'react';
import { Summary, api } from './api';
import { ModelPage } from './components/ModelPage';
import { QueuePage } from './components/QueuePage';
import { ScorePage } from './components/ScorePage';

type Route = { view: 'queue'; id: number | null } | { view: 'score' } | { view: 'model' };

function parse(hash: string): Route {
  const [, view, id] = hash.replace(/^#/, '').split('/');
  if (view === 'score') return { view: 'score' };
  if (view === 'model') return { view: 'model' };
  const n = Number(id);
  return { view: 'queue', id: id !== undefined && Number.isInteger(n) ? n : null };
}

export default function App() {
  const [route, setRoute] = useState<Route>(() => parse(location.hash));
  const [summary, setSummary] = useState<Summary | null>(null);
  const [err, setErr] = useState('');

  useEffect(() => {
    const on = () => setRoute(parse(location.hash));
    addEventListener('hashchange', on);
    return () => removeEventListener('hashchange', on);
  }, []);
  useEffect(() => { api.summary().then(setSummary).catch((e: Error) => setErr(e.message)); }, []);

  const open = (id: number) => { location.hash = `/queue/${id}`; };
  const link = (view: Route['view'], label: string) => (
    <a href={`#/${view}`} aria-current={route.view === view ? 'page' : undefined}>{label}</a>
  );

  return (
    <>
      <header className="top">
        <div className="brand">
          <svg width="22" height="22" viewBox="0 0 32 32" aria-hidden="true">
            <circle cx="16" cy="16" r="14" fill="none" stroke="#fff" strokeWidth="2" />
            <circle cx="16" cy="16" r="5" fill="#C62839" />
          </svg>
          <span className="brand-name">Card fraud review</span>
        </div>
        <nav className="nav" aria-label="Main">
          {link('queue', 'Review queue')}
          {link('score', 'Score a payment')}
          {link('model', 'About the model')}
        </nav>
        {summary && <span className="meta">{summary.flagged.toLocaleString('en-IN')} of {summary.transactions.toLocaleString('en-IN')} payments need review</span>}
      </header>
      <main>
        {err && (
          <div className="page"><div className="error">
            The scoring service is not reachable ({err}). Start it with <b>uvicorn app.api.main:app --port 8000</b> from the project folder, then reload this page.
          </div></div>
        )}
        {!err && route.view === 'queue' && <QueuePage selected={route.id} onSelect={open} threshold={summary?.threshold ?? 0.5} />}
        {!err && route.view === 'score' && <ScorePage onOpen={open} />}
        {!err && route.view === 'model' && <ModelPage summary={summary} />}
      </main>
    </>
  );
}
