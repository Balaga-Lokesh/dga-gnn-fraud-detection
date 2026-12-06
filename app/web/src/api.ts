// Typed calls to the FastAPI backend (app/api/main.py). Same origin in production, proxied by Vite in development.

export type Label = 'fraud' | 'benign' | 'unknown';
export type Group = 'all' | 'benign-looking' | 'fraud-looking';
export type Relation = 'same_card' | 'same_merchant' | 'same_location' | 'same_type';

export interface Row {
  id: number; time: number; card: string; merchant: string; amount: number;
  location: string; type: string; score: number; flagged: boolean; label: Label; split: string;
}

export interface Neighbour {
  id: number; score: number; group: Exclude<Group, 'all'>; label: Label;
  card: string; merchant: string; amount: number; time: number;
}

export interface Explained {
  id: number | null; time: number; card: string; merchant: string; amount: number;
  location: string; type: string; label: Label; split: string;
  score: number; flagged: boolean; threshold: number; risk: 'low' | 'medium' | 'high'; reason: string;
  attention: { relation: Relation; group: Group; weight: number; payments: number }[];
  attention_by_relation: Record<Relation, number>;
  neighbours: Record<Relation, Neighbour[]>;
}

export interface Summary {
  transactions: number; labelled: number; fraud: number; unlabelled: number; cards: number;
  merchants: number; flagged: number; threshold: number; test_payments: number; load_seconds: number;
  model: { run: string; seed: number; k: number; z: number;
           test: Record<string, number>; five_seed_test: Record<string, number> };
}

export interface Distribution { edges: number[]; fraud: number[]; benign: number[]; threshold: number }
export interface Options { merchants: string[]; locations: string[]; types: string[]; example_cards: string[] }
export interface Page { total: number; offset: number; limit: number; items: Row[] }

export interface PaymentInput { card: string; merchant: string; amount: number; location: string; type: string }

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (typeof body.detail === 'string') detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join('; ');
    } catch { /* keep the status text */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  summary: () => call<Summary>('/api/summary'),
  distribution: () => call<Distribution>('/api/score-distribution'),
  options: () => call<Options>('/api/options'),
  transaction: (id: number) => call<Explained>(`/api/transactions/${id}`),
  list: (params: Record<string, string | number | boolean | undefined>) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => { if (v !== undefined && v !== '') q.set(k, String(v)); });
    return call<Page>(`/api/transactions?${q}`);
  },
  score: (p: PaymentInput) => call<Explained>('/api/score', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(p),
  }),
};

export const RELATION_TEXT: Record<Relation, string> = {
  same_card: 'Same card', same_merchant: 'Same merchant', same_location: 'Same location', same_type: 'Same type',
};

export const money = (v: number) =>
  v.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
export const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
