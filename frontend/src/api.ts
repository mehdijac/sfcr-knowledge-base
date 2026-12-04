// Typed client for the FastAPI backend (/api, proxied by Vite in dev).

export type Box = [number, number, number, number, number] // page, x0, y0, x1, y1 (PDF points)

export interface DocumentInfo {
  id: string
  insurer: string
  entity: string
  fiscal_year: number | null
  n_pages: number
  ocr_pages: number
  chunks: number
}

export interface Source {
  sid: string
  kind: 'fact' | 'chunk'
  doc_id: string
  entity: string
  fiscal_year: number | null
  section: string | null
  page_start: number
  page_end: number
  boxes: Box[]
  text: string
  chunk_id: string | null
  score: number | null
}

export interface Citation {
  sid: string
  valid: boolean
  doc_id: string | null
  page: number | null
}

export interface AnswerResult {
  question: string
  answer: string
  provider: string
  sources: Source[]
  citations: Citation[]
  checks: {
    n_citations?: number
    invalid_citations?: string[]
    unsupported_numbers?: string[]
    uncited_sentences_with_numbers?: string[]
    grounded?: boolean
  }
  filters: { doc_ids: string[] | null; years: number[]; metrics: string[] }
  timings: { retrieve_s?: number; generate_s?: number }
  status: 'done' | 'pending'
  request_id: string | null
}

export interface Provider {
  id: string
  label: string
  available: boolean
}

export interface Fact {
  id: string
  doc_id: string
  entity: string
  fiscal_year: number
  metric: string
  value: number
  unit: 'EUR' | 'ratio'
  raw: string
  page: number
  box: [number, number, number, number]
  chunk_id: string
}

export interface GraphData {
  nodes: { id: string; type: string; label: string; props: Record<string, unknown> }[]
  edges: { src: string; rel: string; dst: string }[]
}

export interface RunRow {
  stage: string
  doc_id?: string
  seconds: number
  metrics: Record<string, number | string | null>
  started_at: string
}

export interface MetricsData {
  per_document: RunRow[]
  history: RunRow[]
  evals: Record<string, { summary: Record<string, unknown>; rows?: unknown[]; pages?: unknown[] }>
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  documents: () => fetch('/api/documents').then(json<DocumentInfo[]>),
  providers: () => fetch('/api/llm/providers').then(json<Provider[]>),
  facts: () => fetch('/api/facts').then(json<Fact[]>),
  graph: (docId?: string) =>
    fetch(`/api/graph${docId ? `?doc_id=${encodeURIComponent(docId)}` : ''}`).then(json<GraphData>),
  metrics: () => fetch('/api/metrics').then(json<MetricsData>),
  page: (docId: string, page: number) =>
    fetch(`/api/documents/${docId}/pages/${page}`).then(
      json<{ width: number; height: number; method: string; text: string }>,
    ),
  ask: (question: string, llm: string, k = 8) =>
    fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, llm, k }),
    }).then(json<AnswerResult>),
  askStatus: (rid: string) => fetch(`/api/ask/${rid}`).then(json<AnswerResult>),
  pageImageUrl: (docId: string, page: number, dpi = 110) => `/api/documents/${docId}/pages/${page}/image?dpi=${dpi}`,
}

export const METRIC_LABELS: Record<string, string> = {
  solvency_ratio: 'Ratio de solvabilité',
  mcr_ratio: 'Couverture MCR',
  eligible_own_funds_scr: 'Fonds propres éligibles',
  scr: 'SCR',
  mcr: 'MCR',
}

/** Same convention as the backend (kb/build.py format_value): exact M€, French separators. */
export function formatValue(value: number, unit: string): string {
  const fr = (x: number) => x.toLocaleString('fr-FR', { maximumFractionDigits: Math.abs(x - Math.round(x)) < 0.05 ? 0 : 1 })
  if (unit === 'ratio') return `${fr(value * 100)} %`
  return `${fr(value / 1e6)} M€`
}
