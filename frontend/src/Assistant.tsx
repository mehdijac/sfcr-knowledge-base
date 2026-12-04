import { Fragment, useEffect, useRef, useState } from 'react'
import { api, type AnswerResult, type Provider, type Source } from './api'
import type { ViewTarget } from './PageViewer'

const EXAMPLES = [
  'Quel est le ratio de solvabilité d’AXA SA en 2022 ?',
  'Compare le SCR des assureurs en 2023.',
  'Quels sont les principaux risques de souscription de la MAIF ?',
  'Comment Generali Vie calcule-t-il son SCR : formule standard ou modèle interne ?',
]

function toTarget(s: Source): ViewTarget {
  return { docId: s.doc_id, page: s.page_start, boxes: s.boxes, title: `${s.entity} ${s.fiscal_year ?? ''}` }
}

/** Renders the answer text with [S#] markers turned into clickable source chips. */
function AnswerText({ text, sources, onOpen }: { text: string; sources: Source[]; onOpen: (s: Source) => void }) {
  const byId = new Map(sources.map((s) => [s.sid, s]))
  return (
    <div className="answer-text">
      {text.split('\n').map((line, li) => {
        const isItem = /^\s*[-*•]\s+/.test(line)
        const body = line.replace(/^\s*[-*•]\s+/, '')
        const parts = body.split(/(\[S\d+\])/g)
        const content = parts.map((p, i) => {
          const m = p.match(/^\[(S\d+)\]$/)
          if (!m) return <Fragment key={i}>{p.replace(/\*\*/g, '')}</Fragment>
          const s = byId.get(m[1])
          return s ? (
            <button key={i} className="cite" title={`${s.entity} ${s.fiscal_year} p.${s.page_start}`} onClick={() => onOpen(s)}>
              {m[1]}
            </button>
          ) : (
            <span key={i} className="cite invalid" title="citation invalide">{m[1]}</span>
          )
        })
        if (!line.trim()) return <div key={li} className="spacer" />
        return isItem ? <li key={li}>{content}</li> : <p key={li}>{content}</p>
      })}
    </div>
  )
}

export function Assistant({ onOpen }: { onOpen: (t: ViewTarget) => void }) {
  const [providers, setProviders] = useState<Provider[]>([])
  const [llm, setLlm] = useState('extractive')
  const [question, setQuestion] = useState('')
  const [result, setResult] = useState<AnswerResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const poll = useRef<number | null>(null)

  useEffect(() => {
    // Deep link: ?q=<question>[&llm=<provider>] asks right away.
    const params = new URLSearchParams(window.location.search)
    const linked = params.get('q')
    api.providers().then((ps) => {
      setProviders(ps)
      const wanted = params.get('llm') ?? ps.find((p) => p.id.startsWith('ollama:mistral') && p.available)?.id
      if (wanted) setLlm(wanted)
      if (linked) submit(linked, wanted ?? 'extractive')
    })
    return () => {
      if (poll.current) window.clearInterval(poll.current)
    }
  }, [])

  // Manual provider: the answer is written to a file later; poll until it appears.
  useEffect(() => {
    if (poll.current) window.clearInterval(poll.current)
    if (result?.status === 'pending' && result.request_id) {
      const rid = result.request_id
      poll.current = window.setInterval(async () => {
        const r = await api.askStatus(rid)
        if (r.status === 'done') setResult(r)
      }, 3000)
    }
  }, [result?.status, result?.request_id])

  async function submit(q = question, provider = llm) {
    if (!q.trim()) return
    setQuestion(q)
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const r = await api.ask(q, provider)
      setResult(r)
      const first = r.sources.find((s) => r.citations.some((c) => c.sid === s.sid))
      if (first) onOpen(toTarget(first))
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  const cited = new Set(result?.citations.map((c) => c.sid))
  const checks = result?.checks

  return (
    <div className="assistant">
      <form
        className="ask-form"
        onSubmit={(e) => {
          e.preventDefault()
          submit()
        }}
      >
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Posez une question sur les rapports SFCR…"
          rows={2}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit()
            }
          }}
        />
        <div className="ask-row">
          <select value={llm} onChange={(e) => setLlm(e.target.value)} aria-label="Modèle">
            {providers.map((p) => (
              <option key={p.id} value={p.id} disabled={!p.available}>
                {p.label}
              </option>
            ))}
          </select>
          <button type="submit" disabled={busy || !question.trim()}>
            {busy ? 'Recherche…' : 'Demander'}
          </button>
        </div>
      </form>

      {!result && !busy && (
        <div className="examples">
          {EXAMPLES.map((q) => (
            <button key={q} onClick={() => submit(q)}>
              {q}
            </button>
          ))}
        </div>
      )}

      {error && <div className="error">{error}</div>}

      {result?.status === 'pending' && (
        <div className="pending">
          Réponse manuelle attendue : <code>data/llm_queue/{result.request_id}.answer.md</code>
          <br />
          La page se met à jour automatiquement dès que le fichier est écrit.
        </div>
      )}

      {result?.status === 'done' && (
        <section className="answer">
          <AnswerText text={result.answer} sources={result.sources} onOpen={(s) => onOpen(toTarget(s))} />
          <div className="checks">
            <span className={`tag ${checks?.grounded ? 'ok' : 'warn'}`}>
              {checks?.grounded ? 'Réponse sourcée' : 'À vérifier'}
            </span>
            <span className="tag">{checks?.n_citations ?? 0} citation(s)</span>
            {!!checks?.invalid_citations?.length && (
              <span className="tag warn">citations invalides : {checks.invalid_citations.join(', ')}</span>
            )}
            {!!checks?.unsupported_numbers?.length && (
              <span className="tag warn">chiffres non retrouvés : {checks.unsupported_numbers.join(', ')}</span>
            )}
            <span className="tag muted">
              {result.provider} · recherche {result.timings.retrieve_s ?? '–'} s · génération {result.timings.generate_s ?? '–'} s
            </span>
          </div>
        </section>
      )}

      {result && (
        <section className="sources">
          <h3>Sources ({result.sources.length})</h3>
          {result.sources.map((s) => (
            <button key={s.sid} className={`source ${cited.has(s.sid) ? 'cited' : ''}`} onClick={() => onOpen(toTarget(s))}>
              <div className="source-head">
                <b>{s.sid}</b> {s.entity} {s.fiscal_year} · p.{s.page_start}
                {s.page_end !== s.page_start && `–${s.page_end}`}
                {s.section && ` · ${s.section}`}
                <span className={`tag ${s.kind === 'fact' ? 'ok' : ''}`}>{s.kind === 'fact' ? 'chiffre clé' : 'passage'}</span>
              </div>
              <div className="source-text">{s.text.slice(0, 260)}{s.text.length > 260 ? '…' : ''}</div>
            </button>
          ))}
        </section>
      )}
    </div>
  )
}
