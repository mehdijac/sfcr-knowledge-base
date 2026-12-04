import { useEffect, useState } from 'react'
import { api, METRIC_LABELS, type MetricsData } from './api'

const pct = (v: unknown) => (typeof v === 'number' ? `${(v * 100).toFixed(1)} %` : '—')
const num = (v: unknown, digits = 2) => (typeof v === 'number' ? v.toFixed(digits) : '—')

function Stat({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="stat" title={hint}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
    </div>
  )
}

/** Pipeline performance: per-document parse/chunk/fact stats and the latest evaluation scores. */
export function Performance() {
  const [data, setData] = useState<MetricsData | null>(null)
  useEffect(() => {
    api.metrics().then(setData)
  }, [])
  if (!data) return <div className="hint">Chargement…</div>

  const docs = new Map<string, Record<string, Record<string, unknown> & { seconds: number }>>()
  for (const r of data.per_document) {
    const d = docs.get(r.doc_id!) ?? {}
    d[r.stage] = { ...r.metrics, seconds: r.seconds }
    docs.set(r.doc_id!, d)
  }

  const ocr = data.evals.ocr?.summary as Record<string, Record<string, number>> | undefined
  const facts = data.evals.facts?.summary as
    | {
        precision: number
        recall: number
        gold: number
        correct: number
        per_metric: Record<string, Record<string, number>>
        splits?: Record<string, { precision: number; recall: number; gold: number; correct: number; documents: number }>
      }
    | undefined
  const retrieval = data.evals.retrieval?.summary as Record<string, number> | undefined

  return (
    <div className="perf">
      <section>
        <h3>Phase OCR / lecture</h3>
        <p className="hint">
          Qualité de l’OCR mesurée sans annotation : des pages numériques sont rendues en image, passées à l’OCR, puis
          comparées à leur couche texte native (référence exacte).
        </p>
        <div className="stats">
          {ocr ? (
            Object.entries(ocr).map(([engine, s]) => (
              <div key={engine} className="stat-group">
                <h4>{engine}</h4>
                <Stat label="CER (erreur caractères)" value={pct(s.cer)} hint="distance d’édition / longueur, ordre de lecture inclus" />
                <Stat label="F1 mots" value={pct(s.word_f1)} />
                <Stat label="Rappel des nombres" value={pct(s.number_recall)} hint="part des nombres de la page retrouvés à l’identique" />
                <Stat label="s / page" value={num(s.seconds)} />
                <Stat label="pages évaluées" value={String(s.pages)} />
              </div>
            ))
          ) : (
            <span className="muted">Pas encore évalué : <code>uv run sfcr-extract eval ocr</code></span>
          )}
        </div>
      </section>

      <section>
        <h3>Phase extraction (chiffres clés)</h3>
        {facts ? (
          <>
            <div className="stats">
              <Stat label="Précision" value={pct(facts.precision)} />
              <Stat label="Rappel" value={pct(facts.recall)} />
              <Stat label="Corrects / attendus" value={`${facts.correct} / ${facts.gold}`} />
            </div>
            {facts.splits && (
              <p className="muted">
                {Object.entries(facts.splits).map(([name, v]) => (
                  <span key={name} style={{ marginRight: 24 }}>
                    <b>{name === 'heldout' ? 'Rapports jamais vus (test)' : 'Rapports de réglage'}</b> : {v.documents} rapports,{' '}
                    précision {pct(v.precision)}, rappel {pct(v.recall)} ({v.correct} / {v.gold})
                  </span>
                ))}
              </p>
            )}
            <table className="compact">
              <thead>
                <tr><th>Indicateur</th><th className="num">Attendus</th><th className="num">Corrects</th><th className="num">Précision</th><th className="num">Rappel</th></tr>
              </thead>
              <tbody>
                {Object.entries(facts.per_metric).map(([m, v]) => (
                  <tr key={m}>
                    <td>{METRIC_LABELS[m] ?? m}</td>
                    <td className="num">{v.gold}</td>
                    <td className="num">{v.correct}</td>
                    <td className="num">{pct(v.precision)}</td>
                    <td className="num">{pct(v.recall)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <span className="muted">Pas encore évalué : <code>uv run sfcr-extract eval facts</code></span>
        )}
      </section>

      <section>
        <h3>Phase recherche (RAG)</h3>
        {retrieval ? (
          <div className="stats">
            {['recall@1', 'recall@3', 'recall@5', 'recall@8'].map((k) => (
              <Stat key={k} label={k} value={pct(retrieval[k])} hint="la page attendue est-elle dans les k premières sources ?" />
            ))}
            <Stat label="MRR" value={num(retrieval.mrr, 3)} />
            <Stat label="s / question" value={num(retrieval.avg_seconds)} />
            <Stat label="questions" value={String(retrieval.questions)} />
          </div>
        ) : (
          <span className="muted">Pas encore évalué : <code>uv run sfcr-extract eval retrieval</code></span>
        )}
      </section>

      <section>
        <h3>Ingestion par document</h3>
        <table className="compact">
          <thead>
            <tr>
              <th>Document</th>
              <th className="num">Pages</th>
              <th className="num">Pages OCR</th>
              <th className="num">s / page native</th>
              <th className="num">s / page OCR</th>
              <th className="num">Passages</th>
              <th className="num">dont tableaux</th>
              <th className="num">Sections A–E</th>
              <th className="num">Hors section</th>
              <th className="num">Indicateurs trouvés</th>
            </tr>
          </thead>
          <tbody>
            {[...docs.entries()].map(([id, d]) => (
              <tr key={id}>
                <td>{id}</td>
                <td className="num">{String(d.parse?.pages ?? '—')}</td>
                <td className="num">{String(d.parse?.ocr_pages ?? '—')}</td>
                <td className="num">{num(d.parse?.sec_per_native_page, 3)}</td>
                <td className="num">{num(d.parse?.sec_per_ocr_page)}</td>
                <td className="num">{String(d.chunk?.chunks ?? '—')}</td>
                <td className="num">{String(d.chunk?.table_chunks ?? '—')}</td>
                <td className="num">{String(d.chunk?.main_sections_found ?? '—')} / 5</td>
                <td className="num">{pct(d.chunk?.unsectioned_share)}</td>
                <td className="num">{String(d.facts?.metrics_found ?? '—')} / 5</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  )
}
