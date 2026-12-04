import { useEffect, useState } from 'react'
import { api, formatValue, METRIC_LABELS, type Fact } from './api'
import type { ViewTarget } from './PageViewer'

const COLUMNS = ['solvency_ratio', 'scr', 'eligible_own_funds_scr', 'mcr', 'mcr_ratio']

/** Insurer x metric table of the elected key figures; every cell opens its source page. */
export function KeyFigures({ onOpen }: { onOpen: (t: ViewTarget) => void }) {
  const [facts, setFacts] = useState<Fact[]>([])
  useEffect(() => {
    api.facts().then(setFacts)
  }, [])

  const rows = new Map<string, { entity: string; year: number; byMetric: Record<string, Fact> }>()
  for (const f of facts) {
    const row = rows.get(f.doc_id) ?? { entity: f.entity, year: f.fiscal_year, byMetric: {} }
    row.byMetric[f.metric] = f
    rows.set(f.doc_id, row)
  }

  return (
    <div className="table-view">
      <p className="hint">
        Valeurs extraites automatiquement (règles) puis élues par vote entre les mentions du rapport. Cliquez sur une
        valeur pour voir d’où elle vient.
      </p>
      <table className="compact">
        <thead>
          <tr>
            <th>Entité</th>
            <th>Exercice</th>
            {COLUMNS.map((c) => (
              <th key={c} className="num">{METRIC_LABELS[c]}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[...rows.entries()].map(([docId, r]) => (
            <tr key={docId}>
              <td>{r.entity}</td>
              <td>{r.year}</td>
              {COLUMNS.map((c) => {
                const f = r.byMetric[c]
                return (
                  <td key={c} className="num">
                    {f ? (
                      <button
                        className="linklike"
                        title={f.raw}
                        onClick={() =>
                          onOpen({ docId, page: f.page, boxes: [[f.page, ...f.box]], title: `${r.entity} ${r.year}` })
                        }
                      >
                        {formatValue(f.value, f.unit)}
                      </button>
                    ) : (
                      <span className="muted">—</span>
                    )}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
