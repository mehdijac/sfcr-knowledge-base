import cytoscape from 'cytoscape'
import { useEffect, useRef, useState } from 'react'
import { api, type DocumentInfo } from './api'
import type { ViewTarget } from './PageViewer'

const COLORS: Record<string, string> = {
  Insurer: '#1f4e79',
  Entity: '#2e75b6',
  Report: '#7a5195',
  Section: '#9aa5b1',
  Fact: '#2f9e44',
  Metric: '#e8590c',
}

/** Knowledge-graph explorer. Clicking a Fact or Section node opens its page. */
export function GraphView({ onOpen }: { onOpen: (t: ViewTarget) => void }) {
  const ref = useRef<HTMLDivElement>(null)
  const [docs, setDocs] = useState<DocumentInfo[]>([])
  const [docId, setDocId] = useState<string>('')
  const [counts, setCounts] = useState<Record<string, number>>({})

  useEffect(() => {
    api.documents().then((d) => {
      setDocs(d)
      if (d.length) setDocId(d[0].id)
    })
  }, [])

  useEffect(() => {
    if (!ref.current) return
    let cy: cytoscape.Core | undefined
    api.graph(docId || undefined).then((g) => {
      const c: Record<string, number> = {}
      g.nodes.forEach((n) => (c[n.type] = (c[n.type] ?? 0) + 1))
      setCounts(c)
      cy = cytoscape({
        container: ref.current,
        elements: [
          // Sections show only their code (full title on hover); facts and the rest keep their label.
          ...g.nodes.map((n) => ({
            data: {
              id: n.id,
              label: n.type === 'Section' ? n.label.split(' ')[0] : n.label,
              full: n.label,
              type: n.type,
              props: n.props,
            },
          })),
          ...g.edges.map((e) => ({ data: { id: `${e.src}|${e.rel}|${e.dst}`, source: e.src, target: e.dst, label: e.rel } })),
        ],
        style: [
          {
            selector: 'node',
            style: {
              label: 'data(label)',
              'font-size': 9,
              'text-wrap': 'wrap',
              'text-max-width': '140px',
              color: '#1b1f24',
              'background-color': (el: cytoscape.NodeSingular) => COLORS[el.data('type')] ?? '#888',
              width: 18,
              height: 18,
            },
          },
          {
            selector: 'edge',
            style: {
              width: 1,
              'line-color': '#c5ccd3',
              'target-arrow-color': '#c5ccd3',
              'target-arrow-shape': 'triangle',
              'curve-style': 'bezier',
            },
          },
          { selector: 'node[type = "Section"]', style: { width: 12, height: 12, 'font-size': 8, color: '#5c6670' } },
          { selector: 'node[type = "Fact"], node[type = "Report"]', style: { 'font-weight': 'bold' } },
          { selector: 'edge.hover', style: { label: 'data(label)', 'font-size': 8, color: '#5c6670' } },
        ],
        // Rings: insurer/entity/report in the middle, facts and metrics next, sections outside.
        layout: {
          name: 'concentric',
          animate: false,
          minNodeSpacing: 18,
          concentric: (n: cytoscape.NodeSingular) =>
            ({ Insurer: 6, Entity: 5, Report: 4, Fact: 3, Metric: 2, Section: 1 })[n.data('type') as string] ?? 0,
          levelWidth: () => 1,
        },
      })
      cy.on('mouseover', 'node', (evt) => {
        evt.target.style('label', evt.target.data('full'))
        evt.target.connectedEdges().addClass('hover')
      })
      cy.on('mouseout', 'node', (evt) => {
        evt.target.removeStyle('label')
        evt.target.connectedEdges().removeClass('hover')
      })
      cy.on('tap', 'node', (evt) => {
        const d = evt.target.data()
        const p = d.props as { doc_id?: string; page?: number; page_start?: number; box?: number[] }
        const page = p.page ?? p.page_start
        if (p.doc_id && page) {
          const boxes = p.box ? [[page, ...p.box] as [number, number, number, number, number]] : []
          onOpen({ docId: p.doc_id, page, boxes, title: d.label })
        }
      })
    })
    return () => cy?.destroy()
  }, [docId])

  return (
    <div className="graph-view">
      <div className="graph-bar">
        <select value={docId} onChange={(e) => setDocId(e.target.value)} aria-label="Rapport">
          <option value="">Tout le corpus</option>
          {docs.map((d) => (
            <option key={d.id} value={d.id}>
              {d.entity} {d.fiscal_year}
            </option>
          ))}
        </select>
        <div className="legend">
          {Object.entries(COLORS).map(([t, c]) => (
            <span key={t}>
              <i style={{ background: c }} /> {t} {counts[t] ? `(${counts[t]})` : ''}
            </span>
          ))}
        </div>
      </div>
      <div ref={ref} className="graph-canvas" />
    </div>
  )
}
