import { useEffect, useState } from 'react'
import { api, type Box } from './api'

export interface ViewTarget {
  docId: string
  page: number
  boxes: Box[]
  title?: string
}

/** One PDF page rendered by the backend, with the cited regions highlighted on top. */
export function PageViewer({ target, onNavigate }: { target: ViewTarget | null; onNavigate: (t: ViewTarget) => void }) {
  const [size, setSize] = useState<{ width: number; height: number; method: string } | null>(null)

  useEffect(() => {
    if (!target) return
    setSize(null)
    api.page(target.docId, target.page).then(setSize).catch(() => setSize(null))
  }, [target?.docId, target?.page])

  if (!target) {
    return <div className="viewer empty">Cliquez sur une citation pour ouvrir la page source.</div>
  }

  const boxes = target.boxes.filter((b) => b[0] === target.page)
  const go = (delta: number) => onNavigate({ ...target, page: Math.max(1, target.page + delta) })

  return (
    <div className="viewer">
      <div className="viewer-bar">
        <button onClick={() => go(-1)} aria-label="Page précédente">‹</button>
        <span>
          {target.title ?? target.docId} — page {target.page}
          {size?.method && size.method.startsWith('ocr') && <em className="tag warn">{size.method}</em>}
        </span>
        <button onClick={() => go(1)} aria-label="Page suivante">›</button>
        <a href={api.pageImageUrl(target.docId, target.page, 200)} target="_blank" rel="noreferrer">
          agrandir
        </a>
      </div>
      <div className="page-wrap">
        <img src={api.pageImageUrl(target.docId, target.page)} alt={`page ${target.page}`} />
        {size &&
          boxes.map((b, i) => (
            <div
              key={i}
              className="highlight"
              style={{
                left: `${(b[1] / size.width) * 100}%`,
                top: `${(b[2] / size.height) * 100}%`,
                width: `${((b[3] - b[1]) / size.width) * 100}%`,
                height: `${((b[4] - b[2]) / size.height) * 100}%`,
              }}
            />
          ))}
      </div>
    </div>
  )
}
