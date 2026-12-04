import { useEffect, useState } from 'react'
import { Assistant } from './Assistant'
import { GraphView } from './GraphView'
import { KeyFigures } from './KeyFigures'
import { PageViewer, type ViewTarget } from './PageViewer'
import { Performance } from './Performance'

const TABS = [
  { id: 'ask', label: 'Assistant' },
  { id: 'figures', label: 'Chiffres clés' },
  { id: 'graph', label: 'Graphe' },
  { id: 'perf', label: 'Performance' },
] as const
type Tab = (typeof TABS)[number]['id']

export default function App() {
  // The tab lives in the URL hash (#ask, #figures, #graph, #perf) so views can be linked.
  const fromHash = () => (TABS.find((t) => `#${t.id}` === window.location.hash)?.id ?? 'ask') as Tab
  const [tab, setTabState] = useState<Tab>(fromHash)
  const setTab = (t: Tab) => {
    window.location.hash = t
    setTabState(t)
  }
  useEffect(() => {
    const onHash = () => setTabState(fromHash())
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])
  const [target, setTarget] = useState<ViewTarget | null>(null)
  const withViewer = tab !== 'perf'

  return (
    <div className="app">
      <header>
        <h1>
          <img src="/logo.svg" alt="" className="logo" />
          SFCR Knowledge Base
        </h1>
        <nav>
          {TABS.map((t) => (
            <button key={t.id} className={tab === t.id ? 'active' : ''} onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main className={withViewer ? 'split' : ''}>
        <div className="pane">
          {tab === 'ask' && <Assistant onOpen={setTarget} />}
          {tab === 'figures' && <KeyFigures onOpen={setTarget} />}
          {tab === 'graph' && <GraphView onOpen={setTarget} />}
          {tab === 'perf' && <Performance />}
        </div>
        {withViewer && (
          <aside className="pane viewer-pane">
            <PageViewer target={target} onNavigate={setTarget} />
          </aside>
        )}
      </main>
    </div>
  )
}
