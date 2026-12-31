import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { areaIds, areas, topicsIn, type AreaId, type Topic } from './plan'
import { areaStyle } from './PlanPanel'

/** Every topic as a link to its plan, by area, the ones that need least first. */
export default function TopicList({ steps, main, area, to, onPick }: { steps: Topic[]; main?: string; area?: AreaId; to(t: Topic): string; onPick(): void }) {
  const [open, setOpen] = useState(() => new Set<AreaId>(areaIds))
  const near = area ?? steps[steps.length - 1]?.group
  // on a phone only one area is open at first, so the plan stays close
  useEffect(() => { if (window.matchMedia('(max-width: 720px)').matches) setOpen(new Set(near ? [near] : [])) }, [near])
  const toggle = (id: AreaId, on: boolean) => setOpen((now) => { if (now.has(id) === on) return now; const next = new Set(now); if (on) next.add(id); else next.delete(id); return next })
  return (
    <div className="tm-list">
      {areaIds.map((id) => (
        <details key={id} open={open.has(id)} onToggle={(e) => toggle(id, e.currentTarget.open)} style={areaStyle(id)}>
          <summary>{areas[id].label}</summary>
          <ul>
            {topicsIn(id).map((t) => {
              const n = steps.indexOf(t)
              return <li key={t.id}><Link className="tm-topic" data-topic={t.id} to={to(t)} onClick={onPick} aria-current={t.id === main ? 'true' : undefined}>{t.label}{n >= 0 && steps.length > 1 && <span className="tm-n"><span className="visually-hidden">, step </span>{n + 1}</span>}</Link></li>
            })}
          </ul>
        </details>
      ))}
    </div>
  )
}
