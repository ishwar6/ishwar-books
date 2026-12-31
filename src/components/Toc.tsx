import { useEffect, useMemo, useRef, useState } from 'react'
import { prefersStill } from './useScene'
import { Close, List } from './icons'
import type { TocItem } from '../lib/content'
import { useActiveHeading } from '../lib/hooks'

export default function Toc({ items }: { items: TocItem[] }) {
  const ids = useMemo(() => items.map((i) => i.id), [items])
  const active = useActiveHeading(ids)
  const sheet = useRef<HTMLDialogElement>(null)
  // the button steps aside while you read down, and comes back when you scroll up
  const [away, setAway] = useState(false)
  useEffect(() => {
    let last = window.scrollY
    const onScroll = () => {
      const y = window.scrollY
      if (Math.abs(y - last) < 12) return
      setAway(y > last && y > 300)
      last = y
    }
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])
  if (items.length < 2) return <aside className="toc" />
  const list = (
      <ul>
        {items.map((i) => (
          <li key={i.id}>
            <a
              href={`#${i.id}`}
              className={`depth-${i.depth}${active === i.id ? ' active' : ''}`}
              aria-current={active === i.id ? 'location' : undefined}
              onClick={(e) => {
                e.preventDefault()
                history.replaceState(history.state, '', `#${i.id}`)
                sheet.current?.close()
                const heading = document.getElementById(i.id)
                if (!heading) return
                heading.tabIndex = -1                          // Tab goes on from the section, not from the list
                heading.focus({ preventScroll: true })
                heading.scrollIntoView({ behavior: prefersStill() ? 'instant' : 'smooth' })
              }}
            >
              {i.sec && <span className="toc-sec">{i.sec}</span>}{i.text}
            </a>
          </li>
        ))}
      </ul>
  )
  const open = () => {
    sheet.current?.showModal()
    sheet.current?.querySelector('.active')?.scrollIntoView({ block: 'center' })
  }
  return (
    <>
      <aside className="toc"><h4>On this page</h4>{list}</aside>
      {/* narrow screens have no side column: the same list opens from a button */}
      <button className={`toc-btn${away ? ' away' : ''}`} onClick={open}><List /> Contents</button>
      <dialog className="toc-sheet" ref={sheet} aria-label="On this page" onClick={(e) => { if (e.target === e.currentTarget) e.currentTarget.close() }}>
        <div className="toc-sheet-in">
          <div className="toc-sheet-head"><h4>On this page</h4><button className="icon-btn" onClick={() => sheet.current?.close()} aria-label="Close contents"><Close /></button></div>
          {list}
        </div>
      </dialog>
    </>
  )
}
