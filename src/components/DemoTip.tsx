/* Shared teaching pieces for the paper demos (src/demos/<paper>/).
   Tip: a term with a dotted underline; hover, focus or tap shows a short explanation in a bubble.
   Fig: a figure with a numbered caption that says what to look at.
   Legend: coloured keys that match the --demo-c1..c6 data colours of src/styles/demo.css.
   All colours come from theme tokens, so dark, dim and light all work. */
import { useCallback, useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import '../styles/demo.css'

export function Tip({ tip, children, wide }: { tip: ReactNode; children: ReactNode; wide?: boolean }) {
  const id = useId()
  const [open, setOpen] = useState(false)
  const [pinned, setPinned] = useState(false)
  const [shift, setShift] = useState(0)
  const [below, setBelow] = useState(false)
  const root = useRef<HTMLSpanElement>(null)
  const bubble = useRef<HTMLSpanElement>(null)
  const show = open || pinned

  useLayoutEffect(() => {
    if (!show) { setShift(0); return }
    const b = bubble.current?.getBoundingClientRect()
    if (!b) return
    const pad = 10
    if (b.left < pad) setShift(pad - b.left)
    else if (b.right > window.innerWidth - pad) setShift(window.innerWidth - pad - b.right)
    setBelow(b.top < 64)
  }, [show])

  const close = useCallback(() => { setOpen(false); setPinned(false) }, [])
  useEffect(() => {
    if (!pinned) return
    const away = (e: PointerEvent) => { if (!root.current?.contains(e.target as Node)) close() }
    document.addEventListener('pointerdown', away)
    return () => document.removeEventListener('pointerdown', away)
  }, [pinned, close])

  return (
    <span ref={root} className={`demo-tip${show ? ' is-open' : ''}${below ? ' is-below' : ''}`}>
      <span className="demo-tip-term" tabIndex={0} role="button" aria-describedby={id} aria-expanded={show}
        onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}
        onFocus={() => setOpen(true)} onBlur={() => close()}
        onClick={() => setPinned((p) => !p)}
        onKeyDown={(e) => { if (e.key === 'Escape') close(); if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setPinned((p) => !p) } }}>
        {children}
      </span>
      <span ref={bubble} id={id} role="tooltip" className={`demo-tip-bubble${wide ? ' is-wide' : ''}`}
        style={shift ? { ['--tip-shift' as string]: `${shift}px` } : undefined}>{tip}</span>
    </span>
  )
}

export function Fig({ n, caption, children, className }: { n?: number | string; caption: ReactNode; children: ReactNode; className?: string }) {
  return (
    <figure className={`demo-fig${className ? ' ' + className : ''}`}>
      <div className="demo-fig-body">{children}</div>
      <figcaption className="demo-caption">{n !== undefined && <b>Figure {n}.</b>} {caption}</figcaption>
    </figure>
  )
}

/** c: 1 to 6, the data colour (--demo-c1 .. --demo-c6). */
export function Legend({ items }: { items: { c: number; label: ReactNode; tip?: ReactNode }[] }) {
  return (
    <ul className="demo-legend">
      {items.map((it, i) => (
        <li key={i}><i className={`demo-swatch c${it.c}`} aria-hidden="true" />{it.tip ? <Tip tip={it.tip}>{it.label}</Tip> : it.label}</li>
      ))}
    </ul>
  )
}
