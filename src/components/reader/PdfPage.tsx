import { memo, useEffect, useRef, useState } from 'react'
import type { PDFDocumentProxy, RenderTask } from 'pdfjs-dist'

/** The map written by code/papers/<paper>/reader.py: page sizes in PDF points, and where each box of the articles is.
 *  view and col come from code/papers/reader_view.py: the printed part of the page width, and one column's width. */
export type Region = { page: number; clip: number[]; hl: number[][] }
export type Box = { n: number; id: string; part: string; regions: Region[] }
export type ReaderMap = { pdf: string; pages: [number, number][]; boxes: Box[]; view?: [number, number]; col?: number }

const area = (r: Region) => (r.clip[2] - r.clip[0]) * (r.clip[3] - r.clip[1])
const pct = (v: number, of: number) => `${(100 * v) / of}%`
const rect = (x0: number, y0: number, x1: number, y1: number) => `M${x0} ${y0}H${x1}V${y1}H${x0}Z`

/** Where reader.py drew the number of a passage. */
const markX = (r: Region, w: number) => ((r.clip[0] + r.clip[2]) / 2 < w / 2 ? r.clip[0] - 18 : r.clip[2] + 18)

/** One page of the PDF, cut to its printed width: a box of the right shape at once, the drawing when it comes near. */
function PdfPage({ doc, index, size, view, boxes, active, onPick }: {
  doc: PDFDocumentProxy | null; index: number; size: [number, number]; view: [number, number]
  boxes: { box: Box; r: Region }[]; active: number; onPick: (boxes: number[]) => void
}) {
  const wrap = useRef<HTMLDivElement>(null)
  const sheet = useRef<HTMLDivElement>(null)
  const [near, setNear] = useState(false)
  const [width, setWidth] = useState(0)
  const [x0, x1] = view, w = x1 - x0, h = size[1]

  useEffect(() => {
    const el = wrap.current!
    const io = new IntersectionObserver(([e]) => setNear(e.isIntersecting), { root: el.closest('.pr-paper'), rootMargin: '120% 50%' })
    io.observe(el)
    // while the reader drags or zooms, the old drawing stretches; the sharp one follows when the size rests
    let t = 0
    const ro = new ResizeObserver(() => { clearTimeout(t); t = window.setTimeout(() => setWidth(Math.round(el.clientWidth)), sheet.current?.childElementCount ? 160 : 0) })
    ro.observe(el)
    return () => { io.disconnect(); ro.disconnect(); clearTimeout(t) }
  }, [])

  useEffect(() => {
    if (!near) sheet.current?.replaceChildren()      // long papers: a far page gives its memory back
    if (!doc || !near || !width) return
    let task: RenderTask | null = null, live = true
    doc.getPage(index + 1).then((page) => {
      if (!live) return
      const fit = (width / w) * Math.min(window.devicePixelRatio || 1, 2.5)
      const scale = Math.min(fit, Math.sqrt(12e6 / (w * h)))
      const c = document.createElement('canvas')
      c.width = Math.floor(w * scale)
      c.height = Math.floor(h * scale)
      task = page.render({ canvas: c, viewport: page.getViewport({ scale, offsetX: -x0 * scale }) })
      return task.promise.then(() => {
        const s = sheet.current
        if (!live || !s) return
        if (!s.childElementCount) c.className = 'fresh'
        s.replaceChildren(c)
      })
    }).catch(() => { /* a cancelled drawing */ })
    return () => { live = false; task?.cancel() }
  }, [doc, near, width, index, w, h, x0])

  const lit = boxes.filter(({ box }) => box.n === active)
  const cut = (r: Region) => [Math.max(r.clip[0] - x0, 2), r.clip[1], Math.min(r.clip[2] - x0, w - 2), r.clip[3]] as const
  /** Every passage at this point, the smallest first: two boxes may explain the same lines. */
  const under = (cx: number, cy: number, n: number) => {
    const b = wrap.current!.getBoundingClientRect(), x = ((cx - b.left) / b.width) * w, y = ((cy - b.top) / b.height) * h
    const ns = boxes.filter(({ r }) => { const [x0, y0, x1, y1] = cut(r); return x >= x0 && x <= x1 && y >= y0 && y <= y1 })
      .sort((a, b) => area(a.r) - area(b.r)).map(({ box }) => box.n)
    return ns.length ? ns : [n]
  }
  return (
    <div ref={wrap} className="pr-page" style={{ aspectRatio: `${w} / ${h}` }} data-page={index}>
      <div ref={sheet} className="pr-sheet" role="img" aria-label={`Page ${index + 1} of the paper`} />
      {lit.length > 0 && (
        <svg className="pr-light" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden="true">
          <path className="shade" fillRule="evenodd" d={rect(0, 0, w, h) + lit.map(({ r }) => rect(...cut(r))).join('')} />
          {lit.map(({ r }, i) => <path key={i} className="edge" d={rect(...cut(r))} />)}
        </svg>
      )}
      {boxes.map(({ box, r }, k) => {
        const [a, b, c, d] = cut(r)
        const mark = markX(r, size[0])
        return (
          <button
            key={`${box.n}-${k}`} type="button" tabIndex={-1}
            className={`pr-region${box.n === active ? ' on' : ''}`}
            style={{ left: pct(a, w), top: pct(b, h), width: pct(c - a, w), height: pct(d - b, h) }}
            onClick={(e) => onPick(under(e.clientX, e.clientY, box.n))} aria-label={`Show explanation ${box.n}`}
          >
            {(mark < x0 || mark > x1) && box.n !== active && <b className="pr-num">{box.n}</b>}
          </button>
        )
      })}
      {lit.map(({ box, r }, i) => (       // over the printed number, which may be the number of another part's box
        <b key={i} className="pr-now" aria-hidden="true" style={{ left: pct(Math.min(w - 9, Math.max(9, markX(r, size[0]) - x0)), w), top: pct(r.clip[1] + 7, h), width: pct(17, w), fontSize: `${(850 / w).toFixed(2)}cqw` }}>{box.n}</b>
      ))}
      <span className="pr-pno">{index + 1}</span>
    </div>
  )
}

export default memo(PdfPage)
