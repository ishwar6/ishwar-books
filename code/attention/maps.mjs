// The mind map of every page, drawn by hand-drawn lines from a small data file for each source.
// Usage: node code/attention/maps.mjs      reads maps_pN.json, writes results/maps.json; assemble.py puts each map below the heading "Summary".
// maps_pN.json: { "<slug>": { "centre": "Self-attention", "say": "the page in one sentence (caption)", "branches": [{ "t": "Score", "c": 2, "n": ["q · k: how well they match", ...] }] } }
//   4 to 6 branches, 2 to 4 notes each. c: 1 blue = keys, 2 orange = query, 3 green = the answer, 4 violet = values, "bad" red = a problem, 0 plain.
// The first half of the branches stands on the left, so the reading order is: left column down, then right column down.
import fs from 'node:fs'
import { Sketch } from '../papers/sketch.mjs'

const here = (p) => new URL(p, import.meta.url)
const SIZE = 19.5, LINE = 25, COL = 234, MID = [248, 352]
// width of a character in the handwriting font, as a share of the font size (measured from Chalkboard SE, rounded up)
const wide = (s, bold) => [...s].reduce((w, ch) => w + (/[il.,:;'|!]/.test(ch) ? 0.3 : /[→←↔½W]/.test(ch) ? 1 : /[mwM%×−]/.test(ch) ? 0.84 : /[√#&]/.test(ch) ? 0.78 : /[πσθεµ_]/.test(ch) ? 0.67 : /[A-Z0-9=+]/.test(ch) ? 0.63 : ch === ' ' ? 0.3 : 0.53), 0) * SIZE * (bold ? 1.07 : 1)
export function wrap(text, room, bold) {
  const out = ['']
  for (const word of text.split(' ')) {
    const next = out.at(-1) ? `${out.at(-1)} ${word}` : word
    if (wide(next, bold) <= room) out[out.length - 1] = next
    else if (out.at(-1)) out.push(word)
    else out[0] = word
    if (wide(out.at(-1), bold) > room) throw new Error(`the word "${word}" is wider than its column`)
  }
  return out
}
const size = (b) => {
  const title = wrap(b.t, COL - 24, true), notes = b.n.map((n) => wrap(n, COL - 24))
  return { ...b, title, notes, head: 16 + title.length * LINE, h: 16 + title.length * LINE + 12 + notes.reduce((h, n) => h + n.length * LINE + 9, 0) }
}
const GAP = 26
export function mindmap(slug, { centre, branches, say }) {
  if (branches.length < 4 || branches.length > 6) throw new Error(`${slug}: 4 to 6 branches, not ${branches.length}`)
  const all = branches.map(size), cut = Math.ceil(all.length / 2), sides = [all.slice(0, cut), all.slice(cut)]
  const tall = sides.map((s) => s.reduce((h, b) => h + b.h, 0) + GAP * (s.length - 1)), H = Math.max(...tall) + 16
  const s = new Sketch(Math.round(H), '')
  const name = wrap(centre, MID[1] - MID[0] - 12, true), ch = name.length * LINE + 30, cy = H / 2
  const groups = []
  sides.forEach((side, right) => {
    // a shorter column spreads out, so both columns fill the height
    const gap = side.length > 1 ? GAP + Math.min(40, (H - 16 - tall[right]) / (side.length - 1)) : GAP
    let y = (H - (tall[right] + (gap - GAP) * (side.length - 1))) / 2
    side.forEach((b, k) => {
      const x = right ? 600 - COL : 0, c = b.c ?? 0, mid = y + b.head / 2, from = right ? MID[1] : MID[0], to = right ? x - 2 : x + COL + 2
      const start = cy + (k - (side.length - 1) / 2) * Math.min(20, ch / 4)
      s.out.length = 0
      const bend = (from + to) / 2, arm = (d) => `M${from} ${(start + d).toFixed(1)}C${bend} ${(start + d).toFixed(1)} ${bend} ${(mid + d).toFixed(1)} ${to} ${(mid + d).toFixed(1)}`
      s.out.push(`<path class="sk-l${c} sk-thick" d="${arm(0)}"/>`, `<path class="sk-l${c}" d="${arm(1.6)}"/>`)
      s.box(x + 1, y, COL - 2, b.head, c, b.title.map((t) => '*' + t), { size: SIZE, r: 10 })
      const head = s.out.splice(0).join('')
      let at = y + b.head + 12
      const foot = y + b.h - 14
      s.line(x + 7, y + b.head + 4, x + 7, foot, c)
      for (const lines of b.notes) { lines.forEach((l, i) => s.text(x + 20, +(at + 17 + i * LINE).toFixed(1), l, { size: SIZE, anchor: 'start' })); at += lines.length * LINE + 9 }
      groups.push(`<g class="mm-b"><rect class="mm-hit" x="${x}" y="${y.toFixed(1)}" width="${COL}" height="${b.h.toFixed(1)}" rx="10"/>${head}<g class="mm-n">${s.out.splice(0).join('')}</g></g>`)
      y += b.h + gap
    })
  })
  s.box(MID[0], cy - ch / 2, MID[1] - MID[0], ch, 0, name.map((t) => '*' + t), { size: SIZE, r: 16 })
  const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;')
  return { say, svg: `<svg viewBox="0 0 600 ${Math.round(H)}" role="group" aria-label="Mind map: ${esc(centre)}">${s.out.join('')}${groups.join('')}</svg>` }
}


/** A whole section or series: one branch for each stage, one line for each page, and every line is a link. Once for wide screens, once for phones.
 *  stages: [{ title, c, parts: [{ to: '/writings/...', n: 1, text }] }], 4 to 6 of them. */
export function bigMap({ centre, label, stages, say = 'Every page of the section in one line. Tap a line to open its page.' }) {
  if (stages.length < 4 || stages.length > 6) throw new Error(`${centre}: 4 to 6 branches, not ${stages.length}`)
  const draw = (W, col, cols, cls) => {
    const s = new Sketch(100, ''), gap = (W - col * cols) / (cols - 1), rows = [], groups = []
    const sized = stages.map((st) => ({ ...st, parts: st.parts.map((p) => ({ ...p, lines: wrap(p.text, col - 52) })) })).map((st) => ({ ...st, h: 42 + 10 + st.parts.reduce((h, p) => h + p.lines.length * LINE + 10, 0) }))
    for (let i = 0; i < sized.length; i += cols) rows.push(sized.slice(i, i + cols))
    const wideMap = cls === 'mm-wide', top = wideMap ? 0 : 66
    let y = top, mid = 0
    rows.forEach((row, r) => {
      const H = Math.max(...row.map((b) => b.h))
      if (wideMap && r === 1) { mid = y + 24; y += 126 }
      row.forEach((b, k) => {
        // a short last row stands in the middle
        const x = k * (col + gap) + (wideMap ? (cols - row.length) * (col + gap) / 2 : 0), up = wideMap && r === 0, by = up ? y + H - b.h : y
        b.x = x; b.y = by; b.up = up
        s.out.length = 0
        s.box(x + 1, by + 1, col - 2, 40, b.c, ['*' + b.title], { size: wideMap ? 21 : SIZE, r: 10 })
        const head = s.out.splice(0).join('')
        let at = by + 52
        const links = b.parts.map((p) => {
          s.text(x + 30, at + 17, String(p.n), { size: SIZE, bold: true, c: b.c || undefined, anchor: 'end' })
          p.lines.forEach((l, i) => s.text(x + 42, at + 17 + i * LINE, l, { size: SIZE, anchor: 'start' }))
          const h = p.lines.length * LINE + 10, hit = `<rect class="mm-row" x="${x}" y="${(at - 4).toFixed(1)}" width="${col}" height="${h}" rx="8"/>`
          at += h
          return `<a href="${p.to}">${hit}${s.out.splice(0).join('')}</a>`
        }).join('')
        groups.push(`<g class="mm-b"><rect class="mm-hit" x="${x}" y="${by.toFixed(1)}" width="${col}" height="${b.h}" rx="10"/>${head}<g class="mm-n">${links}</g></g>`)
      })
      y += H + (wideMap ? 0 : 30)
    })
    const H = Math.ceil(y) + 6, cx = W / 2
    s.out.length = 0
    for (const b of sized) {
      const c = b.c, bx = b.x + col / 2
      if (wideMap) {
        // upper branches stand on a line below them, lower ones hang from their titles
        const y1 = b.up ? mid : mid + 50, y2 = b.up ? mid - 18 : b.y - 2, xs = cx + (bx - cx) * 0.16
        s.out.push(`<path class="sk-l${c} sk-thick" d="M${xs.toFixed(1)} ${y1}C${xs.toFixed(1)} ${(y1 + y2) / 2} ${bx} ${(y1 + y2) / 2} ${bx} ${y2}"/>`)
        if (b.up) s.line(b.x + 8, mid - 18, b.x + col - 8, mid - 18, c)
      } else {
        const side = bx < cx ? -1 : 1, x2 = side < 0 ? b.x + col : b.x, x1 = cx + side * 3
        s.out.push(`<path class="sk-l${c} sk-thick" d="M${x1} 48L${x1} ${b.y + 12}Q${x1} ${b.y + 20} ${x2} ${b.y + 20}"/>`)
      }
    }
    if (wideMap) s.box(cx - 110, mid, 220, 50, 0, ['*' + centre], { size: 25, r: 16 })
    else s.box(cx - 90, 2, 180, 46, 0, ['*' + centre], { size: 24, r: 16 })
    return `<svg class="${cls}" viewBox="0 0 ${W} ${H}" role="group" aria-label="${label}">${s.out.join('')}${groups.join('')}</svg>`.replace(/&(?!amp;|lt;|quot;)/g, '&amp;')
  }
  const cols = stages.length === 4 ? 2 : 3
  return `<figure class="fig sketch mm mm-all">${draw(cols * 408 - 24, 384, cols, 'mm-wide')}${draw(600, 288, 2, 'mm-tall')}<figcaption>${say}</figcaption></figure>`
}

/** The big map of the Attention section, from map_all.json. */
function whole() {
  const { centre, stages: colours, leaves } = JSON.parse(fs.readFileSync(here('./map_all.json'), 'utf8'))
  const section = JSON.parse(fs.readFileSync(here('../../src/data/attention.json'), 'utf8'))
  let n = 0
  const stages = section.stages.filter((s) => s.parts.some((p) => leaves[p.slug])).map((s, i) => ({ title: s.title, c: colours[i], parts: s.parts.map((p) => {
    if (!leaves[p.slug]) throw new Error(`map_all.json has no line for ${p.slug}`)
    return { to: `/writings/${p.slug}`, n: ++n, text: leaves[p.slug] }
  }) }))
  if (n !== Object.keys(leaves).length) throw new Error('map_all.json has a line for a page that is not in the section')
  const html = bigMap({ centre, stages, label: `Mind map of the Attention section: ${n} pages in ${stages.length} stages` })
  fs.writeFileSync(here('../../src/data/attention-map.json'), JSON.stringify({ html }) + '\n')
}

if (process.argv[1] === here('').pathname) {
  const out = {}
  let bad = 0
  for (const p of ['1', '5', '2', '3', '4', '6', '7', '8']) {
    const file = here(`./maps_p${p}.json`)
    if (!fs.existsSync(file)) continue
    for (const [slug, map] of Object.entries(JSON.parse(fs.readFileSync(file, 'utf8')))) {
      try { out[slug] = mindmap(slug, map) } catch (e) { bad++; console.error(`source ${p}: ${slug}: ${e.message}`) }
    }
  }
  fs.writeFileSync(here('./results/maps.json'), JSON.stringify(out, null, 1))
  try { whole() } catch (e) { bad++; console.error(`the big map: ${e.message}`) }
  console.log(Object.keys(out).length, 'mind maps')
  if (bad) process.exit(1)
}
