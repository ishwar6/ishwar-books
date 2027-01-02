// Puts the maps and the revision cards of all page groups together.
// code/jepa/maps_gN.json -> code/maps/jepa.json      code/jepa/cards_gN.json -> src/data/jepa-cards.json
// Usage: node code/jepa/gather.mjs     A mistake in one file is printed; the other files still go in.
import fs from 'node:fs'
import { mindmap } from '../attention/maps.mjs'
const here = (p) => new URL(p, import.meta.url)
const order = JSON.parse(fs.readFileSync(here('../../src/data/jepa.json'))).stages
const slugs = new Set(order.flatMap((s) => s.parts.map((p) => p.slug)))
let bad = 0
const say = (...x) => { bad++; console.error('  !', ...x) }
function all(kind, check) {
  const out = {}
  for (const f of fs.readdirSync(here('.')).filter((f) => new RegExp(`^${kind}_g\\d+\\.json$`).test(f)).sort()) {
    let data
    try { data = JSON.parse(fs.readFileSync(here(f))) } catch (e) { say(f, e.message); continue }
    for (const [slug, v] of Object.entries(data)) {
      if (!slugs.has(slug)) { say(f, 'unknown page', slug); continue }
      try { check(v, slug); out[slug] = v } catch (e) { say(f, slug, e.message) }
    }
  }
  return out
}
const maps = all('maps', (m, slug) => {
  if (!m.centre || !m.say || !(m.branches?.length >= 4 && m.branches.length <= 6)) throw new Error('a map needs centre, say and 4 to 6 branches')
  for (const b of m.branches) for (const n of b.n) { if (n.length > 72) throw new Error(`a note over 72 characters: ${n}`); if (/[\u2014$]/.test(n)) throw new Error(`a dash or a dollar sign: ${n}`) }
  mindmap(slug, m)
})
const cards = all('cards', (c) => { for (const { q, a } of c) { if (!q || !a || /[\u2014$`]/.test(q + a) || a.split(/\s+/).length > 45) throw new Error(`check this card: ${q}`) } })
const exists = (s) => fs.existsSync(here(`../../content/writings/${s}.md`))
const series = fs.existsSync(here('map_all.json')) ? JSON.parse(fs.readFileSync(here('map_all.json'))) : undefined
fs.writeFileSync(here('../maps/jepa.json'), JSON.stringify({ pages: Object.fromEntries(Object.entries(maps).filter(([s]) => exists(s)).map(([s, m]) => [`writings/${s}`, m])), ...(series && { series: { jepa: series } }) }, null, 1) + '\n')
let n = 0
fs.writeFileSync(here('../../src/data/jepa-cards.json'), JSON.stringify(order.map((s) => ({ title: s.title, pages: s.parts.flatMap((p) => { n++; return cards[p.slug] ? [{ slug: p.slug, part: n, cards: cards[p.slug].map((c) => [c.q, c.a]) }] : [] }) })).filter((s) => s.pages.length)) + '\n')
console.log(Object.keys(maps).length, 'maps,', Object.values(cards).flat().length, 'cards')
if (bad) process.exitCode = 1
