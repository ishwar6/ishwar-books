// The cards of the revision page: cards_pN.json of every source -> src/data/attention-cards.json, in reading order.
// Usage: node code/attention/cards.mjs      cards_pN.json: { "<slug>": [ { "q": "...", "a": "..." } ] }
import fs from 'node:fs'
const here = (p) => new URL(p, import.meta.url), read = (p) => JSON.parse(fs.readFileSync(here(p), 'utf8'))
const all = Object.assign({}, ...['1', '5', '2', '3', '4', '6', '7'].map((p) => `./cards_p${p}.json`).filter((f) => fs.existsSync(here(f))).map(read))
let n = 0, bad = 0
const none = []
const say = (...x) => { bad++; console.error(...x) }
const stages = read('../../src/data/attention.json').stages.map((s) => ({ title: s.title, pages: s.parts.flatMap((p) => {
  n++
  const cards = all[p.slug]
  delete all[p.slug]
  if (!cards) { if (!p.slug.includes('-revise-')) none.push(p.slug); return [] }
  for (const { q, a } of cards) {
    if (!q || !a) say(p.slug, 'a card needs q and a')
    if (/[\u2014$`]/.test(q + a)) say(p.slug, 'a dash, a dollar sign or a back quote in:', q)
    if (a.split(/\s+/).length > 45) say(p.slug, 'a long answer:', a)
  }
  return [{ slug: p.slug, part: n, cards: cards.map((c) => [c.q, c.a]) }]
}) })).filter((s) => s.pages.length)
for (const slug of Object.keys(all)) say('cards for an unknown page', slug)
fs.writeFileSync(here('../../src/data/attention-cards.json'), JSON.stringify(stages) + '\n')
console.log(stages.flatMap((s) => s.pages).flatMap((p) => p.cards).length, 'cards', none.length ? `(none yet for ${none.length} pages)` : '')
if (bad) process.exit(1)
