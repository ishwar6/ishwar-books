// Checks the mind maps. Usage: node code/maps/check.mjs [group]     group = the name of a file in this folder; none = all, and it lists pages without a map.
// It reports: bad shape, a word too wide for its column, a route that does not exist, an em dash, and every number of a map that is not on its page.
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'
import { headings, loadMaps, pageMap, place } from '../../scripts/lib/page-maps.mjs'

const ROOT = path.join(import.meta.dirname, '../..'), only = process.argv[2]
const clean = (t) => t.replace(/\.md$/, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
const routes = new Map()
for (const f of fs.readdirSync(path.join(ROOT, 'content'), { recursive: true }).filter((f) => f.endsWith('.md')).sort()) {
  const s = f.split(path.sep), { data, content } = matter(fs.readFileSync(path.join(ROOT, 'content', f), 'utf8')), last = s.at(-1), slug = data.slug ?? clean(last)
  const route = last === 'index.md' ? s.slice(0, 2).map(clean).join('/') : s.length === 2 ? `${s[0]}/${slug}` : `${s[0]}/${clean(s[1])}/${slug}`
  routes.set(route, { body: content, index: last === 'index.md', draft: data.draft || data.hidden, file: f })
}
const { pages, series } = loadMaps(only), bad = [], look = [], mine = (m) => !only || m.file === `${only}.json`
const SECTIONS = ['inference', 'deepseek', 'history', 'jepa', 'optimizers']
const numbers = (t) => (t.match(/\d[\d,]*(?:\.\d+)?/g) ?? []).map((n) => n.replace(/,/g, ''))
let n = 0
for (const [route, map] of Object.entries(pages).filter(([, m]) => mine(m))) {
  n++
  const page = routes.get(route), say = (t) => bad.push(`${route}: ${t}`)
  if (!page) { say('there is no such page'); continue }
  if (/<figure class="fig sketch mm[ "]/.test(page.body)) say('the page already has a map in its own source')
  if (!map.centre || !map.say) say('centre and say are needed')
  for (const b of map.branches) if (b.n.length < 2 || b.n.length > 4) say(`"${b.t}": 2 to 4 notes, not ${b.n.length}`)
  if (!map.branches.some((b) => b.c)) say('no branch has a colour')
  const text = [map.centre, map.say, ...map.branches.flatMap((b) => [b.t, ...b.n])]
  for (const t of text) { if (/\u2014/.test(t)) say(`em dash in "${t}"`); if (/[$\\_^]|\*\*|`/.test(t)) say(`Markdown or LaTeX sign in "${t}"`) }
  for (const b of map.branches) for (const t of b.n) if (t.length > 72) say(`too long (${t.length}): "${t}"`)
  let where = ''
  try { const out = place(page.body, pageMap(route, map), map), h = headings(out.slice(0, out.indexOf('<figure class="fig sketch mm">'))); where = h.at(-1)?.text ?? 'top' } catch (e) { say(e.message) }
  const has = page.body.replace(/\{,\}|\\,|(?<=\d),(?=\d{3})/g, ''), set = new Set(numbers(has))
  for (const t of text) for (const x of numbers(t)) if (!set.has(x) && !set.has(String(+x))) look.push(`${route}: ${x} is not on the page: "${t}"`)
  if (only) console.log(`${route}  ->  ${where}`)
}
for (const [key, map] of Object.entries(series).filter(([, m]) => mine(m))) {
  if (!SECTIONS.includes(key) && !routes.has(key)) bad.push(`series ${key}: there is no such page`)
  if (map.branches.length < 4 || map.branches.length > 6) bad.push(`series ${key}: 4 to 6 branches, not ${map.branches.length}`)
  const listed = map.branches.flatMap((b) => Object.keys(b.pages))
  for (const r of listed) if (!routes.has(r)) bad.push(`series ${key}: there is no page ${r}`)
  for (const t of map.branches.flatMap((b) => [b.t, ...Object.values(b.pages)])) if (/\u2014/.test(t)) bad.push(`series ${key}: em dash in "${t}"`)
  if (!SECTIONS.includes(key)) for (const [r, p] of routes) if (r.startsWith(key + '/') && !p.draft && !listed.includes(r)) bad.push(`series ${key}: ${r} is missing`)
}
if (!only) { const no = [...routes].filter(([r, p]) => !p.index && !p.draft && !pages[r] && !/<figure class="fig sketch mm[ "]/.test(p.body)).map(([r]) => r); if (no.length) console.log(`${no.length} pages have no map:\n  ${no.join('\n  ')}`) }
for (const l of look) console.log('CHECK THE NUMBER  ' + l)
for (const b of bad) console.log('WRONG  ' + b)
console.log(`${n} maps, ${bad.length} wrong, ${look.length} numbers to check`)
process.exit(bad.length ? 1 : 0)
