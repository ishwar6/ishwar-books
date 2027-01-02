// Page 39: puts the big map and the small stage maps into the text.
// g9_one_map.template.md + map_all.json + g9_stage_maps.json -> pages/jepa-revise-on-one-map.md      Usage: node code/jepa/g9_one_map.mjs
import fs from 'node:fs'
import { pageMap, seriesMap } from '../../scripts/lib/page-maps.mjs'
const here = (p) => new URL(p, import.meta.url), json = (p) => JSON.parse(fs.readFileSync(here(p)))
const order = json('../../src/data/jepa.json').stages.flatMap((s) => s.parts.map((p) => `writings/${p.slug}`)), all = json('map_all.json'), small = json('g9_stage_maps.json')
const mapped = all.branches.flatMap((b) => Object.keys(b.pages))
if (mapped.join() !== order.join()) throw new Error('map_all.json must name all pages in the reading order')
const text = fs.readFileSync(here('g9_one_map.template.md'), 'utf8')
  .replace('{{BIG}}', () => seriesMap('jepa', all, new Set(order)))
  .replace(/\{\{MAP:([\w-]+)\}\}/g, (_, k) => { if (!small[k]) throw new Error(`no map ${k}`); return pageMap(`jepa-${k}`, small[k]) })
if (/\{\{(BIG|MAP)/.test(text)) throw new Error('a map is missing')
fs.writeFileSync(here('pages/jepa-revise-on-one-map.md'), text)
console.log(`big map: ${mapped.length} pages, small maps: ${Object.keys(small).length}`)
