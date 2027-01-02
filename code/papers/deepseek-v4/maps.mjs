// The mind map of each page of this series. Reads maps_<part>.json ({ "<slug>": { centre, say, branches } }), writes results/maps.json.
// The format and the drawing are those of code/attention/maps.mjs. Usage: node code/papers/deepseek-v4/maps.mjs
import fs from 'node:fs'
import { mindmap } from '../../attention/maps.mjs'
const here = (p) => new URL(p, import.meta.url), out = {}
let bad = 0
for (const p of ['b', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14']) {
  const file = here(`./maps_${p}.json`)
  if (fs.existsSync(file)) for (const [slug, map] of Object.entries(JSON.parse(fs.readFileSync(file, 'utf8')))) {
    try { out[slug] = mindmap(slug, map) } catch (e) { bad++; console.error(`maps_${p}.json: ${slug}: ${e.message}`) }
  }
}
const tmp = here(`./results/maps.${process.pid}.tmp`)
fs.writeFileSync(tmp, JSON.stringify(out, null, 1)); fs.renameSync(tmp, here('./results/maps.json'))
console.log(Object.keys(out).length, 'mind maps')
if (bad) process.exitCode = 1
