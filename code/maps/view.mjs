// Draws the maps of one group as pictures, to look at them. Usage: node code/maps/view.mjs <group> <folder>   -> <folder>/<group>-1.png, 6 maps on each.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { loadMaps, pageMap, seriesMap } from '../../scripts/lib/page-maps.mjs'
const { chromium } = createRequire(path.join(os.homedir(), '.venvs/shots/x.js'))('playwright')
const [group, folder] = process.argv.slice(2), { pages, series } = loadMaps(group), css = ['base', 'prose'].map((f) => fs.readFileSync(path.join(import.meta.dirname, `../../src/styles/${f}.css`), 'utf8').replace(/@import[^;]*;/g, '')).join('\n')
const mine = (o) => Object.entries(o).filter(([, m]) => m.file === `${group}.json`), all = mine(pages).map(([r, m]) => `<div style="width:620px"><small>${r}</small>${pageMap(r, m)}</div>`)
fs.mkdirSync(folder, { recursive: true })
const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1960, height: 900 } })
const shoot = async (html, name) => { await p.setContent(`<html data-theme="dark"><style>${css}</style><body><div class="prose" style="max-width:none;display:flex;flex-wrap:wrap;gap:20px;padding:10px">${html}</div></body></html>`); await p.screenshot({ path: path.join(folder, name), fullPage: true }); console.log(path.join(folder, name)) }
for (let i = 0; i < all.length; i += 6) await shoot(all.slice(i, i + 6).join(''), `${group}-${i / 6 + 1}.png`)
for (const [k, m] of mine(series)) await shoot(`<div style="width:1040px">${seriesMap(k, m, new Map(m.branches.flatMap((x) => Object.keys(x.pages)).map((r) => [r, 1])))}</div>`, `${group}-series-${k.replace(/\W+/g, '-')}.png`)
await b.close()
