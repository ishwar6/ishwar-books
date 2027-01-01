// Mind maps for every page outside the Attention section. The data is in code/maps/<group>.json; the build draws each map
// and puts it in the right place of its page, so the article sources do not change. See code/maps/README.md.
import fs from 'node:fs'
import path from 'node:path'
import { mindmap, bigMap } from '../../code/attention/maps.mjs'

const DIR = path.join(import.meta.dirname, '../../code/maps')
// A page with one of these headings already has a place for its summary.
const SUMMARY = /^(summary|key takeaways|takeaways|the whole paper on one page|the series in one page|the whole picture|how the five parts fit together|the story in one table)$/i
// Otherwise the map gets a heading of its own, after the last section that teaches something.
const AFTERWORD = /^(the paper and the code|references|the papers|papers and sources|data and sources|read more on this site|exercises|🎯 interview questions|interview questions|what comes next|what i am building next|next|next:.*|troubleshooting|how to read the boxes|before you start|running the code|reproduce it|what this page cannot tell you|what (our|this|a) (small|code|model).*(show|cannot show|can not show))$/i
const plain = (h) => h.replace(/\{[^}]*\}\s*$/, '').replace(/^\d+(\.\d+)*\.?\s+/, '').trim()

/** only: the name of one group, so that a half-written file of another group does not matter. */
export function loadMaps(only) {
  const pages = {}, series = {}
  for (const file of fs.readdirSync(DIR).filter((f) => f.endsWith('.json') && (!only || f === `${only}.json`)).sort()) {
    const data = JSON.parse(fs.readFileSync(path.join(DIR, file), 'utf8'))
    for (const [kind, all] of [[data.pages, pages], [data.series, series]]) for (const [key, map] of Object.entries(kind ?? {})) {
      if (all[key]) throw new Error(`${file}: a second map for ${key}`)
      all[key] = { ...map, file }
    }
  }
  return { pages, series }
}

/** The h2 headings of a page, outside code blocks: [{ text, start, end }]. */
export function headings(body) {
  const out = []
  let at = 0, fence = null
  for (const line of body.split('\n')) {
    const f = line.match(/^\s*(`{3,}|~{3,})/)?.[1]
    if (f) { if (!fence) fence = f; else if (f[0] === fence[0] && f.length >= fence.length) fence = null }
    else if (!fence && /^## /.test(line)) out.push({ text: plain(line.slice(3)), start: at, end: at + line.length })
    at += line.length + 1
  }
  return out
}

/** Below the summary heading; else under its own heading before the references. `at` names another heading ("below: X" or "before: X"). */
export function place(body, figure, { at, title = 'This page on one map' } = {}) {
  const all = headings(body), below = (h) => `${body.slice(0, h.end)}\n\n${figure}\n${body.slice(h.end)}`
  // the new heading goes above a closing line such as "Next: ...", so that line stays the last thing before the references
  const insert = (pos) => {
    const text = body.slice(0, pos).trimEnd(), cut = text.lastIndexOf('\n\n') + 2
    const to = /^(\*\*)?Next\b/.test(text.slice(cut)) ? cut : text.length
    return `${body.slice(0, to).trimEnd()}\n\n## ${title}\n\n${figure}\n\n${body.slice(to).trimStart()}`
  }
  const before = (h) => insert(h.start)
  if (at) {
    const [, how, name] = at.match(/^(below|before): (.+)$/) ?? [], h = all.find((x) => x.text === plain(name ?? ''))
    if (!h) throw new Error(`no heading for "${at}"`)
    return how === 'below' ? below(h) : before(h)
  }
  const summary = all.findLast((h) => SUMMARY.test(h.text))
  if (summary) return below(summary)
  // the first heading of the closing block: every heading after it is an afterword too
  let k = all.length
  while (k > 0 && AFTERWORD.test(all[k - 1].text)) k--
  if (k < all.length) return insert(all[k].start)
  // no closing heading: after the last box with the takeaways, above the links that end the page
  const box = [...body.matchAll(/^> \[!TAKEAWAYS\].*\n(?:>.*(?:\n|$))*/gm)].at(-1), end = box ? box.index + box[0].length : 0
  return insert(end > body.length * 0.75 ? end : body.length)
}

// a number keeps its unit on the same line
const glue = (s) => s.replace(/(\d) (?=(?:µs|ms|s|min|hours?|days?|GPUs?|[KMGT]i?B|bytes?|bits?|[BMK])(?![\w]))/g, '$1\u00a0').replace(/ (?=[·×÷−] \S{1,2}$)/, '\u00a0')
export const pageMap = (route, map) => { const m = mindmap(route, { ...map, branches: map.branches.map((b) => ({ ...b, n: b.n.map(glue) })) }); return `<figure class="fig sketch mm">${m.svg}<figcaption>${m.say}</figcaption></figure>` }

/** pages: every page of the site by its route, to number the lines and to leave out pages that are not published. */
export function seriesMap(key, { centre, say, branches }, pages) {
  let n = 0
  const stages = branches.map((b) => ({ title: b.t, c: b.c ?? 0, parts: Object.entries(b.pages).filter(([to]) => pages.has(to)).map(([to, text]) => ({ to: '/' + to, n: ++n, text })) })).filter((s) => s.parts.length)
  return bigMap({ centre, say, stages, label: `Mind map of ${centre.replace(/"/g, '')}: ${n} pages in ${stages.length} branches` })
}
