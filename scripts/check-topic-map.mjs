// Run after `npm run content`: validate the topics, the reading plans and the URL-driven views.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MemoryRouter } from 'react-router-dom'
import { createServer } from 'vite'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const read = (file) => JSON.parse(fs.readFileSync(path.join(root, file), 'utf8'))
const graph = read('src/data/graph.json')
const paths = read('src/data/learning-paths.json')
const manifest = read('src/generated/manifest.json')
const byId = new Map(graph.nodes.map((topic) => [topic.id, topic]))
const ids = new Set(byId.keys())
const needs = (id) => byId.get(id).needs ?? []

// ---- topics, sections and connections ----
assert.equal(ids.size, graph.nodes.length, 'Topic IDs must be unique')
assert.ok(graph.nodes.length <= 105, 'More than 105 topics do not fit on the map')
const demoPages = manifest.papers.filter((paper) => paper.demo).map((paper) => `${paper.route}/demo`)
for (const topic of graph.nodes) {
  assert.ok(graph.groups[topic.group], `Unknown area: ${topic.group}`)
  for (const target of [topic.route, ...(topic.also ?? [])]) {
    const [route, hash] = target.split('#')
    if (demoPages.includes(route)) continue
    const page = read(`public/_content/${route.replace(/\/$/, '')}.json`)
    if (hash) assert.ok(page.html.includes(`id="${hash}"`), `Missing section: ${target}`)
  }
  assert.ok(!topic.blurb.includes('\u2014') && !topic.label.includes('\u2014'), `${topic.id}: no em dash`)
  for (const sentence of topic.blurb.split(/[.!?] /)) assert.ok(sentence.split(/\s+/).length <= 25, `${topic.id}: a sentence has more than 25 words`)
}
const linked = new Set()
for (const edge of graph.edges) {
  assert.equal(edge.length, 2, 'Connections must have two endpoints')
  for (const id of edge) assert.ok(ids.has(id), `Unknown connected topic: ${id}`)
  linked.add([...edge].sort().join(' '))
}
for (const id of ids) assert.ok(graph.edges.some((edge) => edge.includes(id)), `${id} has no connection`)

// ---- every published page can be reached from a topic ----
const NOT_ON_THE_MAP = new Set(['papers/deepseek-superagent'])   // not published yet
const reached = new Set(graph.nodes.flatMap((topic) => [topic.route, ...(topic.also ?? [])]).map((route) => route.split('#')[0]))
const published = [
  ...manifest.writings, ...manifest.videos, ...manifest.papers, ...manifest.competitions, ...manifest.competitions.flatMap((item) => item.entries),
  ...manifest.books.filter((book) => book.chapters.length).map((book) => ({ route: `books/${book.slug}` })), ...demoPages.map((route) => ({ route })),
]
for (const { route } of published) if (!NOT_ON_THE_MAP.has(route)) assert.ok(reached.has(route), `No topic leads to ${route}`)

// ---- a section holds every part of its series, in order, and every link works ----
const pagesNow = new Set([...published, ...manifest.papers.flatMap((paper) => [...paper.parts, ...(paper.reader ? [{ route: `${paper.route}/read` }] : [])])].map((page) => `/${page.route}`))
for (const name of ['inference', 'attention', 'deepseek', 'history']) {
  const section = read(`src/data/${name}.json`)
  const placed = section.stages.flatMap((stage) => stage.parts.map((part) => part.slug))
  assert.deepEqual(placed, manifest.writings.filter((post) => post.series === section.series).sort((a, b) => a.seriesPart - b.seriesPart).map((post) => post.slug), `src/data/${name}.json must list every part of its series, in order`)
  for (const link of section.stages.flatMap((stage) => [...stage.more, ...(stage.pages ?? [])])) assert.ok(pagesNow.has(link.to), `Section ${name}: no page at ${link.to}`)
}

// ---- "read this first": no cycle, nothing said twice ----
const before = new Map()
function everythingBefore(id, trail = []) {
  assert.ok(!trail.includes(id), `Cycle: ${[...trail, id].join(' > ')}`)
  if (!before.has(id)) before.set(id, new Set(needs(id).flatMap((need) => { assert.ok(ids.has(need), `${id} needs an unknown topic: ${need}`); return [need, ...everythingBefore(need, [...trail, id])] })))
  return before.get(id)
}
for (const id of ids) {
  everythingBefore(id)
  assert.equal(new Set(needs(id)).size, needs(id).length, `${id} names a need twice`)
  for (const need of needs(id)) {
    assert.ok(linked.has([need, id].sort().join(' ')), `${id} needs ${need}, but they are not connected`)
    assert.ok(!needs(id).some((other) => other !== need && everythingBefore(other).has(need)), `${id}: ${need} is already needed by another of its needs`)
  }
}

// ---- learning paths ----
assert.equal(new Set(paths.map((item) => item.id)).size, paths.length, 'Path IDs must be unique')
for (const item of paths) {
  assert.equal(item.topics.length, 5, `${item.id} should have five stops`)
  assert.equal(new Set(item.topics).size, item.topics.length, 'Path stops must be unique')
  item.topics.forEach((id, at) => {
    assert.ok(ids.has(id), `Unknown path stop: ${id}`)
    for (const later of item.topics.slice(at + 1)) assert.ok(!everythingBefore(id).has(later), `${item.id}: ${id} comes before ${later}, which it needs`)
  })
}

const minutes = new Map([
  ...manifest.writings, ...manifest.papers, ...manifest.papers.flatMap((paper) => paper.parts), ...manifest.competitions, ...manifest.competitions.flatMap((item) => item.entries), ...manifest.books.flatMap((book) => book.chapters),
].map((page) => [page.route, page.minutes]))
manifest.videos.forEach((video) => minutes.set(video.route, Math.round(video.durationSeconds / 60)))
manifest.books.forEach((book) => minutes.set(`books/${book.slug}`, book.chapters.reduce((sum, chapter) => sum + chapter.minutes, 0)))

const server = await createServer({ root, server: { middlewareMode: true }, appType: 'custom' })
try {
  // ---- every plan resolves ----
  const { planFor, planForPath, timeOf, search, inHours } = await server.ssrLoadModule('/src/components/map/plan.ts')
  const inOrder = (steps, known) => steps.every((topic, at) => (topic.needs ?? []).every((need) => known.has(need) || steps.findIndex((step) => step.id === need) < at && steps.some((step) => step.id === need)))
  for (const id of ids) {
    const goal = graph.nodes.find((topic) => topic.id === id), none = new Set()
    const { steps, skipped } = planFor(planFor(goal, none).steps.at(-1), none)
    assert.equal(steps.at(-1).id, id, `The plan for ${id} must end with it`)
    assert.deepEqual(new Set(steps.map((step) => step.id)), new Set([id, ...everythingBefore(id)]), `The plan for ${id} is not complete`)
    assert.ok(inOrder(steps, none), `The plan for ${id} is out of order`)
    assert.equal(skipped.length, 0)
    const routes = new Set(steps.map((step) => step.route.split('#')[0]))
    assert.deepEqual(timeOf(steps), { pages: routes.size, minutes: [...routes].reduce((sum, route) => sum + minutes.get(route), 0) }, `The time for ${id} must be that of its pages, each once`)
    for (const step of steps.slice(0, -1)) {
      const known = new Set([step.id]), less = planFor(steps.at(-1), known)
      assert.ok(!less.steps.some((item) => item.id === step.id) && less.skipped.some((item) => item.id === step.id))
      assert.ok(inOrder(less.steps, known), `The plan for ${id} breaks without ${step.id}`)
    }
  }
  const kv = graph.nodes.find((topic) => topic.id === 'expert-parallel'), less = planFor(planFor(kv, new Set()).steps.at(-1), new Set(['moe'])).steps.map((step) => step.id)
  assert.deepEqual(less, ['interconnects', 'collectives', 'expert-parallel'], 'A known topic takes with it what only it needed')
  for (const item of paths) assert.deepEqual(planForPath(item.topics, new Set()).steps.map((step) => step.id), item.topics)
  assert.equal(inHours(156), '2 h 36 min')
  assert.equal(inHours(60), '1 h')

  // ---- search ----
  assert.equal(search('KV cache').found[0].id, 'kv-cache')
  assert.deepEqual(search('KV-CACHE').found, search('kv cache').found, 'Search should ignore punctuation and case')
  assert.equal(search('How does RAG work?').found[0].id, 'rag', 'Search should take a question')
  assert.equal(search('segment anything').found[0].id, 'sam')
  assert.ok(search('xgboost').found.some((topic) => topic.id === 'classical-ml'))
  assert.ok(['modern-llm', 'training-pipeline'].includes(search('How do chat models work?').found[0].id), 'A beginner question should find a beginner topic')
  assert.equal(search('How do language models work?').found[0].id, 'modern-llm')
  assert.ok(search('How does ChatGPT work?').found.length > 0)
  assert.equal(search('agents').found[0].id, 'agent-loop', 'The topic that needs least comes first')
  assert.deepEqual(search('transformers').found, search('transformer').found, 'Search should ignore a plural')
  assert.equal(search('zzzznoresults').found.length, 0)

  // ---- the page, from its address ----
  const { default: TopicMap } = await server.ssrLoadModule('/src/pages/Map.tsx')
  const render = (url) => renderToStaticMarkup(createElement(MemoryRouter, { initialEntries: [url] }, createElement(TopicMap)))
  const title = (html) => html.match(/<h2[^>]*id="tm-topic-title"[^>]*>(.*?)<\/h2>/)?.[1]
  const steps = (html) => [...html.matchAll(/data-step="([^"]+)"/g)].map((match) => match[1])
  const listed = (html) => [...html.matchAll(/class="tm-topic"[^>]*data-topic="([^"]+)"/g)].map((match) => match[1])
  const offered = (html) => [...html.matchAll(/data-topic="([^"]+)"/g)].map((match) => match[1])

  const home = render('/map')
  assert.equal(title(home), 'vLLM: paging and batching')
  assert.match(home, /Example plan/)
  assert.deepEqual(steps(home), ['self-attention', 'prefill-decode', 'kv-cache', 'vllm'], 'The first view shows a useful plan')
  assert.match(home, /class="btn primary" href="\/writings\/attention-1-self-attention\/#first-words-become-numbers"/, 'The main button opens the first step')
  assert.deepEqual(new Set(listed(render('/map?view=list'))), ids, 'Every topic should be browsable without 3D')
  assert.equal(listed(render('/map?view=list')).length, graph.nodes.length)
  for (const item of paths) assert.match(home, new RegExp(`href="/map\\?path=${item.id}"`))

  for (const id of Object.keys(graph.groups)) {
    const html = render(`/map?group=${id}`)
    assert.deepEqual(new Set(offered(html)), new Set(graph.nodes.filter((topic) => topic.group === id).map((topic) => topic.id)))
  }
  for (const item of paths) {
    const first = render(`/map?path=${item.id}`)
    assert.equal(title(first), item.title)
    assert.deepEqual(steps(first), item.topics)
    assert.match(first, /<span>Start with /)
    const last = render(`/map?path=${item.id}&topic=${item.topics.at(-1)}`)
    assert.deepEqual(steps(last), item.topics)
    assert.match(last, /You are at stop 5 of 5/)
    assert.match(last, new RegExp(`data-step="${item.topics.at(-1)}"[^>]*aria-current="step"`))
    assert.match(last, /<span>Continue with /)
  }

  const selected = render('/map?topic=kv-cache')
  assert.equal(title(selected), 'KV cache')
  assert.doesNotMatch(selected, /Example plan/)
  assert.deepEqual(steps(selected), ['self-attention', 'prefill-decode', 'kv-cache'])
  assert.match(selected, /href="\/writings\/llm-inference-2-kv-cache\/#what-exactly-is-stored"/)
  const next = selected.slice(selected.indexOf('Leads to'))
  assert.match(next, /vLLM: paging and batching/, 'A plan says what comes after')
  assert.doesNotMatch(next, /Images as patches/, 'Unconnected topics should stay out of the panel')
  assert.equal(title(render('/map?group=inference&topic=kv-cache')), 'KV cache', 'Old links to a topic in an area')
  assert.equal(title(render('/map?q=cache&topic=kv-cache')), 'KV cache', 'Old links to a topic in a search')
  assert.deepEqual(steps(render('/map?topic=kv-cache&known=self-attention')), ['prefill-decode', 'kv-cache'], 'A shared plan keeps what its owner knew')
  assert.deepEqual(steps(render('/map?topic=kv-cache&known=nonsense,kv-cache')), ['self-attention', 'prefill-decode', 'kv-cache'], 'The goal always stays')

  const later = render('/map?path=build-agents&topic=react&known=react')
  assert.match(later, /<span>Continue with Multi-agent systems and guardrails/, 'A known stop leads on to the next one, not back')
  assert.match(render('/map?view=list&path=build-agents&topic=react'), /data-topic="guardrails"[^>]*href="\/map\?path=build-agents&amp;topic=guardrails&amp;view=list"/, 'The list keeps the path, like the map')

  const found = render('/map?q=KV%20cache')
  assert.ok(offered(found).length > 0 && offered(found).length < graph.nodes.length)
  assert.match(found, /<b>KV cache<\/b>/)
  assert.deepEqual(offered(render('/map?q=KV-CACHE')), offered(found))
  const empty = render('/map?q=zzzznoresults')
  assert.equal(offered(empty).length, 0)
  assert.equal(title(empty), 'No topics found')
  assert.equal(title(render('/map?group=invalid&path=invalid&topic=invalid')), 'vLLM: paging and batching')
  assert.doesNotMatch(render('/map?q=%3Cscript%3Ealert%281%29%3C%2Fscript%3E'), /<script>/, 'Search must stay plain text')
  console.log(`Topic map checks passed: ${graph.nodes.length} topics and plans, ${graph.edges.length} connections, ${paths.length} paths, ${published.length} published pages, search and shared URL views.`)
} finally {
  await server.close()
}
