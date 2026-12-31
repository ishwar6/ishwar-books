// Places the topics of src/data/graph.json on a globe. It runs with the content build, so a page load does no layout work.
const norm = (v) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l) }
/** Evenly spread directions on a sphere (Fibonacci spiral). */
const spread = (i, n) => {
  const y = 1 - ((i + 0.5) / n) * 2, r = Math.sqrt(1 - y * y), a = i * Math.PI * (3 - Math.sqrt(5))
  return [Math.cos(a) * r, y, Math.sin(a) * r]
}

/** Each area gets its own region. Topics push each other apart, and links pull related ones together. */
export function topicPositions({ nodes, edges, groups }) {
  const ids = Object.keys(groups), at = new Map(nodes.map((t, i) => [t.id, i]))
  const homes = Object.fromEntries(ids.map((g, i) => [g, spread(i, ids.length)]))
  const links = edges.map(([a, b]) => [at.get(a), at.get(b)])
  const pos = nodes.map((t, i) => { const j = spread(i, nodes.length); return norm(homes[t.group].map((h, k) => h + j[k] * 0.35)) })
  for (let step = 0; step < 140; step++) {
    const heat = 0.03 * (1 - step / 140) + 0.004
    const push = pos.map(() => [0, 0, 0])
    for (let i = 0; i < pos.length; i++) for (let j = i + 1; j < pos.length; j++) {
      const d = [0, 1, 2].map((k) => pos[i][k] - pos[j][k]), f = 0.13 / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 0.01)
      for (let k = 0; k < 3; k++) { push[i][k] += d[k] * f; push[j][k] -= d[k] * f }
    }
    for (const [a, b] of links) for (let k = 0; k < 3; k++) { const f = (pos[b][k] - pos[a][k]) * 0.6; push[a][k] += f; push[b][k] -= f }
    pos.forEach((p, i) => { const h = homes[nodes[i].group]; pos[i] = norm(p.map((x, k) => x + (push[i][k] + h[k] - x) * heat)) })
  }
  // well-connected topics sit a little further out
  return pos.map((p, i) => { const n = new Set(links.flatMap(([a, b]) => (a === i ? [b] : b === i ? [a] : []))).size; return p.map((x) => +(x * (0.9 + Math.min(0.16, n * 0.022))).toFixed(4)) })
}
