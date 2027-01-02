import { stepper } from './v4kit'

type Part = 'S' | 'Q' | 'T' | 'A'
const WIDE: Record<Part, number> = { S: 0.28, Q: 0.19, T: 0.44, A: 0.25 }, GAP = 0.025, LEFT = -1.24, LOW = [0.4, -0.42]
const key = (p: Part, n: number) => p + (n || '')
/** The text at a moment: `asked` questions, and `done` finished rounds. Old thoughts stay only with tools. */
function text(tools: boolean, asked: number, done: number) {
  const out: [Part, number][] = [['S', 0]]
  for (let n = 1; n <= asked; n++) { out.push(['Q', n]); if (n <= done) { if (tools || n === asked) out.push(['T', n]); out.push(['A', n]) } }
  return out
}
const SAY: Record<Part, string> = { S: 'start', Q: 'Q', T: 'thought', A: 'A' }

/** Above: the text that the model has already worked through. Below: the next prompt. Equal beginnings come from the cache. */
export const createPrefixScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.12, pitch: 0.24, pitchRange: [-0.2, 1.2], fit: [1.4, 1.0] },
  cells: [[10, 0.12], [10, 0.12]],
  names: [...Array<string>(20).fill(''), 'is-focus', 'is-focus'],
  modes: { tools: [1.5, 2.4, 1.5], chat: [1.5, 2.4, 1.5] },
  first: 'tools',
  tour: 3,
  place({ c, cells, mode, step, name }) {
    const tools = mode === 'tools', round = step < 2 ? 1 : 2, asked = step % 2 === 1
    const old = text(tools, round, round), next = text(tools, round + 1, round)
    let same = true
    const row = (r: number, parts: [Part, number][], show: boolean) => {
      let x = LEFT
      for (let i = 0; i < 10; i++) {
        const p = parts[i]
        if (!p || !show) { cells[r].hide(i); continue }
        if (r) same = same && !!old[i] && key(...old[i]) === key(...p)
        const w = WIDE[p[0]], hue = r ? (same ? c.green : c.pink) : p[0] === 'T' ? c.violet : p[0] === 'A' ? c.amber : p[0] === 'Q' ? c.blue : c.muted
        cells[r].set(i, x + w / 2, LOW[r], 0, w, 0.2, 0.2, hue)
        name(r * 10 + i, p[0] === 'T' || p[0] === 'S' ? SAY[p[0]] : key(...p), hue, x + w / 2, LOW[r] - 0.1, 0.1, 0, 14)
        x += w + GAP
      }
    }
    row(0, old, true)
    row(1, next, asked)
    name(20, 'the text so far', c.text, LEFT + 0.4, LOW[0] + 0.1, 0, 0, -24)
    if (asked) name(21, 'the next prompt', c.text, LEFT + 0.4, LOW[1] + 0.1, 0, 0, -24)
  },
}))
