import { film, mix, v } from './film'

/** The 22 tokens of the JSON answer, cut by the real Qwen2.5 tokenizer. 1: the schema forces it. */
const TOKENS: [string, 0 | 1][] = [['{"', 1], ['employee', 1], ['":', 1], [' "', 1], ['A', 0], ['sha', 0], [' Rao', 0], ['",', 0], [' "', 1], ['leave', 1], ['_type', 1], ['":', 1], [' "', 1], ['annual', 0], ['",', 1], [' "', 1], ['days', 1], ['":', 1], [' ', 1], ['1', 0], ['2', 0], ['}', 1]]
const N = TOKENS.length, TURN = 0.42
/** Where the walker stands after each step. */
const single = TOKENS.map((_, i) => i), leaps = TOKENS.flatMap(([, f], i) => (f && TOKENS[i + 1]?.[1] ? [] : [i]))
const PATH: Record<string, number[]> = { one: single, jump: leaps }
export const steps = (m: string) => PATH[m].length
const spot = (i: number) => { const a = 2.5 + (i / (N - 1)) * Math.PI * 2.6; return v(Math.cos(a) * 1.12, -0.85 + (i / (N - 1)) * 1.35, Math.sin(a) * 1.12) }
const START = spot(-1)

/** A winding stair with one stone for each token. One model step is one hop. */
export const create = film<{ step: number; written: string }>({
  modes: ['one', 'jump'], still: 'jump', view: { fit: [1.6, 1.25], yaw: 0.2, pitch: 0.36 }, speed: 14, rest: 3,
  length: (m) => PATH[m].length * TURN + 0.2,
  build(kit) {
    const stone = kit.boxes(N, 0.12), walker = kit.balls(1, true)
    return (mode, t, { c, word }) => {
      const path = PATH[mode], k = Math.min(path.length, Math.floor(t / TURN)), u = k >= path.length ? 1 : t / TURN - k, from = k ? path[Math.min(k, path.length) - 1] : -1, to = k >= path.length ? path[path.length - 1] : path[k]
      const a = from < 0 ? START : spot(from), b = spot(to), e = Math.min(1, u * 1.35), p = k >= path.length ? b.clone() : a.clone().lerp(b, e), far = to - from
      // a leap follows the stair, so the ball passes over the stones that it skips
      if (k < path.length && far > 1) p.copy(spot(from + far * e))
      p.y += 0.2 + (k >= path.length ? 0 : Math.sin(e * Math.PI) * (0.14 + far * 0.05))
      const reached = k >= path.length ? N - 1 : e >= 1 ? to : from
      TOKENS.forEach(([, f], i) => { const s = spot(i); stone.set(i, s.x, s.y, s.z, 0.24, 0.09, 0.24, mix(f ? c.amber : c.blue, c.bg, i <= reached ? 0 : 0.6)) })
      walker.set(0, p.x, p.y, p.z, 0.18, 0.18, 0.18, c.green)
      const text = TOKENS.slice(from + 1, to + 1).map(([w]) => w).join('').trim() || 'space'
      if (k < path.length) word('now', text, p, TOKENS[to][1] ? c.amber : c.blue, 0, -24)
      else word('now', 'finished', p, c.green, 0, -24)
      return { step: k, written: TOKENS.slice(0, reached + 1).map(([w]) => w).join('') }
    }
  },
})
