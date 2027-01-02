import { film, mix, v } from './film'

/** The small MLP of the page: XA = [3, -1], then ReLU, then B = [2, 5]. */
type Lane = { name: string; hue: 'blue' | 'violet' | 'muted'; units: [unit: number, value: number][] }
const B = [2, 5]
const LANES: Record<string, Lane[]> = {
  alone: [{ name: 'one GPU', hue: 'muted', units: [[0, 3], [1, -1]] }],
  good: [{ name: 'GPU 0', hue: 'blue', units: [[0, 3]] }, { name: 'GPU 1', hue: 'violet', units: [[1, -1]] }],
  bad: [{ name: 'GPU 0', hue: 'blue', units: [[0, 5], [1, -1]] }, { name: 'GPU 1', hue: 'violet', units: [[0, -2], [1, 0]] }],
}
const relu = (x: number) => Math.max(0, x)
export const outputs = (m: string) => LANES[m].map((l) => l.units.reduce((a, [u, x]) => a + relu(x) * B[u], 0))
const UNIT = 0.1, ZERO = -0.3, COL = [-1.15, -0.1, 0.85], Z = (i: number, n: number) => (n === 1 ? 0 : i ? 0.5 : -0.5)

/** Bars go up for positive numbers and down for negative ones. ReLU removes every bar below the floor. */
export const create = film<{ stage: number; out: number[]; sum: number }>({
  modes: ['alone', 'good', 'bad'], still: 'bad', view: { fit: [2.05, 1.3], yaw: -0.3, pitch: 0.32 }, speed: 9, length: () => 4.6, rest: 3.4,
  build(kit) {
    const bar = kit.boxes(12, 0.06), floor = kit.boxes(6, 0.02)
    return (mode, t, { c, word }) => {
      const lanes = LANES[mode], at = t < 1.2 ? 0 : t < 2.4 ? 1 : t < 3.6 ? 2 : 3, out = outputs(mode), sum = out.reduce((a, b) => a + b, 0), wrong = sum !== 6
      for (let i = 0; i < 12; i++) bar.hide(i)
      const put = (id: number, x: number, z: number, n: number, hue: typeof c.blue) => {
        const h = n * UNIT
        bar.set(id, x, ZERO + h / 2, z, 0.2, Math.max(0.014, Math.abs(h)), 0.24, hue)
        word(`n${id}`, String(n).replace('-', '−'), v(x, ZERO + Math.max(0, h), z), c.text, 0, -13)
      }
      lanes.forEach((l, i) => {
        const z = Z(i, lanes.length), hue = l.hue === 'muted' ? c.green : c[l.hue], half = l.units.length === 1 ? 0 : 0.17
        l.units.forEach(([u, x], k) => {
          const dx = half * (k ? 1 : -1)
          put(i * 5 + k, COL[0] + dx, z, x, x < 0 ? c.pink : mix(hue, c.bg, u * 0.3))
          if (at >= 1) put(i * 5 + 2 + k, COL[1] + dx, z, relu(x), mix(hue, c.bg, u * 0.3))
        })
        if (at >= 2) put(i * 5 + 4, COL[2] - (at === 3 && lanes.length > 1 ? 0.12 : 0), z, out[i], hue)
        for (let k = 0; k < 3; k++) floor.set(i * 3 + k, COL[k], ZERO - 0.008, z, 0.82, 0.014, 0.44, mix(c.muted, c.bg, 0.72))
        word(`g${i}`, l.name, v(COL[0] - 0.42, ZERO, z), hue, lanes.length > 1 ? -26 : -10, lanes.length > 1 ? 0 : 22)
      })
      if (lanes.length === 1) for (let k = 3; k < 6; k++) floor.hide(k)
      if (at === 3 && lanes.length > 1) put(10, COL[2] + 0.42, 0, sum, wrong ? c.pink : c.green)
      word('h1', 'hidden', v(COL[0], ZERO - 0.3, 0.72), c.text, 0, 14)
      word('h2', 'ReLU', v(COL[1], ZERO - 0.3, 0.72), c.text, 0, 14)
      word('h3', at === 3 && lanes.length > 1 ? 'parts, sum' : 'output', v(COL[2], ZERO - 0.3, 0.72), c.text, 0, 14)
      return { stage: at, out: at >= 2 ? out : [], sum: at === 3 ? sum : -1 }
    }
  },
})
