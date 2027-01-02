import { BufferAttribute, BufferGeometry, DoubleSide, Mesh, MeshStandardMaterial } from 'three'
import { film, mix, part, v } from './film'

/** Llama 3.1 8B on an H100. GB that a step reads, GB of notes and GFLOP of attention for each token of a conversation. */
const W = 15.01, NOTES = 131072 / 1e9, LOOK = (32 * 4 * 4096) / 1e9, RIDGE = 989 / 3.35
/** FLOPs per byte of a batch of `b` conversations with `n` tokens each. */
export const perByte = (b: number, n: number) => (b * (W + n * LOOK)) / (W + b * n * NOTES)
export const share = (b: number, n: number) => Math.min(1, perByte(b, n) / RIDGE)
export const LENGTHS: Record<string, number> = { '128': 128, '4096': 4096, '32768': 32768 }
const B = 10, N0 = 7, N1 = 15, NX = 160, NZ = 120   // batch 1 to 1,024 and 128 to 32,768 tokens, both in doublings
const WIDE = 2.5, DEEP = 1.9, TALL = 1.25, FLOOR = -0.62
const X = (log: number) => (log / B - 0.5) * WIDE, Z = (log: number) => ((log - N0) / (N1 - N0) - 0.5) * DEEP, Y = (s: number) => FLOOR + s * TALL

export const create = film<{ batch: number; work: number; part: number }>({
  modes: ['128', '4096', '32768'], still: '4096', view: { fit: [1.95, 1.4], yaw: -0.5, pitch: 0.42, distance: 5.2 }, length: () => 5, rest: 3,
  build(kit) {
    const pos: number[] = [], index: number[] = [], level: number[] = []
    for (let j = 0; j <= NZ; j++) for (let i = 0; i <= NX; i++) {
      const b = (i / NX) * B, n = N0 + (j / NZ) * (N1 - N0), s = share(2 ** b, 2 ** n)
      pos.push(X(b), Y(s), Z(n))
      level.push(s)
      if (i < NX && j < NZ) { const k = j * (NX + 1) + i; index.push(k, k + NX + 1, k + 1, k + 1, k + NX + 1, k + NX + 2) }
    }
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(pos), 3)), paintOn = new BufferAttribute(new Float32Array(pos.length), 3)
    g.setAttribute('color', paintOn)
    g.setIndex(index)
    g.computeVertexNormals()
    kit.root.add(new Mesh(g, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.75 })))
    const paths = Object.fromEntries(Object.entries(LENGTHS).map(([k, n]) => [k, kit.line(Array.from({ length: 81 }, (_, i) => v(X((i / 80) * B), Y(share(2 ** ((i / 80) * B), n)) + 0.015, Z(Math.log2(n)))), 0.014)]))
    const ball = kit.balls(1, true), edge = kit.boxes(4, 0.02)
    let last = ''
    return (mode, t, { c, word, small }) => {
      const key = c.bg.getHexString() + c.blue.getHexString()
      if (key !== last) {
        last = key
        level.forEach((s, i) => { const m = mix(mix(mix(c.blue, c.bg, 0.55), c.blue, Math.min(1, s * 1.3)), c.amber, part(s, 0.86, 0.98)); paintOn.setXYZ(i, m.r, m.g, m.b) })
        paintOn.needsUpdate = true
      }
      const n = LENGTHS[mode], log = part(t, 0.3, 4.7) * B, b = 2 ** log
      Object.entries(paths).forEach(([k, l]) => { l.mesh.material.color.copy(k === mode ? c.text : mix(c.text, c.blue, 0.65)); l.show(k === mode ? log * 8 : 0) })
      ball.set(0, X(log), Y(share(b, n)) + 0.06, Z(Math.log2(n)), 0.12, 0.12, 0.12, c.green)
      const rail = mix(c.muted, c.bg, 0.3)
      edge.set(0, 0, FLOOR - 0.02, DEEP / 2, WIDE, 0.016, 0.016, rail)
      edge.set(1, WIDE / 2, FLOOR - 0.02, 0, 0.016, 0.016, DEEP, rail)
      edge.set(2, -WIDE / 2, FLOOR - 0.02, 0, 0.016, 0.016, DEEP, rail)
      edge.set(3, WIDE / 2, FLOOR + TALL / 2, -DEEP / 2, 0.016, TALL, 0.016, rail)
      word('batch', small ? 'batch: 1 to 1,024' : 'bigger batch: 1 to 1,024', v(0.1, FLOOR, DEEP / 2), c.text, 0, 24)
      word('long', 'longer chats', v(WIDE / 2, FLOOR, -0.15), c.text, 10, 20)
      word('roof', 'the roof: all cores busy', v(0.75, Y(1), -DEEP / 2), c.amber, -24, -18)
      return { batch: Math.round(b), work: Math.round(perByte(b, n) * 10) / 10, part: Math.round(share(b, n) * 1000) / 10 }
    }
  },
})
