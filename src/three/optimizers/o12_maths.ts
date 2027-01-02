/** The narrow valley of the optimizer section, and the walks of its first two source parts. All numbers are calculated here. */
const CURVE = [1, 20]
export const loss = (x: number, y: number) => (CURVE[0] * x * x + CURVE[1] * y * y) / 2
type Two = [number, number]
type Step = (g: number, t: number, s: { m: number; v: number }) => number
/** A rule gives the move of one weight from its slope. Each weight has its own memory. */
const walk = (rule: Step, steps: number): Two[] => {
  const w: Two = [10, 1], mem = [{ m: 0, v: 0 }, { m: 0, v: 0 }], path: Two[] = [[10, 1]]
  for (let t = 1; t <= steps; t++) {
    for (const i of [0, 1]) w[i] -= rule(CURVE[i] * w[i], t, mem[i])
    path.push([w[0], w[1]])
  }
  return path
}
const plain = (lr: number): Step => (g) => lr * g
const heavy = (lr: number, beta: number): Step => (g, _, s) => lr * (s.m = beta * s.m + g)
const adagrad = (lr: number): Step => (g, _, s) => (lr * g) / (Math.sqrt((s.v += g * g)) + 1e-10)
const rms = (lr: number, b: number): Step => (g, _, s) => (lr * g) / (Math.sqrt((s.v = b * s.v + (1 - b) * g * g)) + 1e-8)
const adam = (lr: number, b1: number, b2: number): Step => (g, t, s) => {
  s.m = b1 * s.m + (1 - b1) * g
  s.v = b2 * s.v + (1 - b2) * g * g
  return (lr * (s.m / (1 - b1 ** t))) / (Math.sqrt(s.v / (1 - b2 ** t)) + 1e-8)
}
export const WALKS: Record<string, Two[]> = {
  slow: walk(plain(0.05), 50), plain: walk(plain(0.09), 50), wild: walk(plain(0.105), 8),
  light: walk(heavy(0.09, 0.5), 50), heavy: walk(heavy(0.09, 0.9), 50),
  ada1: walk(adagrad(1), 50), ada2: walk(adagrad(2), 50),
  rms: walk(rms(0.5, 0.9), 50), adam: walk(adam(0.5, 0.9, 0.999), 80),
}
/** The first step after which the loss stays at or below 0.01, if the walk gets there. */
export const arrives = (mode: string) => { const p = WALKS[mode]; let t = p.length; while (t > 0 && loss(...p[t - 1]) <= 0.01) t--; return t < p.length ? t : null }
