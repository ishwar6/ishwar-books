/** Scene 1: every word writes one key-value pair into one small matrix. Made-up numbers from 0 to 1. */
export const D = 4
const noise = (i: number, d: number, s: number) => { const x = Math.sin(i * 12.9898 + d * 78.233 + s * 37.719) * 43758.5453; return x - Math.floor(x) }
export const keyOf = (i: number) => Array.from({ length: D }, (_, d) => 0.1 + 0.9 * noise(i, d, 1))
export const valueOf = (i: number) => Array.from({ length: D }, (_, d) => 0.1 + 0.9 * noise(i, d, 2))
/** Numbers in the list after n words, and in the memory (the matrix S and the vector z). */
export const inList = (n: number) => n * 2 * D
export const IN_MEMORY = D * D + D

/** Scene 2: three names with keys at right angles, so every name has its own pillar. */
export type Rule = 'add' | 'correct' | 'forget'
export const NAMES = ['x', 'y', 'z']
export const STORY: { say: string; name?: number; value?: number }[] = [
  { say: 'x = 1', name: 0, value: 1 }, { say: 'y = 7', name: 1, value: 7 }, { say: 'x = 5', name: 0, value: 5 }, { say: 'z = 4', name: 2, value: 4 },
  { say: 'y = 2', name: 1, value: 2 }, { say: 'a new topic' }, { say: 'x = 3', name: 0, value: 3 },
]
/** What the memory holds after the first n events. */
export function memory(rule: Rule, n: number) {
  let s = [0, 0, 0]
  for (const e of STORY.slice(0, n)) {
    if (e.name === undefined) { if (rule === 'forget') s = s.map(() => 0) }
    else s[e.name] = rule === 'add' ? s[e.name] + e.value! : e.value!
  }
  return s
}
/** What a careful reader would say after n events. */
export const truth = (n: number) => {
  const t: (number | null)[] = [null, null, null]
  for (const e of STORY.slice(0, n)) e.name === undefined ? t.fill(null) : (t[e.name] = e.value!)
  return t
}

/** Scene 3: two facts whose keys overlap by 0.6. The memory is one row of two numbers, so its answers form a flat sheet over all keys. */
export type Way = 'add' | 'correct'
export const FACTS: { name: string; key: [number, number]; value: number }[] = [{ name: 'A', key: [1, 0], value: 10 }, { name: 'B', key: [0.6, 0.8], value: 5 }]
export function sheet(way: Way, n: number) {
  const s = [0, 0]
  for (const f of FACTS.slice(0, n)) {
    const gap = f.value - (way === 'correct' ? s[0] * f.key[0] + s[1] * f.key[1] : 0)
    s[0] += gap * f.key[0]
    s[1] += gap * f.key[1]
  }
  return s
}
export const answer = (way: Way, n: number, i: number) => { const s = sheet(way, n); return s[0] * FACTS[i].key[0] + s[1] * FACTS[i].key[1] }
