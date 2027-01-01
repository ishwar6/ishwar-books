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

/** Scene 4: one state of one number. Each token first fades it by (1 - g), then adds g times its input (Theorem 1 of the Mamba paper). */
export type Step = 'fixed' | 'selective'
export const INPUTS = [4, 0, 0, 2, 9, 0, 0, 0]
/** fixed: the same g for every token (a fixed step, as in S4). selective: g comes from the token (Mamba), large at 4 and 9, small elsewhere. */
export const GATES: Record<Step, number[]> = { fixed: INPUTS.map(() => 0.4), selective: [0.9, 0.05, 0.05, 0.05, 0.9, 0.05, 0.05, 0.05] }
/** The state after the first n tokens, and the state after the fade of token n (before its write). */
export function stateAfter(step: Step, n: number) {
  let h = 0
  for (let t = 0; t < n; t++) h = (1 - GATES[step][t]) * h + GATES[step][t] * INPUTS[t]
  return h
}
export const faded = (step: Step, n: number) => (n ? (1 - GATES[step][n - 1]) * stateAfter(step, n - 1) : 0)

/** Scene 5: one block of Qwen3-Next. A brick is 1 MiB: one memory layer, or the keys and values of 512 tokens. */
export type Blend = 'mixed' | 'lists'
export const QWEN = { lists: 12, memories: 36, kvHeads: 2, headSize: 256, heads: 32, dk: 128, dv: 128, bytes: 2 }
export const PER_TOKEN = 2 * QWEN.kvHeads * QWEN.headSize * QWEN.bytes
export const ONE_MEMORY = QWEN.heads * QWEN.dk * QWEN.dv * QWEN.bytes
export const LAST = 262144
/** The lengths that the scene shows: each one is twice the one before. */
export const LENGTHS = Array.from({ length: 12 }, (_, i) => 128 * 2 ** i)
/** Bytes of the whole model after n tokens. */
export const wholeModel = (blend: Blend, n: number) => (blend === 'mixed' ? QWEN.lists * PER_TOKEN * n + QWEN.memories * ONE_MEMORY : (QWEN.lists + QWEN.memories) * PER_TOKEN * n)
/** 1536 KiB stays 1.5 MiB: the largest unit that gives a number of 1 or more. */
export function size(bytes: number) {
  const k = bytes >= 2 ** 30 ? 30 : bytes >= 2 ** 20 ? 20 : 10
  return `${+(bytes / 2 ** k).toFixed(2)} ${{ 30: 'GiB', 20: 'MiB', 10: 'KiB' }[k]}`
}
/** The pile of b bricks as a box: it doubles along one side after the other, so 512 bricks are 8 x 8 x 8. */
export function pileSides(b: number) {
  const s = [1, 1, 1], k = Math.max(0, Math.round(Math.log2(b)))
  for (let i = 0; i < k; i++) s[i % 3] *= 2
  return { wide: s[0], deep: s[1], high: s[2] * Math.min(1, b) }
}

/** Scene 6: one head, five words. The head has nothing to say. Made-up values; the first one is 0, as a sink gives little. */
export type Gate = 'none' | 'shut' | 'part'
export const WORDS = ['So', 'it', 'is', 'hot', 'now']
export const VALUES = [[0, 0], [6, -1], [3, -4], [7, -2], [4, -3]]
/** Scores after the head has learned to park its attention: 3 for the first word and 0 for the rest. */
const PARKED = [3, 0, 0, 0, 0]
export const OPEN: Record<Gate, number[]> = { none: [1, 1], shut: [0.05, 0.05], part: [0.95, 0.05] }
/** `acted`: the head has used its way out (parking, or the gate). */
export function gateShares(gate: Gate, acted: boolean) {
  const e = WORDS.map((_, i) => Math.exp(gate === 'none' && acted ? PARKED[i] : 0)), sum = e.reduce((a, b) => a + b, 0)
  return e.map((x) => x / sum)
}
export const headOut = (gate: Gate, acted: boolean) => [0, 1].map((d) => gateShares(gate, acted).reduce((s, a, i) => s + a * VALUES[i][d], 0))
export const gated = (gate: Gate, acted: boolean) => headOut(gate, acted).map((y, d) => y * (acted ? OPEN[gate][d] : 1))

/** Scene 7: the 30 models of results/part4_models.json: name, bytes per token, and every design that the model uses. The first design is its row. */
export type Design = 'full' | 'windows' | 'notes' | 'sparse' | 'hybrids'
export const SKY: { name: string; bytes: number; uses: Design[] }[] = [
  { name: 'GLM-4.5', bytes: 376832, uses: ['full'] },
  { name: 'Mistral Medium 3.5 128B', bytes: 360448, uses: ['full'] },
  { name: 'Llama 3.3 70B', bytes: 327680, uses: ['full'] },
  { name: 'Granite 4.2 30B', bytes: 262144, uses: ['full'] },
  { name: 'MiniMax-M2', bytes: 253952, uses: ['full'] },
  { name: 'Qwen3-235B-A22B', bytes: 192512, uses: ['full'] },
  { name: 'MiniMax-M3', bytes: 122880, uses: ['sparse'] },
  { name: 'Qwen3.8-2.4T-A95B', bytes: 94208, uses: ['hybrids'] },
  { name: 'GLM-5', bytes: 89856, uses: ['sparse', 'notes'] },
  { name: 'Gemma 3 27B', bytes: 81920, uses: ['windows'] },
  { name: 'Mistral Large 4', bytes: 71424, uses: ['sparse', 'notes'] },
  { name: 'Kimi K2', bytes: 70272, uses: ['notes'] },
  { name: 'DeepSeek-V3.2', bytes: 70272, uses: ['sparse', 'notes'] },
  { name: 'Olmo 3.1 32B', bytes: 65536, uses: ['windows'] },
  { name: 'Gemma 4 31B', bytes: 51200, uses: ['windows'] },
  { name: 'MiMo-V2.5-Pro', bytes: 51200, uses: ['windows'] },
  { name: 'MiniMax-M1', bytes: 40960, uses: ['hybrids'] },
  { name: 'gpt-oss-120b', bytes: 36864, uses: ['windows'] },
  { name: 'Qwen3.5-397B-A17B', bytes: 30720, uses: ['hybrids'] },
  { name: 'Kimi K3', bytes: 27648, uses: ['hybrids', 'notes'] },
  { name: 'Qwen3-Next-80B-A3B', bytes: 24576, uses: ['hybrids'] },
  { name: 'Qwen4-35B-A3B', bytes: 20480, uses: ['hybrids', 'sparse'] },
  { name: 'Granite 4.0-H Small', bytes: 16384, uses: ['hybrids'] },
  { name: 'Jamba2 Mini', bytes: 16384, uses: ['hybrids'] },
  { name: 'Nemotron 3 Ultra 550B-A55B', bytes: 12288, uses: ['hybrids'] },
  { name: 'GLM-5.3-Flash', bytes: 11264, uses: ['hybrids', 'sparse', 'notes'] },
  { name: 'Kimi Linear 48B', bytes: 8064, uses: ['hybrids', 'notes'] },
  { name: 'Nemotron 3 Nano 30B-A3B', bytes: 6144, uses: ['hybrids'] },
  { name: 'DeepSeek-V4-Flash', bytes: 3514, uses: ['sparse'] },
  { name: 'DeepSeek-V4.1-Flash', bytes: 890, uses: ['sparse'] },
]
export const DESIGNS: Design[] = ['full', 'windows', 'notes', 'sparse', 'hybrids']
export const usersOf = (d: Design) => SKY.filter((m) => m.uses.includes(d))
