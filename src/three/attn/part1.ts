/** Part 1, the worked example: "it" asks, four words answer. The vectors are made up for the page; the rest is computed. */
export const ASK = [
  { word: 'cat', key: [1, 1, 0, 0], value: [10, 0] },
  { word: 'sat', key: [0, 0, 1, 0], value: [0, 0] },
  { word: 'mat', key: [1, 0, 0, 1], value: [0, 10] },
  { word: 'it', key: [0, 0, 0, 0], value: [0, 0] },
]
export const QUERY = [2, 2, 0, 0]
export const SCORE = ASK.map((a) => a.key.reduce((sum, k, i) => sum + k * QUERY[i], 0))
const power = SCORE.map((s) => Math.exp(s / Math.sqrt(QUERY.length))), total = power.reduce((a, b) => a + b, 0)
export const SHARE = power.map((p) => p / total)
export const MIX = [0, 1].map((d) => ASK.reduce((sum, a, i) => sum + SHARE[i] * a.value[d], 0))

/** Part 1, "What real attention heads learn": Qwen2.5-0.5B, from code/attention/results/part1.json. One row for each word; its own word is last. */
export type Head = 'first' | 'before' | 'who'
export const WORDS = ['The', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired', '.']
export const HEADS: Record<Head, { layer: number; head: number; rows: number[][] }> = {
  first: { layer: 11, head: 7, rows: [[1], [1, 0], [1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] },
  before: { layer: 8, head: 7, rows: [[1], [0.95, 0.05], [0.014, 0.983, 0.0031], [0.0095, 0.0246, 0.9628, 0.0031], [0.0061, 0, 0.0826, 0.9098, 0.0015], [0.0878, 0, 0.0002, 0.1785, 0.7158, 0.0177], [0.1538, 0, 0, 0.0001, 0.0767, 0.7433, 0.0262], [0.0031, 0, 0, 0, 0, 0.0126, 0.9838, 0.0005], [0.0091, 0.0012, 0, 0, 0, 0, 0.2034, 0.7849, 0.0014], [0.074, 0.0021, 0.0128, 0.0001, 0, 0, 0.0005, 0.3078, 0.5909, 0.0118], [0.1221, 0, 0.0006, 0.0008, 0, 0, 0, 0.0001, 0.0653, 0.7756, 0.0354]] },
  who: { layer: 5, head: 5, rows: [[1], [0.7528, 0.2472], [0.0146, 0.9729, 0.0125], [0.1565, 0.7426, 0.0606, 0.0404], [0.3125, 0.5736, 0.0569, 0.0505, 0.0064], [0.6174, 0.283, 0.0234, 0.0242, 0.0035, 0.0485], [0.2376, 0.4072, 0.2048, 0.0917, 0.0103, 0.0206, 0.0279], [0.0141, 0.8335, 0.0749, 0.0437, 0.0042, 0.0197, 0.0047, 0.0052], [0.0902, 0.286, 0.2531, 0.1522, 0.0288, 0.1252, 0.0387, 0.0183, 0.0075], [0.0744, 0.7777, 0.0465, 0.0321, 0.0048, 0.0389, 0.0063, 0.014, 0.0027, 0.0027], [0.4397, 0.1442, 0.093, 0.0199, 0.0039, 0.0124, 0.0571, 0.0049, 0.0014, 0.0009, 0.2225]] },
}
export const IT = 7
