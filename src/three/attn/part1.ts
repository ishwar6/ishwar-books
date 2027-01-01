/** The worked example: "it" asks, four words answer. The vectors are made up for the page; the rest is computed. */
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

/** "What real attention heads learn": Qwen2.5-0.5B, from code/attention/results/part1.json. One row for each word; its own word is last. */
export type Head = 'first' | 'before' | 'who'
export const WORDS = ['The', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired', '.']
export const HEADS: Record<Head, { layer: number; head: number; rows: number[][] }> = {
  first: { layer: 11, head: 7, rows: [[1], [1, 0], [1, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]] },
  before: { layer: 8, head: 7, rows: [[1], [0.95, 0.05], [0.014, 0.983, 0.0031], [0.0095, 0.0246, 0.9628, 0.0031], [0.0061, 0, 0.0826, 0.9098, 0.0015], [0.0878, 0, 0.0002, 0.1785, 0.7158, 0.0177], [0.1538, 0, 0, 0.0001, 0.0767, 0.7433, 0.0262], [0.0031, 0, 0, 0, 0, 0.0126, 0.9838, 0.0005], [0.0091, 0.0012, 0, 0, 0, 0, 0.2034, 0.7849, 0.0014], [0.074, 0.0021, 0.0128, 0.0001, 0, 0, 0.0005, 0.3078, 0.5909, 0.0118], [0.1221, 0, 0.0006, 0.0008, 0, 0, 0, 0.0001, 0.0653, 0.7756, 0.0354]] },
  who: { layer: 5, head: 5, rows: [[1], [0.7528, 0.2472], [0.0146, 0.9729, 0.0125], [0.1565, 0.7426, 0.0606, 0.0404], [0.3125, 0.5736, 0.0569, 0.0505, 0.0064], [0.6174, 0.283, 0.0234, 0.0242, 0.0035, 0.0485], [0.2376, 0.4072, 0.2048, 0.0917, 0.0103, 0.0206, 0.0279], [0.0141, 0.8335, 0.0749, 0.0437, 0.0042, 0.0197, 0.0047, 0.0052], [0.0902, 0.286, 0.2531, 0.1522, 0.0288, 0.1252, 0.0387, 0.0183, 0.0075], [0.0744, 0.7777, 0.0465, 0.0321, 0.0048, 0.0389, 0.0063, 0.014, 0.0027, 0.0027], [0.4397, 0.1442, 0.093, 0.0199, 0.0039, 0.0124, 0.0571, 0.0049, 0.0014, 0.0009, 0.2225]] },
}
export const IT = 7

/** The example of "All words at once": three words, two numbers each, and query = key = value = the word's vector. */
export const TRIO = [{ word: 'cat', x: [1, 0] }, { word: 'sat', x: [0, 1] }, { word: 'mat', x: [1, 1] }]
export const BEFORE = [0, 1, 2], AFTER = [2, 0, 1]   // which word stands at place 1, 2, 3
export type MaskMode = 'free' | 'causal'
function answers(mode: MaskMode, order: number[]) {
  const out: number[][] = []
  order.forEach((w, at) => {
    const power = order.map((v, j) => (mode === 'causal' && j > at ? 0 : Math.exp((TRIO[w].x[0] * TRIO[v].x[0] + TRIO[w].x[1] * TRIO[v].x[1]) / Math.SQRT2)))
    const total = power.reduce((a, b) => a + b, 0)
    out[w] = [0, 1].map((d) => order.reduce((sum, v, j) => sum + (power[j] / total) * TRIO[v].x[d], 0))
  })
  return out
}
export const ANSWER = { free: [answers('free', BEFORE), answers('free', AFTER)], causal: [answers('causal', BEFORE), answers('causal', AFTER)] }

/** "Three learned grids": one word of two numbers meets three grids. x = [1, 2] and the query grid are the example of the page, the rest is made up in the same size. */
export type Job = 'query' | 'key' | 'value'
export const JOBS: Job[] = ['query', 'key', 'value']
export const GRID: Record<Job, number[][]> = { query: [[2, 0], [0, 1]], key: [[0, 1], [1, 0]], value: [[1, 1], [0, 1]] }
export const ONE = [1, 2], OTHER = [2, 1]
/** Row i of the grid, taken x[i] times. */
export const taken = (x: number[], grid: number[][]) => grid.map((row, i) => row.map((n) => n * x[i]))
/** A vector times a grid: the taken rows, added up column by column. */
export const times = (x: number[], grid: number[][]) => taken(x, grid).reduce((sum, row) => sum.map((n, c) => n + row[c]))

/** "Cross-attention": opus-mt-en-de, fifth of six decoder layers, mean of its 8 heads, from code/attention/results/part1_cross.json. One row for each German token. */
export const ENGLISH = ['The', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired', '.', '(end)']
export const GERMAN = ['Die', 'Katze', 'saß', 'auf', 'der', 'Matt', '-e', ',', 'weil', 'sie', 'müde', 'war', '.', '(end)']
export const CROSS = [
  [0.3356, 0.1453, 0.0719, 0.0387, 0.0188, 0.0143, 0.0551, 0.02, 0.0123, 0.0132, 0.0631, 0.2119],
  [0.0181, 0.852, 0.0332, 0.0047, 0.003, 0.0142, 0.002, 0.0014, 0.001, 0.0017, 0.0045, 0.0642],
  [0.027, 0.0183, 0.4192, 0.1453, 0.0277, 0.0092, 0.0413, 0.0048, 0.0073, 0.0093, 0.0123, 0.2783],
  [0.0201, 0.017, 0.0474, 0.2961, 0.0655, 0.0149, 0.1796, 0.0072, 0.0045, 0.0261, 0.0265, 0.2952],
  [0.0014, 0.0009, 0.0055, 0.0267, 0.2863, 0.2748, 0.0421, 0.0032, 0.001, 0.0089, 0.011, 0.3382],
  [0.0003, 0.0068, 0.0022, 0.0075, 0.0131, 0.8681, 0.0118, 0.0014, 0.0006, 0.0027, 0.0053, 0.0802],
  [0.0024, 0.002, 0.0036, 0.0029, 0.0058, 0.03, 0.0337, 0.0068, 0.0027, 0.0025, 0.0195, 0.8881],
  [0.0103, 0.0062, 0.0682, 0.0179, 0.0106, 0.0087, 0.5299, 0.0121, 0.0082, 0.0111, 0.0334, 0.2833],
  [0.0041, 0.0035, 0.0045, 0.0029, 0.0031, 0.0029, 0.6425, 0.0886, 0.0359, 0.047, 0.0344, 0.1305],
  [0.003, 0.0036, 0.0008, 0.0007, 0.0031, 0.0025, 0.0294, 0.631, 0.0546, 0.1246, 0.0314, 0.1153],
  [0.0004, 0.0008, 0.0032, 0.0018, 0.0025, 0.0028, 0.0231, 0.0436, 0.066, 0.6956, 0.0479, 0.1122],
  [0.0008, 0.0014, 0.0157, 0.0018, 0.0028, 0.0037, 0.0383, 0.0627, 0.2077, 0.0289, 0.1599, 0.4765],
  [0.0075, 0.0062, 0.0136, 0.0054, 0.0045, 0.0048, 0.024, 0.0164, 0.0081, 0.0089, 0.4085, 0.4921],
  [0.0042, 0.0027, 0.0043, 0.0024, 0.0022, 0.0019, 0.0105, 0.0077, 0.0067, 0.0094, 0.1246, 0.8233],
]

/** "Heads that copy": layer 16, head 3 of Qwen2.5-0.5B, from code/attention/results/part1_heads.json. Each row: a token of the second copy, and its share for every token so far. */
export const LIST = { first: ['river', 'stone', 'green', 'seven', 'paper', 'lamp', 'horse', 'window'], rows: [
  [0.1012, 0.8481, 0.022, 0.0002, 0.0004, 0.0001, 0, 0.0002, 0.0278],
  [0.0007, 0.4094, 0.5892, 0.0004, 0, 0.0002, 0.0001, 0.0001, 0, 0],
  [0.0071, 0.0044, 0.036, 0.9442, 0.0079, 0.0001, 0, 0.0001, 0, 0, 0.0002],
  [0.0031, 0.0007, 0.0003, 0.0032, 0.9926, 0, 0, 0, 0, 0, 0, 0.0001],
  [0.0009, 0.0048, 0.0547, 0.0004, 0, 0.9387, 0, 0.0001, 0.0001, 0, 0.0001, 0.0001, 0],
  [0.0016, 0.0011, 0.0086, 0.0004, 0, 0.0077, 0.9306, 0.0484, 0.0001, 0, 0.0013, 0.0001, 0, 0.0001],
  [0.1438, 0.0011, 0.0033, 0.0154, 0.0009, 0.0015, 0.0363, 0.7937, 0.0003, 0.0002, 0.0002, 0.0014, 0.0002, 0, 0.0017],
] }
/** The same head at the second "cat" of "The cat sat on the mat because it was tired. The cat". `before` and `after`: how likely the model finds "sat" after the first and after the second "cat". */
export const AGAIN = { first: ['The', 'cat', 'sat', 'on', 'the', 'mat', 'because', 'it', 'was', 'tired', '.'], row: [0.6162, 0.0179, 0.3267, 0.0034, 0, 0.0002, 0.0095, 0.0007, 0.0184, 0.006, 0.0003, 0.0005, 0.0001], before: 0.0067, after: 0.4402 }
