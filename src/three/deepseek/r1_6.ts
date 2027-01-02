/** The numbers of the scene of the R1 page on distillation. They equal code/papers/deepseek-r1/results/r1_part6_maths.json. */
export const NAMES = ['A', 'B', 'C'], TEACHER = [0.7, 0.2, 0.1], STUDENT = [0.5, 0.3, 0.2]
/** Tokens sampled from the teacher with a fixed seed: how often each came up. */
export const DRAWS: Record<string, number[]> = { 10: [7, 1, 2], 100: [67, 25, 8], 1000: [687, 205, 108] }
export const SIZES = [10, 100, 1000]
export const loss = (counts: number[]) => counts.reduce((s, c, i) => s - c * Math.log(STUDENT[i]), 0) / counts.reduce((a, b) => a + b, 0)
/** The word-level loss: the mean of -ln(student), weighted by the teacher. */
export const WORD = TEACHER.reduce((s, p, i) => s - p * Math.log(STUDENT[i]), 0)

/** Our saved run: 16 problems with 4 answers each. Tokens of every answer, and what happened to it: 1 right, 0 wrong, c cut off at the limit. From results/part6_eval_gen.jsonl. */
export const LIMIT = 2048
export const RUNS: Record<string, { tokens: number[]; end: string }> = {
  base: {
    tokens: [1035, 816, 779, 736, 2048, 737, 1385, 1155, 2048, 2048, 2048, 2048, 2048, 739, 2048, 2048, 2048, 2048, 261, 2048, 2048, 2048, 2048, 2048, 847, 536, 450, 920, 457, 346, 457, 499, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 42, 2048, 652, 376, 552, 398, 314, 377, 2048, 588, 2048, 628, 2048, 2048, 2048, 2048, 404, 541, 2048, 176, 496, 206, 508, 518, 475],
    end: '0111c010ccccc1cccc0ccccc00001101ccccccc1c111111c1c1cccc11c110000',
  },
  distilled: {
    tokens: [2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 1496, 1519, 885, 1057, 2048, 2048, 2048, 2048, 2048, 2048, 1300, 2048, 2048, 2048, 1687, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 1765, 1181, 1129, 1081, 1128, 1800, 1558, 1488, 1065, 1311, 1364, 2048, 1458, 2048, 2048, 2048, 2048, 1151, 1379, 1328, 1382, 1131, 1091, 1081, 808, 1519, 1826, 2048, 823, 1366, 1636, 2048, 2048],
    end: 'cccccccc1111cccccc1ccc1cccccccc11111111111c1cccc1111111111c111cc',
  },
}
export const countOf = (run: string, kind: string) => [...RUNS[run].end].filter((e) => e === kind).length
