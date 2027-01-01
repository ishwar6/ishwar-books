/** The numbers of the scene of the R1 page on distillation. They equal code/papers/deepseek-r1/results/r1_part6_maths.json. */
export const NAMES = ['A', 'B', 'C'], TEACHER = [0.7, 0.2, 0.1], STUDENT = [0.5, 0.3, 0.2]
/** Tokens sampled from the teacher with a fixed seed: how often each came up. */
export const DRAWS: Record<string, number[]> = { 10: [7, 1, 2], 100: [67, 25, 8], 1000: [687, 205, 108] }
export const SIZES = [10, 100, 1000]
export const loss = (counts: number[]) => counts.reduce((s, c, i) => s - c * Math.log(STUDENT[i]), 0) / counts.reduce((a, b) => a + b, 0)
/** The word-level loss: the mean of -ln(student), weighted by the teacher. */
export const WORD = TEACHER.reduce((s, p, i) => s - p * Math.log(STUDENT[i]), 0)
