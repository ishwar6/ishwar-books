/* The numbers behind the scene of the R1 pages on rewards (source part3.md). The same numbers are in the text and in eqs/r3.py. */
/** The chance that a group of `size` answers holds both right and wrong ones, when each is right with the chance `p`. */
export const useful = (p: number, size: number) => 1 - p ** size - (1 - p) ** size
export const CHANCES = [0, 0.01, 0.25, 0.5], SIZES = [2, 16, 64]

/** Three ways to read a box. Each piece of the text is one step of the walk. */
const box = ['\\boxed', '{', '\\frac', '{', '\\sqrt', '{', '3', '}', '}', '{', '2', '}', '}'], open = ['\\boxed', '{', '\\frac', '{', '1', '}', '{', '2', '}']
export const READS: Record<string, { text: string[]; last: number; got: string; ok: boolean }> = {
  first: { text: box, last: 7, got: '\\frac{\\sqrt{3', ok: false },
  count: { text: box, last: 12, got: '\\frac{\\sqrt{3}}{2}', ok: true },
  open: { text: open, last: 8, got: 'no answer', ok: false },
}
/** How many braces are open after each piece. */
export const depths = (text: string[]) => { let d = 0; return text.map((t) => (d += t === '{' ? 1 : t === '}' ? -1 : 0)) }
