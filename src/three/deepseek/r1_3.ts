/* The numbers behind the scene of the R1 pages on rewards (source part3.md). The same numbers are in the text and in eqs/r3.py. */
/** The chance that a group of `size` answers holds both right and wrong ones, when each is right with the chance `p`. */
export const useful = (p: number, size: number) => 1 - p ** size - (1 - p) ** size
export const CHANCES = [0, 0.01, 0.25, 0.5], SIZES = [2, 16, 64]
