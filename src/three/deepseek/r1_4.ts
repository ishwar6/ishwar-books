/** The worked example of the page: 64 sampled answers to one question whose answer is a whole number from 0 to 999.
 *  The counts are the expected counts, rounded to whole ballots. Which wrong squares they land on is our own choice. */
export const K = 64, WIDE = 40, DEEP = 25, RIGHT = 204
export type VoteMode = 'scatter' | 'agree'
const SPOTS = [17, 58, 93, 131, 176, 239, 288, 317, 362, 405, 451, 498, 533, 587, 612, 668, 721, 779, 846, 935]
const TRAP = 510
/** [value, ballots] with the right value first. */
export const PILES: Record<VoteMode, [number, number][]> = {
  scatter: [[RIGHT, 26], ...SPOTS.map((v, i): [number, number] => [v, i % 10 === 9 ? 1 : 2])],
  agree: [[RIGHT, 26], [TRAP, 29], [93, 2], [288, 2], [451, 2], [779, 2], [935, 1]],
}
/** Exact chance that the vote of 64 is right, from code/papers/deepseek-r1/r1_part4_vote.py. */
export const CHANCE: Record<VoteMode, string> = { scatter: 'above 0.999', agree: '0.308' }
export const top = (m: VoteMode) => PILES[m].slice(1).reduce((a, b) => (b[1] > a[1] ? b : a))
/** The ballots in the order in which they fall: every tower grows at its own steady rate. */
export const BALLOTS: Record<VoteMode, { pile: number; level: number }[]> = Object.fromEntries((Object.keys(PILES) as VoteMode[]).map((m) => [m,
  PILES[m].flatMap(([, n], pile) => Array.from({ length: n }, (_, level) => ({ pile, level, at: (level + ((pile * 0.37) % 1) * 0.9 + 0.05) / n }))).sort((a, b) => a.at - b.at).map(({ pile, level }) => ({ pile, level }))])) as Record<VoteMode, { pile: number; level: number }[]>
