/** Part 4, "A real round, from our run": the first eight rounds with four guesses each. `kept` guesses stay, then the big model adds `own`. */
export const ROUNDS: { guesses: string[]; kept: number; own: string }[] = [
  { guesses: ['refrigerator', 'works', 'by', 'utilizing'], kept: 1, own: 'keeps' },
  { guesses: ['food', 'cold', 'by', 'utilizing'], kept: 2, own: 'through' },
  { guesses: ['a', 'process', 'called', 'refriger'], kept: 4, own: 'ation' },
  { guesses: ['.', 'Here', "'s", 'a'], kept: 1, own: 'It' },
  { guesses: ['works', 'by', 'using', 'a'], kept: 4, own: 'cycle' },
  { guesses: ['of', 'heat', 'and', 'cold'], kept: 1, own: 'heating' },
  { guesses: ['and', 'cooling', 'to', 'transfer'], kept: 2, own: '.' },
  { guesses: ['When', 'food', 'is', 'placed'], kept: 0, own: 'The' },
]
export const K = 4
/** The last token of the text before each round: the big model reads it together with the guesses. The table starts after the first one. */
export const LAST = ['…', ...ROUNDS.slice(0, -1).map((r) => r.own)]
/** Layers of the two models (num_hidden_layers in their config files). */
export const BIG_LAYERS = 36, SMALL_LAYERS = 24
/** Every token of those rounds in order, and who proposed it. */
export const TEXT = ROUNDS.flatMap((r) => [...r.guesses.slice(0, r.kept).map((word) => ({ word, guessed: true })), { word: r.own, guessed: false }])
/** Measured averages in milliseconds: one step of the 0.5B draft, and one pass of the 3B model over 1 token and over 5. */
export const DRAFT_MS = 9.9, ONE_MS = 30.9, CHECK_MS = 33.7
export const ROUND_MS = K * DRAFT_MS + CHECK_MS
