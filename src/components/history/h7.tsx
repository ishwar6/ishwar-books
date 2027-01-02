import type { ReactNode } from 'react'
import { JOINS, PLACES, SHARES, SPOTS, loss, pieces, score, short, small, tokens, arrivals, TURNS } from '../../three/history/maths7'
import { Lesson, num } from './Lesson'

const scenes = () => import('../../three/history/p7')

function Budget() {
  return (
    <Lesson load={async () => (await scenes()).createBudgetScene} title="One budget is a road" group="Place on the map" modes={[['gopher', 'Gopher'], ['chinchilla', 'Chinchilla'], ['best', 'Lowest']]}
      label="A landscape that shows the loss. It falls toward larger models and toward more reading. An orange road joins all points that cost the same. The road goes down and up again like a shallow valley. Gopher stands on its high side, Chinchilla lower, and the lowest point is near Chinchilla."
      rows={(m) => { const [n, d] = SPOTS[m]; return [['Weights', `${m === 'best' ? (n / 1e9).toFixed(1) : n / 1e9} billion`], ['Tokens for each weight', d / n < 2 ? (d / n).toFixed(1) : Math.round(d / n)], ['Lost to small size', small(n).toFixed(4)], ['Lost to little reading', short(d).toFixed(4), m === 'gopher' ? 'bad' : undefined], ['Loss', loss(n, d).toFixed(4), m === 'gopher' ? undefined : 'good']] }}
      say={(m) => m === 'gopher' ? 'A large model that read too little. It stands high on the data side.' : m === 'chinchilla' ? 'About the same budget, and a lower place.' : 'Here the two losses balance. By this fit the best model is even smaller.'}
      note="Drawn from the fitted formula above. The road is Gopher’s budget as the paper counts it, so the two models lie close to it and not exactly on it." />
  )
}

function Tiles() {
  return (
    <Lesson load={async () => (await scenes()).createTilesScene} title="The most frequent pair joins" group="What to do" modes={[['learn', 'Learn the joins'], ['use', 'Cut “lowest”']]}
      label="Four words stand as rows of letter tiles. A row is deeper when its word is more frequent. Step by step the most frequent pair of tiles becomes one tile: first e and s, then es and t. In the second view the same joins cut the new word lowest into low and est."
      rows={(m, k) => [['Join', `${k} of ${JOINS.length}`], ['Pair', k ? `${JOINS[k - 1][0]} + ${JOINS[k - 1][1]}` : '...'], ...(m === 'learn' ? [['Seen', k ? `${JOINS[k - 1][2]} times` : '...'], ['Tiles in the whole text', tokens(k)]] as [string, string | number][] : [['Pieces of “lowest”', pieces('lowest', k).length]] as [string, number][])]}
      say={(m, k, last) => m === 'use' ? (last ? 'The new word is two known pieces: “low” and “est”.' : k && pieces('lowest', k).length < pieces('lowest', k - 1).length ? 'This pair is in the word, so it joins.' : k ? 'This pair is not in the word. Nothing happens.' : 'The word was never in the text. Start with letters.') : last ? 'Frequent parts are now single tiles.' : k ? 'The orange tiles have just joined, in every word.' : 'At first every letter is a tile.'}
      note="The toy text of the 2016 paper. The sign _ marks the end of a word. The depth of a row is the count of its word." />
  )
}

function Hands() {
  return (
    <Lesson load={async () => (await scenes()).createHandsScene} title="Only the distance counts" group="Positions" modes={[['near', '3 and 1'], ['late', '102 and 100'], ['far', '5 and 1']]}
      label="Two dials with one hand each, a key and a query. Each hand turns by the same small angle for every position in the text. A third dial lays the two hands on top of each other. At positions 3 and 1 and at 102 and 100 the angle between them is the same. At 5 and 1 it is another one."
      rows={(m, k) => [['Query at, key at', PLACES[m].join(', ')], ['Distance', PLACES[m][0] - PLACES[m][1]], ['Turned by', `${(PLACES[m][0] * 0.3).toFixed(1)} and ${(PLACES[m][1] * 0.3).toFixed(1)}`], ['Score', k > TURNS ? num(score(m), 4) : '...', k > TURNS ? (m === 'far' ? 'bad' : 'good') : undefined]]}
      say={(m, k) => k <= TURNS ? 'Each hand turns by 0.3 for every position.' : m === 'near' ? 'Two words apart.' : m === 'late' ? 'Much later in the text, still two apart: the angle and the score are the same.' : 'Four apart: the angle is another one, and so is the score.'}
      note="The query (1, 0.5) and the key (0.8, −0.2) of the text. Angles are in radians: 6.28 is a full turn. A real vector has many such pairs, each with its own speed." />
  )
}

const sizes: Record<string, number[][]> = {}
/** how many tokens the busiest and the idlest expert have after k arrivals */
const ends = (m: string, k: number) => { const all = (sizes[m] ??= arrivals(m).reduce<number[][]>((s, { e }) => { const l = s[s.length - 1]; s.push([l[0] + (e === 0 ? 1 : 0), l[1] + (e === 7 ? 1 : 0)]); return s }, [[0, 0]])); return all[k] }
function Crowd() {
  return (
    <Lesson load={async () => (await scenes()).createCrowdScene} title="A hundred tokens, eight experts" group="Router" modes={[['none', 'No help'], ['bias', 'Moving bias']]}
      label="Balls fall on eight places, one for each expert. Without help one tower gets 32 of 100 balls and the last expert gets a single one. With a moving bias the towers are almost equal, from 17 down to 8."
      rows={(m, k) => [['Tokens sent', `${k} of 100`], ['Busiest, idlest', ends(m, k).join(', ')], ['Measured shares', `${SHARES[m][0]}%, ${SHARES[m][7]}%`, m === 'none' ? 'bad' : 'good']]}
      say={(m, _, last) => !last ? 'The router sends each token to one expert.' : m === 'none' ? 'Everybody waits for the tall tower, and the last expert learns almost nothing.' : 'Busy experts were made less attractive, idle ones more. The work is spread.'}
      note="The final shares of our test, rounded to 100 balls. The order of arrival is only for the picture." />
  )
}

const CUT: Record<string, [holds: string, talk: string, what: string]> = {
  data: ['the whole model', 'once for each step', 'Two full copies read different examples. Then they average their corrections.'],
  matrix: ['half of every layer', 'inside every layer', 'Every layer is cut in two. So the halves must talk in each layer, over fast links.'],
  stack: ['2 of the 4 layers', 'once between the parts', 'Like an assembly line: the first machine hands its result to the second.'],
}
function Split() {
  return (
    <Lesson load={async () => (await scenes()).createSplitScene} title="Three ways to share the work" group="What to cut" modes={[['data', 'The data'], ['matrix', 'The matrices'], ['stack', 'The stack']]}
      label="A block of four layers is shared by two machines. In the first view each machine gets a full copy. In the second view every layer is cut into a left and a right half. In the third view one machine gets the two lower layers and the other the two upper ones. Green bars show where the machines must talk."
      rows={(m, k) => [['Each machine holds', k ? CUT[m][0] : '...', 'opt-words'], ['They talk', k > 1 ? CUT[m][1] : '...', 'opt-words']]}
      say={(m, k) => k ? CUT[m][2] : 'One model with four layers.'}
      note="A toy model on two machines. The green bars show the way forward only, and for the copies the averaging. Real runs use all three cuts together." />
  )
}

function Ahead() {
  return (
    <Lesson load={async () => (await scenes()).createAheadScene} title="Four guesses, one pass" group="Way to write" modes={[['draft', 'With guesses'], ['plain', 'Word by word']]}
      label="Below, a small model lays down four words: on, the, old, mat. Above, the large model looks at all four in one pass. It keeps on and the, replaces old with red, and mat is thrown away. In the second view the large model needs one pass for each word."
      rows={(m, k) => { const draft = m === 'draft', p = draft ? (k >= 5 ? 1 : 0) : Math.ceil(k / 2), w = draft ? (k >= 6 ? 3 : 0) : Math.ceil(k / 2); return [['Passes of the large model', p], ['Words that are final', w, w === 3 ? 'good' : undefined], ['Guesses kept', draft ? (k >= 6 ? '2 of 4' : '...') : 'no guesses', 'opt-words']] }}
      say={(m, k, last) => m === 'plain' ? (last ? 'The same three words, and three slow passes.' : 'One slow pass for each word.') : k < 5 ? 'The small model writes ahead. It is fast, and sometimes wrong.' : k === 5 ? 'The large model checks all four together.' : k === 6 ? 'Two guesses are right. The first wrong one is repaired.' : '“Mat” was a guess for the text after “old”, so it is thrown away.'}
      note="The example of the drawing. Orange: a guess. Green: kept. Blue: written by the large model." />
  )
}

/** The 3D scenes of source part 7 of the history section. Every key starts with ds_h7_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h7_budget: Budget, ds_h7_tiles: Tiles, ds_h7_hands: Hands, ds_h7_crowd: Crowd, ds_h7_split: Split, ds_h7_ahead: Ahead }
