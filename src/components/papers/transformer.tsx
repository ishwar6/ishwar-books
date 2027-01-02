import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/transformer')

/** The 3D scenes of the Attention Is All You Need pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_tf_look: paperScene({
    load: async () => (await from()).createLook, title: "One note, or an open book?", ask: "How the decoder reads", lines: 3,
    modes: [["one", "One vector"], ["look", "Attention"]],
    label: "Three words, each with a small vector of two numbers. First they pass through one another into a single vector in front. Then each word has its own line to a new mix, and the line of the word black is much thicker than the others.",
    note: "The three vectors and the weights are those of the calculation above. The height of a block is the size of one number.",
  }),
  pp_tf_turns: paperScene({
    load: async () => (await from()).createTurns, title: "Six turns, or one", ask: "How the layer works", lines: 3,
    modes: [["rnn", "Recurrent"], ["attn", "Self-attention"]],
    label: "Six words in a row. In the recurrent network six states appear one after the other, each further back in time, and the towers halve in height: the trace of word one fades. With self-attention six new vectors appear together, each with a line to every word.",
    note: "Depth is time: further back is later. A tower is the trace of word 1 in our one-number example. With self-attention all towers have the same height, because no fading is measured here.",
  }),
  pp_tf_clocks: paperScene({
    load: async () => (await from()).createClocks, title: "Three hands of the clock", ask: "What to show", lines: 3,
    modes: [["walk", "Walk along"], ["shift", "Move 5 places"]],
    label: "Three spirals, one above the other, along a line of 64 positions. The top one turns ten times, the middle one about three times and the lowest one once. A hand on each spiral shows the angle at one position. In the second mode two positions both move five places on, and their hands turn by the same angles.",
    note: "Pairs 0, 32 and 64 of the 256 pairs. Seen from the end, each pair of numbers (sine, cosine) is a hand on a dial.",
  }),
  pp_tf_query: paperScene({
    load: async () => (await from()).createQuery, title: "One query meets three keys", ask: "Query", lines: 4,
    modes: [["q1", "(1, 0)"], ["q2", "(0, 1)"], ["q3", "(1, 1)"]],
    label: "A flat map with three blue arrows, the keys, and one pink arrow, the query. A tower grows at the tip of each key, as high as its weight. Then a green ball moves over the map to the weighted average of the three values.",
    note: "The three values are 5 times the three keys, so each value lies at the tip of its key. The green ball is the output on the same map.",
  }),
  pp_tf_path: paperScene({
    load: async () => (await from()).createPath, title: "How far is word 1?", ask: "Layer type", lines: 3,
    modes: [["rnn", "Recurrent"], ["conv", "Dilated"], ["attn", "Attention"]],
    label: "Eight positions in a curved row, with the links of one kind of layer. An orange ball starts at word 1 and runs to output 8: along seven states in the recurrent layer, through two layers of the dilated convolution, and over one link with self-attention.",
    note: "Kernel 3, with dilation 1 in the first layer and 3 in the second. The thin lines are all the links of each layer.",
  }),
  pp_tf_shelf: paperScene({
    load: async () => (await from()).createShelf, title: "Pack the sentences", ask: "Order of the sentences", lines: 3,
    modes: [["given", "As given"], ["sorted", "Sorted"]],
    label: "Eight sentences as rows of blue tokens. In one batch each row is filled up with flat amber padding to 22 places. Sorted by length, the rows slide into three batches of similar length, and little amber is left.",
    note: "The eight sentences and the 48-slot limit of the example above.",
  }),
  pp_tf_beam: paperScene({
    load: async () => (await from()).createBeam, title: "Keep one sentence, or four", ask: "How to search", lines: 4,
    modes: [["greedy", "Greedy"], ["beam", "Beam of 4"]],
    label: "A tree of sentences that grows word by word. Higher means more likely. Greedy search keeps one branch at each step. Beam search keeps four, and its best final sentence starts with the second best first word and ends higher.",
    note: "A small made-up tree with three candidates after each sentence. The real model scores 58,101 tokens there.",
  }),
  pp_tf_split: paperScene({
    load: async () => (await from()).createSplit, title: "Cut, and put back", ask: "Step", lines: 4,
    modes: [["one", "One table"], ["split", "Split"], ["merge", "Merge"]],
    label: "Five tokens as five long rows of 512 numbers. Each row is cut in eight pieces. The pieces move apart into eight separate small tables, one behind the other, and then slide back into long rows.",
    note: "Five tokens are drawn. One small block stands for 64 numbers.",
  }),
}
