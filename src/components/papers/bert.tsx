import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/bert')

/** The 3D scenes of the BERT pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_bt_fill: paperScene({
    load: async () => (await from()).createFill, title: "Which blank first?", ask: "Order of writing", lines: 4,
    modes: [["sure", "Surest first"], ["left", "Left to right"]],
    label: "Eight blanks in a row. BERT fills the full stop first, then words at the start and near the end, and last the words in the middle. A tower on each word shows how sure it was. In the other mode the blanks are filled from left to right.",
    note: "The eight steps of our run, after the prompt “the best thing about a quiet morning is”. A tower is p. In the second mode only the order is shown, and nothing is measured.",
  }),
  pp_bt_sides: paperScene({
    load: async () => (await from()).createSides, title: "What can the blank see?", ask: "What the model reads", lines: 3,
    modes: [["left", "Left side"], ["both", "Both sides"]],
    label: "The words of the sentence stand around a blank. With a left-to-right model only four words send a line to the blank, and the tower of its best guess is very low. With both sides eight words send lines, and the tower of bank is almost full.",
    note: "The pale frame is a chance of 1. GPT-2 and BERT are two models, so compare what each one may see, not who is better.",
  }),
  pp_bt_sum: paperScene({
    load: async () => (await from()).createSum, title: "Three vectors become one", ask: "Step", lines: 4,
    modes: [["add", "Add"], ["norm", "LayerNorm"]],
    label: "Three arrows, put end to end: a blue one for the token dog, an orange one for segment A and a violet one for position 2. A green arrow from start to end is their sum. Then the view zooms out and LayerNorm makes the green arrow about eleven times longer.",
    note: "The lengths are real. The directions are simplified: 768 numbers do not fit in three, so the arrows stand almost at right angles, which gives the right sum.",
  }),
  pp_bt_leak: paperScene({
    load: async () => (await from()).createLeak, title: "The answer leaks back", ask: "Model", lines: 3,
    modes: [["one", "1 layer"], ["two", "2 layers"], ["mask", "Masked"]],
    label: "Three words on a floor and one or two floors above them. In the two-layer model an orange ball carries the answer cat up to the word sat, and from there back to the place that must guess it. In the masked model the word is missing at the bottom, so nothing can leak.",
    note: "The losses are those of the small models B and C above. In the third mode every place may look at every place, and only the useful links are bold.",
  }),
  pp_bt_span: paperScene({
    load: async () => (await from()).createSpan, title: "The highest legal tower", ask: "Which spans count", lines: 3,
    modes: [["all", "All spans"], ["legal", "Legal spans"]],
    label: "Sixteen towers in a square, one for each pair of a start and an end. The highest, 5.8, starts at token 2 and ends at token 0. When all spans that end before they start are taken away, the highest tower left is 4.5, from token 2 to token 3.",
    note: "The four-token example above. The height is the start score plus the end score.",
  }),
  pp_bt_layers: paperScene({
    load: async () => (await from()).createLayers, title: "Which layers to take?", ask: "Frozen features", lines: 4,
    modes: [["emb", "Input"], ["last", "Last"], ["second", "Second last"], ["four", "Last four"]],
    label: "A stack of thirteen plates: the input vectors and the twelve layers of BERT. The chosen plates light up and their vectors slide out to the tagger: one vector of 768 numbers, or the last four joined into 3,072.",
    note: "F1 on the Dev set, from Table 7 of the paper. Two more choices of the table, the weighted sums, are not drawn.",
  }),
  pp_bt_pairs: paperScene({
    load: async () => (await from()).createPairs, title: "Count the BERT runs", ask: "How to compare", lines: 3,
    modes: [["pair", "Every pair"], ["single", "One each"]],
    label: "Twelve texts in a circle. In the first mode a line is drawn for every pair until 66 lines fill the circle. In the second mode each text gets one green dot, 12 in all, and the dots are compared by cosine.",
    note: "Twelve texts make 12 × 11 ÷ 2 = 66 pairs. The same formula gives about 50 million for 10,000.",
  }),
}
