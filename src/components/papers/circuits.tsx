import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/circuits')

/** The 3D scenes of the Transformer Circuits pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_tc_road: paperScene({
    load: async () => (await from()).createRoad, title: "The shared road", ask: "What happens on the road", lines: 3,
    modes: [["talk", "One talk"], ["two", "Two talks"], ["wipe", "Wipe"]],
    label: "A wide road made of lanes, with three gates over it, one for each layer. An orange note written by layer 1 travels in its own lanes to layer 3. A second, blue note can travel beside it in other lanes. In the last mode layer 2 writes the negative and the note disappears.",
    note: "Sixteen strips stand for 512 lanes. In a real model a lane is a direction, not one dimension.",
  }),
  pp_tc_carry: paperScene({
    load: async () => (await from()).createCarry, title: "Three steps of one head", ask: "Step", lines: 3,
    modes: [["v", "1. Value"], ["a", "2. Pattern"], ["o", "3. Output"]],
    label: "Three tokens, each with three numbers drawn as blocks. Step 1 lifts one value out of each token. Step 2 moves and mixes values between the tokens. Step 3 drops each result into the third number of its own token.",
    note: "The toy head of the figure above. The thickness of a line in step 2 is the attention weight.",
  }),
  pp_tc_routes: paperScene({
    load: async () => (await from()).createRoutes, title: "Follow each route", ask: "Route", lines: 3,
    modes: [["direct", "Direct"], ["head", "Head"], ["sum", "Both"]],
    label: "The tokens a and b on the left, three bars for the logits on the right. A blue road goes straight from b to the bars. Two orange roads go from a and b through the head. When both routes are on, their parts stack up to the logits of the model.",
    note: "The toy model on the text “a b”, at position 2. The thin grey roads are not used in this mode.",
  }),
  pp_tc_volume: paperScene({
    load: async () => (await from()).createVolume, title: "Volume and song", ask: "What to show", lines: 4,
    modes: [["need", "Needed"], ["head", "One head"]],
    label: "Four towers for two last words and two next words. What the text needs: high towers on one diagonal. What one head gives: both rows have the same shape, one louder than the other, and the tower of bay is always three times the tower of mind.",
    note: "The toy numbers of the example: 2 for mind and 6 for bay. In the first mode the heights only mean high and low.",
  }),
  pp_tc_relay: paperScene({
    load: async () => (await from()).createRelay, title: "A relay of two heads", ask: "How many heads", lines: 3,
    modes: [["one", "One head"], ["two", "Two heads"]],
    label: "Four tokens in a row, each with a coloured parcel. A head moves every parcel one place forward. After a second head, token 4 holds the parcel that began at token 2, as if one head had looked two places back.",
    note: "Each head copies all of what it reads. Token 1 has nothing before it, so it reads itself.",
  }),
  pp_tc_induct: paperScene({
    load: async () => (await from()).createInduct, title: "Find it, then copy it", ask: "Step", lines: 3,
    modes: [["note", "1. Note"], ["match", "2. Match"], ["copy", "3. Copy"]],
    label: "The tokens Mrs, Br, indle, wick, a gap, Mrs, Br. Each token sends a note with its name one place to the right. The second Br asks for a place with the note Br, finds it over indle, and copies indle to the end as the next token.",
    note: "The name of our test sentence, with the words between left out. 0.93 is the chance that our two-layer model gives.",
  }),
  pp_tc_features: paperScene({
    load: async () => (await from()).createFeatures, title: "Five features, two numbers", ask: "How rare the features are", lines: 4,
    modes: [["dense", "Never off"], ["some", "S = 0.7"], ["sparse", "S = 0.9"]],
    label: "Arrows on a round table. With dense features there are two arrows at a right angle. At sparsity 0.7 there are four, in two opposite pairs. At 0.9 there are five, spread as a pentagon. One arrow is switched on, and small towers on its neighbours show the echo.",
    note: "The angles of our trained models. A tower is how much a feature answers when the orange one is on. A negative answer has no tower, because the ReLU cuts it off.",
  }),
}
