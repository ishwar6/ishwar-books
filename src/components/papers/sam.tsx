import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/sam')

/** The 3D scenes of the Segment Anything pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_sm_yolo: paperScene({
    load: async () => (await from()).createYolo, title: "One block of answers", ask: "What to show", lines: 3,
    modes: [["block", "The block"], ["cell", "One cell"], ["parts", "Its parts"]],
    label: "A block of 7 by 7 by 30 numbers. One column of it, the answer of one cell, moves out. Then it opens into three pieces: five numbers for the first box, five for the second and twenty for the classes.",
    note: "The first YOLO. The depth of the block is the 30 numbers of each cell.",
  }),
  pp_sm_once: paperScene({
    load: async () => (await from()).createOnce, title: "Share the heavy part", ask: "Clicks on the picture", lines: 4,
    modes: [["k1", "1 click"], ["k10", "10"], ["k100", "100"]],
    label: "One tall blue tower, the time of the image encoder. With ten clicks the tower is cut into ten equal parts that spread over the floor, and with one hundred clicks into one hundred thin tiles. Each part carries the same thin orange layer, the time of the decoder.",
    note: "Measured on our computer. Blue and orange have the same scale; the orange layer is a little too thick, so that you can see it.",
  }),
  pp_sm_nested: paperScene({
    load: async () => (await from()).createNested, title: "One click, three masks", ask: "Points", lines: 3,
    modes: [["click", "One point"], ["plus", "+ body"], ["minus", '\u2212 body']],
    label: "A straight rod, the click, goes through three round plates above each other: the tail, the tail with the back leg, and the whole cat. A second rod on the body keeps only the whole cat when it is a yes point, and only the tail when it is a no point.",
    note: "The area of each plate is in proportion to the pixels of the mask. The round shape is a simplification.",
  }),
  pp_sm_card: paperScene({
    load: async () => (await from()).createCard, title: "Same pixels, new card", ask: "Mask token", lines: 3,
    modes: [["ear", "Ear"], ["cat", "Cat"]],
    label: "A floor of small tiles with a simple cat on it. With the card of the ear mask only the ear rises above the zero level. With the card of the cat mask the ear and the body rise, and the blanket stays below.",
    note: "The three heights are the logits that we measured. Every other tile takes the height of its region, and the cat is a simple drawing.",
  }),
  pp_sm_cut: paperScene({
    load: async () => (await from()).createCut, title: "Move the cut", ask: "Cut the logits at", lines: 4,
    modes: [["zero", "0"], ["high", "+1"], ["low", '\u22121']],
    label: "Ten bars with the logits of ten pixels and a flat sheet that cuts them. At zero the sheet leaves five bars above it, at plus one it leaves three, and at minus one seven.",
    note: "The ten pixels of the example. Green is sure, above +1. Amber is the part of the mask that depends on the cut.",
  }),
  pp_sm_center: paperScene({
    load: async () => (await from()).createCenter, title: "Walk to the centre", ask: "Steps from the shore", lines: 3,
    modes: [["one", "1"], ["two", "2"], ["three", "3"]],
    label: "An island of 5 by 7 blocks in water. With each step inland the outer ring stays low and the inner part rises. After three steps only three blocks in the middle are left, and a pin marks the first of them.",
    note: "The 5 × 7 mask of the example. The height of a block is its distance to the water.",
  }),
  pp_sm_memory: paperScene({
    load: async () => (await from()).createMemory, title: "Follow it through a video", ask: "Model", lines: 3,
    modes: [["sam", "SAM"], ["sam2", "SAM 2"]],
    label: "Frames of a video stand one behind the other, and a green object moves through them. With SAM each frame needs its own pink click. With SAM 2 only the first frame has a click, and a small memory below keeps that frame and the last few, which every new frame reads.",
    note: "A simple drawing. It keeps the clicked frame and three recent ones; the real size of the memory is a setting of the model.",
  }),
}
