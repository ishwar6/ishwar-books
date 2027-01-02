import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/vllm')

/** The 3D scenes of the vLLM pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_vl_pages: paperScene({
    load: async () => (await from()).createPages, title: "Where is this byte?", ask: "Virtual address", lines: 3,
    modes: [["10000", "10,000"], ["4095", "4,095"], ["4096", "4,096"]],
    label: "Four pages in a row above, eight frames of real memory below. A line joins each page to its frame: 0 to 5, 1 to 2, 2 to 7 and 3 to 0. A ball with an address goes down the line of its page and keeps its place inside the page.",
    note: "The page table and the three addresses of our run. Only 8 frames are drawn.",
  }),
  pp_vl_waste: paperScene({
    load: async () => (await from()).createWaste, title: "100 cubes of memory", ask: "System", lines: 3,
    modes: [["max", "Max"], ["pow", "Pow2"], ["oracle", "Oracle"], ["vllm", "vLLM"]],
    label: "A square of 100 cubes, all of the memory for the KV cache. High green cubes hold real tokens: 20 with Orca Max, 27 with Pow2, 38 with Oracle and 96 with vLLM. The flat cubes in other colours are kinds of waste.",
    note: "The percentages are those of Figure 2 in the paper, rounded to whole cubes. The places of the cubes have no meaning.",
  }),
  pp_vl_seats: paperScene({
    load: async () => (await from()).createSeats, title: "Who gets the free slot?", ask: "Batching", lines: 3,
    modes: [["batch", "By request"], ["step", "By iteration"]],
    label: "Two lanes, the slots of a server, filled step by step by the requests A, B, C and D. By request, the lane of A stays empty and pink until B is done, and C and D wait. By iteration, C takes the lane at once and then D, and everything ends one step sooner.",
    note: "The four requests of the example. One block is one step of one request.",
  }),
  pp_vl_pool: paperScene({
    load: async () => (await from()).createPool, title: "Nine blocks, two requests", ask: "Moment", lines: 3,
    modes: [["i1", "Step 1"], ["i2", "Step 2"], ["i3", "Step 3"], ["end", "A ends"]],
    label: "Nine trays with four places each. Amber tokens of request A and blue tokens of request B drop into trays in mixed order: 7 and 1, 5, then 2, then 3. When A ends its trays are empty, and the green tokens of request C fill trays 0, 4 and 6.",
    note: "The run above. Each tray is a physical block with 4 slots.",
  }),
  pp_vl_cow: paperScene({
    load: async () => (await from()).createCow, title: "Share until you write", ask: "Moment", lines: 4,
    modes: [["share", "Shared"], ["a1", "A1 writes"], ["a2", "A2 writes"]],
    label: "Two answers, each with a small table of two entries, above three memory blocks. At first both tables point to blocks 7 and 1. When A1 wants to write, block 1 is copied to block 3 and its line moves there. Then A2 writes straight into block 1. Block 7 stays shared.",
    note: "The blocks of Figure 8. Green tokens belong to both answers, and pink ones are new.",
  }),
  pp_vl_queue: paperScene({
    load: async () => (await from()).createQueue, title: "Close to the wall", ask: "People who come each minute", lines: 4,
    modes: [["5", "5"], ["8", "8"], ["9", "9"], ["9.9", "9.9"]],
    label: "A cashier and a line of people. At 5 arrivals a minute there is one person in the shop, at 8 there are four, at 9 nine, and at 9.9 the line winds through the whole room with 99 people.",
    note: "The cashier serves 10 a minute. Means from the formula above. People in the shop = people who come × mean time.",
  }),
  pp_vl_engine: paperScene({
    load: async () => (await from()).createEngine, title: "Once around the engine", ask: "How long to run", lines: 3,
    modes: [["once", "One step"], ["on", "Four steps"]],
    label: "Five stations in a ring: schedule, copy blocks, run the model, sample, tidy up. Two small cubes, requests A and B, go around together. At the sample station each gets one new token. In the second mode they go around four times.",
    note: "Decoding step 1 of the run above. The ring shows the order, not the time of each part.",
  }),
}
