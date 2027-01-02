import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/vit')
const after = () => import('../../three/papers/vit_after')

/** The 3D scenes of the Vision Transformer pages. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_vt_shift: paperScene({
    load: async () => (await from()).createShift, title: "Move the picture", ask: "Move to the right by", lines: 3,
    modes: [["s0", "0 px"], ["s4", "4 px"], ["s12", "12 px"], ["s16", "16 px"]],
    label: "A mosaic picture lies under a fixed frame of square patches. The picture slides to the right by 4, 12 or 16 pixels. At 4 and 12 pixels each patch holds other pixels than before. At 16 pixels each patch has moved as a whole into the next frame.",
    note: "A made-up picture of 5 × 3 patches, where one small square is 4 pixels. The likeness is the mean cosine that we measured on the real photo.",
  }),
  pp_vt_patches: paperScene({
    load: async () => (await from()).createPatches, title: "From a picture to a row", ask: "Step", lines: 3,
    modes: [["cut", "Cut"], ["row", "Line up"], ["token", "Add [class]"]],
    label: "A picture of 14 by 14 tiles comes apart. The tiles leave it one by one, from the top left to the bottom right, and stand in one long row like cards. At the end one extra pink card joins at the front.",
    note: "The picture is made up. The number of tiles and their order are those of ViT-B/16.",
  }),
  pp_vt_stretch: paperScene({
    load: async () => (await from()).createStretch, title: "Stretch the map", ask: "Table of positions", lines: 4,
    modes: [["old", "14 × 14"], ["map", "As a map"], ["list", "As a list"]],
    label: "A field of pins with one hill. Stretched as a map from 14 to 24 pins on each side, the hill keeps its shape. Stretched as one long list, the hill breaks up into stripes.",
    note: "The hill is made up: it stands for how alike the position rows are. The two stretches use the formula above. The accuracy is from our test on the real model.",
  }),
  pp_vt_bill: paperScene({
    load: async () => (await after()).createBill, title: "The bill of a training run", ask: "Model", lines: 4,
    modes: [["b32", "B/32"], ["b16", "B/16"], ["l16", "L/16"], ["l16x", "L/16, longer"]],
    label: "A block grows slab by slab, one slab for each epoch. The floor of the block is the work for one picture. ViT-B/32 has a small floor, ViT-B/16 a floor four times as large, ViT-L/16 a much larger one. With 14 epochs the block is twice as high.",
    note: "The floor is drawn to scale, from the formula above. All four runs read 303 million pictures in each epoch. The thin frame is the floor of ViT-L/16.",
  }),
  pp_vt_axial: paperScene({
    load: async () => (await after()).createAxial, title: "Who meets whom?", ask: "Look at", lines: 2,
    modes: [["full", "All"], ["row", "The row"], ["col", "The column"], ["two", "Row, then column"]],
    label: "A field of 14 by 14 patches with one patch that asks. In full attention all 196 patches rise. Along the row 14 rise, along the column 14. In the last view news from one patch first fills its row and then spreads along every column to all 196 patches.",
    note: "The grid is that of ViT-B/16 at 224 pixels. A patch also meets itself.",
  }),
  pp_vt_like: paperScene({
    load: async () => (await after()).createLike, title: "The landscape of positions", ask: "Place", lines: 4,
    modes: [["corner", "Corner"], ["middle", "Middle"], ["edge", "Edge"]],
    label: "A net of 7 by 7 points. The height of a point is how similar its position embedding is to that of the chosen place. The chosen place is the peak, and one ridge runs along its row and another along its column.",
    note: "Cosines measured on the released ViT-L/32. The net between the points only guides the eye.",
  }),
  pp_vt_roll: paperScene({
    load: async () => (await after()).createRoll, title: "Follow the pipes", ask: "Count", lines: 3,
    modes: [["last", "Last layer"], ["two", "Both layers"], ["short", "With shortcuts"]],
    label: "Pipes lead from three tokens at the bottom through a middle row to the [class] token at the top. A pipe is as thick as its share. With only the last layer, patch B has the thickest pipe. With both layers and the shortcuts, patch A carries much more.",
    note: "The small example of this page. The thickness of each pipe is the share of the final answer that flows through it.",
  }),
  pp_vt_pots: paperScene({
    load: async () => (await after()).createPots, title: "A box of 512 colours", ask: "Colour", lines: 3,
    modes: [["cube", "All pots"], ["pick", "200, 120, 40"], ["same", "210, 125, 50"], ["next", "230, 120, 40"]],
    label: "A cube of 8 by 8 by 8 coloured pots. A path runs 6 steps along red, 3 along green and 1 along blue, and ends at pot 409. A slightly different colour ends in the same pot. A colour with more red ends one step further, in pot 473.",
    note: "Each pot shows the colour in the middle of its range. One step is 32 of the 256 levels of a colour.",
  }),
  pp_vt_windows: paperScene({
    load: async () => (await after()).createWindows, title: "How far does the news get?", ask: "Windows", lines: 3,
    modes: [["fixed", "Fixed"], ["shifted", "Shifted"]],
    label: "A field of 56 by 56 patches with the walls of windows of 7 by 7. One patch has news. With fixed windows only its 49 patches ever know. With shifted windows the area grows in every layer to 1,764 patches after six.",
    note: "Our count, not a trained model. Each ring is one layer: there its patches hear the news for the first time.",
  }),
  pp_vt_clip: paperScene({
    load: async () => (await after()).createClip, title: "Find the right pairs", ask: "Show", lines: 3,
    modes: [["score", "Scores"], ["rows", "Pictures choose"], ["cols", "Captions choose"]],
    label: "Nine towers on a floor of three pictures and three captions. First their height is the score. Then it is the share along each row, and then the share down each column. The towers on the diagonal are the right pairs.",
    note: "The small table of this page. The height of a tower is the score divided by 4, or the share.",
  }),
  pp_vt_small: paperScene({
    load: async () => (await after()).createSmall, title: "Shrink the picture", ask: "Width", lines: 4,
    modes: [["p224", "224"], ["p112", "112"], ["p56", "56"], ["p28", "28"]],
    label: "A field of 14 by 14 patches. The green part that holds the picture shrinks from all patches to about three. Two towers beside it show the accuracy of ViT-B/16 and ResNet-50, which fall from 83.2% and 77.7% to 2.3% and 7.0%.",
    note: "Green shows how much of a patch the picture covers. The accuracy is from our test with 400 pictures. The grey plates mark 100%.",
  }),
}
