import type { ReactNode } from 'react'
import { paperScene } from '../paperPanel'

const from = () => import('../../three/papers/vit')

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
}
