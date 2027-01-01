import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { SCENES as P1 } from './deepseek/part1'
import { SCENES as P2 } from './deepseek/part2'
import { SCENES as P3 } from './deepseek/part3'
import { SCENES as P4 } from './deepseek/part4'
import { SCENES as P5 } from './deepseek/part5'
import { SCENES as P6 } from './deepseek/part6'
import { SCENES as P7 } from './deepseek/part7'
import { SCENES as P8 } from './deepseek/part8'
import { SCENES as P9 } from './deepseek/part9'
import { SCENES as P10 } from './deepseek/part10'
import { SCENES as P11 } from './deepseek/part11'
import { SCENES as RB } from './deepseek/r1_b'
import { SCENES as R1 } from './deepseek/r1_1'
import { SCENES as R2 } from './deepseek/r1_2'
import { SCENES as R3 } from './deepseek/r1_3'
import { SCENES as R4 } from './deepseek/r1_4'
import { SCENES as R5 } from './deepseek/r1_5'
import { SCENES as R6 } from './deepseek/r1_6'
import { SCENES as R7 } from './deepseek/r1_7'
import { SCENES as R8 } from './deepseek/r1_8'
import { SCENES as Vb } from './deepseek/v32_b'
import { SCENES as V11 } from './deepseek/v32_11'
import { SCENES as V10 } from './deepseek/v32_10'
import { SCENES as V9 } from './deepseek/v32_9'
import { SCENES as V8 } from './deepseek/v32_8'
import { SCENES as V7 } from './deepseek/v32_7'
import { SCENES as V6 } from './deepseek/v32_6'
import { SCENES as V5 } from './deepseek/v32_5'
import { SCENES as V4 } from './deepseek/v32_4'
import { SCENES as V3 } from './deepseek/v32_3'
import { SCENES as H1 } from './history/h1'
import { SCENES as H2 } from './history/h2'
import { SCENES as H3 } from './history/h3'
import { SCENES as H4 } from './history/h4'
import { SCENES as H5 } from './history/h5'
import { SCENES as H6 } from './history/h6'
import { SCENES as H7 } from './history/h7'

const SCENES: Record<string, () => ReactNode> = { ...H1, ...H2, ...H3, ...H4, ...H5, ...H6, ...H7, ...P1, ...P2, ...P3, ...P4, ...P5, ...P6, ...P7, ...P8, ...P9, ...P10, ...P11, ...RB, ...R1, ...R2, ...R3, ...R4, ...R5, ...R6, ...R7, ...R8, ...V3, ...V4, ...V5, ...V6, ...V7, ...V8, ...V9, ...V10, ...V11, ...Vb }

/** Puts each scene of the DeepSeek series and of the R1 paper pages into its placeholder in the article. */
export default function DeepseekScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
