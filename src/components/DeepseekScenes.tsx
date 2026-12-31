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

const SCENES: Record<string, () => ReactNode> = { ...P1, ...P2, ...P3, ...P4, ...P5, ...P6, ...P7, ...P8, ...P9, ...P10, ...P11 }

/** Puts each scene of the DeepSeek series into its placeholder in the article. */
export default function DeepseekScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
