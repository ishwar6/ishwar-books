import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { SCENES as P1 } from './attn/part1'
import { SCENES as P2 } from './attn/part2'
import { SCENES as P3 } from './attn/part3'
import { SCENES as P4 } from './attn/part4'

const SCENES: Record<string, () => ReactNode> = { ...P1, ...P2, ...P3, ...P4 }

/** Puts each scene of the attention series into its placeholder in the article. */
export default function AttentionScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
