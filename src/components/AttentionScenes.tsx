import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { SCENES as P1 } from './attn/part1'
import { SCENES as P2 } from './attn/part2'
import { SCENES as P3 } from './attn/part3'
import { SCENES as P4 } from './attn/part4'
import { SCENES as P5 } from './attn/part5'
import { SCENES as P6 } from './attn/part6'
import { SCENES as P7 } from './attn/part7'
import cards from '../data/attention-cards.json'
import { makeDeck } from './attn/Deck'
import { LABS } from './attn/labs'
import { LABS as LABS2 } from './attn/labs2'
import { LABS as LABS3 } from './attn/labs3'

const SCENES: Record<string, () => ReactNode> = { ...P1, ...P2, ...P3, ...P4, ...P5, ...P6, ...P7, ...LABS, ...LABS2, ...LABS3, attn_deck: makeDeck(cards, 'attention-cards') }

/** Puts each scene of the attention series into its placeholder in the article. */
export default function AttentionScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
