import type { ReactNode } from 'react'
import { createPortal } from 'react-dom'

type Part = { SCENES: Record<string, () => ReactNode> }
const PARTS = import.meta.glob<Part>('./papers/*.tsx', { eager: true })
const SCENES = Object.assign({}, ...Object.values(PARTS).map((part) => part.SCENES)) as Part['SCENES']

/** Puts each scene of the research paper, book and video pages into its placeholder. Keys start with pp_. */
export default function PaperScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const Body = SCENES[box.dataset.scene ?? '']
    return Body ? createPortal(<Body />, box, box.dataset.scene) : null
  })
}
