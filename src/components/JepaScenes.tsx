import { lazy, Suspense, type ComponentType, type ReactNode } from 'react'
import { createPortal } from 'react-dom'

type Group = { SCENES: Record<string, () => ReactNode> }
const pick = (load: () => Promise<Group>, key: string) => lazy(async () => ({ default: ((await load()).SCENES[key] ?? (() => null)) as ComponentType }))
// a page loads only the scenes of its own group: the key jp_g3_slices lives in ./jepa/g3
const groups = import.meta.glob<Group>('./jepa/g*.tsx')
const made: Record<string, ComponentType> = {}
function scene(key: string) {
  const load = groups[`./jepa/${key.split('_')[1]}.tsx`]
  return load && (made[key] ??= pick(load, key))
}

/** Puts each scene of the JEPA section into its placeholder in the article. */
export default function JepaScenes({ boxes }: { boxes: HTMLElement[] }) {
  return boxes.map((box) => {
    const key = box.dataset.scene ?? '', Body = scene(key)
    return Body ? createPortal(<Suspense fallback={null}><Body /></Suspense>, box, key) : null
  })
}
