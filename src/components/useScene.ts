import { useEffect, useRef, useState, type RefObject } from 'react'
import type { SceneControls } from '../three/stage'

export const prefersStill = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

/** Loads a 3D scene when its box comes near the screen. If 3D is not available, the still drawing stays. */
export function useScene<C extends SceneControls>(host: RefObject<HTMLElement | null>, load: () => Promise<() => C>, key = '') {
  const controls = useRef<C>(null)
  const [state, setState] = useState<'waiting' | 'live' | 'failed'>('waiting')
  useEffect(() => {
    const el = host.current
    if (!el) return
    let alive = true, idle = 0, gone = false
    // the browser may take the 3D context away and give it back
    const lost = () => { gone = true; el.classList.remove('is-live'); setState('failed') }
    const back = () => { gone = false; el.classList.add('is-live'); setState('live') }
    el.addEventListener('scenelost', lost)
    el.addEventListener('sceneback', back)
    const begin = () => {
      load().then((create) => {
        if (!alive) return
        controls.current = create()
        setState('live')
        requestAnimationFrame(() => alive && !gone && el.classList.add('is-live'))
      }).catch(() => { if (alive) setState('failed') })
    }
    // the words on the page come first: wait for a quiet moment
    const near = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return
      near.disconnect()
      idle = 'requestIdleCallback' in window ? requestIdleCallback(begin, { timeout: 1200 }) : (setTimeout(begin, 200) as unknown as number)
    }, { rootMargin: '300px' })
    near.observe(el)
    return () => {
      alive = false
      el.removeEventListener('scenelost', lost)
      el.removeEventListener('sceneback', back)
      near.disconnect()
      if ('cancelIdleCallback' in window) cancelIdleCallback(idle); else clearTimeout(idle)
      controls.current?.dispose()
      controls.current = null
      el.classList.remove('is-live')
      setState('waiting')
    }
    // the scene is rebuilt only when `key` names a different one
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return { controls, state }
}
