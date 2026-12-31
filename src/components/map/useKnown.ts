import { useCallback, useEffect, useState } from 'react'
import { byId } from './plan'

const KEY = 'map-known-topics'
export const readIds = (value: string | null) => new Set((value ?? '').split(',').filter((id) => byId.has(id)))
const load = () => {
  if (typeof window === 'undefined') return new Set<string>()
  try { return readIds(localStorage.getItem(KEY)) } catch { return new Set<string>() }
}

/** The topics this reader said they know. They stay in this browser. */
export function useKnown() {
  const [known, setKnown] = useState(load)
  useEffect(() => {
    const other = (e: StorageEvent) => { if (e.key === KEY || e.key === null) setKnown(load()) }   // another tab changed it
    window.addEventListener('storage', other)
    return () => window.removeEventListener('storage', other)
  }, [])
  const mark = useCallback((ids: string[], on: boolean) => {
    const next = load()   // another tab may have written since
    ids.forEach((id) => (on ? next.add(id) : next.delete(id)))
    try { localStorage.setItem(KEY, [...next].join(',')) } catch { /* storage unavailable: it lasts until the page closes */ }
    setKnown((now) => { const all = new Set(now); ids.forEach((id) => (on ? all.add(id) : all.delete(id))); return all })
  }, [])
  return [known, mark] as const
}
