import { useLayoutEffect, useRef } from 'react'
import { useLocation, useNavigationType } from 'react-router-dom'

// Where the reader was on each entry of the history. It is kept while the tab is open, also over a full load.
const STORE = 'scroll-places'
const places = new Map<string, number>()
try {
  Object.entries(JSON.parse(sessionStorage.getItem(STORE) ?? '{}')).forEach(([id, y]) => places.set(id, Number(y)))
} catch { /* storage unavailable: a reload starts at the top */ }
const save = () => { try { sessionStorage.setItem(STORE, JSON.stringify(Object.fromEntries(places))) } catch { /* the same */ } }
history.scrollRestoration = 'manual'

// The router names only the entries that it makes. This names the others, before the router reads them.
const named = () => { if (!history.state?.key) history.replaceState({ ...history.state, key: Math.random().toString(36).slice(2, 10) }, '') }
named()
// a reader may begin before the app is ready
const early = () => { if (window.scrollY > 0 && !location.hash) places.set(history.state.key, window.scrollY) }
early()
window.addEventListener('scroll', early, { passive: true })
window.addEventListener('popstate', named)

/** A new page opens at its top or at its heading. Back, forward and reload return to where the reader was. */
export default function ScrollPlace() {
  const { pathname, hash, key } = useLocation(), kind = useNavigationType()
  const page = useRef(''), moving = useRef(false)
  useLayoutEffect(() => {
    const note = () => { if (!moving.current) places.set(key, window.scrollY) }
    window.removeEventListener('scroll', early)
    const leave = () => { note(); save() }   // the last scroll event may not have come yet
    window.addEventListener('scroll', note, { passive: true })
    window.addEventListener('pagehide', leave)
    return () => {
      window.removeEventListener('scroll', note)
      window.removeEventListener('pagehide', leave)
    }
  }, [key])
  // before the browser draws: a shorter page moves the scroll, and that must not count as the reader's place
  useLayoutEffect(() => {
    const place = kind === 'POP' ? places.get(key) : undefined, same = page.current === pathname + hash
    page.current = pathname + hash
    if (place === 0 || (place === undefined && !hash)) {
      if (!same || place === 0) window.scrollTo({ top: 0, behavior: 'instant' })   // a new query on the same page does not move it
      places.set(key, window.scrollY)
      return
    }
    const heading = decodeURIComponent(hash.slice(1)), hands = ['wheel', 'touchmove', 'keydown'] as const
    let timer = 0, begun = performance.now()
    const stop = () => {
      clearTimeout(timer)
      moving.current = false
      hands.forEach((e) => window.removeEventListener(e, stop))
    }
    const look = () => {
      // the text of a page is fetched, so wait until the place exists
      const loading = document.querySelector('main [aria-busy="true"]') !== null
      if (loading) begun = performance.now()
      const waited = performance.now() - begun
      const there = place !== undefined ? document.documentElement.scrollHeight - window.innerHeight >= place : document.getElementById(heading) !== null
      if (!loading && (there || waited > (place !== undefined ? 3000 : 8000))) {
        if (place !== undefined) window.scrollTo({ top: place, behavior: 'instant' })
        else document.getElementById(heading)?.scrollIntoView()
        places.set(key, window.scrollY)
        return stop()
      }
      timer = window.setTimeout(look, 50)
    }
    moving.current = true
    hands.forEach((e) => window.addEventListener(e, stop, { passive: true }))   // the reader has taken over
    look()
    return stop
  }, [pathname, hash, key, kind])
  return null
}
