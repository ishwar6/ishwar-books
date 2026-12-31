import { Link, NavLink, Outlet, useLocation, useNavigationType } from 'react-router-dom'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { site } from '../data/site'
import { books, competitions, papers, videos, writings } from '../lib/content'
import { useFontSize, useTheme, type FontSize } from '../lib/hooks'
import Search from './Search'
import { Close, Dim, GitHub, Mail, Menu, Moon, Sun, X, YouTube } from './icons'

const spots = new Map<string, number>()   // where the reader was on each page of the history

/** A new page starts at its top or at its heading. Back and forward return to where the reader was. */
function ScrollToTop() {
  const { pathname, hash, key } = useLocation(), kind = useNavigationType()
  const back = useRef<number>(undefined)
  back.current = kind === 'POP' ? spots.get(key) : undefined
  useLayoutEffect(() => {
    const note = () => { spots.set(key, window.scrollY) }
    window.addEventListener('scroll', note, { passive: true })
    return () => window.removeEventListener('scroll', note)
  }, [key])
  useEffect(() => {
    const spot = back.current
    if (spot !== undefined) {
      let tries = 0, timer = 0
      const tick = () => {
        // the page may still be loading, so wait until it is long enough
        if (document.documentElement.scrollHeight - window.innerHeight >= spot || tries++ > 60) window.scrollTo(0, spot)
        else timer = window.setTimeout(tick, 50)
      }
      tick()
      return () => clearTimeout(timer)
    }
    if (!hash) { window.scrollTo(0, 0); return }
    const id = decodeURIComponent(hash.slice(1))
    let tries = 0
    const tick = () => {
      const el = document.getElementById(id)
      if (el) el.scrollIntoView()                       // page content is fetched, so the heading may appear a moment later
      else if (tries++ < 60) setTimeout(tick, 50)
    }
    tick()
  }, [pathname, hash])
  return null
}

const THEME_LABEL = { dark: 'Dark', dim: 'Dim', light: 'Light' } as const

export function FontSizeControl({ size, setSize }: { size: FontSize; setSize: (f: FontSize) => void }) {
  const opts = [['small', 'A-', 'sm', 'Smaller text'], ['normal', 'A', '', 'Normal text'], ['large', 'A+', 'lg', 'Larger text']] as const
  return (
    <div className="font-size" role="group" aria-label="Text size">
      {opts.map(([value, label, cls, title]) => (
        <button key={value} className={cls} aria-pressed={size === value} title={title} onClick={() => setSize(value)}>{label}</button>
      ))}
    </div>
  )
}

const NAV = [
  ['/writings', 'Writings'], ['/attention', 'Attention'], ['/inference', 'Inference'], ['/deepseek', 'DeepSeek'], ['/papers', 'Papers'], ['/demos', 'Demos'],
  ['/videos', 'Videos'], ['/competitions', 'Competitions'], ['/map', 'Map'], ['/about', 'About'],
] as const

export default function Layout() {
  const [theme, toggle] = useTheme()
  const [size, setSize] = useFontSize()
  const [menu, setMenu] = useState(false)
  const header = useRef<HTMLElement>(null)
  const menuBtn = useRef<HTMLButtonElement>(null)
  const { pathname } = useLocation()

  useEffect(() => setMenu(false), [pathname])
  useEffect(() => {
    if (!menu) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { setMenu(false); menuBtn.current?.focus() } }
    const onDown = (e: PointerEvent) => { if (!header.current?.contains(e.target as Node)) setMenu(false) }
    window.addEventListener('keydown', onKey)
    window.addEventListener('pointerdown', onDown)
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('pointerdown', onDown) }
  }, [menu])

  const reading = /^\/(writings|books|videos|papers|competitions)\/[^/]+/.test(pathname)
  return (
    <>
      <ScrollToTop />
      <a href="#main" className="skip-link">Skip to content</a>
      <header
        className="site-header"
        ref={header}
        // Tab past the last item closes the menu. No relatedTarget means a tap, not a move of focus: leave it to onDown.
        onBlur={(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setMenu(false) }}
      >
        <div className={`container${reading ? ' wide' : ''}`}>
          <Link to="/" className="brand">
            <span className="brand-mark">IJ</span>
            <span className="brand-name">{site.name}</span>
          </Link>
          <nav className="nav" aria-label="Main">
            {NAV.map(([to, label]) => <NavLink key={to} to={to}>{label}</NavLink>)}
          </nav>
          <div className="header-actions">
            <Search />
            {reading && <FontSizeControl size={size} setSize={setSize} />}
            <button className="icon-btn" onClick={toggle} aria-label={`Theme: ${THEME_LABEL[theme]}. Switch theme`} title={`Theme: ${THEME_LABEL[theme]}`}>
              {theme === 'dark' ? <Moon /> : theme === 'dim' ? <Dim /> : <Sun />}
            </button>
            <button ref={menuBtn} className="icon-btn menu-btn" onClick={() => setMenu((m) => !m)} aria-expanded={menu} aria-controls="site-menu" aria-label={menu ? 'Close menu' : 'Open menu'}>
              {menu ? <Close /> : <Menu />}
            </button>
          </div>
        </div>
        {menu && (
          <div className="site-menu" id="site-menu">
            <nav aria-label="Menu">
              {NAV.map(([to, label]) => <NavLink key={to} to={to} onClick={() => setMenu(false)}>{label}</NavLink>)}
            </nav>
            {reading && <div className="menu-size"><span>Text size</span><FontSizeControl size={size} setSize={setSize} /></div>}
          </div>
        )}
      </header>
      <main id="main" tabIndex={-1}>
        <Outlet />
      </main>
      <footer className="site-footer">
        <div className="container">
          <div className="footer-grid">
            <div>
              <div className="brand" style={{ marginBottom: 12 }}>
                <span className="brand-mark">IJ</span>
                {site.name}
              </div>
              <p style={{ margin: 0, maxWidth: 420, lineHeight: 1.6 }}>{site.tagline}</p>
              <div className="socials" style={{ marginTop: 18 }}>
                <a className="icon-btn" href={site.links.github} target="_blank" rel="noreferrer" aria-label="GitHub"><GitHub /></a>
                <a className="icon-btn" href={site.links.youtube} target="_blank" rel="noreferrer" aria-label="YouTube"><YouTube /></a>
                <a className="icon-btn" href={site.links.x} target="_blank" rel="noreferrer" aria-label="X"><X /></a>
                <a className="icon-btn" href={`mailto:${site.email}`} aria-label="Email"><Mail /></a>
              </div>
            </div>
            <div>
              <h4>Read</h4>
              <Link to="/writings">Writings ({writings.length})</Link>
              <Link to="/attention">Attention</Link>
              <Link to="/inference">Inference engineering</Link>
              <Link to="/deepseek">DeepSeek</Link>
              <Link to="/competitions">Competitions ({competitions.length})</Link>
              <Link to="/papers">Research papers ({papers.length})</Link>
              <Link to="/demos">Interactive demos</Link>
              <Link to="/videos">Videos ({videos.length})</Link>
              <Link to="/books">Books ({books.length})</Link>
              <Link to="/map">Topic map</Link>
            </div>
            <div>
              <h4>Connect</h4>
              <Link to="/about">About</Link>
              <a href={`${import.meta.env.BASE_URL}rss.xml`}>RSS feed</a>
              <a href={`${import.meta.env.BASE_URL}llms.txt`}>Content index for AI tools</a>
              <a href={`mailto:${site.email}`}>Email</a>
              <a href={site.links.youtube} target="_blank" rel="noreferrer">YouTube</a>
            </div>
          </div>
          <div className="footer-bottom">© {new Date().getFullYear()} {site.name}</div>
        </div>
      </footer>
    </>
  )
}
