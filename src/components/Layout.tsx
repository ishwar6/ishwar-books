import { Link, NavLink, Outlet, useLocation } from 'react-router-dom'
import { useEffect, useRef, useState } from 'react'
import { site } from '../data/site'
import { books, competitions, papers, videos, writings } from '../lib/content'
import { useFontSize, useTheme, type FontSize } from '../lib/hooks'
import ScrollPlace from './ScrollPlace'
import Search from './Search'
import { Close, Dim, GitHub, Mail, Menu, Moon, Sun, X, YouTube } from './icons'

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

/** In the header row. Every page, these too, is in the menu. */
const MAIN = [['/inference', 'Inference'], ['/attention', 'Attention'], ['/deepseek', 'DeepSeek'], ['/jepa', 'JEPA'], ['/optimizers', 'Optimizers'], ['/history', 'History'], ['/papers', 'Papers'], ['/writings', 'Writings'], ['/about', 'About']] as const
const ALL = [
  ['/inference', 'Inference'], ['/attention', 'Attention'], ['/deepseek', 'DeepSeek'], ['/jepa', 'JEPA'], ['/optimizers', 'Optimizers'], ['/history', 'History'], ['/papers', 'Papers'], ['/demos', 'Demos'],
  ['/writings', 'Writings'], ['/videos', 'Videos'], ['/books', 'Books'], ['/competitions', 'Competitions'], ['/map', 'Topic map'], ['/about', 'About'],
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
      <ScrollPlace />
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
            {MAIN.map(([to, label]) => <NavLink key={to} to={to}>{label}</NavLink>)}
          </nav>
          <div className="header-actions">
            <Search />
            {reading && <FontSizeControl size={size} setSize={setSize} />}
            <button className="icon-btn" onClick={toggle} aria-label={`Theme: ${THEME_LABEL[theme]}. Switch theme`} title={`Theme: ${THEME_LABEL[theme]}`}>
              {theme === 'dark' ? <Moon /> : theme === 'dim' ? <Dim /> : <Sun />}
            </button>
            <button ref={menuBtn} title="All pages" className="icon-btn menu-btn" onClick={() => setMenu((m) => !m)} aria-expanded={menu} aria-controls="site-menu" aria-label={menu ? 'Close menu' : 'Open menu'}>
              {menu ? <Close /> : <Menu />}
            </button>
          </div>
          {menu && (
            <div className="site-menu" id="site-menu">
              <nav aria-label="Menu">
                {ALL.map(([to, label]) => <NavLink key={to} to={to} onClick={() => setMenu(false)}>{label}</NavLink>)}
              </nav>
              {reading && <div className="menu-size"><span>Text size</span><FontSizeControl size={size} setSize={setSize} /></div>}
            </div>
          )}
        </div>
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
              <Link to="/jepa">JEPA and world models</Link>
              <Link to="/optimizers">Optimizers</Link>
              <Link to="/history">History</Link>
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
