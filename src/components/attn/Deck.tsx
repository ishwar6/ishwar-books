import { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import '../../styles/attnlab.css'

interface Card { id: string; q: string; a: string; slug: string; part: number; stage: string }
/** box 0: missed, comes back tomorrow. A card that is known moves one box up and waits longer. */
type Saved = Record<string, [box: number, due: number]>
export type DeckStages = { title: string; pages: { slug: string; part: number; cards: [q: string, a: string][] }[] }[]
const WAIT = [1, 1, 3, 7, 21], KNOWN = 3, ROUND = 15
const today = () => { const d = new Date(); return Math.floor((d.getTime() - d.getTimezoneOffset() * 60000) / 86400000) }
/** A deck of revision cards for one section. `KEY` is the place in the browser where the answers are kept. */
export function makeDeck(data: unknown, KEY: string) {
  const stages = data as DeckStages
  const ALL: Card[] = stages.flatMap((s) => s.pages.flatMap((p) => p.cards.map(([q, a], i) => ({ id: `${p.slug}#${i}`, q, a, slug: p.slug, part: p.part, stage: s.title }))))
  function load(): Saved {
    try { const v = JSON.parse(localStorage.getItem(KEY) ?? '{}'); return v && typeof v === 'object' ? v : {} } catch { return {} }
  }
  /** Cards that are due first, the ones known worst at the front; then new cards, one from each page in turn. */
  function deal(saved: Saved, stage: string): Card[] {
    const pool = ALL.filter((c) => !stage || c.stage === stage), now = today()
    const due = pool.filter((c) => saved[c.id] && saved[c.id][1] <= now).sort((a, b) => saved[a.id][0] - saved[b.id][0])
    const fresh = pool.filter((c) => !saved[c.id]).map((c) => ({ c, turn: Number(c.id.split('#')[1]) })).sort((a, b) => a.turn - b.turn).map((x) => x.c)
    // neighbours in the list come from the same stage: jump through it, so that the round is mixed
    const step = Math.max(1, Math.floor(fresh.length / Math.max(1, ROUND - due.length)))
    const mixed = Array.from({ length: step }, (_, k) => fresh.filter((_, i) => i % step === k)).flat()
    return [...due, ...mixed].slice(0, ROUND)
  }

  function Deck() {
    const [saved, setSaved] = useState(load), [stage, setStage] = useState('')
    const [round, setRound] = useState(() => deal(load(), '')), [open, setOpen] = useState(false), [done, setDone] = useState(0)
    const show = useRef<HTMLButtonElement>(null), again = useRef<HTMLButtonElement>(null), end = useRef<HTMLParagraphElement>(null), moved = useRef(false)
    const card = round[0], known = ALL.filter((c) => (saved[c.id]?.[0] ?? 0) >= KNOWN).length, seen = ALL.filter((c) => saved[c.id]).length
    const later = ALL.filter((c) => saved[c.id] && (!stage || c.stage === stage)).map((c) => saved[c.id][1]), next = later.length ? Math.min(...later) - today() : 0

    const start = (s: string, from = saved) => { setStage(s); setRound(deal(from, s)); setOpen(false); setDone(0) }
    const keep = (next: Saved) => { setSaved(next); try { localStorage.setItem(KEY, JSON.stringify(next)) } catch { /* private window: the round still works */ } }
    const answer = useCallback((knew: boolean) => {
      if (!card) return
      const [box, due] = saved[card.id] ?? [0, 0], missedToday = box === 0 && due > today()
      // a card that was missed in this round and is known now still comes back tomorrow
      const to = knew && !missedToday ? Math.min(box + 1, WAIT.length - 1) : 0
      // another tab may have saved answers since: add to what is stored now
      keep({ ...saved, ...load(), [card.id]: [to, today() + WAIT[to]] })
      setRound(knew ? round.slice(1) : [...round.slice(1), card])
      setDone((d) => d + (knew ? 1 : 0))
      setOpen(false)
      moved.current = true
    }, [card, round, saved])
    // the keyboard stays on the card: first on "Show the answer", then on the two answers
    useEffect(() => { if (moved.current) (!card ? end : open ? again : show).current?.focus({ preventScroll: true }); moved.current = false }, [open, card, round])
    useEffect(() => {
      const other = (e: StorageEvent) => { if (e.key === KEY || e.key === null) setSaved(load()) }
      addEventListener('storage', other)
      return () => removeEventListener('storage', other)
    }, [])

    return (
      <div className="attn-deck">
        <div className="deck-top">
          <label>
            <span>Cards from</span>
            <select value={stage} onChange={(e) => start(e.target.value)}>
              <option value="">every stage</option>
              {stages.map((s) => <option key={s.title}>{s.title}</option>)}
            </select>
          </label>
          <p role="status">{card ? `${round.length} left in this round` : 'Round finished'}</p>
        </div>
        {card ? (
          <div className="deck-card" key={card.id + done + round.length}>
            <p className="deck-q" id="deck-q">{card.q}</p>
            {open && <p className="deck-a" id="deck-a">{card.a} <Link to={`/writings/${card.slug}`}>Page {card.part}</Link></p>}
            <div className="deck-go">
              {open ? (
                <>
                  <button type="button" ref={again} aria-describedby="deck-a" onClick={() => answer(false)}>I missed it</button>
                  <button type="button" className="is-main" onClick={() => answer(true)}>I knew it</button>
                </>
              ) : <button type="button" ref={show} aria-describedby="deck-q" className="is-main" onClick={() => { moved.current = true; setOpen(true) }}>Show the answer</button>}
            </div>
          </div>
        ) : (
          <div className="deck-card">
            <p className="deck-q" ref={end} tabIndex={-1}>{done ? `${done} cards done.` : 'Nothing is due here.'}</p>
            <p className="deck-a">{next > 0 ? `The next cards come back ${next === 1 ? 'tomorrow' : `in ${next} days`}.` : ''}</p>
            <div className="deck-go">{deal(saved, stage).length > 0 && <button type="button" className="is-main" onClick={() => start(stage)}>One more round</button>}</div>
          </div>
        )}
        <div className="deck-foot">
          <p>{ALL.length} cards. You have seen {seen} and know {known} well.</p>
          {seen > 0 && <button type="button" onClick={() => { keep({}); start(stage, {}) }}>Start from zero</button>}
        </div>
      </div>
    )
  }
  return Deck
}
