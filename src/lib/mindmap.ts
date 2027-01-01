/** Gives every mind map of a page a button that hides its notes. Then each branch is a question: say it, tap it, check. */
export function wireMaps(root: HTMLElement) {
  const undo: (() => void)[] = []
  for (const fig of root.querySelectorAll<HTMLElement>('figure.mm')) {
    // the map of a section is drawn twice, for wide and for narrow screens: the same branch opens in both
    const drawings = [...fig.querySelectorAll('svg')].map((svg) => [...svg.querySelectorAll<SVGGElement>('.mm-b')]), branches = drawings[0]
    const bar = document.createElement('div'), button = document.createElement('button'), say = document.createElement('span')
    bar.className = 'mm-bar'
    button.className = 'mm-btn'
    button.type = 'button'
    say.className = 'mm-say'
    say.setAttribute('role', 'status')
    bar.append(button, say)
    fig.prepend(bar)
    const name = (b: Element) => [...b.querySelectorAll(':scope > text')].map((t) => t.textContent).join(' ')
    const count = () => {
      const open = branches.filter((b) => b.classList.contains('is-open')).length
      say.textContent = !fig.classList.contains('is-test') ? '' : open === branches.length ? 'All branches checked.' : `Say a branch aloud, then tap it. ${open} of ${branches.length} checked.`
    }
    const set = (test: boolean) => {
      fig.classList.toggle('is-test', test)
      button.textContent = test ? 'Show all notes' : 'Hide the notes and test yourself'
      for (const b of drawings.flat()) {
        b.classList.remove('is-open')
        // the box is the button, and the notes stay beside it, because notes can hold links
        const notes = b.querySelector('.mm-n')!, box = b.querySelector('.mm-hit')!
        if (test) { box.setAttribute('role', 'button'); box.setAttribute('tabindex', '0'); box.setAttribute('aria-expanded', 'false'); box.setAttribute('aria-label', name(b)); notes.setAttribute('aria-hidden', 'true') }
        else { for (const a of ['role', 'tabindex', 'aria-expanded', 'aria-label']) box.removeAttribute(a); notes.removeAttribute('aria-hidden') }
      }
      count()
    }
    const flip = (b: Element) => {
      const open = b.classList.toggle('is-open'), notes = b.querySelector('.mm-n')!
      b.querySelector('.mm-hit')!.setAttribute('aria-expanded', String(open))
      if (open) notes.removeAttribute('aria-hidden')
      else notes.setAttribute('aria-hidden', 'true')
      count()
    }
    const onTap = (e: Event) => {
      const b = (e.target as Element).closest('.mm-b')
      if (!b || !fig.classList.contains('is-test') || (e.target as Element).closest('a')) return
      if (e instanceof KeyboardEvent) { if (e.key !== 'Enter' && e.key !== ' ') return; e.preventDefault(); if (e.repeat) return }
      const at = drawings.find((d) => d.includes(b as SVGGElement))!.indexOf(b as SVGGElement)
      for (const d of drawings) flip(d[at])
    }
    button.addEventListener('click', () => set(!fig.classList.contains('is-test')))
    fig.addEventListener('click', onTap)
    fig.addEventListener('keydown', onTap)
    set(false)
    undo.push(() => { bar.remove(); set(false); fig.removeEventListener('click', onTap); fig.removeEventListener('keydown', onTap) })
  }
  return () => undo.forEach((f) => f())
}
