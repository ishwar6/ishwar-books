import type { Status } from '../../three/history/kit'
import { WALKS, arrives, loss } from '../../three/optimizers/o12_maths'
import { Lesson, num } from '../history/Lesson'
import type { Create } from '../SceneBox'

/** The panel of every scene in the narrow valley: a few rules, and where the ball is now. */
export function Valley({ load, title, group, modes, label, says, note }: { load: () => Promise<Create<Status>>; title: string; group: string; modes: [string, string][]; label: string; says: Record<string, [string, string]>; note: string }) {
  return (
    <Lesson load={load} title={title} group={group} modes={modes} label={label}
      rows={(m, k) => { const [x, y] = WALKS[m][k], now = loss(x, y), t = arrives(m); return [
        ['Step', k],
        ['Flat weight x', num(Math.round(x * 100) / 100 + 0, 2)],
        ['Steep weight y', num(Math.round(y * 100) / 100 + 0, 2)],
        ['Loss', now < 0.01 ? 'below 0.01' : num(now, 2), t !== null && k >= t ? 'good' : now > 60.01 ? 'bad' : undefined],
      ] }}
      say={(m, _, last) => says[m][last ? 1 : 0]} note={note} />
  )
}
