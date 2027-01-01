import type { ReactNode } from 'react'
import { kept, pairs, part, POINTS, WINDOW, type Keep } from '../../three/attn/part7'
import type { RankStatus } from '../../three/attn/rankScene'
import type { StairsStatus } from '../../three/attn/stairsScene'
import { Key, Modes, Scene } from '../SceneBox'

const percent = (x: number) => `${(x * 100).toFixed(1).replace('.0', '')}%`
const KEEPS: [Keep, string][] = [['3', '3 numbers'], ['2', '2 numbers'], ['1', '1 number']]
const HOW: Record<Keep, string> = { '3': 'Nothing is lost, and nothing is saved.', '2': 'Almost flat: a short note is enough.', '1': 'Too short: the red lines are long.' }
function Rank() {
  return (
    <Scene<RankStatus> load={async () => (await import('../../three/attn/rankScene')).createRankScene} label="A cloud of blue dots in a space of three numbers. The dots lie near a tilted plane. With two numbers, every dot drops onto the plane, and the red lines show the small loss. With one number, every dot then slides onto one line, and the red lines are long.">
      {(now, act, ready) => {
        const keep = now?.keep ?? '2'
        return (
          <>
            <h4>How many numbers does a word need?</h4>
            <Modes label="Numbers in the note" options={KEEPS} on={keep} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Direction</th><th>Part of the spread</th></tr></thead>
              <tbody>{[0, 1, 2].map((k) => <tr key={k}><th>{k + 1}{k < Number(keep) ? ', kept' : ', dropped'}</th><td className={k < Number(keep) ? 'good' : ''}>{percent(part(k))}</td></tr>)}</tbody>
            </table>
            <p className="opt-result">{now?.done ? <><b>{percent(kept(keep))}</b> is kept. {HOW[keep]}</> : <>&nbsp;</>}</p>
            <p className="opt-note">{POINTS} made-up words with 3 numbers each, placed near a plane on purpose. The directions are computed from the dots. A real word of GPT-2 has 1,536 numbers.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Stairs() {
  return (
    <Scene<StairsStatus> load={async () => (await import('../../three/attn/stairsScene')).createStairsScene} label="A staircase of cubes: row 1 has one cube, row 2 has two, and the last row has as many as the text has words. A second staircase of the same size turns upside down and fills the gap, so both make a full rectangle. With a window of three words, every row has at most three cubes.">
      {(now, act, ready) => {
        const n = now?.n ?? 8, windowed = now?.windowed ?? false, rows = now?.rows ?? 0, sum = pairs(rows, windowed), small = pairs(Math.min(rows, WINDOW), windowed)
        return (
          <>
            <h4>Count the pairs</h4>
            <Modes label="Length of the text" options={[['8', '8 words'], ['16', '16 words']]} on={String(n)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <Modes label="What a word may read" options={[['all', 'All earlier words'], ['window', `Window of ${WINDOW}`]]} on={windowed ? 'window' : 'all'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Words read</th><td>{rows} of {n}</td></tr>
                {windowed ? (
                  <>
                    <tr><th><Key c="amber">First {WINDOW} rows</Key></th><td>{small}</td></tr>
                    <tr><th><Key c="blue">Other rows, {WINDOW} each</Key></th><td>{sum - small}</td></tr>
                  </>
                ) : (
                  <>
                    <tr><th><Key c="amber">One staircase</Key></th><td>{sum}</td></tr>
                    <tr><th>Both, {n} × {n + 1}</th><td>{now?.done ? n * (n + 1) : <>&nbsp;</>}</td></tr>
                  </>
                )}
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : windowed ? <>{small} + {n - WINDOW} × {WINDOW} = <b>{sum}</b> pairs, not {pairs(n, false)}</> : <>{n} × {n + 1} ÷ 2 = <b>{sum}</b> pairs</>}</p>
            <p className="opt-note">One row is one word, and one cube is one earlier word that it reads. Each word also reads itself.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of maths pages 31 to 33. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_rank: Rank, attn_stairs: Stairs }
