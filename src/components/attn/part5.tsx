import type { ReactNode } from 'react'
import { APART, deg, dot, KEY, off, QUERY, SAME, SPEED, SPEEDS, STEP, TO, TRAINED, turned, WAVES, WAYS, type Pair } from '../../three/attn/part5'
import type { SpeedsStatus } from '../../three/attn/speedsScene'
import type { StretchStatus } from '../../three/attn/stretchScene'
import type { TurnStatus } from '../../three/attn/turnScene'
import type { WaveStatus } from '../../three/attn/waveScene'
import { Key, Modes, Scene } from '../SceneBox'
import { num as tidy } from './Lab'

const num = (v: number) => v.toFixed(2).replace('-', '−')
const NAMES = ['fast', 'slower', 'slowest']
function Waves() {
  return (
    <Scene<WaveStatus> load={async () => (await import('../../three/attn/waveScene')).createWaveScene} label="Three waves along a line of text, one fast and two slow. A plane at one place cuts them, and the three heights are part of the position vector of that place. Seen with their cosines the waves are spirals, and between two places that are three apart each spiral always turns by the same angle: 172, 43 and 11 degrees.">
      {(now, act, ready) => {
        const step = now?.step ?? 'read', at = now?.at ?? 0
        return (
          <>
            <h4>{step === 'read' ? 'The vector of one place' : 'Two places, always 3 apart'}</h4>
            <Modes label="View" options={[['read', 'Waves'], ['shift', 'Spirals']]} on={step} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead>{step === 'read' ? <tr><th>Pair</th><th>Sine</th><th>Cosine</th></tr> : <tr><th>Pair</th><th>Place {at}</th><th>Place {at + APART}</th><th>Turn</th></tr>}</thead>
              <tbody>
                {WAVES.map((w, i) => (
                  <tr key={w}>
                    <th>{NAMES[i]}</th>
                    {step === 'read'
                      ? <><td>{num(Math.sin(w * at))}</td><td>{num(Math.cos(w * at))}</td></>
                      : <><td>{num(Math.sin(w * at))}</td><td>{num(Math.sin(w * (at + APART)))}</td><td className="good">{Math.round((w * APART * 180) / Math.PI)}°</td></>}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="opt-result">{!now ? <>&nbsp;</> : step === 'read' ? <>Place {at} is these <b>6</b> numbers</> : now.done ? <>The places move, the turns stay</> : <>Places <b>{at}</b> and <b>{at + APART}</b></>}</p>
            <p className="opt-note">Computed with the equation of this page for 6 numbers. The base is 64 here, so that you can see the slow waves move. The paper uses 10,000 and 512 numbers.</p>
          </>
        )
      }}
    </Scene>
  )
}

const TELL = { none: 'The slow pairs reach angles they never met', pi: 'No new angle, but neighbours are hard to tell apart', parts: 'No new angle, and the fast pair keeps its step' }
function Stretch() {
  return (
    <Scene<StretchStatus> load={async () => (await import('../../three/attn/stretchScene')).createStretchScene} label="Four clocks for the four pairs of a key with eight numbers. Without help the hands of the two slow pairs leave the angles that were met in training. With position interpolation they stay inside, but the step of the fast pair shrinks from 57 to 14 degrees. By parts, the slow pairs stay inside and the fast pair keeps its step of 57 degrees.">
      {(now, act, ready) => {
        const way = now?.way ?? 'none', place = now?.place ?? 0
        return (
          <>
            <h4>A text 4 times too long</h4>
            <Modes label="Method" options={[['none', 'None'], ['pi', 'All equal'], ['parts', 'By parts']]} on={way} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Pair</th><th>In training</th><th>Slower by</th><th>Turns so far</th></tr></thead>
              <tbody>
                {SPEED.map((w, i) => {
                  const so = (w * WAYS[way][i] * place) / (2 * Math.PI), most = (w * TRAINED) / (2 * Math.PI)
                  return (
                    <tr key={w}>
                      <th>{i + 1}</th>
                      <td>{most.toFixed(2)}</td>
                      <td>{(1 / WAYS[way][i]).toFixed(1)}×</td>
                      <td className={most < 1 && so <= most + 0.001 ? 'good' : ''}>{so.toFixed(2)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? TELL[way] : now ? <>Place <b>{place.toLocaleString('en-US')}</b> of 1,024</> : <>&nbsp;</>}</p>
            <p className="opt-note">The worked example of this page: 8 numbers, base 10,000, trained on 256 places. Green: angles met in training. Red: new ones. The second, thin hand is the next word.</p>
          </>
        )
      }}
    </Scene>
  )
}

const pair = (v: Pair) => `(${tidy(v[0])}, ${tidy(v[1])})`
const SMALL = { fontSize: 14.5 }
const TURN = {
  turn: { title: 'Turn both, then compare', end: 'without a turn it was 5' },
  move: { title: 'Move both by 6 places', end: 'as at places 1 and 3' },
  swap: { title: 'Swap the two places', end: 'now the key comes after the query' },
}
function Turn() {
  return (
    <Scene<TurnStatus> load={async () => (await import('../../three/attn/turnScene')).createTurnScene} label="A spiral stair with a blue step for the key and an orange step for the query at every place of the text, each turned 30 degrees further than the step below. The key climbs to place 1 and the query to place 3. Seen from above they are 15 degrees apart and the score is 6.83. At places 7 and 9 they are 15 degrees apart again. With the key at 3 and the query at 1 they are 105 degrees apart and the score is minus 1.83.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'turn', k = now?.k ?? 0, q = now?.q ?? 0, a = turned(KEY, k * STEP), b = turned(QUERY, q * STEP)
        return (
          <>
            <h4>{TURN[mode].title}</h4>
            <Modes label="Case" options={[['turn', 'Turn'], ['move', 'Move both'], ['swap', 'Swap']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th></th><th>Place</th><th>Turn</th><th>After the turn</th></tr></thead>
              <tbody>
                <tr><th><Key c="blue">key</Key></th><td>{k}</td><td>{k * STEP}°</td><td style={SMALL}>{pair(a)}</td></tr>
                <tr><th><Key c="amber">query</Key></th><td>{q}</td><td>{q * STEP}°</td><td style={SMALL}>{pair(b)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now ? <>Score <b>{tidy(dot(a, b))}</b>{now.done && <>, {TURN[mode].end}</>}</> : <>&nbsp;</>}</p>
            <p className="opt-note">{now?.down ? 'Seen from above, only the angle between the arrows is left.' : 'One step up is one place further, and 30° more turn.'} The key is (1, 3) and the query (2, 1).</p>
          </>
        )
      }}
    </Scene>
  )
}

function Speeds() {
  return (
    <Scene<SpeedsStatus> load={async () => (await import('../../three/attn/speedsScene')).createSpeedsScene} label="First one spiral that turns 30 degrees at each place: places 0, 12 and 24 point in the same direction. Then four spirals for the four pairs of a vector with 8 numbers, each turning ten times slower than the one before. Between place 0 and place 1 only the first pair shows a clear turn, 57 degrees. At place 44 the first pair has made 7 rounds and points to its start again, but the second pair is 108 degrees away.">
      {(now, act, ready) => {
        const look = now?.look ?? 'one', at = now?.at ?? 0, one = look === 'one'
        return (
          <>
            <h4>{one ? 'One pair, 30° for each place' : look === 'near' ? 'The next word' : 'A word 44 places away'}</h4>
            <Modes label="Case" options={[['one', 'One pair'], ['near', 'Near'], ['far', 'Far']]} on={look} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              {one ? (
                <>
                  <thead><tr><th>Place</th><th>Turn</th><th>Away from place 0</th></tr></thead>
                  <tbody>{[0, TO.one / 2, TO.one].map((p) => <tr key={p}><th>{p}</th><td>{at >= p ? `${p * STEP}°` : '·'}</td><td>{at >= p ? deg(off((p * STEP * Math.PI) / 180)) : '·'}</td></tr>)}</tbody>
                </>
              ) : (
                <>
                  <thead><tr><th>Pair</th><th>One place</th><th>At place {at}</th><th>Away from place 0</th></tr></thead>
                  <tbody>{SPEEDS.map((w, i) => { const away = off(w * at); return <tr key={w}><th>{i + 1}</th><td>{deg((w * 180) / Math.PI)}</td><td>{deg((w * at * 180) / Math.PI)}</td><td className={away >= SAME ? 'good' : ''}>{deg(away)}</td></tr> })}</tbody>
                </>
              )}
            </table>
            <p className="opt-result">{!now ? <>&nbsp;</> : !now.done ? <>Place <b>{at}</b></> : one ? <>Places 12 and 24 look like place 0</> : look === 'near' ? <>Only pair <b>1</b> shows a clear turn</> : <>Pair 1 is almost back, pair <b>2</b> is not</>}</p>
            <p className="opt-note">{one ? 'The 30° of the example above. The same arrow stands at every place.' : 'The real speeds for 8 numbers and the base 10,000. Green: at least 10° away from place 0.'}</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of code/attention/part5.md. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_waves: Waves, attn_stretch: Stretch, attn_turn: Turn, attn_speeds: Speeds }
