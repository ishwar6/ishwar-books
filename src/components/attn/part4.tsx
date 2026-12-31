import type { ReactNode } from 'react'
import type { FoldStatus } from '../../three/attn/foldScene'
import type { RuleStatus } from '../../three/attn/ruleScene'
import type { TiltStatus } from '../../three/attn/tiltScene'
import { answer, FACTS, IN_MEMORY, inList, memory, NAMES, STORY, truth, type Rule } from '../../three/attn/part4'
import { Modes, Scene } from '../SceneBox'

function Fold() {
  return (
    <Scene<FoldStatus> load={async () => (await import('../../three/attn/foldScene')).createFoldScene} label="Left, a list that gets a new row with a key and a value for every word. Right, a small square of sixteen pillars. Each word makes a square plate, key times value, which falls onto the pillars and makes them taller. The list grows and the square keeps its size.">
      {(now, act, ready) => {
        const n = now?.words ?? 0, of = now?.of ?? 8
        return (
          <>
            <h4>A list, or one memory</h4>
            <Modes label="Length" options={[['8', '8 words'], ['24', '24 words']]} on={String(of)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Words read</th><td>{n} of {of}</td></tr>
                <tr><th>Numbers in the list</th><td className="bad">{inList(n)}</td></tr>
                <tr><th>Numbers in the memory</th><td className="good">{IN_MEMORY}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? <>The list is <b>{(inList(of) / IN_MEMORY).toFixed(1)}</b> times larger</> : <>&nbsp;</>}</p>
            <p className="opt-note">Keys and values of 4 made-up numbers. The memory is a square of 16 sums, S, plus 4 numbers for the total, z, which are not drawn. The heights are the real sums, drawn on a smaller scale for 24 words.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SAY: Record<Rule, string> = { add: 'It adds everything up: x is 9.', correct: 'Right for x, but y and z are old news.', forget: 'Only the new topic is left.' }
function Rules() {
  return (
    <Scene<RuleStatus> load={async () => (await import('../../three/attn/ruleScene')).createRuleScene} label="A list keeps seven lines of a story. Beside it, a memory has three pillars, for x, y and z. With adding, the pillars become too high. With correcting they have the right height, but the old topic stays. With forgetting, the new topic clears the pillars first.">
      {(now, act, ready) => {
        const rule = now?.rule ?? 'add', n = now?.n ?? 0, s = memory(rule, n), t = truth(n)
        return (
          <>
            <h4>Three ways to write</h4>
            <Modes label="Rule" options={[['add', 'Add'], ['correct', 'Correct'], ['forget', '+ Forget']]} on={rule} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Name</th><th>Memory</th><th>Right</th></tr></thead>
              <tbody>
                {NAMES.map((name, k) => <tr key={name}><th>{name}</th><td className={s[k] === (t[k] ?? 0) ? 'good' : 'bad'}>{s[k]}</td><td>{t[k] ?? 'nothing'}</td></tr>)}
                <tr><th>Lines in the list</th><td>{n}</td><td>{' '}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[rule] : n ? <>The text says: {STORY[n - 1].say}</> : <>&nbsp;</>}</p>
            <p className="opt-note">Each name has a key of its own, at a right angle to the others, so nothing leaks. The writing strength is 1. The gate is 0 at the new topic and 1 everywhere else. Real gates lie in between.</p>
          </>
        )
      }}
    </Scene>
  )
}

const TOLD = { add: 'Both answers are too high.', correct: 'B is exact. A moved from 10 to 9.4.' }
function Tilt() {
  return (
    <Scene<TiltStatus> load={async () => (await import('../../three/attn/tiltScene')).createTiltScene} label="A round floor on which every point is a key. A flat sheet of dots above it shows the answer of the memory for every key. Writing fact A tilts the sheet, so that the answer at B also becomes 6. Adding B gives 13 and 11. Correcting B gives 9.4 and 5.">
      {(now, act, ready) => {
        const way = now?.way ?? 'add', n = now?.n ?? 0
        return (
          <>
            <h4>Why one fact moves another</h4>
            <Modes label="Rule" options={[['add', 'Add'], ['correct', 'Correct']]} on={way} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <thead><tr><th>Ask for</th><th>Memory</th><th>Right</th></tr></thead>
              <tbody>
                {FACTS.map((f, i) => { const a = Number(answer(way, n, i).toFixed(1)); return <tr key={f.name}><th>{f.name}</th><td className={n <= i ? '' : a === f.value ? 'good' : 'bad'}>{a}</td><td>{n > i ? f.value : 'not written yet'}</td></tr> })}
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? TOLD[way] : n ? 'A is written. B already reads 6.' : 'The memory is empty.'}</p>
            <p className="opt-note">Keys of two numbers and values of one, from the example in the text. The height of a dot is the answer for the key below it. The flat plates mark the right answers.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of Attention Part 4. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_fold: Fold, attn_rules: Rules, attn_tilt: Tilt }
