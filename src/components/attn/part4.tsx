import type { ReactNode } from 'react'
import type { FoldStatus } from '../../three/attn/foldScene'
import type { RuleStatus } from '../../three/attn/ruleScene'
import type { TiltStatus } from '../../three/attn/tiltScene'
import type { StateStatus } from '../../three/attn/stateScene'
import type { MixedStatus } from '../../three/attn/mixedScene'
import type { GateStatus } from '../../three/attn/gateScene'
import type { SkylineStatus } from '../../three/attn/skylineScene'
import { answer, DESIGNS, FACTS, faded, GATES, gated, gateShares, headOut, IN_MEMORY, inList, INPUTS, LAST, memory, NAMES, ONE_MEMORY, OPEN, PER_TOKEN, SKY, size, stateAfter, STORY, truth, usersOf, wholeModel, type Design, type Gate, type Rule } from '../../three/attn/part4'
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

const HOLD = { fixed: 'Every value fades within a few tokens. The state ends at 0.93.', selective: 'The 4 stays until the 9 replaces it. The state ends at 7.22.' }
function State() {
  return (
    <Scene<StateStatus> load={async () => (await import('../../three/attn/stateScene')).createStateScene} label="A row of eight tokens with the values 4, 0, 0, 2, 9, 0, 0, 0. Under each one, a small bar shows its step size g. One pillar on the right is the state. Every token first makes the pillar shorter, then adds a part of its value. With a fixed step the pillar sinks back between the large values. With a step chosen by the token, it keeps 4 until the 9 replaces it.">
      {(now, act, ready) => {
        const step = now?.step ?? 'fixed', n = now?.n ?? 0, g = n ? GATES[step][n - 1] : 0
        return (
          <>
            <h4>One state: fade, then write</h4>
            <Modes label="Step size" options={[['fixed', 'Fixed (S4)'], ['selective', 'From the token (Mamba)']]} on={step} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens read</th><td>{n} of {INPUTS.length}</td></tr>
                <tr><th>This token</th><td>{n ? <>x = {INPUTS[n - 1]}, g = {g}</> : 'none yet'}</td></tr>
                <tr><th>After the fade</th><td>{n ? faded(step, n).toFixed(2) : '0'}</td></tr>
                <tr><th>State h</th><td className="good">{stateAfter(step, n).toFixed(2)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? HOLD[step] : <>h = (1 − g) × h + g × x</>}</p>
            <p className="opt-note">One state of one number, with the rule of Theorem 1 in the Mamba paper. The fixed step uses g = 0.4 for every token. The other uses 0.9 for the tokens 4 and 9, and 0.05 for the rest. Thin bars behind the pillar keep its height after each token.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Mixed() {
  return (
    <Scene<MixedStatus> load={async () => (await import('../../three/attn/mixedScene')).createMixedScene} label="One block of Qwen3-Next, four layers side by side, built from bricks of 1 MiB. Three memory layers are one brick each and never change. The attention layer is a pile that doubles with the text: a quarter of a brick at 128 tokens, one brick at 512, and a cube of 512 bricks at 262,144 tokens. In the second mode all four layers are such cubes.">
      {(now, act, ready) => {
        const blend = now?.blend ?? 'mixed', n = now?.n ?? 128, list = n * PER_TOKEN, times = list / ONE_MEMORY
        return (
          <>
            <h4>One block, four layers</h4>
            <Modes label="Layers" options={[['mixed', '3 memories, 1 list'], ['lists', '4 lists']]} on={blend} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens read</th><td>{n.toLocaleString('en-US')}</td></tr>
                <tr><th>One memory layer</th><td className="good">{size(ONE_MEMORY)}</td></tr>
                <tr><th>One attention layer</th><td>{size(list)}</td></tr>
                <tr><th>All 48 layers</th><td>{size(wholeModel(blend, n))}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">
              {now?.done ? (blend === 'mixed' ? <>In all: <b>{size(wholeModel('mixed', LAST) - 36 * ONE_MEMORY)} + {size(36 * ONE_MEMORY)}</b></> : <>In all: <b>{size(wholeModel('lists', LAST))}</b></>)
                : times < 1 ? 'The list is still the smaller one.' : times === 1 ? <>Now both are <b>equal</b>.</> : <>The list is <b>{times}</b> times larger.</>}
            </p>
            <p className="opt-note">A brick is 1 MiB: one memory layer, or the keys and values of 512 tokens. All numbers have 16 bits. The picture zooms out when the pile gets wide. Buffers of the short convolutions are left out.</p>
          </>
        )
      }}
    </Scene>
  )
}

const n2 = (v: number) => String(+v.toFixed(2)).replace('-', '−')
const pair = (v: number[]) => `(${v.map(n2).join(', ')})`
const WAY: Record<Gate, string> = { none: 'The first word gets 83%, only to keep the head quiet.', shut: 'Nobody gets extra attention, and the head is quiet.', part: 'One number passes, the other is almost removed.' }
function Gates() {
  return (
    <Scene<GateStatus> load={async () => (await import('../../three/attn/gateScene')).createGateScene} label="Left, five pillars show how one head shares its attention over five words; together they always make 100%. Right, two bars show the two numbers that the head hands on, 4 and minus 2. Without a gate, the head becomes quiet by parking 83% of its attention on the first word. With a gate, the pillars stay equal and the gate shrinks the two bars.">
      {(now, act, ready) => {
        const gate = now?.gate ?? 'none', step = now?.step ?? 0, shares = gateShares(gate, step === 2)
        return (
          <>
            <h4>How a head stays quiet</h4>
            <Modes label="Gate" options={[['none', 'No gate'], ['shut', 'Gates shut'], ['part', 'One shut']]} on={gate} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>All shares together</th><td>{Math.round(shares.reduce((a, b) => a + b, 0) * 100)}%</td></tr>
                <tr><th>Share of the first word</th><td className={step === 2 && gate === 'none' ? 'bad' : ''}>{Math.round(shares[0] * 100)}%</td></tr>
                <tr><th>Mix of the values</th><td>{step ? pair(headOut(gate, step === 2)) : '...'}</td></tr>
                <tr><th>Times the gates</th><td>{gate === 'none' ? 'no gate' : step === 2 ? pair(OPEN[gate]) : '...'}</td></tr>
                <tr><th>Output</th><td className="good">{step === 2 ? pair(gated(gate, true)) : '...'}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? WAY[gate] : step ? 'The mix is far from 0: the head still speaks.' : <>&nbsp;</>}</p>
            <p className="opt-note">A toy head with made-up values of two numbers. The value of the first word is 0, because a sink gets much attention and gives little. Shut means a gate of 0.05. Pale bars show the output before the change. The shares are rounded.</p>
          </>
        )
      }}
    </Scene>
  )
}

const LABEL: Record<Design, [string, string]> = {
  full: ['Full', 'Every layer keeps every token.'],
  windows: ['Windows', 'A few global layers keep every token, the others a window.'],
  notes: ['Notes', 'MLA keeps one small note per token.'],
  sparse: ['Sparse', 'Fewer tokens are read. Small only with notes, hybrids or packed entries.'],
  hybrids: ['Hybrids', 'Most layers keep no list at all.'],
}
/** Up to 12 rows must fit, so they are lower than in the other panels. */
const THIN = { padding: '2px 4px 2px 0', fontSize: 13.5, lineHeight: '21px' }
const LLAMA = SKY.find((m) => m.name.startsWith('Llama'))!
function Skyline() {
  return (
    <Scene<SkylineStatus> load={async () => (await import('../../three/attn/skylineScene')).createSkylineScene} label="Thirty towers, one for each open model. The height is the number of bytes that each new token adds. At the back stand the six models with full attention, between 192,512 and 376,832 bytes. In front of them stand the models with windows, notes, sparse reading and hybrids. All of these are lower, and the lowest stores 890 bytes.">
      {(now, act, ready) => {
        const design = now?.design ?? 'full', lit = now?.lit ?? 0, mine = usersOf(design), low = mine[mine.length - 1]
        return (
          <>
            <h4>Bytes for one more token</h4>
            <Modes label="Design" options={DESIGNS.map((d) => [d, LABEL[d][0]])} on={design} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <div style={{ minHeight: 12 * 26 }}>
              <table>
                <tbody>
                  {mine.map((m, i) => <tr key={m.name} style={{ opacity: i < lit ? 1 : 0.25 }}><th style={THIN}>{m.name}</th><td style={{ ...THIN, fontSize: 14 }}>{m.bytes.toLocaleString('en-US')}</td></tr>)}
                </tbody>
              </table>
            </div>
            <p className="opt-result">{LABEL[design][1]} {now?.done && design !== 'full' && <>Down to <b>{Math.round(LLAMA.bytes / low.bytes)}</b> times less than Llama 3.3 70B.</>}</p>
            <p className="opt-note">Heights are in true proportion. A model that uses two designs is lit in both. Fixed memories and windows are not in the heights.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of Attention Part 4. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_fold: Fold, attn_rules: Rules, attn_tilt: Tilt, attn_state: State, attn_mixed: Mixed, attn_gate: Gates, attn_skyline: Skyline }
