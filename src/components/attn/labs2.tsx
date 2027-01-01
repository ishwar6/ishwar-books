import { useState, type ReactNode } from 'react'
import { Bar, Choice, Lab, num } from './Lab'
import '../../styles/attnlab2.css'

const whole = (n: number) => n.toLocaleString('en-US')
/** At most `digits` places, and no zeros at the end. */
const short = (x: number, digits = 2) => { const s = num(x, digits); return s.includes('.') ? s.replace(/\.?0+$/, '') : s }
/** = when two decimals show every number exactly, and ≈ when a number on the line is rounded. */
const is = (...xs: number[]) => (xs.every((x) => Math.abs(x * 100 - Math.round(x * 100)) < 1e-6) ? '=' : '≈')
/** The slider of the kit, with a label that may hold a small letter below the line. */
function Slide({ label, value, min, max, step = 1, show = String, onChange }: { label: ReactNode; value: number; min: number; max: number; step?: number; show?: (n: number) => string; onChange: (n: number) => void }) {
  return (
    <label className="lab-slide">
      <span>{label}</span>
      <output>{show(value)}</output>
      <input type="range" min={min} max={max} step={step} value={value} aria-valuetext={show(value)} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  )
}
/** A slider over a list of round values. */
function Pick({ label, list, value, show = whole, onChange }: { label: ReactNode; list: number[]; value: number; show?: (n: number) => string; onChange: (n: number) => void }) {
  return <Slide label={label} value={list.indexOf(value)} min={0} max={list.length - 1} show={(i) => show(list[i])} onChange={(i) => onChange(list[i])} />
}

// ------------------------------------------------------------------------------- page 31: bytes of a cache
const size = (bytes: number) => { const u = ['bytes', 'KiB', 'MiB', 'GiB', 'TiB'], k = Math.min(4, Math.max(0, Math.floor(Math.log2(bytes) / 10))); return `${short(bytes / 1024 ** k, 1)} ${u[k]}` }
const exact = (bytes: number) => { const x = bytes / 1024 ** Math.min(4, Math.max(0, Math.floor(Math.log2(bytes) / 10))); return Math.abs(x * 10 - Math.round(x * 10)) < 1e-9 ? '=' : '≈' }
type Cache = { layers: number; way: 'heads' | 'note'; heads: number; d: number; note: number; place: number; b: number }
const MODELS: Record<string, Cache> = {
  'Llama 2 7B': { layers: 32, way: 'heads', heads: 32, d: 128, note: 512, place: 64, b: 2 },
  'Llama 3.1 8B': { layers: 32, way: 'heads', heads: 8, d: 128, note: 512, place: 64, b: 2 },
  'DeepSeek-V3': { layers: 61, way: 'note', heads: 128, d: 128, note: 512, place: 64, b: 2 },
  'Falcon 7B': { layers: 32, way: 'heads', heads: 1, d: 64, note: 512, place: 64, b: 2 },
}
const numbers = (c: Cache) => (c.way === 'note' ? c.note + c.place : 2 * c.heads * c.d)
const perWord = (c: Cache) => c.layers * numbers(c) * c.b
const same = (a: Cache, b: Cache) => a.layers === b.layers && a.way === b.way && a.b === b.b && (a.way === 'note' ? a.note === b.note && a.place === b.place : a.heads === b.heads && a.d === b.d)
const POWERS = Array.from({ length: 11 }, (_, i) => 1024 * 2 ** i)
function Bytes() {
  const [c, setC] = useState(MODELS['Llama 2 7B']), [n, setN] = useState(4096), [w, setW] = useState(0)
  const set = (part: Partial<Cache>) => setC({ ...c, ...part })
  const one = perWord(c), kept = w ? Math.min(n, w) : n, model = Object.keys(MODELS).find((m) => same(MODELS[m], c)) ?? '', most = Math.max(one, ...Object.values(MODELS).map(perWord))
  return (
    <Lab title="The bytes of your own cache" controls={
      <>
        <Choice label="Load a real model" options={Object.keys(MODELS).map((m) => [m, m])} on={model} pick={(m) => setC(MODELS[m])} />
        <Choice label="What a layer stores for a word" options={[['heads', 'Keys and values'], ['note', 'One note']]} on={c.way} pick={(way) => set({ way })} />
        <Slide label="Layers" value={c.layers} min={1} max={128} onChange={(layers) => set({ layers })} />
        {c.way === 'heads' ? (
          <>
            <Pick label={<>Key/value heads, H<sub>kv</sub></>} list={[1, 2, 4, 8, 16, 32, 64, 128]} value={c.heads} onChange={(heads) => set({ heads })} />
            <Pick label="Numbers in one key, d" list={[32, 64, 96, 128, 192, 256]} value={c.d} onChange={(d) => set({ d })} />
          </>
        ) : (
          <>
            <Pick label={<>Numbers in the note, d<sub>c</sub></>} list={[64, 128, 256, 384, 512, 768, 1024, 1536]} value={c.note} onChange={(note) => set({ note })} />
            <Pick label={<>Numbers in the position key, d<sub>r</sub></>} list={[0, 16, 32, 64, 128]} value={c.place} onChange={(place) => set({ place })} />
          </>
        )}
        <Pick label="Bytes for each number, b" list={[0.5, 1, 2, 4]} value={c.b} show={String} onChange={(b) => set({ b })} />
        <Pick label="Words in the text, n" list={POWERS} value={n} onChange={setN} />
        <Pick label="Window, w" list={[0, ...POWERS.slice(0, 7)]} value={w} show={(x) => (x ? whole(x) : 'none')} onChange={setW} />
      </>
    } sum={
      <>
        <p>One word: {c.layers} layers × {c.way === 'note' ? <>({c.note} + {c.place})</> : <>(2 × {c.heads} × {c.d})</>} numbers × {c.b} bytes = {whole(one)} bytes {exact(one)} <b>{size(one)}</b></p>
        <p>Whole text: {whole(one)} bytes × {w ? <>min({whole(n)}, {whole(w)})</> : whole(n)} words kept {exact(one * kept)} <b>{size(one * kept)}</b></p>
      </>
    }>
      <p className="lab-name">For each word</p>
      <div className="lab-rows">
        <Bar name="yours" part={one / most} value={size(one)} c="green" />
        {Object.keys(MODELS).map((m) => <Bar key={m} name={m} part={perWord(MODELS[m]) / most} value={size(perWord(MODELS[m]))} />)}
      </div>
      <p className="lab-name">For the whole text</p>
      <div className="lab-rows">
        <Bar name="every word" part={1} value={size(one * n)} c="amber" />
        <Bar name="words kept" part={kept / n} value={size(one * kept)} c="green" />
      </div>
      <p>{kept < n ? <>The window keeps {whole(kept)} of {whole(n)} words, so {whole(n / kept)} times less memory.</> : w ? <>The text is not longer than the window, so the window saves nothing.</> : <>Without a window, twice the words need twice the memory.</>}</p>
    </Lab>
  )
}

// ------------------------------------------------------------------------------- page 32: when does a scout pay?
const FULL = 73728, CL = <>c<sub>L</sub></>, CS = <>c<sub>S</sub></>
const many = (x: number) => { const k = x >= 1e15 ? 15 : x >= 1e12 ? 12 : x >= 1e9 ? 9 : 6; return `${short(x / 10 ** k, x / 10 ** k < 10 ? 2 : 1)} ${({ 6: 'million', 9: 'billion', 12: 'trillion', 15: 'quadrillion' } as Record<number, string>)[k]}` }
const LENGTHS = [500, 1000, 1500, 2048, 2304, 2560, 3072, 4096, 6144, 8192, 12288, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
const all = (n: number) => (n * (n + 1)) / 2
const atMost = (n: number, k: number) => (n <= k ? all(n) : all(k) + (n - k) * k)
function Pays() {
  const [unit, setUnit] = useState<'word' | 'text'>('word'), [n, setN] = useState(2304), [k, setK] = useState(2048), [times, setTimes] = useState(9)
  const cheap = FULL / times, text = unit === 'text'
  const looks = text ? all : (x: number) => x, few = text ? atMost : Math.min
  const full = (x: number) => FULL * looks(x), scout = (x: number) => cheap * looks(x) + FULL * few(x, k)
  let low = k, high = k * 8   // the scout costs more at `low` and less at `high`
  while (high - low > 1) { const mid = Math.floor((low + high) / 2); if (scout(mid) < full(mid)) high = mid; else low = mid }
  const now = [full(n), FULL * few(n, k), scout(n)], most = Math.max(...now), gain = now[0] / now[2], root = Math.sqrt(1 / times), equal = (k * times) / (times - 1)
  return (
    <Lab title="When does the scout pay?" controls={
      <>
        <Choice label="What to count" options={[['word', 'One new word'], ['text', 'A whole text']]} on={unit} pick={setUnit} />
        <Pick label="Words in the text, n" list={LENGTHS} value={n} onChange={setN} />
        <Slide label="Words that the scout chooses, k" value={k} min={256} max={8192} step={256} show={whole} onChange={setK} />
        <Pick label={<>A scout look is cheaper, {CL} ÷ {CS}</>} list={[2, 3, 4, 6, 8, 9, 12, 16, 24, 32]} value={times} show={(x) => `${x} times`} onChange={setTimes} />
      </>
    } sum={
      <>
        <p>Full: {text ? <>{whole(FULL)} × {whole(all(n))} pairs</> : <>{CL} × n = {whole(FULL)} × {whole(n)}</>} = {many(now[0])}</p>
        <p>Scout: {text ? <>{whole(cheap)} × {whole(all(n))} + {whole(FULL)} × {whole(atMost(n, k))} pairs</> : <>{CS} × n + {CL} × min(n, k) = {whole(cheap)} × {whole(n)} + {whole(FULL)} × {whole(Math.min(n, k))}</>} = {many(now[2])}</p>
        <p>{text ? <>Counted exactly, the scout costs less from <b>{whole(high)} words</b>. The formula for long texts: {whole(k)} ÷ (1 − √(1 ÷ {times})) ≈ {whole(Math.round(k / (1 - root)))}</> : <>Equal at k × {CL} ÷ ({CL} − {CS}) = {whole(k)} × {times} ÷ {times - 1} {Number.isInteger(equal) ? '=' : '≈'} <b>{whole(Math.round(equal))} words</b>. The scout pays from {whole(high)} words</>}</p>
      </>
    }>
      <p className="lab-name">Multiplications for {text ? 'the whole text' : 'one new word'}</p>
      <div className="lab-rows">
        <Bar name="full" part={now[0] / most} value={many(now[0])} c="amber" />
        <Bar name="with a scout" part={now[2] / most} value={many(now[2])} c={gain < 1 ? 'red' : 'green'} />
        <Bar name="window" part={now[1] / most} value={many(now[1])} />
      </div>
      <p className="lab-name">Full ÷ scout, and the limit of {times}</p>
      <div className="lab-rows"><Bar name="gain" part={gain / times} value={num(Math.floor(gain * 100 + 1e-9) / 100)} c={gain < 1 ? 'red' : 'green'} /></div>
      <p>{n <= k ? 'Nothing is left out yet, so the scout is only extra work.' : gain < 1 ? 'Too few words are left out to pay for the scout.' : gain === 1 ? 'Both cost the same here.' : gain < 1.005 ? 'The scout has just started to save work.' : `The scout saves work. The gain stays below ${times}, because the scout still looks at every word.`} A window of the last {whole(k)} words is cheaper still, but it cannot choose.</p>
    </Lab>
  )
}

// ------------------------------------------------------------------------------- page 33: write into a memory by hand
type Pair = [number, number]
type Fact = 'A' | 'B'
const SAME = (Math.acos(0.6) * 180) / Math.PI   // the key (0.6, 0.8) of the page
const ANGLES = [0, 10, 20, 30, 40, SAME, 60, 70, 80, 90, 100, 120, 140, 160, 180], LIMIT = 40
const dot = (a: Pair, b: Pair) => a[0] * b[0] + a[1] * b[1]
const row = (a: Pair) => `(${short(a[0])}, ${short(a[1])})`
const neg = (x: number) => (num(x).startsWith('\u2212') ? `(${short(x)})` : short(x))
function Ask({ name, says, right, low, high }: { name: string; says: number; right?: number; low: number; high: number }) {
  const at = (x: number) => ((x - low) / (high - low)) * 100, good = right !== undefined && Math.abs(says - right) < 0.005
  return (
    <div className="lab-ask" style={{ ['--k' as string]: right === undefined ? 'var(--muted)' : good ? 'var(--h4)' : 'var(--red)' }}>
      <span>Ask {name}</span>
      <i aria-hidden="true"><u style={{ left: `${at(Math.min(0, says))}%`, width: `${at(Math.max(0, says)) - at(Math.min(0, says))}%` }} />{right !== undefined && <s style={{ left: `${at(right)}%` }} />}</i>
      <b>{short(says)}</b>
    </div>
  )
}
function Memory() {
  const [rule, setRule] = useState<'add' | 'correct'>('add'), [value, setValue] = useState({ A: 10, B: 5 }), [angle, setAngle] = useState(SAME), [beta, setBeta] = useState(1), [alpha, setAlpha] = useState(1), [log, setLog] = useState<Fact[]>(['A', 'B'])
  const turn = (angle * Math.PI) / 180, key: Record<Fact, Pair> = { A: [1, 0], B: [Math.cos(turn), Math.sin(turn)] }
  let s: Pair = [0, 0], last = { before: s, faded: s, says: 0, gap: 0 }
  for (const f of log) {
    const faded: Pair = [alpha * s[0], alpha * s[1]], says = dot(faded, key[f]), gap = rule === 'correct' ? value[f] - says : value[f]
    last = { before: s, faded, says, gap }
    s = [faded[0] + beta * gap * key[f][0], faded[1] + beta * gap * key[f][1]]
  }
  const end = log.at(-1), right = (f: Fact) => (angle === 0 && end ? value[end] : log.includes(f) ? value[f] : undefined)   // one key can hold only the newest value
  const says = { A: dot(s, key.A), B: dot(s, key.B) }, low = Math.min(0, says.A, says.B), high = Math.max(10, says.A, says.B)
  const wrong = (['A', 'B'] as const).filter((f) => right(f) !== undefined && Math.abs(says[f] - right(f)!) >= 0.005)
  const write = (f: Fact) => setLog([...log, f]), bx = 120 + 88 * key.B[0], by = 104 - 88 * key.B[1]
  const tip = (x: number, y: number, a: number) => `M${x - 12 * Math.cos(a - 0.45)} ${y + 12 * Math.sin(a - 0.45)}L${x} ${y}L${x - 12 * Math.cos(a + 0.45)} ${y + 12 * Math.sin(a + 0.45)}`
  return (
    <Lab title="Write into the memory yourself" controls={
      <>
        <Choice label="How to write" options={[['add', 'Add'], ['correct', 'Correct (delta rule)']]} on={rule} pick={setRule} />
        <div className="opt-modes" role="group" aria-label="Write a fact">
          <button type="button" disabled={log.length >= LIMIT} onClick={() => write('A')}>Write A</button>
          <button type="button" disabled={log.length >= LIMIT} onClick={() => write('B')}>Write B</button>
          <button type="button" onClick={() => setLog([])}>Empty it</button>
        </div>
        <Slide label="Value of A" value={value.A} min={0} max={10} onChange={(A) => setValue({ ...value, A })} />
        <Slide label="Value of B" value={value.B} min={0} max={10} onChange={(B) => setValue({ ...value, B })} />
        <Pick label="Angle between the keys" list={ANGLES} value={angle} show={(x) => `${Math.round(x)}°`} onChange={setAngle} />
        <Slide label="Writing strength, β" value={beta} min={0} max={1} step={0.05} show={(x) => num(x)} onChange={setBeta} />
        <Slide label="Forget gate, α" value={alpha} min={0} max={1} step={0.05} show={(x) => num(x)} onChange={setAlpha} />
      </>
    } sum={!end ? <p>The memory is empty: S = (0, 0). Write A or B.</p> : (
      <>
        <p>The last write was {end}. Fade: {short(alpha)} × {row(last.before)} {is(...last.before, ...last.faded)} {row(last.faded)}.{rule === 'correct' && <> Ask for {end}: {row(last.faded)} · {row(key[end])} {is(...last.faded, ...key[end], last.says)} {short(last.says)}. Gap: {value[end]} − {neg(last.says)} {is(last.says)} {short(last.gap)}.</>}</p>
        <p>New S = {row(last.faded)} + {short(beta)} × {neg(last.gap)} × {row(key[end])} {is(...last.faded, last.gap, ...key[end], ...s)} <b>{row(s)}</b></p>
        <p>Ask for A: {short(s[0])} × 1 + {neg(s[1])} × 0 {is(...s)} <b>{short(says.A)}</b></p>
      </>
    )}>
      <div className="lab-two">
        <svg className="lab-keys" viewBox="0 0 240 130" role="img" aria-label={`The key of A points right. The key of B stands at ${Math.round(angle)} degrees to it.`}>
          <path className="half" d="M32 104A88 88 0 0 1 208 104" />
          {angle > 0 && <path className="angle" d={`M150 104A30 30 0 0 0 ${120 + 30 * key.B[0]} ${104 - 30 * key.B[1]}`} />}
          <line x1="120" y1="104" x2="206" y2="104" /><path d={tip(208, 104, 0)} />
          <line x1="120" y1="104" x2={bx} y2={by} /><path d={tip(bx, by, turn)} />
          <text x="196" y="126">A</text><text x={120 + 106 * key.B[0]} y={Math.min(104, 104 - 101 * key.B[1] + 5)}>B</text>
          <text className="deg" x="120" y="126">{Math.round(angle)}°</text>
        </svg>
        <div>
          <p className="lab-name">Memory S, {log.length} {log.length === 1 ? 'write' : 'writes'}</p>
          <span className="lab-matrix">{s.map((x, i) => <span key={i}>{num(x, Math.abs(x) < 100 ? 2 : 0)}</span>)}</span>
        </div>
      </div>
      <p className="lab-name">What it answers (the mark is the right value)</p>
      <Ask name="A" says={says.A} right={right('A')} low={low} high={high} />
      <Ask name="B" says={says.B} right={right('B')} low={low} high={high} />
      <p>{!end ? 'Nothing is written yet.' : angle === 0 ? 'Both facts have the same key, so only the newest value can be right.' : wrong.length ? `Wrong: ${wrong.map((f) => `${f} by ${short(Math.abs(says[f] - right(f)!))}`).join(', ')}.` : log.includes('A') && log.includes('B') ? (Math.abs(says.A - value.A) + Math.abs(says.B - value.B) < 1e-9 ? 'Both facts are right.' : 'Both facts are right to two decimals.') : `${end} is right, and the other fact is not written yet.`} The two keys have the product {short(key.B[0])}.</p>
    </Lab>
  )
}

/** The simulators of pages 31 to 33. Key: the name in {{SCENE:attn_lab_key|caption}}. */
export const LABS: Record<string, () => ReactNode> = { attn_lab_bytes: Bytes, attn_lab_pays: Pays, attn_lab_memory: Memory }
