import { useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { FIRST, learn, pass, softmax, type M2, type Task } from '../../three/attn/part6'
import { Bar, Choice, Lab, num, Slide } from './Lab'
import '../../styles/attnlab-maths.css'

const WORDS = ['cat', 'sat', 'mat', 'it'], SCORE = [2, 0, 1, 0]
/** A share for the reader: softmax never gives exactly 0 or 1, so the print must not say so. */
const shareText = (a: number) => (a < 0.001 ? 'under 0.001' : a > 0.9995 ? 'over 0.999' : num(a, 3))
/** A factor or a term after a sign: a negative number stands in brackets. */
const safe = (x: number, digits = 2) => { const t = num(x, digits); return t.startsWith('\u2212') ? `(${t})` : t }
/** A power of e: small ones keep three digits, large ones get a comma and no decimals. */
const power = (x: number) => (x >= 100 ? Math.round(x).toLocaleString('en-US') : x < 0.1 ? x.toPrecision(3) : num(x))

function Softmax() {
  const [score, setScore] = useState(SCORE), [heat, setHeat] = useState(1)
  const share = softmax(score.map((s) => s / heat)), up = score.map((s) => Math.exp(s / heat)), sum = up.reduce((a, b) => a + b, 0)
  const top = Math.max(...score), shift = (by: number) => setScore(score.map((s) => s + by))
  return (
    <Lab title="Softmax, with your own scores" controls={
      <>
        {WORDS.map((n, i) => <Slide key={n} label={`Score of “${n}”`} value={score[i]} min={-4} max={4} step={0.5} show={(x) => num(x, 1)} onChange={(x) => setScore(score.map((s, j) => (j === i ? x : s)))} />)}
        <Slide label="Temperature τ" value={heat} min={0.5} max={4} step={0.5} show={(x) => num(x, 1)} onChange={setHeat} />
        <div className="lab-row">
          <button type="button" disabled={top > 3} onClick={() => shift(1)}>All scores + 1</button>
          <button type="button" disabled={Math.min(...score) < -3} onClick={() => shift(-1)}>All scores − 1</button>
        </div>
      </>
    } sum={
      <>
        <p>Powers of e: {up.map((u, i) => <span key={i}>{i > 0 && ' + '}{power(u)}</span>)} = {power(sum)}</p>
        <p>Share of “cat” = {power(up[0])} ÷ {power(sum)} = <b>{shareText(share[0])}</b></p>
        <p>Answer = {num(share[0])} × (10, 0) + {num(share[2])} × (0, 10) = <b>({num(share[0] * 10, 1)}, {num(share[2] * 10, 1)})</b></p>
      </>
    }>
      {WORDS.map((n, i) => <Bar key={n} name={n} part={share[i]} value={shareText(share[i])} c="green" />)}
      <p>“Cat” gets {ratio(up[0] / up[2])} as much as “mat”: e to the power of {heat === 1 ? <>{num(score[0] - score[2], 1)}, the gap</> : <>{num((score[0] - score[2]) / heat)}, the gap divided by τ</>}.</p>
    </Lab>
  )
}
const ratio = (x: number) => `${power(x)} times`

// ---- two arrows
type Arrow = { len: number; deg: number }
const S = 50, AT = 165, tip = ({ len, deg }: Arrow) => [len * Math.cos((deg * Math.PI) / 180), len * Math.sin((deg * Math.PI) / 180)]
const px = ([x, y]: number[]) => [AT + x * S, AT - y * S]
function Dot() {
  const [q, setQ] = useState<Arrow>({ len: 1, deg: 0 }), [k, setK] = useState<Arrow>({ len: Math.SQRT2 * 2, deg: 45 })
  const svg = useRef<SVGSVGElement>(null), held = useRef<{ which: 'q' | 'k'; id: number } | null>(null)
  const a = tip(q), b = tip(k), dot = a[0] * b[0] + a[1] * b[1], turn = Math.abs(((k.deg - q.deg + 540) % 360) - 180), cos = Math.cos((turn * Math.PI) / 180), shadow = k.len * cos
  const foot = tip({ len: shadow, deg: q.deg }), [A, B, F] = [a, b, foot].map(px), O = [AT, AT]
  const far = [tip({ len: 3.2, deg: q.deg }), tip({ len: -3.2, deg: q.deg })].map(px)
  const drag = (e: PointerEvent) => {
    if (held.current?.id !== e.pointerId || !svg.current) return
    const r = svg.current.getBoundingClientRect(), x = (((e.clientX - r.left) / r.width) * 2 * AT - AT) / S, y = (AT - ((e.clientY - r.top) / r.height) * 2 * AT) / S
    const len = Math.min(3, Math.max(0.5, Math.round(Math.hypot(x, y) * 20) / 20)), deg = Math.round((Math.atan2(y, x) * 180) / Math.PI / 5) * 5
    ;(held.current.which === 'q' ? setQ : setK)({ len, deg: deg === -180 ? 180 : deg })
  }
  const drop = (e: PointerEvent) => { if (held.current?.id === e.pointerId) held.current = null }
  const hold = (which: 'q' | 'k') => ({ onPointerDown: (e: PointerEvent) => { if (held.current) return; held.current = { which, id: e.pointerId }; (e.target as Element).setPointerCapture(e.pointerId); e.preventDefault() }, onPointerMove: drag, onPointerUp: drop, onPointerCancel: drop, onLostPointerCapture: drop })
  // a name stands beside the tip of its arrow, on the side away from the other arrow
  const ahead = (k.deg - q.deg + 720) % 360 < 180, beside = (v: Arrow, side: number) => { const [x, y] = tip(v), [u, w] = tip({ len: 0.34, deg: v.deg + side * 90 }); return px([x + u, y + w]) }, nameQ = beside(q, ahead ? -1 : 1), nameK = beside(k, ahead ? 1 : -1)
  const arc = (r: number) => { const from = px(tip({ len: r, deg: q.deg })), to = px(tip({ len: r, deg: k.deg })), ccw = ahead; return `M${from}A${r * S} ${r * S} 0 0 ${ccw ? 0 : 1} ${to}` }
  const head = (v: Arrow) => { const [x, y] = px(tip(v)), side = (d: number) => { const t = ((v.deg + d) * Math.PI) / 180; return [x - 13 * Math.cos(t), y + 13 * Math.sin(t)] }; return `M${x} ${y}L${side(26)}L${side(-26)}Z` }
  const angle = (x: number) => `${num(x, 0)}°`
  return (
    <Lab title="Two arrows, one score" controls={
      <>
        <Slide label="Angle of the query" value={q.deg} min={-180} max={180} step={5} show={angle} onChange={(deg) => setQ({ ...q, deg })} />
        <Slide label="Length of the query" value={q.len} min={0.5} max={3} step={0.05} show={(x) => num(x)} onChange={(len) => setQ({ ...q, len })} />
        <Slide label="Angle of the key" value={k.deg} min={-180} max={180} step={5} show={angle} onChange={(deg) => setK({ ...k, deg })} />
        <Slide label="Length of the key" value={k.len} min={0.5} max={3} step={0.05} show={(x) => num(x)} onChange={(len) => setK({ ...k, len })} />
      </>
    } sum={
      <>
        <p>Sum of products: {safe(a[0])} × {safe(b[0])} + {safe(a[1])} × {safe(b[1])} = <b>{num(dot)}</b></p>
        <p>Length × length × cosine: {num(q.len)} × {num(k.len)} × {safe(cos, 3)} = <b>{num(dot)}</b></p>
        <p>Length of q × shadow of k: {num(q.len)} × {safe(shadow)} = <b>{num(dot)}</b></p>
      </>
    }>
      <svg ref={svg} className="lab-plane" viewBox="0 0 330 330" role="img" aria-label={`Query and key as arrows, ${num(turn, 0)} degrees apart. The shadow of the key on the query is ${num(shadow)} long.`}>
        {[-3, -2, -1, 0, 1, 2, 3].map((g) => <path key={g} className={g ? 'grid' : 'grid axis'} d={`M${AT + g * S} 8V322M8 ${AT + g * S}H322`} />)}
        <path className="line" d={`M${far[0]}L${far[1]}`} />
        <path className="arc" d={arc(0.45)} />
        <path className="drop" d={`M${B}L${F}`} />
        <path className="k" d={`M${O}L${B}`} /><path className="k tip" d={head(k)} />
        <path className="shadow" d={`M${O}L${F}`} />
        <path className="q" d={`M${O}L${A}`} /><path className="q tip" d={head(q)} />
        <text className="k" x={nameK[0]} y={nameK[1] + 6}>k</text><text className="q" x={nameQ[0]} y={nameQ[1] + 6}>q</text>
        <circle className="hand" cx={B[0]} cy={B[1]} r="22" {...hold('k')} /><circle className="hand" cx={A[0]} cy={A[1]} r="22" {...hold('q')} />
      </svg>
      <p>Angle between them: {num(turn, 0)}°. {turn === 90 ? 'A right angle: no shadow, score 0.' : turn > 90 ? 'The green shadow of the key points away from the query, so the score is below 0.' : 'The green shadow of the key lies on the side of the query, so the score is above 0.'}</p>
    </Lab>
  )
}

// ---- the slope of softmax against the real change
const SETS = { two: { names: ['word 1', 'word 2'], s: [1, 0] }, four: { names: WORDS, s: SCORE } }
type Set = keyof typeof SETS
const wx = (d: number) => 40 + ((d + 2) / 4) * 270, wy = (a: number) => 176 - a * 140
function Slope() {
  const [set, setSet] = useState<Set>('two'), [who, setWho] = useState(0), [push, setPush] = useState(0.1)
  const { names, s } = SETS[set], a = softmax(s), at = (d: number) => softmax(s.map((x, i) => (i === who ? x + d : x))), b = at(push)
  const slope = a.map((x, i) => x * ((i === who ? 1 : 0) - a[who])), guess = slope.map((g) => g * push), real = b.map((x, i) => x - a[i])
  const line = (d: number) => a[who] + slope[who] * d, signed = (x: number) => { const t = num(x, 4); return x > 0 && Number(x.toFixed(4)) !== 0 ? `+${t}` : t }
  const miss = Math.abs(real[who] - guess[who])
  return (
    <Lab title="One push, two answers" controls={
      <>
        <Choice label="Scores" options={[['two', 'Two words'], ['four', 'Four words']]} on={set} pick={(id) => { setSet(id); setWho(0) }} />
        <div className="lab-field"><span>Push the score of</span><Choice label="Push the score of" options={names.map((n, i) => [String(i), n])} on={String(who)} pick={(id) => setWho(Number(id))} /></div>
        <Slide label="Size of the push" value={push} min={-2} max={2} step={0.1} show={(x) => (Number(x.toFixed(1)) > 0 ? '+' : '') + num(x, 1)} onChange={setPush} />
        <p>The scores are {s.join(', ')}. The <span className="c-amber">orange line</span> has the slope at the start. The <span className="c-green">green curve</span> is softmax.</p>
      </>
    } sum={<p>Slope for “{names[who]}” = a(1 − a) = {num(a[who], 3)} × {num(1 - a[who], 3)} = {num(slope[who], 3)}. Times the push {num(push, 1)}: {signed(guess[who])}. Real change: <b>{signed(real[who])}</b>. The slope misses it by {miss > 0 && miss < 0.00005 ? 'less than 0.0001' : num(miss, 4)}.{(line(push) > 1 || line(push) < 0) && ' The line has left the range from 0 to 1. A share never does that.'}</p>}>
      <svg className="lab-plane" viewBox="0 0 320 226" role="img" aria-label={`Share of ${names[who]} against the push. After a push of ${num(push, 1)} the line says ${num(line(push), 3)} and softmax says ${num(b[who], 3)}.`}>
        <path className="grid" d={`M${wx(-2)} ${wy(0)}H${wx(2)}M${wx(-2)} ${wy(0.5)}H${wx(2)}M${wx(-2)} ${wy(1)}H${wx(2)}`} /><path className="grid axis" d={`M${wx(0)} ${wy(1.1)}V${wy(0)}`} />
        {[0, 0.5, 1].map((v) => <text key={v} className="small end" x="32" y={wy(v) + 5}>{v}</text>)}
        {[[-2, '−2'], [0, 'no push'], [2, '+2']].map(([d, t]) => <text key={d} className="small" x={wx(Number(d))} y="216">{t}</text>)}
        <path className="guess" d={`M${wx(-2)} ${wy(line(-2))}L${wx(2)} ${wy(line(2))}`} />
        <path className="real" d={'M' + Array.from({ length: 41 }, (_, i) => `${wx(-2 + i / 10)} ${wy(at(-2 + i / 10)[who]).toFixed(1)}`).join('L')} />
        <path className="drop" d={`M${wx(push)} ${wy(0)}V${wy(Math.max(line(push), b[who]))}`} />
        <circle className="start" cx={wx(0)} cy={wy(a[who])} r="4" /><circle className="dot guess" cx={wx(push)} cy={wy(line(push))} r="6" /><circle className="dot real" cx={wx(push)} cy={wy(b[who])} r="6" />
      </svg>
      <table>
        <thead><tr><th>Change of</th><th>slope × push</th><th>real</th></tr></thead>
        <tbody>
          {names.map((n, i) => <tr key={n}><th>{n}</th><td className="c-amber">{signed(guess[i])}</td><td className="c-green">{signed(real[i])}</td></tr>)}
          <tr><th>together</th><td>{num(guess.reduce((x, y) => x + y, 0), 4)}</td><td>{num(real.reduce((x, y) => x + y, 0), 4)}</td></tr>
        </tbody>
      </table>
    </Lab>
  )
}

// ---- the backward pass by hand
type Stop = 'out' | 'share' | 'score' | 'query' | 'key'
const STOPS: [Stop, string][] = [['out', '1. Output'], ['share', '2. Shares'], ['score', '3. Scores'], ['query', '4. Query'], ['key', '5. Key']]
const MOST = 30, none = (x: number) => Math.abs(x) < 1e-9, f3 = (x: number) => (!Number.isFinite(x) ? '−∞' : !none(x) && Math.abs(x) < 0.0005 ? '≈ 0' : num(x, 3))
/** One small table. With `pull`, an arrow shows which way each number makes the loss smaller: against its sign. */
function Grid({ name, m, on, pull, c = '' }: { name: string; m: M2; on?: boolean; pull?: boolean; c?: string }) {
  return (
    <div className={`lab-grid ${c}${on ? ' on' : ''}`}>
      <span>{name}</span>
      {m.flatMap((r, i) => r.map((x, j) => { const zero = none(x); return <b key={`${i}${j}`}>{f3(x)}{pull && <i aria-label={zero ? 'no push' : x < 0 ? 'should rise' : 'should fall'}>{zero ? '' : x < 0 ? '↑' : '↓'}</i>}</b> }))}
    </div>
  )
}
function Backward() {
  const [task, setTask] = useState<Task>({ out: [1, 1], extra: 0, alone: false }), [w, setW] = useState(FIRST), [past, setPast] = useState<number[]>([]), [stop, setStop] = useState<Stop>('score')
  const p = pass(w, task), n = past.length, all = [...past, p.loss], [u, v] = task.out
  const reset = () => { setW(FIRST); setPast([]) }
  const change = (t: Partial<Task>) => { setTask({ ...task, ...t }); reset() }
  const train = (times: number) => {
    let now = w
    const seen = [...past]
    for (let i = 0; i < times && seen.length < MOST; i++) { const r = pass(now, task); seen.push(r.loss); now = learn(now, r.d) }
    setW(now)
    setPast(seen)
  }
  const pair = (r: number[]) => `(${r.map(f3).join(', ')})`
  const low = Math.min(...all), high = Math.max(...all), y = (x: number) => (high - low < 1e-9 ? 35 : 10 + ((high - x) / (high - low)) * 50)
  const why: Record<Stop, ReactNode> = {
    out: <p>Loss = {safe(u, 1)} × {safe(p.Y[0][0], 3)} + {safe(v, 1)} × {safe(p.Y[1][1], 3)} = <b>{f3(p.loss)}</b>. So the signal of these two outputs is {num(u, 1)} and {num(v, 1)}. The other two are not in the loss: 0.</p>,
    share: <p>Signal for the share that word 1 gives to word 2: the signal of the answer of word 1, {pair(p.dZ[0])}, dot the value of word 2, {pair(p.V[1])} = <b>{f3(p.dA[0][1])}</b>. A share can only rise when another one falls, so the next step subtracts the average.</p>,
    score: <p>Word 1: the average is {f3(p.A[0][0])} × {safe(p.dA[0][0], 3)} + {f3(p.A[0][1])} × {safe(p.dA[0][1], 3)} = {f3(p.mean[0])}. The signal of the score for word 2 = share × (signal of the share − average) = {f3(p.A[0][1])} × ({f3(p.dA[0][1])} − {safe(p.mean[0], 3)}) = <b>{f3(p.dG[0][1])}</b>.</p>,
    query: <p>Query of word 1: each key, times the signal of its score. ({safe(p.dG[0][0], 3)} × {pair(p.K[0])} + {safe(p.dG[0][1], 3)} × {pair(p.K[1])}) ÷ √2 = <b>{pair(p.dQ[0])}</b>.</p>,
    key: <p>Key of word 2: each query that looked at it, times the signal of that score. ({safe(p.dG[0][1], 3)} × {pair(p.Q[0])} + {safe(p.dG[1][1], 3)} × {pair(p.Q[1])}) ÷ √2 = <b>{pair(p.dK[1])}</b>.</p>,
  }
  return (
    <Lab title="The backward pass, by hand" controls={
      <>
        <Slide label="Factor of output 1 of word 1 in the loss" value={u} min={-1} max={1} step={0.5} show={(x) => num(x, 1)} onChange={(x) => change({ out: [x, v] })} />
        <Slide label="Factor of output 2 of word 2 in the loss" value={v} min={-1} max={1} step={0.5} show={(x) => num(x, 1)} onChange={(x) => change({ out: [u, x] })} />
        {!task.alone && <Slide label="Added to the score of word 1 for word 2" value={task.extra} min={-4} max={4} step={0.5} show={(x) => num(x, 1)} onChange={(extra) => change({ extra })} />}
        <div className="lab-field"><span>Word 1 sees</span><Choice label="Word 1 sees" options={[['both', 'Both words'], ['alone', 'Only itself']]} on={task.alone ? 'alone' : 'both'} pick={(id) => change({ alone: id === 'alone' })} /></div>
        <div className="lab-loss" aria-live="polite">
          <p>Loss <b>{f3(p.loss)}</b>{n > 0 ? <>, was {f3(past[0])}. {n} {n === 1 ? 'step' : 'steps'}.</> : <> before training</>}{!u && !v && <> No output is in the loss, so nothing learns.</>}</p>
          <svg viewBox="0 0 300 70" aria-hidden="true"><path className="grid" d="M6 64H294" />{n > 0 && <path className="real" d={'M' + all.map((x, i) => `${8 + (i / MOST) * 284} ${y(x).toFixed(1)}`).join('L')} />}<circle className="dot real" cx={8 + (n / MOST) * 284} cy={y(p.loss)} r="5" /></svg>
        </div>
        <div className="lab-row">
          <button type="button" className="go" disabled={n >= MOST} onClick={() => train(1)}>One training step</button>
          <button type="button" disabled={n >= MOST} onClick={() => train(10)}>Ten steps</button>
          <button type="button" disabled={!n} onClick={reset}>Start again</button>
        </div>
      </>
    } sum={why[stop]}>
      <p className="lab-head">Forward: row 1 is word 1, row 2 is word 2</p>
      <div className="lab-grids"><Grid name="Scores" m={p.G} /><Grid name="Shares" m={p.A} c="green" /><Grid name="Output" m={p.Y} /></div>
      <p className="lab-head">Backward: the signal of each number. An arrow shows which way makes the loss smaller, if only this number moves.</p>
      <div className="lab-grids">
        <Grid name="1. Output" m={p.dY} on={stop === 'out'} /><Grid name="2. Shares" m={p.dA} on={stop === 'share'} c="green" /><Grid name="3. Scores" m={p.dG} pull on={stop === 'score'} />
        <Grid name="4. Query" m={p.dQ} pull on={stop === 'query'} c="amber" /><Grid name="5. Key" m={p.dK} pull on={stop === 'key'} c="blue" />
      </div>
      <div className="lab-field"><span>Show the sum of</span><Choice label="Show the sum of" options={STOPS} on={stop} pick={setStop} /></div>
    </Lab>
  )
}

/** The simulators of the first two maths pages. Key: the name in {{SCENE:attn_lab_key|caption}}. */
export const LABS: Record<string, () => ReactNode> = { attn_lab_softmax: Softmax, attn_lab_dot: Dot, attn_lab_slope: Slope, attn_lab_backward: Backward }
