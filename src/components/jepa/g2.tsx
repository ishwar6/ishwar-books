import { useState, type ReactNode } from 'react'
import { LAST, MARKS, ROLLS, SPEEDS, STARTS, TESTS, cosines, energy, free, grow, rest, rolled, row, tileRow, type Arm, type Freedom } from '../../three/jepa/maths2'
import { Lesson, type Row } from '../history/Lesson'
import { Choice, Lab, Slide, num } from '../attn/Lab'
import '../../styles/attnlab-maths.css'

const scenes = () => import('../../three/jepa/g2')
const small = (x: number) => (x < 0.0005 ? '< 0.001' : num(x, x < 0.1 ? 3 : 2))

function Landscape() {
  return (
    <Lesson load={async () => (await scenes()).createLandscapeScene} title="Pick x, then let the balls roll in y" group="Speed of the ball" modes={[['slow', 'x = 0.25'], ['middle', 'x = 1'], ['fast', 'x = 2.25']]}
      label="A surface over x and y. Its height is the energy. For each x the surface has two valleys, one on each side. Four balls start at different answers y and roll down into the two valleys."
      rows={(m, k) => { const x = SPEEDS[m], e = Math.max(...STARTS.map((s) => energy(x, rolled(x, s, k)))); return [['Right answers', `\u2212${Math.sqrt(x)} and +${Math.sqrt(x)}`, 'good'], ['Energy of the average, y = 0', num(energy(x, 0)), 'bad'], ['Steps down', `${k} of ${ROLLS}`], ['Highest ball', small(e), e < 0.01 ? 'good' : undefined]] }}
      say={(_, k, last) => !k ? 'The blue line is the slice for this speed. Only y may move.' : last ? 'Two balls roll into each valley. Where a ball ends depends on where it began.' : 'Each ball follows the slope of its own place.'}
      note="Calculated live: E = (y² − x)², steps of 0.05 times the slope. High walls are drawn flatter than they are, the order of the heights is kept." />
  )
}

function Latent() {
  return (
    <Lesson load={async () => (await scenes()).createLatentScene} title="How much may z decide?" group="Freedom of z" modes={[['angle', 'Angle only'], ['band', 'Angle and a little more'], ['free', 'Everything']]}
      label="The free energy as a surface over two-dimensional answers. If z is only an angle, there is a narrow valley along an ellipse. If z can also shift the point a little, the valley is wider. If z can be any point, the surface is flat at zero."
      rows={(m, k) => TESTS.map(([name, a, b], i): Row => { const f = free(m as Freedom, a, b); return [`Answer ${name}`, k > i ? num(f) : '…', k > i ? (i === 0 || f > 0 ? 'good' : 'bad') : undefined] })}
      say={(m) => m === 'angle' ? 'Only the ring is cheap. The energy can tell a right answer from a wrong one.' : m === 'band' ? 'The valley is wider, and the two wrong answers got cheaper.' : 'For every answer there is a z that explains it. The energy is 0 everywhere and says nothing.'}
      note="Calculated live. The ring has the half axes 2 and 1. Green in the table: the energy gives the right verdict. Heights are squeezed, their order is kept." />
  )
}

function Cloud() {
  return (
    <Lesson load={async () => (await scenes()).createCloudScene} title="What the loss does not tell" group="Loss" modes={[['agree', 'Agree only'], ['no_cov', 'Keep the spread'], ['vicreg', 'Spread, no copies']]}
      label="Forty balls, each seen twice, as points in the three numbers that a small network gives them. With the loss that only asks for agreement the cloud shrinks to a point. With a term for the spread it becomes a line. With a term against copies as well it fills the space."
      rows={(m, k) => { const r = row(m as Arm, k); return [['Training step', num(MARKS[k], 0)], ['Loss', small(r.loss)], ['Spread (std)', small(r.std), r.std < 0.1 ? 'bad' : 'good'], ['RankMe, of 3', num(r.rank), r.rank < 1.5 ? 'bad' : 'good'], ['R² of the probe', num(r.r2), r.r2 < 0.1 ? 'bad' : undefined]] }}
      say={(m, k) => !k ? 'An untrained network. Blue and green are two looks at the same ball.' : m === 'agree' ? 'The loss falls and falls. The cloud dies, and RankMe hardly notices.' : m === 'no_cov' ? 'The spread is fine. But the three numbers become almost copies of one.' : 'Neither a point nor a line. Blue and green still meet.'}
      note="One run of our toy network (seed 0, embeddings of 3 numbers). The first picture is magnified ten times more than the two others." />
  )
}

function Sphere() {
  return (
    <Lesson load={async () => (await scenes()).createSphereScene} title="Pull, or pull and push" group="Loss" modes={[['cosine', 'Pull only'], ['infonce', 'Pull and push']]}
      label="Forty balls, each seen twice, as points on a sphere. With a loss that only pulls the pairs together all points end in one spot. With InfoNCE the pairs meet and the different balls spread over the sphere."
      rows={(m, k) => { const r = row(m as Arm, k), c = cosines(m as Arm, k); return [['Training step', num(MARKS[k], 0)], ['Cosine, same ball', num(c.same), 'good'], ['Cosine, other balls', num(c.other), c.other > 0.9 ? 'bad' : c.other < 0.2 ? 'good' : undefined], ['R² of the probe', num(r.r2), r.r2 > 0.4 ? 'good' : 'bad']] }}
      say={(m, k) => !k ? 'An untrained network. Lines join two looks at the same ball.' : m === 'cosine' ? 'The pairs agree, and so does everybody else.' : k === LAST ? 'Pairs are still together. The others keep their distance.' : 'The negatives push the crowd apart.'}
      note="One run of our toy network (seed 0, embeddings of 3 numbers, temperature 0.2)." />
  )
}

function Tiles() {
  return (
    <Lesson load={async () => (await scenes()).createTilesScene} title="The covariance matrix, term by term" group="Loss" modes={[['vicreg', 'All three terms'], ['no_inv', 'No invariance'], ['no_var', 'No variance'], ['no_cov', 'No covariance']]}
      label="The eight by eight covariance matrix of the embeddings as towers. With all terms the diagonal stands at about one. Without the variance term all towers vanish. Without the covariance term all towers are equally high: eight copies of one number."
      rows={(m, k) => { const r = tileRow(m, k); return [['Training step', num(MARKS[k], 0)], ['Spread (std)', small(r.std), r.std < 0.1 ? 'bad' : 'good'], ['RankMe, of 8', num(r.rank), r.rank < 1.5 ? 'bad' : undefined], ['R² of the probe', num(r.r2), r.r2 < 0.1 ? 'bad' : undefined]] }}
      say={(m, k) => !k ? 'An untrained network. All towers are low.' : m === 'vicreg' ? 'The diagonal climbs to about 1. The rest is pushed down, but it does not reach 0.' : m === 'no_inv' ? 'It ends as an almost perfect matrix, but the two looks no longer have to agree.' : m === 'no_var' ? 'Nothing holds the towers up. Zero satisfies both other terms.' : 'In the end all towers have almost one height. Eight numbers say nearly the same thing.'}
      note="One run of our toy network (seed 0, embeddings of 8 numbers). Height is the absolute value." />
  )
}

const W = 420, HH = 250, px = (t: number) => 46 + (t / 40) * (W - 62), py = (s: number) => HH - 34 - Math.min(1, s) * (HH - 56)
const line = (v: number[]) => v.map((s, i) => `${i ? 'L' : 'M'}${px((i * 40) / (v.length - 1)).toFixed(1)} ${py(s).toFixed(1)}`).join('')

function Eigen() {
  const [stop, setStop] = useState<'on' | 'off'>('on'), [pred, setPred] = useState<'on' | 'off'>('on')
  const [start, setStart] = useState(0.5), [decay, setDecay] = useState(0), [noise, setNoise] = useState(0.25)
  const s = grow(start, stop === 'on', pred === 'on', noise, decay), end = s[s.length - 1], r = rest(noise, decay), both = stop === 'on' && pred === 'on'
  const lives = both ? !!r && (decay ? start > r[0] - 1e-6 : true) : end > 0.01, slow = both && !!r && lives && Math.abs(Math.sqrt(end) - r[1]) > 0.1
  return (
    <Lab title="Does the mode live?"
      controls={<>
        <div className="lab-field"><span>Stop-gradient</span><Choice label="Stop-gradient" options={[['on', 'On'], ['off', 'Off']]} on={stop} pick={setStop} /></div>
        <div className="lab-field"><span>Predictor</span><Choice label="Predictor" options={[['on', 'Learns'], ['off', 'None']]} on={pred} pick={setPred} /></div>
        <Slide label={pred === 'on' ? 'Start size of p and w' : 'Start size of w'} value={start} min={0.02} max={0.9} step={0.01} show={(n) => num(n)} onChange={setStart} />
        <Slide label="Weight decay η" value={decay} min={0} max={0.3} step={0.01} show={(n) => num(n)} onChange={setDecay} />
        <Slide label="What the looks do not share, σ²" value={noise} min={0} max={1} step={0.05} show={(n) => num(n)} onChange={setNoise} />
      </>}
      sum={<p>{both
        ? r ? <>{decay > 0 ? <>Border p = {num(r[0], 3)}, goal p = {num(r[1], 3)}. </> : <>No border. Goal p = {num(r[1], 3)}. </>}The start {num(start)} {lives ? <b className="c-green">{decay > 0 ? 'does not lie below the border: the mode lives.' : 'is enough: the mode lives.'}</b> : <b className="c-amber">lies below the border: the mode dies.</b>}{slow && ' It needs more time than the plot shows.'}</> : <>The weight decay {num(decay)} is above the limit 1 / (4(1 + σ²)) = {num(1 / (4 * (1 + noise)), 3)}. <b className="c-amber">No start can live.</b></>
        : pred === 'off' && stop === 'on' && noise === 0 && decay === 0 ? <>Two equal looks and no predictor: the loss is 0 from the start, and nothing moves.</> : pred === 'off' && noise === 0 && decay === 0 ? <>Two equal looks: nothing moves.</> : stop === 'off' && pred === 'on' && noise === 0 && decay === 0 ? <>Two equal looks: the mode shrinks until the loss is 0. Either p reaches 1 first, or the mode dies first.</> : stop === 'off' && pred === 'on' ? <b className="c-amber">Without the stop-gradient both sides move towards the cheap answer, zero.</b> : <b className="c-amber">Without the predictor the mode only shrinks.</b>}</p>}>
      <svg className="lab-plane" viewBox={`0 0 ${W} ${HH}`} role="img" aria-label={`The strength of the mode over time. It starts at ${num(start * start)} and is ${num(end, 3)} at the end.`}>
        {[0, 0.5, 1].map((v) => <g key={v}><path className={v ? 'grid' : 'grid axis'} d={`M46 ${py(v)}H${W - 16}`} /><text className="small end" x="38" y={py(v) + 5}>{v}</text></g>)}
        {both && r && lives && <path className="drop" d={`M46 ${py(r[1] ** 2)}H${W - 16}`} />}
        <path className={lives ? 'real' : 'guess'} d={line(s)} />
        {[0, 20, 40].map((t) => <text key={t} className="small" x={px(t)} y={HH - 12}>{t}</text>)}
        <text className="small" x={W / 2 + 90} y={HH - 12}>time</text>
        <text className="small" x="104" y="14">strength s of the mode</text>
      </svg>
    </Lab>
  )
}

/** The 3D scenes of JEPA page group 2. Every key starts with jp_g2_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g2_landscape: Landscape, jp_g2_latent: Latent, jp_g2_cloud: Cloud, jp_g2_sphere: Sphere, jp_g2_tiles: Tiles, jp_g2_eigen: Eigen }
