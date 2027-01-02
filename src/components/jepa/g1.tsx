import { useState, type ReactNode } from 'react'
import { ANSWERS, LAST, LEARNED, MOVES, TOKENS, answers, ballAt, between, chance, distance, fellAt, gapOf, guessAt, isHiddenAt, miss, neverWrong, second, shareRight, speedAt, spreadOf, stillRight } from '../../three/jepa/maths1'
import { Bar, Lab, Slide, num as n } from '../attn/Lab'
import { Lesson, num } from '../history/Lesson'
import '../../styles/attnlab-maths.css'

const scenes = () => import('../../three/jepa/g1')
const pair = (a: number, b: number) => `(${a}, ${b})`

function Ball() {
  return (
    <Lesson load={async () => (await scenes()).createBallScene} title="The ball behind the box" group="Behind the box" modes={[['on', 'It rolls on'], ['slow', 'A cloth slows it'], ['stop', 'It stops']]}
      label="A ball rolls on a table and goes behind a box. While it is hidden, an orange guess moves on above the box with the speed that was seen last. Then the box is lifted, and a red bar shows the distance, made of a part for the place and a part for the speed. If the ball rolled on, the guess is exact. If a cloth slowed it down, the distance is 1.25. If it stopped, the distance is 5."
      rows={(m, k) => { const t = second(k); return [
        ['Seen (place, speed)', isHiddenAt(k) ? 'hidden' : pair(ballAt(m, t), speedAt(m, t))],
        ['Guess', k > 2 ? pair(guessAt(t), 1) : '...', 'opt-words'],
        ['Distance D', k === LAST ? num(distance(m)) : '...', k === LAST ? (distance(m) ? 'bad' : 'good') : undefined],
      ] }}
      say={(m, k) => k < 2 ? 'The camera sees the ball. It moves 1 hand width per second.' : k === 2 ? 'The last clear look: place 2, speed 1.' : k < LAST ? 'Nobody sees the ball now. The predictor moves its guess on.' : m === 'on' ? 'The box is lifted. Guess and truth are the same.' : m === 'slow' ? 'The ball is slower than the guess. Place and speed are both wrong.' : 'The ball stands still inside. Nothing in the past could tell this.'}
      note="The same numbers as in the table above. A trained JEPA has many numbers, and nobody gives them names." />
  )
}

function Blur() {
  return (
    <Lesson load={async () => (await scenes()).createBlurScene} title="One guess, or many small steps" group="Learner" modes={[['square', 'Squared error'], ['abs', 'Absolute error'], ['many', 'Diffusion']]}
      label="At the back, green bars show where the balls go: 30 percent left, 70 percent right, none in the middle. In front, the answers. With squared error all answers stand at 0.40, in the gap. With absolute error all stand on the right side. Diffusion starts as a hill of noise and splits into left and right with nearly the true shares."
      rows={(m, k) => { const show = m === 'many' || k > 0, h = answers(m, m === 'many' ? k : 0), mid = between(m, k); return [
        ['Answers on the right', show ? `${Math.round(100 * shareRight(h))}%` : '...', 'opt-words'],
        ['Answers between \u22120.5 and 0.5', show ? `${num(100 * mid, m === 'many' && k > 5 ? 1 : 0)}%` : '...', show ? (mid < 0.02 ? 'good' : 'bad') : undefined],
      ] }}
      say={(m, k, last) => m === 'many' ? (!k ? 'It starts with noise, which looks like nothing.' : last ? 'Each answer has chosen a side, and the shares are nearly the true 30 and 70.' : 'Each step mixes the points with the average of what is still possible, and adds a little noise.') : !k ? 'Green: where 20,000 simulated balls went.' : m === 'square' ? 'The average of left and right. No ball has ever been there.' : 'The median. It is a real place, but the left side is forgotten.'}
      note="Histograms from our run, 20,000 answers. The bar of a single guess is cut so that it fits." />
  )
}

function Guess() {
  const [p, setP] = useState(70), [c, setC] = useState(0)
  const q = p / 100, sq = q * (1 - c) ** 2 + (1 - q) * (1 + c) ** 2, ab = q * (1 - c) + (1 - q) * (1 + c), mean = 2 * q - 1
  const P = n(q), L = n(1 - q)
  return (
    <Lab title="Which single guess is best?"
      controls={<>
        <Slide label="Chance that the ball goes right" value={p} min={0} max={100} step={5} show={(x) => `${x}%`} onChange={setP} />
        <Slide label="Your one guess (left is −1, right is +1)" value={c} min={-1} max={1} step={0.05} show={(x) => n(x)} onChange={setC} />
      </>}
      sum={<>
        <p>squared: {P} × (1 − {c < 0 ? `(${n(c)})` : n(c)})² + {L} × (1 + {c < 0 ? `(${n(c)})` : n(c)})² = {n(sq)}</p>
        <p>absolute: {P} × {n(1 - c)} + {L} × {n(1 + c)} = {n(ab)}</p>
      </>}>
      <Bar name="Squared error" part={sq / 4} value={n(sq)} c="amber" />
      <Bar name="Smallest possible" part={(1 - mean * mean) / 4} value={`${n(1 - mean * mean)} at ${n(mean)}`} c="green" />
      <Bar name="Absolute error" part={ab / 2} value={n(ab)} c="violet" />
      <Bar name="Smallest possible" part={(2 * Math.min(q, 1 - q)) / 2} value={`${n(2 * Math.min(q, 1 - q))} at ${p === 50 ? 'any guess' : p > 50 ? '1' : '−1'}`} c="green" />
    </Lab>
  )
}

function Plan() {
  return (
    <Lesson load={async () => (await scenes()).createPlanScene} title="Plan once, or look again" group="Driver" modes={[['once', 'Plan once'], ['again', 'Look again']]}
      label="A cart must pass a hole to reach a goal. It imagines thirteen ways and takes the cheapest one. A side wind pushes it at every step. With one plan and closed eyes it is blown into the hole at the third step. When it plans again after every step, it passes the hole and ends near the goal."
      rows={(m, k) => { const fell = fellAt(m), down = fell >= 0 && k >= fell; return [
        ['Steps done', `${down ? fell : k} of ${MOVES}`],
        ['Plans made', m === 'once' ? 1 : Math.min(MOVES, k + 1), 'opt-words'],
        ['Result', down ? 'in the hole' : k === MOVES ? `${num(miss(m), 2)} from the goal` : '...', down ? 'bad' : k === MOVES ? 'good' : undefined],
      ] }}
      say={(m, k) => !k ? 'Thin lines: the ways it imagines. The thick one is the cheapest that stays away from the hole.' : m === 'once' ? (k >= fellAt(m) ? 'The plan was good. The world was a little different.' : 'It follows the old plan. The wind pushes it towards the hole.') : k === MOVES ? 'The last push of the wind is all that is left of the error.' : 'After each step it looks where it really is, and plans from there.'}
      note="Our small simulation. The wind adds 0.24 to the side per step, and the planner never learns it." />
  )
}

function Agree() {
  return (
    <Lesson load={async () => (await scenes()).createAgreeScene} title="Two halves that must agree" group="Rule" modes={[['agree', 'Only agree'], ['vary', 'Agree and vary']]}
      label="Eight cases in a row. Each has a blue ball, the output of the first half, and a green ball, the output of the second half. With the rule only agree, all balls sink to one height and every case gets the same answer. With the score of Becker and Hinton, blue and green come closer on average and the cases stay at different heights."
      rows={(m, k) => { const w = LEARNED[m][k], s = spreadOf(w); return [
        ['Mean squared gap', num(gapOf(w), 3), 'opt-words'],
        ['Spread over the cases', num(s, 2), s < 0.1 ? 'bad' : k === 6 ? 'good' : undefined],
      ] }}
      say={(m, k, last) => !k ? 'Each half sees the same depth with its own noise. They do not agree yet.' : m === 'agree' ? (last ? 'The gap is almost zero, and so is everything else. This is collapse.' : 'The easiest way to agree is to say less and less.') : last ? 'The gap is four times smaller, and the eight cases can still be told apart.' : 'Each half learns to listen to the depth and not to its noise.'}
      note="Two linear halves with two weights each, trained by gradient descent in your browser. Our small version, not the network of 1992." />
  )
}

function Paths() {
  return (
    <Lesson load={async () => (await scenes()).createPathsScene} title="Forty answers, token by token" group="After an error" modes={[['never', 'No way back'], ['often', 'Repair 20%']]}
      label="Forty rows, one for each answer, over 200 tokens. Blue and flat means never wrong, green and flat means right again after an error, red and raised means off the track. Without repair, only five rows are still blue at the end. With a repair chance of 20 percent per token, 36 are right at the end, and most of these are green."
      rows={(m, k) => [['Tokens written', k * TOKENS], ['Right at this moment', `${stillRight(m, k)} of ${ANSWERS}`, k ? (m === 'never' ? 'bad' : 'good') : undefined], ['The formula says', num(ANSWERS * chance(0.01, m === 'never' ? 0 : 0.2, k * TOKENS), 1), 'opt-words'], ['Never wrong so far', neverWrong(m, k)]]}
      say={(m, k, last) => !k ? 'All answers start well. Each token goes wrong with a chance of 1%.' : m === 'never' ? (last ? 'A row that turned red stays red.' : 'Every error is final.') : last ? 'Errors happen as often as before, but they do not stay. Few answers never had one.' : 'Red spots appear and turn green again.'}
      note="One random draw. Each tile shows the state after another 20 tokens, so short errors between two tiles are not seen in red." />
  )
}

function Errors() {
  const [e, setE] = useState(10), [r, setR] = useState(0), [len, setLen] = useState(1000)
  const E = e / 1000, R = r / 100, p = chance(E, R, len), rest = R / (R + E), show = (x: number) => (x > 0 && x < 0.001 ? 'under 0.001' : n(x, 3))
  return (
    <Lab title="How long does an answer stay right?"
      controls={<>
        <Slide label="Error chance per token" value={e} min={1} max={50} show={(x) => `${(x / 10).toFixed(1)}%`} onChange={setE} />
        <Slide label="Repair chance per token" value={r} min={0} max={50} show={(x) => `${x}%`} onChange={setR} />
        <Slide label="Length in tokens" value={len} min={10} max={3000} step={10} show={(x) => x.toLocaleString('en')} onChange={setLen} />
      </>}
      sum={r ? <>
        <p>settles at r / (r + e) = {n(R)} / {n(R + E, 3)} = {n(rest, 3)}</p>
        <p>{n(rest, 3)} + {n(1 - rest, 3)} × {n(1 - E - R, 3)}<sup>{len}</sup> = {show(p)}</p>
      </> : <p>(1 − {n(E, 3)})<sup>{len}</sup> = {show(p)}</p>}>
      <Bar name="Right at the end" part={p} value={show(p)} c={p > 0.5 ? 'green' : 'red'} />
      <Bar name="Same, without repair" part={chance(E, 0, len)} value={show(chance(E, 0, len))} c="red" />
      <p>{r ? `For a very long answer: ${n(rest, 3)}.` : `Half of the answers are off after ${Math.round(Math.log(0.5) / Math.log(1 - E)).toLocaleString('en')} tokens.`}</p>
    </Lab>
  )
}

/** The 3D scenes of JEPA page group 1. Every key starts with jp_g1_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g1_ball: Ball, jp_g1_blur: Blur, jp_g1_guess: Guess, jp_g1_plan: Plan, jp_g1_agree: Agree, jp_g1_paths: Paths, jp_g1_errors: Errors }
