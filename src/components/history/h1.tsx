import type { ReactNode } from 'react'
import { AND, BACK, CUTS, FACTOR, XOR_LOSS, at, best, energy, right, shown } from '../../three/history/maths1'
import { Lesson, num } from './Lesson'

const scenes = () => import('../../three/history/p1')

function Plane() {
  return (
    <Lesson load={async () => (await scenes()).createPlaneScene} title="A neuron is a tilted sheet" group="Weights" modes={[['hand', 'Set by hand'], ['learn', 'Learned']]}
      label="A square whose corners are the four inputs of a two-input table. A tilted sheet above and below it shows the total of the neuron. Where the sheet crosses height zero, a straight line cuts the corner (1, 1) off from the other three."
      rows={(m, k) => { const s = AND[k], hand = m === 'hand'; return [
        ['Round', hand ? 'none' : s.round ? `${s.round} of 6` : 'start'],
        ['Shown', hand || !s.round ? '...' : `(${s.x.join(', ')})`],
        ['It said, and should say', hand || !s.round ? '...' : `${s.said}, ${s.want}`, !hand && s.round ? (s.said === s.want ? 'good' : 'bad') : undefined],
        ['Both weights', hand ? '1 and 1' : `${s.w[0]} and ${s.w[1]}`],
        ['Bias', num(hand ? -1.5 : s.b)],
      ] }}
      say={(m, k, last) => m === 'hand' ? 'The sheet is above zero only at (1, 1). So the neuron says yes there, and no at the other three.' : last ? 'Round 6 has no mistake. The border is another one than ours, and just as good.' : !k ? 'All weights are 0, so the sheet lies flat.' : AND[k].said === AND[k].want ? 'Right answer: the sheet stays where it is.' : 'Wrong answer: the sheet tilts or moves.'}
      note="Height is the total before the yes or no. The orange line is height 0. Green corners are right, pink ones wrong." />
  )
}

function Cut() {
  return (
    <Lesson load={async () => (await scenes()).createCutScene} title="Look for one straight cut" group="Table" modes={[['and', 'AND'], ['or', 'OR'], ['xor', 'XOR']]}
      label="Four posts on the corners of a square, tall for yes and short for no. A straight wall tries one place after the other. For AND and OR it finds a place that puts all tall posts on one side. For XOR it never gets more than three posts right."
      rows={(m, k) => { const r = right(m, shown(m, k)), b = best(m, k); return [['Cuts tried', `${Math.min(k + 1, CUTS.length)} of ${CUTS.length}`], ['Right corners now', `${r} of 4`, r === 4 ? 'good' : undefined], ['Best so far', `${b} of 4`, b === 4 ? 'good' : undefined]] }}
      say={(m, _, last) => !last ? 'The wall tries another place.' : m !== 'xor' ? 'Found: all tall posts stand on the yes side.' : 'No cut got more than three. Here is one of the best, and it still fails at one corner.'}
      note="We try 8 directions and 3 places for each. That is a picture and not a proof; the proof is in the text." />
  )
}

const VALLEY: Record<string, [string, string]> = {
  near: ['The state is on the slope of memory A.', 'Every dot is repaired. The memory is whole again.'],
  far: ['Most dots are wrong, so this slope leads the other way.', 'It rests in the twin of A, where every dot is turned around.'],
  mix: ['Half like A and half like B.', 'It stays here: a mixture that nobody stored.'],
}
function Valley() {
  return (
    <Lesson load={async () => (await scenes()).createValleyScene} title="A memory rolls downhill" group="Start" modes={[['near', '25 dots wrong'], ['far', '75 dots wrong'], ['mix', 'A mixture']]}
      label="A landscape shaped like a diamond, high in the middle, with a low point at each of its four corners. Two corners are the stored memories A and B, the other two are their false twins. A ball starts on a slope and rolls to the corner below it."
      rows={(m, k) => { const [a, b] = at(m, k); return [
        ['Dots that agree with A', `${Math.round(50 + 50 * a)} of 100`, a === 1 ? 'good' : a === -1 ? 'bad' : undefined],
        ['Dots that agree with B', `${Math.round(50 + 50 * b)} of 100`],
        ['Energy', num(energy(a, b), 1)],
      ] }}
      say={(m, _, last) => VALLEY[m][last ? 1 : 0]}
      note="Calculated from the energy formula for 100 neurons and two stored patterns that agree in exactly half of their dots. The real landscape has 100 directions; here are the two that matter." />
  )
}

function Fold() {
  return (
    <Lesson load={async () => (await scenes()).createFoldScene} title="The sheet learns to bend" group="What to show" modes={[['answer', 'The answer'], ['h1', 'Hidden 1'], ['h2', 'Hidden 2']]}
      label="A sheet over the square of the four XOR inputs shows what the network answers at each point. At first it is almost flat. During training it rises at the corners (1, 0) and (0, 1) and stays low at the other two. Two more views show the single slope that each hidden neuron makes."
      rows={(m, k) => m === 'answer' ? [['Training step', XOR_LOSS[k][0].toLocaleString('en-US')], ['Loss', XOR_LOSS[k][1].toFixed(4), k > 6 ? 'good' : undefined]] : [['Training step', '5,000'], ['High only for', m === 'h1' ? '(0, 1)' : '(1, 0)']]}
      say={(m, k, last) => m !== 'answer' ? 'One hidden neuron alone still makes one slope in one direction.' : last ? 'Two corners are high and two are low. One tilted sheet could never do that.' : k < 3 ? 'Almost flat: the network says about one half to everything.' : 'The hidden neurons find their jobs, and the sheet bends.'}
      note="The run of this page, drawn from its real weights. A ball marks the answer that each corner should get." />
  )
}

const strength = (f: number, k: number) => { const s = f ** k; return s >= 0.01 ? s.toFixed(2) : s >= 0.001 ? s.toFixed(3) : s.toFixed(6) }
function Signal() {
  return (
    <Lesson load={async () => (await scenes()).createSignalScene} title="The long way back to “river”" group="Factor at each step" modes={[['half', '0.5'], ['near', '0.99'], ['more', '1.1'], ['one', '1']]}
      label="A row of 17 words from bank back to river. A ball, the correction, goes from word to word. With a factor of 0.5 it shrinks to nothing after a few words, with 1.1 it grows, and with 1 it keeps its size."
      rows={(m, k) => [['Steps back', `${k} of ${BACK}`], ['Strength left', strength(FACTOR[m], k), m === 'one' ? 'good' : m === 'half' && k > 6 ? 'bad' : undefined]]}
      say={(m, _, last) => !last ? 'The correction goes back, one word at a time.' : m === 'half' ? 'Almost nothing arrives. “River” gets no advice.' : m === 'more' ? 'It has grown. Over 100 steps it would explode.' : m === 'near' ? 'Most of it arrives, but it still fades.' : 'It arrives unchanged. This is the idea of the LSTM.'}
      note="The width of a ball is the strength of the signal. We use the same factor at every step; in a real network it changes." />
  )
}

/** The 3D scenes of source part 1 of the history section. Every key starts with ds_h1_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h1_plane: Plane, ds_h1_cut: Cut, ds_h1_valley: Valley, ds_h1_fold: Fold, ds_h1_signal: Signal }
