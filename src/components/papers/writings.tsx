import type { ReactNode } from 'react'
import { SIZE } from '../../three/hnsw'
import { range } from '../../three/papers/sa_data'
import { before, bitsOf, CARDS, comparedAt, FRAME, INPUT, MIRRORS, moved, ON, sent, turn, turned, walkOf, WEIGHTS } from '../../three/papers/wr_data'
import { Steps } from '../PaperSteps'

const pc = (x: number) => `${Math.round(x * 100)}%`

function Hnsw() {
  return <Steps load={async () => (await import('../../three/papers/wr_hnswScene')).createHnswScene} first="near" pick="Search" options={[['near', 'Query A'], ['far', 'Query B'], ['all', 'Check all']]}
    label="Three floors of points, one above the other. The top floor has few points, the bottom floor has all 600. A search starts on the top floor, makes long hops, goes down twice, and finishes with short steps near the query."
    panel={({ mode, step, done }) => {
      const all = mode === 'all', w = walkOf(mode), s = w.steps[Math.min(step, w.steps.length) - 1], count = all ? step * (SIZE / 10) : comparedAt(mode, step)
      return {
        title: 'A small index of 600 points',
        rows: [['Layer now', all ? 0 : s ? s.layer : 2], ['Points on it', ON[all ? 0 : s ? s.layer : 2]], ['Distances computed', `${count} of ${SIZE}`, done ? (all ? 'bad' : 'good') : undefined]],
        say: all ? (done ? 'The exact answer, and the price: every point was compared.' : 'Every point is compared with the query.') : done ? (w.exact ? 'The walk found the true nearest point.' : 'The walk ends close to the query, but not at the nearest point.') : !s ? 'The search starts at the entry point, on the top layer.' : s.layer ? (s.next === s.from ? 'No friend is closer. Go down one layer.' : 'A long hop to the closest friend.') : 'On layer 0 the search keeps 8 candidates and looks around.',
        note: 'Pink ball: the query. Orange: the way down and the answer. This is a real small index in two dimensions, with few links for each point and no pruning.',
      }
    }} />
}

function Door() {
  return <Steps load={async () => (await import('../../three/papers/wr_doorScene')).createDoorScene} first="r90" pick="Card" options={[['spark', 'DGX Spark'], ['r80', '5080'], ['r90', 'RTX 5090']]}
    label="A warehouse of boxes, the weights, on the left and the chip on the right. Between them is a wall with a door. For each token all boxes must go through the door once. A wide door lets many through at a time, and more tokens appear on the chip."
    panel={({ mode, step, done }) => {
      const card = CARDS[mode], gb = moved(mode, step * FRAME), ms = (WEIGHTS / card.speed) * 1000
      return {
        title: 'One read of the weights, one token',
        rows: [['Bandwidth', `${card.speed.toLocaleString('en-US')} GB/s`], ['Time for one token', `${ms.toFixed(1)} ms`], ['Read so far', `${gb.toFixed(1)} GB`], ['Tokens so far', Math.floor(gb / WEIGHTS), done ? (mode === 'spark' ? 'bad' : 'good') : undefined]],
        say: done ? <>At this rate, at most about {Math.round(card.speed / WEIGHTS)} tokens per second.</> : 'The boxes stay in the VRAM. The chip reads each of them again for every token.',
        note: 'The model of 5 GB from the text, in slow motion: 40 milliseconds in all. The door is as wide as the bandwidth. This is the ceiling, and real cards are slower.',
      }
    }} />
}

const GUIDE_SAY: Record<string, string> = { same: 'Equal mirrors give a picture that gets darker from left to right.', full: 'Three equal parts. But the last mirror is opaque and would block your view.', clear: 'Three equal parts again, and you can see through. 40% of the light is left over.' }
function Guide() {
  return <Steps load={async () => (await import('../../three/papers/wr_guideScene')).createGuideScene} first="full" pick="Mirrors" options={[['same', '33, 33, 33'], ['full', '33, 50, 100'], ['clear', '20, 25, 33']]}
    label="A clear plate of glass. An orange beam zigzags inside it from left to right and meets three slanted mirrors. Each mirror sends a green part of the light down to the eye, and the beam behind it gets thinner."
    panel={({ mode, step, done }) => ({
      title: 'Three mirrors share one beam',
      rows: range(3).map((k) => [`Mirror ${k + 1} sends`, step > k ? `${pc(MIRRORS[mode][k])} of ${pc(before(mode, k))} = ${pc(sent(mode, k))}` : '…', step > k ? (mode === 'same' && k ? 'bad' : 'good') : undefined] as [string, string, string?]),
      say: done ? GUIDE_SAY[mode] : !step ? 'The light enters on the left and is trapped in the glass.' : step > 2 ? 'The last mirror takes its share.' : 'Each mirror sees only what the others let through.',
      note: 'The thickness of a beam shows how much light it carries. The plate is drawn much too thick, and the real number of mirrors in these glasses is not public.',
    })} />
}

function Phase() {
  return <Steps load={async () => (await import('../../three/papers/wr_phaseScene')).createPhaseScene} first="x100" pick="Input" options={[['x4', 'x = 4'], ['x9', 'x = 9'], ['x100', 'x = 100']]}
    label="A clock face with a green line at the wanted turn, one over the square root of x. A blue hand turns towards it in fixed steps: a half, a quarter, an eighth and so on. Only the bits that are 1 move the hand."
    panel={({ mode, step }) => {
      const x = INPUT[mode], on = step ? bitsOf(x)[step - 1] : false
      return {
        title: `The hand turns by 1/√${x}`,
        rows: [['Wanted turn', turn(x).toFixed(4)], ['Bit now', step ? `${step}: worth 1/${2 ** step}` : 'none'], ['The bit is', step ? (on ? '1' : '0') : '…', on ? 'good' : undefined], ['Turn so far', turned(x, step).toFixed(4)]],
        say: !step ? 'The circuit reads the answer bit by bit.' : on ? `This bit is 1. The hand turns by 1/${2 ** step}.` : 'This bit is 0. The hand stays where it is.',
        note: 'Green: where the hand must end. We show the first 10 bits. The real circuit needs far more, because it must be right to about seven digits.',
      }
    }} />
}

/** The 3D scenes of single writings, one competition page and one video page. The book and the video about vector search use the first one too. */
export const SCENES: Record<string, () => ReactNode> = { pp_wr_hnsw: Hnsw, pp_wr_door: Door, pp_wr_guide: Guide, pp_wr_phase: Phase }
