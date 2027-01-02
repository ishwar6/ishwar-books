import type { ReactNode } from 'react'
import { ACTS, CHAIN, PLAN, TASKS, TIMES, W, films, links, looks, terms, type Eye, type Task, type Way } from '../../three/jepa/maths6'
import { Lesson, num } from '../history/Lesson'

const scenes = () => import('../../three/jepa/g6')

function State() {
  return (
    <Lesson load={async () => (await scenes()).createStateScene} title="One picture is not enough" group="What the model sees" modes={[['one', 'One picture'], ['two', 'Two pictures']]}
      label="Two balls lie at the same place on two tables. In the next moment one is on the right, the other on the left. From one picture the model guesses the middle both times and is wrong by 1. From two pictures it guesses both places exactly."
      rows={(m, k) => { const f = films(m === 'one' ? 1 : 2); return [['Ball now', `${f[0].now} and ${f[1].now}`], ['Guess', k > 0 ? `${f[0].guess} and ${f[1].guess}` : '...', 'opt-words'], ['Truth', k > 1 ? `${f[0].truth} and ${f[1].truth}` : '...', 'opt-words'], ['Mean squared error', k > 2 ? (f[0].error + f[1].error) / 2 : '...', k > 2 ? (f[0].error ? 'bad' : 'good') : undefined]] }}
      say={(m, k) => m === 'one' ? (k < 1 ? 'Both pictures are the same. Which way does the ball roll?' : k < 2 ? 'The guess with the smallest error is the average: the ball stays where it is.' : 'The ball never does that. It goes right or left.') : k < 1 ? 'The picture before shows where the ball came from.' : 'Nothing pushes the ball, so place and velocity are enough for the next place.'}
      note="Blue: what the model sees. Orange: its guess with the smallest squared error. Green: what happens." />
  )
}

function Plan() {
  const name: Record<Task, string> = { near: 'straight line', line: 'straight line', foot: 'way on foot' }
  return (
    <Lesson load={async () => (await scenes()).createPlanScene} title="Imagine many, do one step" group="Goal and energy" modes={[['near', 'Same room'], ['line', 'Other room, straight line'], ['foot', 'Other room, on foot']]}
      label="Two rooms seen from above, with a wall and a door. From the agent 40 imagined paths spread out. The six best are green. Each round draws new paths around the good ones. Then the agent does one step. With the straight-line energy it gets stuck at the wall, with the way on foot it goes through the door."
      rows={(m, k) => { const l = looks(m as Task)[k]; return [['Energy', name[m as Task], 'opt-words'], ['Round', l.round ? `${l.round} of ${PLAN.rounds}` : 'one step done', 'opt-words'], ['Spread of the first action', num(l.spread, 2)], ['Steps done', l.moves], ['Imagined steps so far', l.calls.toLocaleString('en-GB')]] }}
      say={(m, k, last) => { const l = looks(m as Task)[k]; return last ? (l.done ? `At the goal after ${l.moves} steps.` : 'Stuck. Five steps towards the door cost more than standing here.') : !l.round ? 'The first step of the plan is done. The rest is thrown away.' : l.round === 1 ? 'A wide cloud: 40 plans with five steps each. Green are the six with the lowest energy.' : 'New plans, drawn around the green ones of the last round.' }}
      note={`A live calculation: ${PLAN.candidates} plans, keep ${PLAN.keep}, ${PLAN.rounds} rounds, ${PLAN.horizon} steps ahead. The energy is the squared distance to the goal, added up over the ${PLAN.horizon} steps. At most ${TASKS.foot.moves} steps.`} />
  )
}

function Eyes() {
  const show = (x: number) => num(x, Number.isInteger(x) ? undefined : 2)
  return (
    <Lesson load={async () => (await scenes()).createEyesScene} title="An eye that looks at the wall" group="What the eye sees" modes={[['wall', 'Only the wall'], ['agent', 'Only the agent']]}
      label="On the left, four films: an agent steps once to the right and once to the left in front of a wall with its own colour. On the right, the embeddings. An eye that sees only the wall gives four points that never move. An eye that sees the agent gives points that move with it."
      rows={(m, k) => { const t = terms(m as Eye), on = k === TIMES, v = (x: number): string => (on ? show(x) : '...'); return [['Prediction', v(t.prediction)], ['Variance', v(t.variance)], ['Covariance', v(t.covariance)], ['Smoothness', v(t.smoothness)], ['Inverse dynamics', v(t.inverse), on ? (t.inverse ? 'bad' : 'good') : undefined]] }}
      say={(m, k) => m === 'wall' ? (k < TIMES ? 'The agents move. The embeddings do not.' : 'Four terms are perfect. Only the last one sees that the action is missing.') : k < TIMES ? 'Every action moves a point.' : 'The action can be read from two embeddings. Smoothness costs a little, because something moves.'}
      note={`Four films with ${ACTS[0].length} actions each: one to the right, one to the left. Every number is calculated with the formulas of this page, with γ = 1, and is the average over the steps.`} />
  )
}

function Rollout() {
  return (
    <Lesson load={async () => (await scenes()).createRolloutScene} title="Its own guess as the next input" group="Loss" modes={[['forced', 'Teacher forcing'], ['free', 'Rollout'], ['bug', 'The bug']]}
      label="A row of green balls is the truth: 1, 2, 3 and so on. Orange balls are guesses. With teacher forcing every guess starts from the truth and the error stays 0.1. In a rollout every guess starts from the last guess and the error grows from 0.1 to 0.6. With the bug the second guess is compared with the wrong true state."
      rows={(m, k) => { const l = links(m as Way, m === 'bug' ? 2 : CHAIN)[Math.max(0, k - 1)]; return [['Step', k || 'start'], ['Starts from', k ? num(l.from, 1) : '...'], ['Guess', k ? num(l.guess, 1) : '...'], ['Compared with', k ? l.truth : '...', m === 'bug' && k === 2 ? 'bad' : undefined], ['Error', k ? num(l.error, 1) : '...', k ? (l.error > 0.15 ? 'bad' : 'good') : undefined]] }}
      say={(m, k, last) => m === 'forced' ? 'Every guess starts from the truth, so no error is passed on.' : m === 'free' ? (last ? 'Six small errors in the same direction became one of 0.6.' : 'The next guess starts from this guess, error included.') : k < 2 ? 'The first guess is compared with the right state.' : 'The second guess belongs to state 3, but it is compared with state 2.'}
      note={`World: next = now + action. Model: next = now + ${W} × action. Every action is 1. The height of a red bar is the error.`} />
  )
}

/** The 3D scenes of JEPA page group 6. Every key starts with jp_g6_. */
export const SCENES: Record<string, () => ReactNode> = { jp_g6_state: State, jp_g6_plan: Plan, jp_g6_eyes: Eyes, jp_g6_rollout: Rollout }
