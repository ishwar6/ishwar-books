import type { ReactNode } from 'react'
import { CASES, clipped, COL, count, EPS, GAPS, LONG, pushes, REPLIES, ROW, value, wins } from '../../three/papers/tr_data'
import { Steps } from '../PaperSteps'

const sign = (x: number, d = 2) => `${x < 0 ? '−' : '+'}${Math.abs(x).toFixed(d)}`

function Lora() {
  return <Steps load={async () => (await import('../../three/papers/tr_loraScene')).createLoraScene} first="one" pick="B" options={[['zero', 'Start of training'], ['one', 'The example']]}
    label="Four orange bars behind a table are the row A. Four violet bars on its left are the column B. Each row of the table is the row A, multiplied by one number of B. So 8 numbers fill a table of 16, with bars up and bars down."
    panel={({ mode, step, done }) => {
      const r = Math.min(3, step - 1), zero = mode === 'zero'
      return {
        title: 'Sixteen numbers out of eight',
        rows: [['A', ROW.join(', ').replace(/-/g, '−')], ['B', zero ? '0, 0, 0, 0' : COL.join(', ').replace(/-/g, '−')], [step && !zero ? `Row ${r + 1} of B × A` : 'B × A', step && !zero ? ROW.map((x) => +(x * COL[r]).toFixed(2) + 0).join(', ').replace(/-/g, '−') : 'all 0', done ? 'good' : undefined]],
        say: zero ? 'B starts at zero, so the change is zero. The model starts exactly as it was.' : !step ? 'Two thin matrices: one column and one row.' : !done ? <>Row {r + 1} is the row A times {String(COL[r]).replace('-', '−')}.</> : 'Every row has the shape of A, larger, smaller or upside down. This is rank 1.',
        note: 'Green bars are above zero, pink bars below. The bars of B are drawn at half height. With rank 16, LoRA adds 16 such tables.',
      }
    }} />
}

function Values() {
  return <Steps load={async () => (await import('../../three/papers/tr_valuesScene')).createValuesScene} first="win" pick="Reply" options={[['win', 'ABAABA'], ['lose', 'BABABA'], ['late', 'BBAAAA']]}
    label="A staircase of pillars. Each pillar is a state: how many tokens are written and how many of them are A. Its height is the chance that the reply will succeed. A white ball walks over the pillars, one token at a time, up after an A and down after a B."
    panel={({ mode, step, done }) => {
      const reply = REPLIES[mode], k = count(reply, step), v = value(step, k), was = step ? value(step - 1, count(reply, step - 1)) : v
      return {
        title: 'The value of each state',
        rows: [['Written so far', reply.slice(0, step) || 'nothing'], ['Value of this state', v.toFixed(4)], ['Advantage of the token', step ? sign(v - was, 4) : '…', step && v !== was ? (v > was ? 'good' : 'bad') : undefined]],
        say: done ? (v === 1 ? 'Four A tokens: the reward is 1.' : 'Only three A tokens: the reward is 0.') : !step ? 'At the start this policy succeeds 54% of the time.' : reply[step - 1] === 'A' ? 'An A raises the chance, so its advantage is above zero.' : 'A B lowers the chance, so its advantage is below zero.',
        note: <>The policy writes A with probability 0.6, and the reply needs at least four A in {LONG} tokens. All values are exact. Green pillars are above one half, pink ones below.</>,
      }
    }} />
}

function Judge() {
  return <Steps load={async () => (await import('../../three/papers/tr_judgeScene')).createJudgeScene} first="g09" pick="Gap" options={[['g0', '0'], ['g09', '0.9'], ['g2', '2']]}
    label="One hundred balls in a ring are people who compare two answers. They move to two plates, green for the better answer and pink for the other. With no gap they split evenly. With a gap of 0.9 about 71 choose the better one, and with a gap of 2 about 88."
    panel={({ mode, step, done }) => ({
      title: 'A hundred people choose',
      rows: [['Gap of the rewards', GAPS[mode]], ['Chance of the better one', wins(GAPS[mode]).toFixed(2)], ['People so far', step * 10], ['Loss when it wins', (-Math.log(wins(GAPS[mode]))).toFixed(2), done && GAPS[mode] ? 'good' : undefined]],
      say: !done ? 'Each person sees both answers, with some noise.' : mode === 'g0' ? 'No gap: the choice is like a coin.' : mode === 'g09' ? 'The better answer wins often, but not always.' : 'A large gap: few people choose the other one.',
      note: 'We show the average result for 100 people. A real group would differ a little each time. Only the gap counts, not the two rewards themselves.',
    })} />
}

const CLIP: Record<string, string> = { up: 'A good token that was already pushed up a lot. The ground is flat: no more push.', down: 'A good token that lost probability. The ground still slopes, so it is pushed back up.', low: 'A bad token that was already pushed down a lot. The ground is flat: no more push.', high: 'A bad token that became more likely. The slope is still there, so it is pushed down.' }
function Clip() {
  return <Steps load={async () => (await import('../../three/papers/tr_clipScene')).createClipScene} first="up" pick="Token" options={[['up', 'Good, up'], ['down', 'Good, down'], ['low', 'Bad, down'], ['high', 'Bad, up']]}
    label="A landscape over two directions: the ratio of new to old probability, and the advantage. Good tokens are on the back half and bad ones on the front half. Grey areas are flat: on the right for good tokens, on the left for bad ones. An orange ball shows one token."
    panel={({ mode, done }) => {
      const { r, a } = CASES[mode], push = pushes(r, a)
      return {
        title: 'Where PPO stops pushing',
        rows: [['Ratio', done ? r.toFixed(2) : '1.00'], ['Advantage', sign(a, 1)], ['Objective', sign(clipped(done ? r : 1, a))], ['Gradient', done ? (push ? sign(r * a) : '0') : sign(a), done ? (push ? 'good' : undefined) : undefined]],
        say: done ? CLIP[mode] : 'Before the first step every ratio is 1.',
        note: <>Height is the clipped objective for one token, with ε = {EPS}. Grey is flat in the direction of the ratio. Green and pink still slope.</>,
      }
    }} />
}

/** The 3D scenes of the book about how models are trained. */
export const SCENES: Record<string, () => ReactNode> = { pp_tr_lora: Lora, pp_tr_values: Values, pp_tr_judge: Judge, pp_tr_clip: Clip }
