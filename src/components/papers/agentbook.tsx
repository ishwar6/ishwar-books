import type { ReactNode } from 'react'
import { alive, KEEP, SOLVED, STEPS, SURE, TREES, WRONG } from '../../three/papers/ag_data'
import { Steps, type Row } from '../PaperSteps'

function Reliable() {
  return <Steps load={async () => (await import('../../three/papers/ag_stepsScene')).createStepsScene} first="p90" pick="Each step is right" options={[['p90', '90%'], ['p95', '95%'], ['p99', '99%']]}
    label="One hundred green balls are 100 runs of an agent. They pass through ten gates, one for each step. At every gate some fall and turn pink. With 90 percent at each step about 35 are left at the end. With 99 percent about 90 are left."
    panel={({ mode, step, done }) => ({
      title: 'A hundred runs, ten steps',
      rows: [['Step', `${step} of ${STEPS}`], ['Still right', `${alive(mode, step)} of 100`, done ? (mode === 'p99' ? 'good' : 'bad') : undefined], ['By the formula', `${(SURE[mode] ** step * 100).toFixed(1)}%`]],
      say: !done ? 'One wrong step is enough to lose the run.' : mode === 'p90' ? 'A step that is right 90% of the time loses two runs in three.' : mode === 'p95' ? 'Two runs in five are lost.' : 'Only now do nine runs in ten reach the end.',
      note: 'We show the average, rounded to whole runs. Here a run never recovers from a mistake. A good agent can recover from some.',
    })} />
}

function Tree() {
  return <Steps load={async () => (await import('../../three/papers/ag_treeScene')).createTreeScene} first="tree5" pick="Search" options={[['chain', 'One chain'], ['tree1', 'Keep 1'], ['tree5', 'Keep 5']]}
    label="A search that grows from a puzzle at the top. One chain is a single line of thoughts. In a tree, each kept thought has five new ones below it, a score marks the good ones green, and only those grow further. Keeping five makes a wide tree."
    panel={({ mode, step, done }) => {
      const chain = mode === 'chain', level = chain ? step : Math.ceil(step / 2), rows: Row[] = [['Level', `${level} of 3`], ['Kept at each level', KEEP[mode]], ['Thoughts written', TREES[mode].filter((n) => n.level && n.level <= level).length], ['Puzzles solved in the paper', `${SOLVED[mode]}%`, done ? (chain ? 'bad' : 'good') : undefined]]
      return {
        title: 'A chain or a tree', rows,
        say: !step ? 'The puzzle: make 24 from four numbers.' : done ? (chain ? 'One wrong first step, and the chain has no way back.' : mode === 'tree1' ? 'Scores at each level help, but one path is a narrow search.' : 'Five paths stay open, so one bad choice does not end the search.') : chain ? 'The next thought follows, without a check.' : step % 2 ? 'Blue: new proposals.' : 'Green thoughts are kept. Pink ones are dropped.',
        note: 'We draw five proposals for each kept thought, and the scores are made up. The share of solved puzzles is from the paper.',
      }
    }} />
}

function Vote() {
  return <Steps load={async () => (await import('../../three/papers/ag_voteScene')).createVoteScene} first="m1" pick="Ways to be wrong" options={[['m1', 'One'], ['m2', 'Two'], ['m5', 'Five']]}
    label="One hundred answers fall as coins on piles. Forty are right and sixty are wrong. If there is only one wrong answer, its pile is the highest. If the wrong answers are spread over two or five piles, the pile of the right answer is the highest."
    panel={({ mode, step, done }) => {
      const { m, vote } = WRONG[mode]
      return {
        title: 'Right only 40% of the time',
        rows: [['Answers so far', step * 10], ['Right', `${step === 10 ? 40 : '…'} of 100`], ['Each wrong answer', step === 10 ? 60 / m : '…'], ['A vote of 11 is right', `${vote}%`, done ? (vote > 40 ? 'good' : 'bad') : undefined]],
        say: !done ? 'Each coin is one answer of the same model.' : m === 1 ? 'The wrong pile is higher. Voting makes the model worse.' : 'The wrong answers are split, so the right pile is the highest. Voting helps.',
        note: 'The piles show the average of 100 answers. A vote takes only 11 of them, so luck still plays a part. The answers are assumed to be independent.',
      }
    }} />
}

/** The 3D scenes of the book about agentic systems. */
export const SCENES: Record<string, () => ReactNode> = { pp_ag_steps: Reliable, pp_ag_tree: Tree, pp_ag_vote: Vote }
