import type { ReactNode } from 'react'
import { BLOCKS, CHAINS, CHIPS, finished, LANES, needed, PATH, reached, rounds, THREADS, TOP, turnOf } from '../../three/papers/gpu_data'
import { Steps } from '../PaperSteps'

function Pipes() {
  return <Steps load={async () => (await import('../../three/papers/gpu_pipesScene')).createPipesScene} first="c1" pick="Chains" options={[['c1', '1 chain'], ['c4', '4 chains'], ['c12', '12 chains']]}
    label="Four pipes side by side, each with three places. Work moves one place for each cycle. One chain fills only one of the twelve places. Four chains fill a third of them. Twelve chains fill them all, and the pile of finished work grows much faster."
    panel={({ mode, step, done }) => {
      const n = CHAINS[mode]
      return {
        title: 'Why one long sum is slow',
        rows: [['Cycle', step], ['Places in use', `${n} of 12`], ['Finished', finished(n, step), done ? (n === 1 ? 'bad' : 'good') : undefined]],
        say: !done ? (n === 1 ? 'The next step needs the last result, so it has to wait.' : 'Each chain is a sum of its own, so the chains do not wait for each other.') : n === 1 ? 'One result every 3 cycles. Eleven places stay empty.' : n === 4 ? 'Four times the work in the same time.' : 'All 12 places are full, and 4 results come out in every cycle.',
        note: 'A model with 4 pipes and a latency of 3 cycles, as measured in the text. The real loop gained 3.79× from four chains.',
      }
    }} />
}

function Flight() {
  return <Steps load={async () => (await import('../../three/papers/gpu_flightScene')).createFlightScene} first="t8" pick="Threads" options={[['t8', '8,000'], ['t32', '32,000'], ['t64', '64,000']]}
    label="A long clear pipe leads to the memory. Orange balls in it are loads on their way, one ball for 1,000 loads. With 8,000 threads the pipe is mostly empty. With 32,000 it is full. With 64,000 half of the threads wait outside."
    panel={({ mode, step }) => {
      const n = THREADS[mode], got = reached(n)
      return {
        title: 'How many loads fill the pipe?',
        rows: [['Loads that fit', needed.toLocaleString('en-US')], ['Loads under way', Math.min(n, needed).toLocaleString('en-US')], ['Bandwidth', `${got} of ${TOP} GB/s`, got < TOP ? 'bad' : 'good']],
        say: !step ? 'Each load needs 400 ns to come back.' : n < needed ? 'The memory is fast, but it has too little to do.' : n === needed ? 'The pipe is full. This is the full bandwidth.' : 'More threads do not help. The pipe was full before.',
        note: 'The T4 from the text: 320 GB/s, 400 ns, and one load of 4 bytes for each thread. The pipe holds 128 KB. One ball is 1,000 loads.',
      }
    }} />
}

function Mask() {
  return <Steps load={async () => (await import('../../three/papers/gpu_maskScene')).createMaskScene} first="split" pick="The branch" options={[['same', 'All agree'], ['split', 'They disagree']]}
    label="The 32 threads of one warp stand on a board. When all take the same path, all work together for three turns. When they disagree, the blue group works first and the orange group waits, and then they change places. The time doubles."
    panel={({ mode, step, done }) => {
      const turn = turnOf(mode, step), split = mode === 'split', busy = turn === 'a' ? (split ? 11 : LANES) : turn === 'b' ? 21 : 0, cost = Math.min(step, split ? 2 * PATH : PATH)
      return {
        title: 'One warp meets an if',
        rows: [['Path now', turn === 'a' ? 'if' : turn === 'b' ? 'else' : 'none'], ['Lanes at work', `${busy} of ${LANES}`, split && busy ? 'bad' : undefined], ['Instructions issued', cost, done ? (split ? 'bad' : 'good') : undefined]],
        say: !step ? '32 threads share one stream of instructions.' : done ? (split ? 'Both paths were run. The cost is the sum of the two.' : 'One path for all. The other path costs nothing.') : split ? 'The lanes of the other path are switched off and wait.' : 'All lanes run the same instruction.',
        note: 'Our example: every third thread takes the if, and each path has 3 instructions. Tall blocks work, flat blocks wait.',
      }
    }} />
}

function Blocks() {
  return <Steps load={async () => (await import('../../three/papers/gpu_blocksScene')).createBlocksScene} first="laptop" pick="Chip" options={[['laptop', '20 SMs'], ['server', '148 SMs']]}
    label="A grid of 1,024 small blocks and, beside it, the SMs of a chip. In each round every SM takes one block from the grid. A chip with 20 SMs needs 52 rounds. A chip with 148 SMs needs 7 rounds for the same grid."
    panel={({ mode, step, done }) => ({
      title: 'One launch, two chips',
      rows: [['Blocks', `${BLOCKS.toLocaleString('en-US')} of 256 threads`], ['Blocks at a time', CHIPS[mode]], ['Round', `${Math.min(step, rounds(mode))} of ${rounds(mode)}`, done ? 'good' : undefined]],
      say: done ? <>The same program, done in {rounds(mode)} rounds.</> : 'Orange blocks are running now. Each one stays on its SM until it ends.',
      note: 'We give each SM one block at a time and let all blocks take equally long. Real SMs often hold several blocks at once. One round of the small chip is drawn faster.',
    })} />
}

/** The 3D scenes of the book about GPU programming. */
export const SCENES: Record<string, () => ReactNode> = { pp_gpu_pipes: Pipes, pp_gpu_flight: Flight, pp_gpu_mask: Mask, pp_gpu_blocks: Blocks }
