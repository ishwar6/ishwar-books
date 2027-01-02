import type { ReactNode } from 'react'
import { apartBy, callsAt, chunks, COS, CUTTERS, degrees, fused, ITEMS, KS, LEN, part, QUEUE, RAM, ROUTES, TRIES, whole } from '../../three/papers/rag_data'
import { Steps, type Row } from '../PaperSteps'

function Sphere() {
  return <Steps load={async () => (await import('../../three/papers/rag_sphereScene')).createSphereScene} first="near" pick="Compare with" options={[['near', 'Carry-over'], ['apart', 'Payload'], ['long', 'Twice as long']]}
    label="Two arrows that start at one point, inside a dome. The first is the sentence about paid time off. The second is another sentence. An orange arc marks the angle between them: small for a related sentence, almost a right angle for an unrelated one."
    panel={({ mode, step, done }) => ({
      title: 'Meaning as a direction',
      rows: [['Angle', step > 1 ? `${degrees(COS[mode]).toFixed(1)}°` : '…'], ['Cosine', step > 1 ? COS[mode] : '…', step > 1 ? (mode === 'apart' ? 'bad' : 'good') : undefined], ['Dot product', step > 1 ? (COS[mode] * LEN[mode]).toFixed(3) : '…'], ['Distance', step > 1 ? apartBy(mode).toFixed(3) : '…']],
      say: !done ? 'Every sentence is an arrow from the same point.' : mode === 'near' ? 'A related sentence: the smaller angle, the larger cosine, the smaller distance.' : mode === 'apart' ? 'An unrelated sentence: almost a right angle.' : 'The angle and the cosine stay the same. The dot product and the distance change.',
      note: 'The angles are the real ones of the ten-sentence test. The true space has 1,536 directions, but two arrows always lie in one flat plane, so the picture is exact for each pair.',
    })} />
}

function Overlap() {
  return <Steps load={async () => (await import('../../three/papers/rag_overlapScene')).createOverlapScene} first="none" pick="Chunks" options={[['none', '200, no overlap'], ['over', '200, overlap 30'], ['small', '50, no overlap']]}
    label="A ribbon of 600 tokens with one orange fact in it. Below it lie the chunks that are cut from the ribbon. Without overlap the fact is cut into two halves. With an overlap of 30 tokens one chunk holds all of it."
    panel={({ mode, step, done }) => {
      const all = chunks(mode), ok = all.some(whole), stored = all.reduce((n, [a, b]) => n + b - a, 0), { size } = CUTTERS[mode]
      return {
        title: 'One fact near a cut',
        rows: [['Chunks', step ? all.length : '…'], ['Tokens in each', `up to ${size}`], ['Tokens stored', step ? stored : '…'], ['The fact is', done ? (ok ? 'whole' : 'cut in two') : '…', done ? (ok ? 'good' : 'bad') : undefined]],
        say: !done ? 'The text is cut by count alone.' : ok ? <>One chunk holds all of the fact. The price: {stored - 600} tokens are stored twice.</> : 'Neither chunk holds the whole fact, so no search can return it in one piece.',
        note: 'One block is 10 tokens. We placed a fact of 20 tokens on a cut, at token 200. An overlap helps a fact that is not longer than the overlap itself.',
      }
    }} />
}

const s4 = (x: number) => x.toFixed(4)
function Rrf() {
  return <Steps load={async () => (await import('../../three/papers/rag_rrfScene')).createRrfScene} first="k60" pick="k" options={[['k0', 'k = 0'], ['k10', 'k = 10'], ['k60', 'k = 60']]}
    label="Two ranked lists of five documents on the left. On the right, one tower for each of the best five documents. A tower is built from what each list gives. Document A is first in one list, document B is third in both."
    panel={({ mode, step, done }) => {
      const k = KS[mode], a = part(k, 0, 'A'), b = part(k, 0, 'B') + part(k, 1, 'B'), win = fused(k)[0].d
      return {
        title: 'Two lists become one',
        rows: [['A: first in one list', step ? s4(a) : '…'], ['B: third in both lists', step > 1 ? s4(b) : step ? s4(b / 2) : '…'], ['First place', done ? (win === 'B' ? 'B' : 'A') : '…', done ? 'good' : undefined]],
        say: !step ? 'Each list ranks five documents by its own rule.' : !done ? 'The second list adds its part.' : win === 'B' ? 'Two lists that agree beat one list that is sure.' : 'With k = 0 the first place is worth so much that one list decides.',
        note: 'Pink: A. Green: B. Each tower is the sum of 1 / (k + rank). The heights are scaled to the tallest tower for each k, so compare them only within one picture.',
      }
    }} />
}

const MEET: Record<string, [string, string, string, string]> = {
  one: ['before the question', 'one vector', 'about 1 ms', 'Each text is squeezed into one vector first. The two sides meet only in one number.'],
  late: ['before the question', 'one vector per token', 'about 5 s', 'Each word of the question picks its best word in the chunk. Then the scores are added.'],
  cross: ['after the question', 'nothing', '1.7 hours', 'Every word may look at every other word. This is the closest look, and nothing can be prepared.'],
}
function Meet() {
  return <Steps load={async () => (await import('../../three/papers/rag_meetScene')).createMeetScene} first="one" pick="Design" options={[['one', 'Bi-encoder'], ['late', 'Late interaction'], ['cross', 'Cross-encoder']]}
    label="Six blue words of a question above, twelve green words of a chunk below. In a bi-encoder each side shrinks to one ball, and only the balls are compared. In late interaction each word finds its best partner. In a cross-encoder every word is linked to every other."
    panel={({ mode, done }) => {
      const [when, keep, time, say] = MEET[mode]
      return {
        title: 'Where the two texts meet',
        rows: [['Chunk is read', when], ['Stored for it', keep], ['One query, 1M chunks', time, mode === 'one' ? 'good' : mode === 'cross' ? 'bad' : undefined]],
        say: done ? say : 'Blue: the question. Green: a chunk that may hold the answer.',
        note: 'Six and twelve words are our choice, and so are the best partners. A cross-encoder also links the words inside each text, which we leave out. Its output is one score too.',
      }
    }} />
}

function Ram() {
  return <Steps load={async () => (await import('../../three/papers/rag_ramScene')).createRamScene} first="full" pick="In memory" options={[['full', 'float32'], ['int8', 'int8'], ['bin', 'Binary']]}
    label="A tower of 93 blocks stands on the memory plate. Each block is 100 gigabytes. With int8 a small green copy of 23 blocks appears and the tower moves to the disk. With binary numbers only three blocks stay in memory."
    panel={({ mode, step, done }) => {
      const small = mode !== 'full', after = small && done
      return {
        title: '1.6 billion vectors',
        rows: [['One number takes', mode === 'full' ? '32 bits' : mode === 'int8' ? '8 bits' : '1 bit'], ['Smaller by', mode === 'full' ? '1×' : mode === 'int8' ? '4×' : '32×'], ['In memory', `${Math.round(after || !small ? RAM[mode] : RAM.full).toLocaleString('en-US')} GB`, after ? 'good' : 'bad']],
        say: !small ? 'All vectors in full size need 9.2 TB of memory.' : !step ? 'The same vectors, in full size.' : !done ? 'A small copy of every vector is made.' : 'The search runs on the small copy. The originals wait on the disk.',
        note: 'One block is 100 GB, rounded to whole blocks. Only the vectors are counted, without the links of the index and without the text.',
      }
    }} />
}

function Lease() {
  return <Steps load={async () => (await import('../../three/papers/rag_leaseScene')).createLeaseScene} first="crash" pick="Show" options={[['well', 'All is well'], ['crash', 'A worker dies'], ['poison', 'A bad file']]}
    label="Twelve documents wait in a line. Four workers each borrow one, and finished documents go to a green shelf. When a worker dies, its document waits until the lease ends and then goes back to the line. A file that always fails ends on a separate plate."
    panel={({ mode, step, done }) => {
      const q = QUEUE[mode], now = q.frames[step], n = (at: string) => now.filter((p) => p.at === at).length
      const rows: Row[] = [['Waiting', n('queue')], ['With a worker', n('work')], ['Done', `${n('done')} of ${ITEMS}`, done ? 'good' : undefined], mode === 'poison' ? ['Dead letters', n('dead'), n('dead') ? 'bad' : undefined] : ['Held by the dead', n('lost'), n('lost') ? 'bad' : undefined]]
      return {
        title: 'A queue with leases', rows,
        say: done ? (mode === 'well' ? 'Every document is done after one try.' : mode === 'crash' ? 'Nothing is lost. Three workers finished the work of four.' : `After ${TRIES} tries the bad file is put aside. The others never waited for it.`) : mode === 'crash' && step > 1 ? (n('lost') ? 'Worker 2 is dead. Its document is still on loan.' : 'The lease has ended, and the document is free again.') : mode === 'poison' && step > 1 ? 'The pink file fails and goes back to the line.' : 'A worker borrows a document for a fixed time.',
        note: 'A small example of ours: 12 documents, 4 workers, a lease of two turns. The run in the text has 19 documents, 4 workers, and the same limit of three tries.',
      }
    }} />
}

const LOOP: Record<string, string> = { you: 'You ask, or you get the reply.', agent: 'The model decides: search, or answer at once.', search: 'The handbook is searched. This step needs no call to the model.', grade: 'The model grades the chunks: do they help?', rewrite: 'They do not help. The model writes a better question.', answer: 'The chunks help. The model writes the answer.' }
function Loop() {
  return <Steps load={async () => (await import('../../three/papers/rag_loopScene')).createLoopScene} first="bad" pick="Question" options={[['chat', 'Small talk'], ['good', 'Good chunks'], ['bad', 'Bad chunks']]}
    label="Six stations on a board: you, agent, search, grade, rewrite and answer. An orange ball is the question. Small talk turns back at the agent. A hard question goes round the loop twice before it reaches the answer."
    panel={({ mode, step, done }) => ({
      title: 'One question on its way',
      rows: [['Station', ROUTES[mode][step]], ['Calls to the model', callsAt(mode, step), done ? 'good' : undefined], ['Searches', ROUTES[mode].slice(0, step + 1).filter((x) => x === 'search').length]],
      say: done ? (mode === 'chat' ? 'No search at all. The agent answered at once.' : mode === 'good' ? 'One search was enough.' : 'The second search brought better chunks.') : LOOP[ROUTES[mode][step]],
      note: 'The stations are the nodes of the graph in the code. In the code the number of rewrites has a limit, so the ball cannot go round for ever.',
    })} />
}

/** The 3D scenes of the book about RAG. */
export const SCENES: Record<string, () => ReactNode> = { pp_rag_sphere: Sphere, pp_rag_overlap: Overlap, pp_rag_rrf: Rrf, pp_rag_meet: Meet, pp_rag_ram: Ram, pp_rag_lease: Lease, pp_rag_loop: Loop }
