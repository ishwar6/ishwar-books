import type { ReactNode } from 'react'
import { ANSWERED, ASKED, BEAT, CALLS, climb, CUTS, cycle, ALONE, NEEDS, doing, endOf, EVERYTHING, HOPS, lane, LOADS, MAIL, percentile, range, readSoFar, REREAD, reread, SESSIONS, stoppedBy, task, TASKS, TICK, times } from '../../three/papers/sa_data'
import { Steps } from '../PaperSteps'

const n = (x: number) => x.toLocaleString('en-US'), million = (x: number) => `${(x / 1e6).toFixed(1)} million`

function Reread() {
  return <Steps load={async () => (await import('../../three/papers/sa_rereadScene')).createRereadScene} first="k1" pick="Number of sessions" options={[['k1', '1'], ['k2', '2'], ['k5', '5'], ['k10', '10 sessions']]}
    label="Two hundred thin walls in a row, one for each model call. Each wall is as high as the text that the call reads. In one session the walls grow into a high ramp. Cut into five sessions, they make five low ramps."
    panel={({ mode, step }) => {
      const k = CUTS[mode], all = reread(k), fixed = REREAD.steps * REREAD.fixed
      return {
        title: '200 steps of work',
        rows: [['Sessions', `${k} of ${REREAD.steps / k} steps`], ['Fixed text, read again', million(fixed)], ['History, read again', million(all - fixed), k === 1 ? 'bad' : undefined], ['All tokens read', million(all), k === 1 ? 'bad' : 'good']],
        say: step < 8 ? 'Each call reads a little more than the call before it.' : k === 1 ? 'One long history. The ramp never comes down.' : `Each new session starts low again. One session reads ${(reread(1) / all).toFixed(1)} times as much.`,
        note: 'Violet: the 5,000 tokens of fixed text. Blue: the history, 1,000 tokens more with each step. A short session does not know what the others know.',
      }
    }} />
}

function Knee() {
  return <Steps load={async () => (await import('../../three/papers/sa_kneeScene')).createKneeScene} first="n12" pick="Number of sessions" options={[['n3', '3'], ['n5', '5'], ['n12', '12 sessions']]}
    label="Agent sessions stand in a circle around one person. A session works alone on the outside, then comes to the middle, where the person has time for only one. With 12 sessions, several always stand in line."
    panel={({ mode, step }) => {
      const k = SESSIONS[mode], is = range(k).map((i) => doing(k, i, step).is), c = cycle(k)
      return {
        title: `${k} sessions, one person`,
        rows: [['Work alone now', is.filter((s) => s === 'works').length], ['Wait for you now', is.filter((s) => s === 'waits').length, is.includes('waits') ? 'bad' : 'good'], ['Each one waits', `${c - ALONE - NEEDS} min a round`], ['Finished rounds', `${(k / c) * 60} an hour`]],
        say: k === 3 ? 'You have free time. Nobody waits.' : k === 5 ? 'The knee: you are always busy, and nobody waits.' : 'You finish no more than with 5 sessions. The rest only stands in line.',
        note: 'Blue: works alone for 8 minutes. Green: has you for 2 minutes. Pink: waits. All times are equal here. With random times, as in the simulation below, sessions already wait at 5.',
      }
    }} />
}

function Morning() {
  return <Steps load={async () => (await import('../../three/papers/sa_morningScene')).createMorningScene} first="one" pick="Design" options={[['one', 'One session'], ['two', 'Router and Workers']]}
    label="Twenty tasks arrive as small cubes. In the first design they stand in line in front of one session. In the second design a Router sends each one to a free Worker, and no line grows."
    panel={({ mode, step, done }) => {
      const minute = step * TICK, at = range(TASKS).map((i) => task(mode, i, minute).at), count = (p: string) => at.filter((x) => x === p).length, line = count('line')
      return {
        title: 'The morning, minute by minute',
        rows: [['Minute', minute], ['Tasks that arrived', `${TASKS - count('later')} of ${TASKS}`], ['Wait in line', line, line ? 'bad' : 'good'], ['In work now', count('work')]],
        say: done ? <>The last task is done at minute {Math.round(endOf(mode))}.</> : mode === 'one' ? 'Work comes in faster than one pair of hands can do it.' : 'The Router only passes tasks on. Its hands stay free.',
        note: 'Simplified: tasks arrive evenly within 44 minutes, each needs 3.16 minutes, and the time of the model calls is left out.',
      }
    }} />
}

const PASS: Record<string, { calls: number; say: string }> = {
  code: { calls: 0, say: 'Free, but 8 messages of small talk get through.' },
  model: { calls: MAIL, say: 'All the work is found. But the four pink ones only sound like work.' },
  both: { calls: 18, say: 'Code stops 22 by their envelope. The model reads only the other 18.' },
}
function Gates() {
  return <Steps load={async () => (await import('../../three/papers/sa_gatesScene')).createGatesScene} first="both" pick="Gates" options={[['code', 'Code'], ['model', 'Model'], ['both', 'Both gates']]}
    label="Forty balls, the messages, fly towards two gates. The gate of code drops those from the wrong group or sender. The gate of the model drops those that are not work. With both gates on, exactly the ten orange ones get through."
    panel={({ mode, step, done }) => {
      const through = range(MAIL).filter((i) => !stoppedBy(mode, i)).length
      return {
        title: '40 messages, 10 are work',
        rows: [['Calls to the model', step >= 2 || mode !== 'both' ? PASS[mode].calls : '…', mode === 'both' ? 'good' : undefined], ['Get through', done ? through : '…'], ['False alarms', done ? through - 10 : '…', done ? (through > 10 ? 'bad' : 'good') : undefined]],
        say: done ? PASS[mode].say : 'The messages go to the gates.',
        note: 'Orange: work. Blue: small talk and advertising. Pink: a false alarm. The counts are from our test with a small model.',
      }
    }} />
}

function Recall() {
  return <Steps load={async () => (await import('../../three/papers/sa_recallScene')).createRecallScene} first="walk" pick="Way to read" options={[['walk', 'Walk'], ['cut', 'Link missing'], ['all', 'Load all']]}
    label="A net of cards hangs in space. The walk opens Trigger 42, Thread 08, Worker 03 and Thread 15, one after the other, and a few blocks of tokens arrive in the window. Loading everything builds a tower of blocks."
    panel={({ mode, step, done }) => {
      const all = mode === 'all', open = all ? 0 : step, tokens = all && step ? EVERYTHING : readSoFar(open)
      return {
        title: 'The blank page, in the evening',
        rows: [['Reads', all ? (step ? 1 : 0) : open], ['Last card', open ? HOPS[open - 1][0] : all && step ? 'everything' : 'none'], ['Tokens in the window', n(tokens), all && step ? 'bad' : done && mode === 'walk' ? 'good' : undefined]],
        say: !done ? (all ? 'The whole store goes into the window.' : 'Each card shows the IDs of the next cards.') : all ? <>{n(EVERYTHING)} tokens: 21 times as much as the walk.</> : mode === 'cut' ? 'Worker 03 does not name Thread 15. The walk stops here.' : 'Four small reads, and the story is back.',
        note: 'One block in the window is about 100 tokens. The small grey cards are IDs that the walk sees and does not open.',
      }
    }} />
}

function Duplex() {
  return <Steps load={async () => (await import('../../three/papers/sa_duplexScene')).createDuplexScene} first="run" pick="Tool call" options={[['run', 'run() waits'], ['start', 'start() goes on']]}
    label="Seven seconds drawn as two round tracks. On the inner track the tests run from second 0.3 to 6.3. On the outer track is the conversation. A ball, the second message, arrives at second 2. With run() it travels almost to the end before it gets an answer. With start() it is answered at once."
    panel={({ mode, step, done }) => {
      const now = step * 0.5, wait = Math.max(0, Math.min(now, ANSWERED[mode]) - ASKED), model = CALLS[mode].some(([a, b]) => now >= a && now < b), tool = now >= 0.3 && now < 6.3
      return {
        title: 'Seven seconds of two loops',
        rows: [['Second', now.toFixed(1)], ['The tests', now < 0.3 ? 'not started' : tool ? 'run' : 'done'], ['The session', model ? 'model call' : tool && mode === 'run' ? 'blocked' : 'free', tool && mode === 'run' ? 'bad' : undefined], ['Message 2 waited', `${wait.toFixed(1)} s`, now >= ANSWERED[mode] ? (mode === 'run' ? 'bad' : 'good') : undefined]],
        say: done ? (mode === 'run' ? 'Message 2 waited 4.9 seconds: for the tool, and for two answers.' : 'Message 2 waited 0.3 seconds. The tests did not end any sooner.') : '',
        note: 'Blue: a model call of 0.3 seconds. Pink: the session is blocked. Green: it is free. Orange, inside: the tool.',
      }
    }} />
}

function Crash() {
  return <Steps load={async () => (await import('../../three/papers/sa_crashScene')).createCrashScene} first="memory" pick="Where the notes are" options={[['memory', 'In memory'], ['database', 'In a database']]}
    label="A ball, the worker, climbs ten stairs and is killed on the sixth. With notes in its own memory the notes vanish, and a second ball starts at the first stair. With notes on a shelf outside, the database, the second ball starts at the seventh stair."
    panel={({ mode, step, done }) => {
      const s = climb(mode, step)
      return {
        title: 'Killed after step 6',
        rows: [['Worker', s.dead ? '1, killed' : s.worker, s.dead ? 'bad' : undefined], ['Step of the task', `${s.stair} of 10`], ['Steps done in total', s.total, done ? (s.total > 10 ? 'bad' : 'good') : undefined]],
        say: done ? (mode === 'memory' ? '16 steps for a task of 10. Six were done twice.' : '10 steps for a task of 10. Nothing was done twice.') : s.dead ? (mode === 'memory' ? 'The notes die with the worker.' : 'The worker is gone. Its notes are still there.') : s.worker === 2 ? (mode === 'memory' ? 'Worker 2 knows nothing. It begins at step 1.' : 'Worker 2 counts the notes and begins at step 7.') : 'After each step, worker 1 writes a note.',
        note: 'Green: one note for each finished step. We killed the real process between two steps, and never in the middle of one.',
      }
    }} />
}

function Tail() {
  return <Steps load={async () => (await import('../../three/papers/sa_tailScene')).createTailScene} first="bad" pick="The fifth run" options={[['bad', 'Without helpers'], ['good', 'With helpers']]}
    label="One hundred towers, one for each task, as high as its minutes. They stand in five rows, one for each run, and then move into one row from the fastest to the slowest. If the fifth run works without helpers, its towers fill the slow end of the row."
    panel={({ mode, step }) => {
      const t = times(mode), p = (x: number) => `${percentile(t, x).toFixed(1)} min`
      return {
        title: 'Five runs, 100 tasks',
        rows: [['Runs without helpers', mode === 'bad' ? '1 of 5' : '0 of 5'], ['p50, the middle task', step > 1 ? p(0.5) : '…'], ['p95', step > 1 ? p(0.95) : '…', step > 1 ? (mode === 'bad' ? 'bad' : 'good') : undefined]],
        say: !step ? 'Each row is one run of 20 tasks.' : step === 1 ? 'Now all tasks stand in one list, sorted by time.' : mode === 'bad' ? '18 of the 20 pink tasks fill the slowest places. The p95 lands among them, the middle does not.' : 'All runs are alike. The p95 stays close to the middle.',
        note: 'The minutes of our own simulation, not of DeepSeek’s test. A higher tower is a slower task.',
      }
    }} />
}

function Bus() {
  return <Steps load={async () => (await import('../../three/papers/sa_busScene')).createBusScene} first="l40" pick="Messages a minute" options={[['l20', '20'], ['l30', '30'], ['l40', '40 a minute']]}
    label="Two lanes get the same messages for one minute. In the back lane each ride takes one message, and a long line grows. In the front lane each ride takes everybody who waits, and the line stays short."
    panel={({ mode, step, done }) => {
      const s = step * BEAT, one = lane(mode, false, s), group = lane(mode, true, s), load = LOADS[mode]
      return {
        title: 'One minute of messages',
        rows: [['Arrived', `${one.arrived} of ${load}`], ['Wait, one by one', one.waiting, one.waiting > 3 ? 'bad' : undefined], ['Wait, in groups', group.waiting, 'good'], ['Group on the bus', group.size]],
        say: load === 20 ? 'Below 24 a minute, one by one also keeps up. The groups stay small.' : done ? `One by one, ${load - 24} more messages stand in line after each minute. The bus keeps up.` : 'The fuller the stop, the larger the next group.',
        note: 'A ride is one model call: 2.5 seconds for one message, and 0.78 seconds more for each further one. Here the messages arrive evenly, in the simulation below at random.',
      }
    }} />
}

const KEY_SAY: Record<string, string[]> = {
  right: ['The agent holds a stand-in. The real key is with the guard.', 'The request arrives at the door with the stand-in in it.', 'Right address: the guard swaps the stand-in for the key.', 'The server gets the real key. The agent hears only “sent”.'],
  wrong: ['The agent holds a stand-in. The real key is with the guard.', 'The request arrives at the door with the stand-in in it.', 'The guard looks at the address: it is not on the list.', 'The agent hears “refused”. Nothing arrives.'],
  paste: ['Somebody talks the agent into pasting its whole memory.', 'The text goes into the public chat.', 'Only the stand-in is in it. Nobody can use it outside.'],
}
function KeyGuard() {
  return <Steps load={async () => (await import('../../three/papers/sa_keyScene')).createKeyScene} first="right" pick="What the agent does" options={[['right', 'Right address'], ['wrong', 'Wrong one'], ['paste', 'Public paste']]}
    label="An agent sends a request with an orange ticket, the stand-in, to a guard at a door. For the right address the guard swaps the ticket for the green key and lets the request pass. For a wrong address the door closes. In a public chat only the ticket can be read."
    panel={({ mode, step, done }) => ({
      title: 'A ticket in place of a key',
      rows: [['The agent knows', 'the stand-in'], ['The server gets', mode === 'right' && done ? 'the real key' : 'nothing yet', mode === 'right' && done ? 'good' : undefined], ['The agent hears', mode === 'paste' ? 'nothing' : done ? (mode === 'right' ? '“sent”' : '“refused”') : '…', done && mode === 'wrong' ? 'bad' : undefined]].map((r) => (mode !== 'right' && done && r[0] === 'The server gets' ? [r[0], 'nothing', 'good'] : r)) as [string, string, string?][],
      say: KEY_SAY[mode][step],
      note: 'The guard protects the key and not its use. A bad request to the right address still gets through.',
    })} />
}

/** The 3D scenes of the Super-agent pages. Key: the name in {{SCENE:key|caption}}; every key starts with pp_sa_. */
export const SCENES: Record<string, () => ReactNode> = {
  pp_sa_reread: Reread, pp_sa_knee: Knee, pp_sa_morning: Morning, pp_sa_gates: Gates, pp_sa_recall: Recall,
  pp_sa_duplex: Duplex, pp_sa_crash: Crash, pp_sa_tail: Tail, pp_sa_bus: Bus, pp_sa_key: KeyGuard,
}
