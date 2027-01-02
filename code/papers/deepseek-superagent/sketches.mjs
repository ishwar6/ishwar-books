// Whiteboard sketches of the whole series. Usage: node code/papers/deepseek-superagent/sketches.mjs   (writes results/sketches_<part>.json)
import fs from 'node:fs'
import { Sketch } from '../sketch.mjs'
const F = {}
const draw = (key, h, label, f) => { const s = new Sketch(h, label); f(s); (F[key.match(/^rk(\w)_/)[1]] ??= {})[key] = s.svg() }
/** A small person: head and body. */
const person = (s, x, y, c = 0) => s.circle(x, y, 34, c).curve([[x - 26, y + 52], [x, y + 20], [x + 26, y + 52]], c)
/** A pile of sheets, the newest on top. */
const pile = (s, x, y, n, colours) => { for (let i = 0; i < n; i++) s.box(x + (i % 2) * 5, y - i * 17, 96, 13, colours[i % colours.length], [], { r: 3 }) }

// ---- Background
draw('rkb_loop', 380, 'A circle of three steps: the model thinks, a program does it, the model looks at the result. On the right, a growing pile of sheets: the history, read again in every round.', (s) => {
  s.box(120, 20, 140, 58, 1, ['*think'])
  s.box(216, 190, 140, 58, 2, ['*do']).box(20, 190, 140, 58, 3, ['*look'])
  s.arrow(236, 84, 282, 184, 0, { bend: -14, thick: true }).arrow(210, 226, 166, 226, 0, { thick: true }).arrow(88, 184, 138, 84, 0, { bend: -14, thick: true })
  s.text(190, 140, 'round and round', { size: 20, c: 'q' })
  pile(s, 440, 236, 9, [0, 1, 2, 3]); s.text(490, 84, 'the history', { size: 21, bold: true })
  s.arrow(430, 110, 270, 52, 4, { dash: true }); s.text(490, 280, '+1 sheet', { size: 20 }).text(490, 306, 'each round', { size: 20 })
  s.text(300, 356, 'Simple loop: each round reads the whole pile.', { size: 21, c: 4, bold: true })
})
draw('rkb_ideas', 430, 'Five old ideas of computers and what they become in a Super-agent: fast and slow path, sort messages. Cache, choose what the model sees. Speculative execution, fix before asked. Storage apart from compute, survive a closed laptop. Watchdog, a guard outside.', (s) => {
  s.text(140, 32, 'in a computer', { size: 22, bold: true }).text(450, 32, 'in a Super-agent', { size: 22, bold: true })
  const rows = [['fast and slow path', 'sort the messages', 1], ['cache', 'choose what it sees', 2], ['guess and start early', 'fix before anybody asks', 3], ['storage apart', 'survive a closed laptop', 4], ['watchdog', 'a guard outside', 'bad']]
  rows.forEach(([a, b, c], i) => { const y = 54 + i * 74; s.box(14, y, 236, 52, 0, [a]).arrow(258, y + 26, 314, y + 26, c, { thick: true }).box(322, y, 266, 52, c, [b]) })
})

// ---- Part 1
draw('rk1_switch', 400, 'Alice in the middle, five windows around her. Every window has a line to her. Three of them show a question mark and wait.', (s) => {
  const W = [[20, 24, 'fonts', 0], [236, 24, 'the bug', 1], [452, 24, 'waits: ?', 2], [60, 284, 'waits: ?', 2], [410, 284, 'waits: ?', 2]]
  for (const [x, y, t, c] of W) s.box(x, y, 128, 76, c, [t])
  person(s, 300, 176, 4); s.text(300, 262, 'Alice', { size: 21, bold: true, c: 4 })
  s.line(150, 100, 268, 168, 0).line(300, 104, 300, 152, 1, { thick: true }).line(452, 100, 332, 168, 0).line(184, 284, 266, 214, 0).line(412, 284, 334, 214, 0)
  s.text(300, 390, 'The agents are quick. Alice can answer only one.', { size: 21, bold: true })
})
draw('rk1_walls', 330, 'Three walls. It blocks: Part 5 takes it down. It mixes tasks: Parts 2 to 4. It stops with the laptop: Part 6.', (s) => {
  const W = [['it blocks', 'nobody gets', 'an answer', 'Part 5', 1], ['it mixes', 'two tasks in', 'one pile', 'Parts 2 to 4', 2], ['it stops', 'the laptop', 'sleeps', 'Part 6', 4]]
  W.forEach(([t, a, b, p, c], i) => { const x = 14 + i * 198
    s.box(x, 20, 176, 170, c, [], { r: 4 })
    s.line(x, 91, x + 176, 91, c)
    s.box(x + 18, 36, 140, 42, 0, [`*${t}`], { size: 21 }).box(x + 18, 104, 140, 68, 0, [a, b], { size: 20 })
    s.arrow(x + 88, 244, x + 88, 200, 3, { thick: true }).text(x + 88, 272, p, { size: 21, bold: true, c: 3 }) })
  s.text(300, 316, 'Each wall falls in another part.', { size: 20 })
})

// ---- Part 2
draw('rk2_three', 400, 'Three designs. One session: a single tall mixed pile. One session for each message: loose sheets that do not know each other. Router and Workers: a desk in front and three rooms behind it.', (s) => {
  s.text(92, 30, 'one session', { size: 21, bold: true }); pile(s, 44, 250, 11, [1, 2, 3]); s.lines(94, 312, ['knows all,', 'one at a time'])
  s.text(292, 30, 'one for each', { size: 21, bold: true })
  for (const [x, y, c] of [[210, 60, 1], [306, 78, 2], [222, 136, 3], [310, 158, 1], [232, 214, 2]]) s.box(x, y, 66, 46, c, ['?'])
  s.lines(292, 312, ['all at once,', 'nobody knows all'])
  s.text(494, 30, 'two levels', { size: 21, bold: true }); s.box(428, 60, 136, 50, 4, ['*Router'])
  ;[1, 2, 3].forEach((c, i) => { const x = 408 + i * 62; s.arrow(496, 114, x + 26, 164, c).box(x, 170, 52, 86, c, [`W${i + 1}`]) })
  s.lines(494, 312, ['one memory,', 'many hands'], { c: 3 })
  s.cross(94, 370, 11).cross(292, 370, 11).tick(494, 370, 12)
})
draw('rk2_rooms', 330, 'A Worker behind a door, with a cloud of tries, logs and errors. Only one short line leaves the room, goes to the Router and becomes one sentence in the chat.', (s) => {
  s.box(14, 22, 250, 216, 1, [], { r: 6 }); s.text(138, 54, 'room of Worker 3', { size: 21, bold: true })
  for (const [x, y, t] of [[72, 96, 'try 1'], [190, 90, 'error'], [88, 140, 'log, log, log'], [200, 176, 'try 7'], [80, 196, '40 files']]) s.text(x, y, t, { size: 20, c: 'q' })
  s.arrow(268, 130, 326, 130, 3, { thick: true }).box(332, 96, 112, 68, 4, ['*Router'])
  s.text(298, 84, '1 line', { size: 20, c: 3 })
  s.arrow(448, 130, 490, 130, 3, { thick: true }).box(496, 84, 92, 92, 0, ['chat:', '"Fixed."'])
  s.text(300, 296, 'The noise stays in. One short report comes out.', { size: 21, bold: true })
})

// ---- Part 3
draw('rk3_gate', 400, 'Three letters. At gate one, code looks only at the envelope and stops the lunch letter. At gate two, a model opens the letter and stays silent about praise. Only the bug report goes on.', (s) => {
  const L = [['lunch?', 0], ['nice UI', 2], ['blank page', 3]]
  L.forEach(([t, c], i) => { const y = 56 + i * 92; s.box(10, y, 128, 60, c, [t], { r: 4 }).line(12, y + 2, 74, y + 20, c).line(136, y + 2, 74, y + 20, c) })
  s.box(214, 40, 30, 274, 1, [], { r: 4, hatch: true }).box(398, 40, 30, 274, 4, [], { r: 4, hatch: true })
  s.text(229, 28, 'gate 1: code', { size: 21, bold: true, c: 1 }).text(430, 28, 'gate 2: model', { size: 21, bold: true, c: 4 })
  s.arrow(146, 86, 204, 86, 0).cross(188, 112, 9)
  s.arrow(146, 178, 388, 178, 2).cross(372, 206, 9)
  s.arrow(146, 270, 470, 270, 3, { thick: true }).box(478, 236, 112, 66, 3, ['*work!'])
  s.text(229, 350, 'reads the envelope', { size: 20, c: 1 }).text(450, 350, 'reads the letter', { size: 20, c: 4 })
  s.text(300, 388, 'Cheap question first, costly question last.', { size: 20, bold: true })
})
draw('rk3_mail', 330, 'The first letter goes to the Router, and the Router opens a room for the task. Later letters of the same Thread go along a direct line to the Worker that follows it.', (s) => {
  s.box(14, 40, 130, 60, 0, ['1st letter']).arrow(150, 70, 232, 70, 0, { dash: true }).box(240, 36, 124, 68, 4, ['*Router'])
  s.arrow(370, 76, 462, 150, 0, { dash: true }); s.text(468, 92, 'opens a room', { size: 20, c: 'q' })
  s.box(440, 158, 148, 88, 1, ['*Worker', 'follows it'])
  ;[0, 1, 2].forEach((i) => s.box(14 + i * 12, 176 + i * 12, 116, 48, 1, i === 2 ? ['2nd, 3rd'] : [], { r: 5 }))
  s.arrow(162, 212, 432, 206, 1, { thick: true }); s.text(292, 192, 'straight to the room', { size: 20, c: 1, bold: true })
  s.text(300, 310, 'A list says who follows what. No model is asked.', { size: 20 })
})

// ---- Part 4
draw('rk4_desk', 380, 'A small desk with a few sheets: the message, its neighbours, and a slip that says where the rest is. Below it, a large archive with many boxes.', (s) => {
  s.text(300, 30, 'the desk: the window', { size: 22, bold: true, c: 1 })
  s.box(60, 44, 480, 104, 1, [], { r: 6 }); s.line(90, 148, 90, 190, 1, { thick: true }).line(510, 148, 510, 190, 1, { thick: true })
  s.box(82, 60, 142, 70, 2, ['*message 42']).box(238, 60, 126, 70, 0, ['neighbours']).box(378, 60, 144, 70, 3, ['slip: rest', 'is in box 08'], { dash: true })
  s.arrow(450, 136, 420, 226, 3, { dash: true })
  for (let r = 0; r < 2; r++) for (let k = 0; k < 10; k++) { const on = r === 0 && k === 7; s.box(20 + k * 56, 232 + r * 52, 50, 44, on ? 3 : 0, on ? ['08'] : [], { r: 3 }) }
  s.text(300, 364, 'the archive: everything that ever happened', { size: 21, bold: true })
})
draw('rk4_hops', 300, 'Four cards in a row, joined by arrows: message 42, Thread 08, Worker 03, Thread 15 with the pull request. Each card names the next.', (s) => {
  const C = [['message', '42', 2], ['Thread', '08', 1], ['Worker', '03', 4], ['Thread', '15', 1]]
  C.forEach(([a, b, c], i) => { const x = 10 + i * 152; s.box(x, 50, 122, 104, c, [a, `*${b}`], { size: 22 }); if (i < 3) s.arrow(x + 126, 102, x + 148, 102, 0, { thick: true }) })
  s.lines(71, 192, ['Alice asks', 'for a fix']).lines(223, 192, ['the talk', 'about it']).lines(375, 192, ['who', 'worked on it']).lines(523, 192, ['the', 'pull request'])
  s.text(300, 272, 'Each card names the next card.', { size: 21, bold: true })
})

// ---- Part 5
draw('rk5_ahead', 350, 'Two time lines. Above: the report comes, somebody asks later, then the work starts and people wait. Below: the work starts with the report and is ready when somebody asks.', (s) => {
  s.text(14, 34, 'start when asked', { size: 21, bold: true, anchor: 'start' }); s.line(14, 104, 298, 104, 0).line(502, 104, 586, 104, 0)
  s.circle(40, 104, 22, 2).circle(286, 104, 22, 4).box(300, 76, 200, 56, 'bad', ['work: people wait'])
  s.text(50, 74, 'report', { size: 20, c: 2 }).text(262, 74, 'asks', { size: 20, c: 4 })
  s.text(14, 204, 'start at once', { size: 21, bold: true, anchor: 'start' }); s.line(14, 274, 52, 274, 0).line(518, 274, 586, 274, 0)
  s.circle(40, 274, 22, 2).box(54, 246, 200, 56, 3, ['work, in silence']).circle(286, 274, 22, 4).text(286, 244, 'asks', { size: 20, c: 4 })
  s.arrow(300, 274, 350, 274, 3, { thick: true }).box(356, 250, 160, 48, 3, ['*here it is'])
  s.text(300, 338, 'Not needed in the end? Throw it away.', { size: 20, c: 'q' })
})
draw('rk5_oven', 350, 'Left: a cook stands in front of the oven and a guest waits with a question. Right: the oven has a timer, and the cook talks with the guest.', (s) => {
  const oven = (x) => s.box(x, 92, 88, 108, 2, [], { r: 5 }).box(x + 14, 128, 60, 52, 0, [], { r: 4 })
  s.text(142, 34, 'run(): wait', { size: 22, bold: true, c: 'bad' }); oven(18); person(s, 148, 128, 1); s.arrow(124, 134, 110, 134, 1)
  person(s, 246, 128, 0); s.text(246, 92, '?', { size: 30, bold: true, c: 'bad' }); s.text(142, 242, 'the guest waits', { size: 20 })
  s.line(300, 20, 300, 260, 0, { dash: true })
  s.text(452, 34, 'start(): go on', { size: 22, bold: true, c: 3 }); oven(322); s.circle(366, 72, 34, 3, '6')
  person(s, 468, 128, 1); person(s, 556, 128, 0); s.arrow(490, 118, 530, 118, 3).arrow(530, 140, 490, 140, 3); s.text(452, 242, 'they talk', { size: 20 })
  s.text(300, 296, 'The cake is ready at the same time.', { size: 21, bold: true }).text(300, 328, 'Only the guest is happier.', { size: 20 })
})

// ---- Part 6
draw('rk6_house', 400, 'Above a dashed line, a cloud with the loop and a database. Below it, three machines with a small helper each. One laptop sleeps, and its line is dashed.', (s) => {
  s.box(30, 20, 540, 116, 1, [], { r: 40 }); s.box(70, 44, 190, 68, 4, ['*the loop', 'only thinks']).box(340, 44, 190, 68, 2, ['*database', 'keeps all']).arrow(266, 70, 334, 70, 0).arrow(334, 92, 266, 92, 0)
  s.line(10, 172, 590, 172, 0, { dash: true }); s.text(66, 162, 'thinking', { size: 20, c: 'q' }).text(54, 196, 'hands', { size: 20, c: 'q' })
  const M = [['office PC', 3], ['cloud PC', 3], ['laptop', 0]]
  M.forEach(([t, c], i) => { const x = 22 + i * 196; s.box(x, 250, 164, 76, c, [`*${t}`, i === 2 ? 'asleep' : 'daemon'], { dash: i === 2 }); s.arrow(165 + i * 8, 116, x + 82, 244, c, { dash: i === 2, thick: i < 2 }) })
  s.text(300, 372, 'Only the jobs for the sleeping laptop wait.', { size: 21, bold: true })
})
draw('rk6_guard', 340, 'Two guards look at a Worker that runs in a circle. The first asks: alive? and hears yes. The second asks: what is new? and hears nothing.', (s) => {
  s.curve([[300, 60], [356, 92], [340, 156], [272, 160], [244, 104], [290, 62]], 2, { thick: true }).head(296, 60, -0.5, 2); s.text(300, 116, 'Worker', { size: 20, bold: true, c: 2 }).text(300, 200, 'the same try, again', { size: 20, c: 'q' })
  person(s, 60, 84, 0); s.box(10, 160, 150, 56, 0, ['"Alive?"']).arrow(166, 150, 232, 130, 0); s.text(85, 250, '"Yes, very busy!"', { size: 20 }).cross(85, 282, 11)
  person(s, 540, 84, 3); s.box(440, 160, 150, 56, 3, ['"What is new?"']).arrow(434, 150, 368, 130, 3); s.text(515, 250, '"... nothing."', { size: 20 }).tick(515, 282, 12)
  s.text(300, 328, 'The question makes the guard.', { size: 21, bold: true })
})

// ---- Part 7
draw('rk7_choice', 330, 'Left: a prompt is a sign in front of two open doors, delegate or do it myself. Right: an architecture has one door only, to a Worker.', (s) => {
  s.text(142, 32, 'a prompt asks', { size: 22, bold: true, c: 2 }); s.box(56, 48, 176, 52, 2, ['please delegate'])
  s.arrow(120, 106, 78, 158, 3).arrow(168, 106, 212, 158, 'bad'); s.box(16, 166, 118, 84, 3, ['delegate', '*4 runs']).box(154, 166, 118, 84, 'bad', ['do it alone', '*1 run'])
  s.line(300, 20, 300, 260, 0, { dash: true })
  s.text(454, 32, 'a design decides', { size: 22, bold: true, c: 3 }); s.box(366, 48, 176, 52, 4, ['*Router']).arrow(454, 106, 454, 158, 3, { thick: true }).box(366, 166, 176, 84, 3, ['Worker', '*always'])
  s.text(300, 304, 'The Router is not built to do the work.', { size: 21, bold: true })
})
draw('rk7_tail', 300, 'One hundred tasks as a row of 20 blocks, sorted by time. The last four blocks belong to the bad run. The middle stands in a good block, the p95 in a bad one.', (s) => {
  for (let i = 0; i < 20; i++) { const bad = i > 15, h = bad ? 70 + (i - 15) * 18 : 26 + i * 1.4; s.box(14 + i * 29, 200 - h, 24, h, bad ? 'bad' : 3, [], { r: 3, hatch: bad }) }
  s.arrow(304, 110, 304, 158, 0, { thick: true }).text(304, 98, 'the middle: p50', { size: 20, bold: true }); s.arrow(556, 32, 556, 52, 'bad', { thick: true }).text(546, 24, 'p95', { size: 20, bold: true, c: 'bad' })
  s.text(230, 236, '4 good runs', { size: 21, c: 3, bold: true }).text(534, 236, '1 bad run', { size: 21, c: 'bad', bold: true })
  s.text(300, 282, 'The middle hardly moves. The p95 jumps.', { size: 21 })
})

// ---- Part 8
draw('rk8_bus', 350, 'Left: three taxis, one passenger each. Right: one bus with three passengers that takes only a little longer.', (s) => {
  const car = (x, y, c, n, w) => { s.box(x, y, w, 46, c, [], { r: 10 }).circle(x + 22, y + 50, 20, 0).circle(x + w - 22, y + 50, 20, 0); for (let i = 0; i < n; i++) s.circle(x + 26 + i * 40, y + 22, 24, 2) }
  s.text(130, 32, 'one by one', { size: 22, bold: true, c: 'bad' }); [0, 1, 2].forEach((i) => { car(20, 50 + i * 76, 'bad', 1, 100); s.text(186, 82 + i * 76, '2.5 s', { size: 21 }) })
  s.line(264, 20, 264, 290, 0, { dash: true })
  s.text(430, 32, 'in a group', { size: 22, bold: true, c: 3 }); car(336, 104, 3, 3, 150); s.text(430, 200, 'about 4 s for all', { size: 21 }).text(430, 236, '1.4 s of work each', { size: 21, c: 3, bold: true })
  s.text(300, 332, 'The busier the stop, the fuller the bus.', { size: 21, bold: true })
})
draw('rk8_balance', 330, 'A circle of two boxes: a larger group makes a longer call, a longer call lets more messages arrive. They settle at one size.', (s) => {
  s.box(20, 90, 210, 88, 1, ['*larger group', 'longer call']).box(370, 90, 210, 88, 2, ['*longer call', 'more arrive'])
  s.arrow(200, 84, 400, 84, 1, { bend: -44, thick: true }).arrow(400, 184, 200, 184, 2, { bend: -44, thick: true })
  s.text(300, 128, 'balance:', { size: 21, bold: true, c: 3 }).text(300, 156, '2.4', { size: 24, bold: true, c: 3 })
  s.text(300, 292, 'Group size = what arrives during one call.', { size: 21, bold: true })
})

// ---- Part 9
draw('rk9_open', 390, 'In the middle, what works today: a small team that trusts each other. Four roads lead away and end: growth and memory, people in the middle, walls between groups, safety.', (s) => {
  s.box(196, 144, 208, 92, 3, ['*works today:', 'one small team', 'that trusts'], { size: 20 })
  const R = [[10, 20, 'grow, and', 'remember a year', 1, 190, 140, 150, 104], [392, 20, 'let people step', 'in halfway', 2, 410, 140, 450, 104], [10, 286, 'walls between', 'groups', 4, 190, 240, 150, 280], [392, 286, 'safety', 'against strangers', 'bad', 410, 240, 450, 280]]
  for (const [x, y, a, b, c, x1, y1, x2, y2] of R) s.box(x, y, 198, 78, c, [a, b], { dash: true }).arrow(x1, y1, x2, y2, c, { dash: true })
})
draw('rk9_key', 360, 'The agent holds a ticket. A guard at the door changes it into the real key for the right address. For a wrong address, the guard says no.', (s) => {
  s.box(14, 60, 150, 150, 1, ['*agent', 'has only', 'a ticket'])
  s.arrow(170, 134, 228, 134, 1, { thick: true }).box(160, 80, 76, 34, 2, ['ticket'], { r: 4, size: 19.5 })
  person(s, 290, 104, 4); s.text(290, 190, 'guard', { size: 21, bold: true, c: 4 }).text(290, 218, 'has the key', { size: 20 })
  s.arrow(330, 110, 430, 74, 3, { thick: true }).box(438, 40, 150, 66, 3, ['right address', '*real key'])
  s.arrow(330, 150, 430, 196, 'bad').box(438, 168, 150, 66, 'bad', ['wrong address', '*no'])
  s.line(290, 20, 290, 74, 4, { dash: true }).line(290, 234, 290, 276, 4, { dash: true })
  s.text(300, 326, 'Away from this guard, the ticket opens nothing.', { size: 21, bold: true })
})
for (const [p, f] of Object.entries(F)) fs.writeFileSync(new URL(`./results/sketches_${p}.json`, import.meta.url), JSON.stringify(f, null, 1))
console.log(Object.values(F).reduce((n, f) => n + Object.keys(f).length, 0), 'sketches')
