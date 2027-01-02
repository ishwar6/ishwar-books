import { Color, type Vector3 } from 'three'
import { at, film, mix, part, type Row } from './film'

// ---- Part 1: the residual stream as a road. Lanes are drawn for groups of dimensions.
export const createRoad = film({
  view: { yaw: -0.62, pitch: 0.48 }, modes: ['talk', 'two', 'wipe'], length: 6.4, speed: 16,
  build(f) {
    const road = f.boxes(16, 0.02), gates = f.boxes(3, 0.06), notes = f.boxes(12, 0.2), rods = f.rods(6), names = [f.name(), f.name(), f.name()], say = f.name(true), other = f.name(true)
    const L = 16, X = (l: number) => (l - 7.5) * 0.14, Z = [1.0, 0, -1.0], FLOOR = -0.5
    return (mode, t, c) => {
      const s = Math.max(0, (t - 0.8) / 4.6), z = (k: number) => mix(Z[0], Z[2], Math.min(1, Math.max(0, k)))
      for (let l = 0; l < L; l++) {
        const mine = l >= 2 && l < 5, second = mode === 'two' && l >= 10 && l < 13
        road.set(l, X(l), FLOOR, -0.05, 0.11, 0.03, 2.9, mine ? f.dim(c.amber, 0.55) : second ? f.dim(c.blue, 0.55) : f.dim(c.muted, 0.6))
      }
      const gone = mode === 'wipe' && s > 0.5
      Z.forEach((g, i) => {
        const busy = Math.abs(z(s) - g) < 0.16 && t > 0.5
        gates.set(i, 0, FLOOR + 0.62, g, 2.3, 0.14, 0.14, busy && !(gone && i === 2) ? (mode === 'wipe' && i === 1 ? c.pink : c.text) : f.dim(c.muted, 0.2))
        for (const e of [-1, 1]) rods.line(at(e * 1.12, FLOOR, g), at(e * 1.12, FLOOR + 0.6, g), 0.02, f.dim(c.muted, 0.2))
        names[i](`layer ${i + 1}`, c.text, 1.12, FLOOR + 0.7, g, 10, -12)
      })
      if (t > 0.5) for (let k = 0; k < 3; k++) {
        if (!gone) notes.set(k, X(2 + k), FLOOR + 0.12, z(s), 0.12, 0.16, 0.16, c.amber)
        if (mode === 'two') notes.set(3 + k, X(10 + k), FLOOR + 0.12, z(s * 1.0), 0.12, 0.16, 0.16, c.blue)
      }
      if (t > 0.5 && !gone) say('lanes 1 to 10', c.amber, X(3), FLOOR + 0.2, z(s), -30, 24)
      if (t > 0.5 && mode === 'two') other('lanes 300 to 310', c.blue, X(11), FLOOR + 0.2, z(s), 30, 24)
      const there = s >= 1
      return {
        rows: [
          ['Layer 1 writes in', 'lanes 1 to 10'],
          mode === 'wipe' ? ['Layer 2 writes', gone ? 'the negative' : ' ', 'bad'] : ['Layer 2 changes them', 'no'],
          ['Layer 3 reads', mode === 'wipe' ? (there ? '0: the lanes are free' : ' ') : there ? 'what layer 1 wrote' : ' ', mode === 'wipe' ? 'bad' : 'good'],
        ],
        say: { talk: 'A direct wire, though no wire exists.', two: 'Two talks share the road and do not mix.', wipe: 'Note plus its negative is zero.' }[mode],
      }
    }
  },
})

// ---- Part 2: the toy head. Three tokens with three numbers each.
const XS = [[2, 0, 0], [0, 1, 0], [0, 0, 1]], PAT = [[1, 0, 0], [0.5, 0.5, 0], [0.8, 0.2, 0]], VAL = XS.map((x) => x[0] + x[1]), RES = PAT.map((a) => a.reduce((s, w, j) => s + w * VAL[j], 0))
export const createCarry = film({
  view: { yaw: -0.5, pitch: 0.42 }, modes: ['v', 'a', 'o'], length: 3, speed: 7,
  build(f) {
    const cells = f.boxes(9, 0.08), vals = f.boxes(3, 0.15), res = f.boxes(3, 0.15), rods = f.rods(20), names = [0, 1, 2].map(() => f.name()), tell = [0, 1, 2].map(() => f.name(true))
    const X = (i: number) => (i - 1) * 0.92, LOW = -0.85, h = (v: number) => 0.05 + v * 0.27, Z = (d: number) => 0.3 - d * 0.3
    return (mode, t, c) => {
      XS.forEach((x, i) => {
        x.forEach((v, d) => {
          const got = mode === 'o' && d === 2 && t > 1.4 ? v + RES[i] : v
          cells.set(i * 3 + d, X(i), LOW + h(got) / 2, Z(d), 0.24, h(got), 0.24, d === 2 ? (got !== v ? c.green : c.violet) : f.dim(c.blue, d * 0.3))
        })
        names[i](`token ${i + 1}`, c.text, X(i), LOW, Z(0), 0, 24)
        const up = 0.55
        if (mode === 'v') {
          if (t > 0.9) { vals.set(i, X(i), up, 0.15, 0.24, h(VAL[i]), 0.24, c.amber); tell[i](String(VAL[i]), c.amber, X(i), up + h(VAL[i]) / 2, 0.15, 0, -20) }
          for (const d of [0, 1]) rods.line(at(X(i), LOW + h(x[d]), Z(d)), at(X(i), up - 0.1, 0.15), 0.012, c.amber, part(t, 0.1, 1))
        }
        if (mode === 'a') {
          vals.set(i, X(i), up, 0.9, 0.2, h(VAL[i]), 0.2, f.dim(c.amber, 0.25))
          PAT[i].forEach((w, j) => w && rods.line(at(X(j), up, 0.78), at(X(i), up, -0.35), 0.008 + w * 0.035, c.text, part(t, 0.3, 1.5)))
          if (t > 1.5) { res.set(i, X(i), up, -0.5, 0.24, h(RES[i]), 0.24, c.green); tell[i](RES[i].toFixed(1), c.green, X(i), up + h(RES[i]) / 2, -0.5, 0, -20) }
        }
        if (mode === 'o') {
          res.set(i, X(i), mix(up, LOW + h(XS[i][2]) + 0.12, part(t, 0.3, 1.4)), Z(2), 0.2, t < 1.4 ? h(RES[i]) : 0, 0.2, c.green)
          if (t > 1.5) tell[i](`+${RES[i].toFixed(1)}`, c.green, X(i), LOW + h(XS[i][2] + RES[i]), Z(2), 0, -18)
        }
      })
      const rows: Record<string, Row[]> = {
        v: [['Works on', 'each token alone'], ['Reads', 'numbers 1 and 2'], ['Values', t > 0.9 ? VAL.join(', ') : ' ']],
        a: [['Works', 'between tokens', 'good'], ['Token 3 takes', '0.8 of token 1, 0.2 of token 2'], ['Results', t > 1.5 ? RES.map((r) => r.toFixed(1)).join(', ') : ' ']],
        o: [['Works on', 'each token alone'], ['Writes in', 'number 3'], ['Token 3 had its own value', '0, and gets 1.8', 'good']],
      }
      return { rows: rows[mode], say: { v: 'What each token can send.', a: 'The only step that crosses between tokens.', o: 'The message lands in a new place.' }[mode] }
    }
  },
})

// ---- Part 3: the toy model as a pipeline and as two separate routes
const DIRECT = [0, 1, 0], HEAD = [0.5, 0.5, 0]
export const createRoutes = film({
  view: { yaw: -0.45, pitch: 0.36 }, modes: ['direct', 'head', 'sum'], length: 4, speed: 10,
  build(f) {
    const toks = f.boxes(2, 0.15), head = f.boxes(1, 0.12), bars = f.boxes(6, 0.05), dots = f.balls(3), rods = f.rods(14), nT = [f.name(), f.name()], nH = f.name(true), nL = [0, 1, 2].map(() => f.name()), LOW = -0.6, S = 0.7
    return (mode, t, c) => {
      const A = at(-1.4, LOW, -0.5), B = at(-1.4, LOW, 0.5), M = at(-0.35, LOW + 0.75, -0.5), OUT = at(0.62, LOW, 0), X = (i: number) => 0.85 + i * 0.32
      toks.set(0, A.x, A.y, A.z, 0.22, 0.22, 0.22, c.text); toks.set(1, B.x, B.y, B.z, 0.22, 0.22, 0.22, c.text)
      nT[0]('a', c.text, A.x, A.y, A.z, 0, -24); nT[1]('b', c.text, B.x, B.y, B.z, 0, 24)
      head.set(0, M.x, M.y, M.z, 0.3, 0.3, 0.3, mode === 'direct' ? f.dim(c.amber, 0.7) : c.amber)
      nH('the head', c.amber, M.x, M.y, M.z, 0, -30)
      const d = mode !== 'head', h = mode !== 'direct', k = part(t, 0.4, 2)
      const roads: [Vector3[], Color, boolean][] = [[[B, OUT], c.blue, d], [[A, M, OUT], c.amber, h], [[B, M, OUT], c.amber, h]]
      roads.forEach(([way, hue, on], i) => {
        for (let p = 0; p + 1 < way.length; p++) rods.line(way[p], way[p + 1], on ? 0.022 : 0.007, on ? hue : f.dim(c.muted, 0.5))
        if (!on || t < 0.3 || t > 2.1) return
        const s = k * (way.length - 1), p = Math.min(way.length - 2, Math.floor(s)), q = way[p].clone().lerp(way[p + 1], s - p)
        dots.set(i, q.x, q.y, q.z, 0.15, 0.15, 0.15, hue)
      })
      const full = t > 2, sum = [0, 1, 2].map((i) => (d ? DIRECT[i] : 0) + (h ? HEAD[i] : 0))
      for (let i = 0; i < 3; i++) {
        const x = d && full ? DIRECT[i] * S : 0, y = h && full ? HEAD[i] * S : 0
        if (x) bars.set(i, X(i), LOW + x / 2, 0, 0.2, x, 0.2, c.blue)
        if (y) bars.set(3 + i, X(i), LOW + x + y / 2, 0, 0.2, y, 0.2, c.amber)
        rods.line(at(X(i) - 0.1, LOW, 0), at(X(i) + 0.1, LOW, 0), 0.012, c.muted)
        nL[i](['a', 'b', 'c'][i], c.text, X(i), LOW, 0, 0, 16)
      }
      const show = (v: number[]) => (full ? `(${v.join(', ')})` : ' ')
      return {
        rows: [['Direct path adds', d ? show(DIRECT) : 'not now'], ['Head term adds', h ? show(HEAD) : 'not now'], ['Logits of a, b, c', show(sum), mode === 'sum' ? 'good' : undefined]],
        say: { direct: 'Token b votes alone.', head: 'Half of what a says, half of what b says.', sum: 'The sum is the model, exactly.' }[mode],
      }
    }
  },
})

// ---- Part 4: one head can change the volume, not the song
const VOLUME = { in: 0.5, at: 0.8 }, SONG = [2, 6]
export const createVolume = film({
  view: { yaw: -0.55, pitch: 0.36 }, modes: ['need', 'head'], length: 3, speed: 5,
  build(f) {
    const bars = f.boxes(4, 0.05), rods = f.rods(12), nums = [0, 1, 2, 3].map(() => f.name(true)), rowsN = [f.name(), f.name()], cols = [f.name(), f.name()], LOW = -0.75
    return (mode, t, c) => {
      const need = mode === 'need'
      ;(['in', 'at'] as const).forEach((to, d) => {
        const z = 0.42 - d * 0.95
        SONG.forEach((s, o) => {
          const x = o ? 0.5 : -0.5, v = need ? (d === o ? 1.05 : 0.1) : (VOLUME[to] * s) / 3.6, i = d * 2 + o
          bars.set(i, x, LOW + (t > 0.3 ? v : 0.02) / 2, z, 0.34, t > 0.3 ? v : 0.02, 0.34, need ? (d === o ? c.green : f.dim(c.muted, 0.3)) : o ? c.amber : c.blue)
          if (t > 1) nums[i](need ? (d === o ? 'high' : 'low') : (VOLUME[to] * s).toFixed(1), need ? (d === o ? c.green : c.muted) : o ? c.amber : c.blue, x, LOW + v, z, 0, -18)
        })
        rowsN[d](`keep … ${to}`, c.text, -0.75, LOW, z, -36, 4)
        rods.line(at(-0.75, LOW, z), at(0.75, LOW, z), 0.008, c.muted)
      })
      cols[0]('mind', c.text, -0.5, LOW, 0.62, 0, 20); cols[1]('bay', c.text, 0.5, LOW, 0.62, 0, 20)
      return {
        rows: need
          ? [['After “keep … in”', 'mind, not bay'], ['After “keep … at”', 'bay, not mind'], ['High towers', 'on one diagonal']]
          : [['“in” reads keep with', '0.5'], ['“at” reads keep with', '0.8'], ['bay ÷ mind after “in”', '3.0 ÷ 1.0 = 3'], ['bay ÷ mind after “at”', '4.8 ÷ 1.6 = 3', 'bad']],
        say: need ? 'The favourite must change with the last word.' : 'Louder, but bay wins both times.',
      }
    }
  },
})

// ---- Part 5: two heads that look one token back make one that looks two back
export const createRelay = film({
  view: { yaw: -0.35, pitch: 0.4 }, modes: ['one', 'two'], length: (m) => (m === 'one' ? 3 : 5), speed: 14,
  build(f) {
    const homes = f.boxes(4, 0.08), parcels = f.boxes(4, 0.2), rods = f.rods(60), names = [0, 1, 2, 3].map(() => f.name()), tell = [0, 1, 2, 3].map(() => f.name(true)), X = (i: number) => (i - 1.5) * 0.8, FLOOR = -0.55
    return (mode, t, c) => {
      const hue = [c.amber, c.blue, c.green, c.violet], hops = mode === 'one' ? 1 : 2, back = (i: number, n: number) => Math.max(0, i - n), n = Math.min(hops, Math.floor(Math.max(0, t - 0.4) / 2)), k = n < hops ? part(t, 0.5 + n * 2, 2.3 + n * 2) : 0
      for (let i = 0; i < 4; i++) {
        homes.set(i, X(i), FLOOR, 0, 0.5, 0.1, 0.5, f.dim(c.muted, 0.35))
        names[i](`token ${i + 1}`, c.text, X(i), FLOOR, 0.25, 0, 20)
        // the parcel that arrives at place i comes from the place before it
        const from = back(i, 1), x = k ? mix(X(from), X(i), k) : X(i), lift = k && from !== i ? Math.sin(k * Math.PI) * 0.65 : 0, owner = back(i, n + (k ? 1 : 0))
        parcels.set(i, x, FLOOR + 0.22 + lift, 0, 0.26, 0.26, 0.26, hue[owner])
        if (!k) tell[i](`from ${owner + 1}`, hue[owner], X(i), FLOOR + 0.35, 0, 0, -22)
      }
      const arc = (a: number, b: number, h: number, z: number, hue: Color, r: number, grow: number) => {
        for (let s = 0; s < 16; s++) if (s / 16 < grow) { const p = (u: number) => at(mix(X(a), X(b), u), FLOOR + 0.5 + Math.sin(u * Math.PI) * h, z); rods.line(p(s / 16), p((s + 1) / 16), r, hue) }
      }
      if (t > 2.3) arc(2, 3, 0.42, 0, f.dim(c.text, 0.3), 0.012, 1)
      if (n === 2) { arc(1, 2, 0.42, 0, f.dim(c.text, 0.3), 0.012, 1); arc(1, 3, 0.95, 0, c.blue, 0.02, part(t, 4.4, 4.9)) }
      return {
        rows: [['Heads in a row', String(hops)], ['Token 4 now holds', n === 0 ? 'its own' : n === 1 ? 'news of token 3' : 'news of token 2', n === hops ? 'good' : undefined], ['Seen as one head, it looks', hops === 1 ? 'one token back' : 'two tokens back']],
        say: hops === 1 ? 'One previous-token head.' : 'The pair works like a head nobody stored.',
      }
    }
  },
})

// ---- Part 6: the induction circuit on “Mrs Brindlewick … Mrs Br”
const TEXT = ['Mrs', 'Br', 'indle', 'wick', '…', 'Mrs', 'Br']
export const createInduct = film({
  view: { yaw: -0.25, pitch: 0.34 }, modes: ['note', 'match', 'copy'], length: 3.6, speed: 12,
  build(f) {
    const base = f.boxes(7, 0.1), notes = f.boxes(7, 0.15), rods = f.rods(70), word = f.boxes(1, 0.15), names = TEXT.map(() => f.name()), tell = f.name(true), ask = f.name(true), done = f.name(true)
    const X = (i: number) => (i - 3) * 0.5, LOW = -0.7, MID = -0.05, Z = (i: number) => 0.35 - 0.07 * (i - 3) ** 2
    return (mode, t, c) => {
      const copied = mode === 'note' ? part(t, 0.4, 2.2) : 1, same = (i: number) => i === 1 || i === 6
      TEXT.forEach((w, i) => {
        const hue = same(i) ? c.amber : i === 2 ? c.green : f.dim(c.muted, 0.15)
        base.set(i, X(i), LOW, Z(i), 0.36, 0.2, 0.26, hue)
        names[i](w, c.text, X(i), LOW, Z(i) + 0.13, 0, 22)
        if (!i) return
        const x = mix(X(i - 1), X(i), copied), lit = mode === 'note' ? i === 2 : i === 2 && t > 1.5
        notes.set(i, x, mix(LOW + 0.16, MID, copied), mix(Z(i - 1), Z(i), copied), 0.26, 0.13, 0.05, same(i - 1) ? (lit || mode === 'note' ? c.amber : f.dim(c.amber, 0.3)) : f.dim(c.muted, 0.4))
        rods.line(at(X(i), LOW + 0.1, Z(i)), at(X(i), MID - 0.06, Z(i)), 0.005, f.dim(c.muted, 0.4), copied)
      })
      if (copied > 0.98) tell('note: after “Br”', c.amber, X(2), MID + 0.05, Z(2), mode === 'note' ? 0 : -40, -20)
      const arc = (a: number, b: number, h: number, y: number, hue: Color, r: number, grow: number) => { for (let s = 0; s < 24; s++) if (s / 24 < grow) { const p = (u: number) => at(mix(X(a), X(b), u), y + Math.sin(u * Math.PI) * h, mix(Z(a), Z(b), u)); rods.line(p(s / 24), p((s + 1) / 24), r, hue) } }
      if (mode === 'match') { arc(6, 2, 0.55, MID + 0.1, c.pink, 0.016, part(t, 0.5, 2)); if (t > 0.3) ask('who comes after “Br”?', c.pink, X(5), MID + 0.6, Z(5), 0, -16) }
      if (mode === 'copy') {
        const k = part(t, 0.5, 2.3), p = at(mix(X(2), X(6) + 0.1, k), mix(LOW + 0.25, 0.5, k) + Math.sin(k * Math.PI) * 0.35, mix(Z(2), Z(6), k))
        arc(2, 6, 0.55, MID + 0.1, f.dim(c.pink, 0.4), 0.01, 1)
        word.set(0, p.x, p.y, p.z, 0.36, 0.2, 0.2, c.green)
        if (t > 2.3) done('next: indle', c.green, p.x, p.y, p.z, -14, -24)
      }
      const rows: Record<string, Row[]> = {
        note: [['Works in', 'layer 0'], ['Each place gets', 'the token before it'], ['The note on “indle”', copied > 0.98 ? 'Br' : ' ', 'good']],
        match: [['Works in', 'layer 1, by Q and K'], ['“Br” looks for', 'the note Br'], ['It finds the note on', t > 2 ? 'indle' : ' ', 'good']],
        copy: [['Works in', 'layer 1, by V and O'], ['It carries', 'indle'], ['Chance of “indle”', t > 2.3 ? '0.93' : ' ', 'good']],
      }
      return { rows: rows[mode], say: { note: 'The notes are shifted by one place.', match: 'So the search lands one place later.', copy: 'The pattern goes on as it did before.' }[mode] }
    }
  },
})

// ---- Part 7: five features in two dimensions. Angles of our trained toy models, from the page.
const SETS: Record<string, { angle: (number | null)[]; echo: number[]; kept: number }> = {
  dense: { angle: [0, 90.2, null, null, null], echo: [1, 0, 0, 0, 0], kept: 2 },
  some: { angle: [336.2, 66.8, 156.7, 246.4, null], echo: [1, 0, -1, 0, 0], kept: 4 },
  sparse: { angle: [31.1, 104.5, 175.8, 247.0, 319.1], echo: [1, 0.35, -0.8, -0.8, 0.38], kept: 5 },
}
export const createFeatures = film({
  view: { yaw: -0.35, pitch: 0.72 }, modes: ['dense', 'some', 'sparse'], length: 3, speed: 5,
  build(f) {
    const tips = f.boxes(5, 0.1), heads = f.balls(5), rods = f.rods(80), disc = f.discs(1), one = f.name(true), echo = [f.name(), f.name()], R = 1, FLOOR = -0.4
    const was = [0, 72, 144, 216, 288], long = [0, 0, 0, 0, 0]
    return (mode, t, c) => {
      const s = SETS[mode], hue = [c.amber, c.blue, c.green, c.violet, c.pink], k = part(t, 0, 1)
      disc.set(0, 0, FLOOR - 0.03, 0, 2.3, 0.02, 2.3, f.dim(c.muted, 0.75))
      rods.line(at(-1.15, FLOOR - 0.01, 0), at(1.15, FLOOR - 0.01, 0), 0.005, c.muted); rods.line(at(0, FLOOR - 0.01, -1.15), at(0, FLOOR - 0.01, 1.15), 0.005, c.muted)
      s.angle.forEach((a, i) => {
        if (a !== null) was[i] = a
        long[i] = a === null ? Math.min(long[i], 1 - k) : t >= 1 ? 1 : Math.max(long[i], k)
        const r = Math.max(0.03, long[i] * R), w = (was[i] * Math.PI) / 180, x = Math.cos(w) * r, z = -Math.sin(w) * r
        rods.line(at(0, FLOOR, 0), at(x, FLOOR, z), 0.02, hue[i])
        heads.set(i, x, FLOOR, z, 0.12, 0.12, 0.12, hue[i])
        if (t > 1.4 && a !== null && s.echo[i] > 0) { const h = s.echo[i] * 0.85; tips.set(i, x, FLOOR + h / 2, z, 0.12, h, 0.12, hue[i]) }
      })
      if (t > 1.4) {
        const w = (s.angle[0]! * Math.PI) / 180
        one('this feature is on', c.amber, Math.cos(w), FLOOR + 0.85, -Math.sin(w), -20, -18)
        if (mode === 'sparse') [1, 4].forEach((i, n) => { const a = (s.angle[i]! * Math.PI) / 180; echo[n](`echo ${s.echo[i]}`, hue[i], Math.cos(a), FLOOR + 0.32, -Math.sin(a), 0, -14) })
      }
      return {
        rows: [['Each feature is off', { dense: 'never', some: '70% of the time', sparse: '90% of the time' }[mode]!], ['Features stored', `${s.kept} of 5`, s.kept === 5 ? 'good' : undefined], ['Angles', { dense: '90.2°', some: 'about 90°', sparse: '71° to 73°' }[mode]!], ['Echo in the others', { dense: 'almost none', some: 'cut by the ReLU', sparse: '0.35 and 0.38' }[mode]!]],
        say: { dense: 'Three features are thrown away.', some: 'Opposite pairs share one line.', sparse: 'All five fit, for a little noise.' }[mode],
      }
    }
  },
})
