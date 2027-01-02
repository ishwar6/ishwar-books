import { at, film, mix, part, type Row } from './film'

// ---- Background: the whole answer of the first YOLO is one block of numbers
export const createYolo = film({
  view: { yaw: -0.6, pitch: 0.32 }, modes: ['block', 'cell', 'parts'], length: 2.6, speed: 6,
  build(f) {
    const cells = f.boxes(147, 0.03), D = 0.2, LONG = [0.25, 0.25, 1.0], one = f.name(true), names = [f.name(), f.name(), f.name()]
    return (mode, t, c) => {
      const hue = [c.amber, c.pink, c.blue], pulled = mode !== 'block' && t > 0.3, wide = mode === 'parts' && t > 0.3
      for (let r = 0; r < 7; r++) for (let k = 0; k < 7; k++) {
        const mine = r === 2 && k === 4
        let z = 0.75
        LONG.forEach((l, p) => {
          const out = mine && pulled, x = (k - 3) * D - (pulled ? 0.45 : 0), y = (3 - r) * D
          const gap = wide && out ? p * 0.18 - 0.18 : 0
          cells.set((r * 7 + k) * 3 + p, out ? 0.9 : x, out ? 0.15 : y, z - l / 2 - gap, out ? 0.24 : D * 0.88, out ? 0.24 : D * 0.88, l * 0.97, pulled && !mine ? f.dim(hue[p], 0.6) : hue[p])
          if (wide && out) names[p](['box 1: 5', 'box 2: 5', 'classes: 20'][p], hue[p], 0.9, 0.15, z - l / 2 - gap, [-4, 20, 6][p], [32, -32, 34][p])
          z -= l
        })
      }
      if (pulled && !wide) one('one cell: 30 numbers', c.text, 0.9, 0.15, 0.5, -20, -34)
      if (!pulled) one('7 × 7 × 30', c.text, 0, 0.7, 0, 0, -24)
      const rows: Record<string, Row[]> = {
        block: [['Cells over the picture', '7 × 7 = 49'], ['Numbers in each cell', '30'], ['The whole answer', '1,470 numbers', 'good']],
        cell: [['This cell looks at', 'one part of the picture'], ['It gives', '2 boxes and 1 class list'], ['Numbers', '2 × 5 + 20 = 30', 'good']],
        parts: [['One box', 'x, y, width, height, confidence'], ['Two boxes', '2 × 5 = 10 numbers'], ['Class list', '20 numbers, fixed', 'bad']],
      }
      return { rows: rows[mode], say: { block: 'One pass gives the block.', cell: 'Every cell answers in the same way.', parts: 'A type outside the list has no number.' }[mode] }
    }
  },
})

// ---- Part 1: one heavy pass, shared by many clicks
const ENC = 3069, DEC = 17.5
export const perPrompt = (k: number) => ENC / k + DEC
export const createOnce = film({
  view: { yaw: -0.55, pitch: 0.42 }, modes: ['k1', 'k10', 'k100'], length: 3, speed: 4,
  build(f) {
    const enc = f.boxes(100, 0.03), dec = f.boxes(100, 0.03), name = f.name(true), A = 1.7 / ENC, LOW = -0.8
    return (mode, t, c) => {
      const k = Number(mode.slice(1)), cols = k === 1 ? 1 : k === 10 ? 5 : 10, rows = k / cols, cut = t > 1 ? k : 1, D = 0.2
      for (let i = 0; i < k; i++) {
        const x = (i % cols - (cols - 1) / 2) * D * (k === 10 ? 1.3 : 1), z = (Math.floor(i / cols) - (rows - 1) / 2) * D * (k === 10 ? 1.6 : 1), h = (ENC / k) * A, d = Math.max(DEC * A, 0.012)
        if (cut === 1 && k > 1) enc.set(i, 0, LOW + (i + 0.5) * h, 0, D * 0.9, h, D * 0.9, c.blue)
        else { enc.set(i, x, LOW + h / 2, z, D * 0.9, h, D * 0.9, c.blue); dec.set(i, x, LOW + h + d / 2 + 0.004, z, D * 0.9, d, D * 0.9, c.amber) }
      }
      if (cut === k) name(`each click: ${Math.round(perPrompt(k)).toLocaleString('en-US')} ms`, c.text, 0, LOW + (ENC / k) * A + 0.05, k === 100 ? -0.9 : k === 10 ? -0.2 : 0, 0, -26)
      return {
        rows: [['Clicks on this picture', String(k)], ['Share of the encoder (blue)', `${k === 1 ? '3,069' : (ENC / k).toFixed(1)} ms`], ['Decoder (amber)', '17.5 ms'], ['Time for each click', `${Math.round(perPrompt(k)).toLocaleString('en-US')} ms`, k === 100 ? 'good' : k === 1 ? 'bad' : undefined]],
        say: { k1: 'The first click pays for everything.', k10: 'The same block, cut in ten.', k100: 'Near the floor of 17.5 ms.' }[mode],
      }
    }
  },
})

// ---- Part 2: one click goes through three masks
const AREA = [2347, 12024, 50290], PLUS = 50567, MINUS = 2379
export const createNested = film({
  view: { yaw: -0.4, pitch: 0.42 }, modes: ['click', 'plus', 'minus'], length: 2.8, speed: 5,
  build(f) {
    const discs = f.discs(3), dots = f.balls(2), rods = f.rods(4), names = [f.name(), f.name(), f.name()], second = f.name(true), R = (a: number) => Math.sqrt(a / AREA[2]) * 2.1
    return (mode, t, c) => {
      const Y = [0.72, 0.05, -0.62], hue = [c.amber, c.green, c.blue], keep = mode === 'click' ? [0, 1, 2] : mode === 'plus' ? [2] : [0], said = ['tail', 'tail and back leg', 'whole cat']
      AREA.forEach((a, i) => {
        const on = keep.includes(i) || t < 0.9, show = mode !== 'click' || t > 0.4 + i * 0.5, area = mode === 'plus' && i === 2 ? PLUS : mode === 'minus' && i === 0 ? MINUS : a
        if (show && on) { discs.set(i, 0.55 - R(a) * 0.38, Y[i], 0, R(area), 0.045, R(area), hue[i]); if (t > 0.9 || mode === 'click') names[i](`${said[i]}: ${area.toLocaleString('en-US')}`, hue[i], 0.55 - R(a) * 0.38, Y[i], R(a) / 2, i === 0 ? -66 : 0, i === 0 ? 2 : 14) }
      })
      dots.set(0, 0.55, 1.02, 0, 0.11, 0.11, 0.11, c.text)
      rods.line(at(0.55, 1.02, 0), at(0.55, -0.66, 0), 0.012, c.text)
      if (mode !== 'click') { const hue2 = mode === 'plus' ? c.green : c.pink; dots.set(1, -0.45, 1.02, 0, 0.11, 0.11, 0.11, hue2); rods.line(at(-0.45, 1.02, 0), at(-0.45, -0.66, 0), 0.012, hue2); second(mode === 'plus' ? 'and here' : 'not here', hue2, -0.45, 1.02, 0, 0, -22) }
      return {
        rows: [['Points', mode === 'click' ? 'one, on the tail' : mode === 'plus' ? 'tail, and the body too' : 'tail, but not the body'], ['Masks that fit', mode === 'click' ? '3' : '1', mode === 'click' ? undefined : 'good'], ['Pixels', mode === 'click' ? '2,347 to 50,290' : (mode === 'plus' ? PLUS : MINUS).toLocaleString('en-US')]],
        say: { click: 'One point, three honest answers.', plus: 'The second point asks for the whole cat.', minus: 'The second point leaves only the tail.' }[mode],
      }
    }
  },
})

// ---- Part 3: the same pixels, two cards. Three heights are measured, every other pixel of a region gets the same height.
const NX = 22, NZ = 15, LOGIT = { ear: [33.97, -22.51, -35.86], cat: [9.9, 4.14, -10.85] }
/** 0 ear, 1 body, 2 blanket, on a simple cat shape */
export const region = (x: number, z: number) => (Math.hypot(x - 5, z - 3) < 1.9 ? 0 : Math.hypot((x - 7) / 1.1, z - 6) < 3.2 || Math.hypot((x - 13) / 1.9, z - 8.5) < 3.3 ? 1 : 2)
export const createCard = film({
  view: { yaw: -0.4, pitch: 0.6 }, modes: ['ear', 'cat'], length: 2.8, speed: 5,
  build(f) {
    const px = f.boxes(NX * NZ, 0.05), sea = f.boxes(1, 0.01), names = [f.name(true), f.name(true), f.name(true)], zero = f.name(), D = 0.14
    return (mode, t, c) => {
      const l = LOGIT[mode as 'ear' | 'cat'], up = t > 0.7, H = (v: number) => v * 0.017, X = (x: number) => (x - (NX - 1) / 2) * D, Z = (z: number) => (z - (NZ - 1) / 2) * D
      for (let z = 0; z < NZ; z++) for (let x = 0; x < NX; x++) {
        const r = region(x, z), v = up ? H(l[r]) : 0, inside = up && v > 0
        px.set(z * NX + x, X(x), v, Z(z), D * 0.9, 0.07, D * 0.9, inside ? c.amber : f.dim([c.violet, c.blue, c.muted][r], up ? 0.45 : 0.15))
      }
      sea.set(0, 0, 0, Z(NZ - 1) + 0.16, NX * D, 0.012, 0.04, c.text)
      const spots = [[5, 3], [14, 9], [18, 2]]
      if (up) spots.forEach(([x, z], r) => names[r](`${['ear', 'body', 'blanket'][r]} ${l[r] > 0 ? '+' : '\u2212'}${Math.abs(l[r]).toFixed(2)}`, l[r] > 0 ? c.amber : c.muted, X(x), H(l[r]), Z(z), 0, -26))
      zero('zero level', c.text, X(NX - 1), 0, Z(NZ - 1) + 0.16, -20, 18)
      return {
        rows: [['Card from the', mode === 'ear' ? 'ear mask token' : 'cat mask token'], ['Pixel descriptions', 'the same for both', 'good'], ['Ear, body, blanket', up ? (mode === 'ear' ? 'in, out, out' : 'in, in, out') : ' ']],
        say: mode === 'ear' ? 'This card only matches ear pixels.' : 'A new card, and the whole cat rises.',
      }
    }
  },
})

// ---- Part 4: the same row of ten pixels, cut at three heights
const ROW = [-4, -1.5, -0.6, 0.3, 1.8, 3.2, 2.5, 0.9, -0.4, -2], CUT: Record<string, number> = { zero: 0, high: 1, low: -1 }
export const above = (cut: number) => ROW.filter((v) => v > cut).length
export const createCut = film({
  view: { yaw: -0.28, pitch: 0.16 }, modes: ['zero', 'high', 'low'], length: 2.6, speed: 7,
  build(f) {
    const bars = f.boxes(20, 0.06), sheet = f.boxes(1, 0.01), name = f.name(true), nums = ROW.map(() => f.name()), S = 0.2, X = (i: number) => (i - 4.5) * 0.3, LOW = -4.2
    return (mode, t, c) => {
      const cut = CUT[mode], y = mix(3.9, cut, part(t, 0.2, 1.4)) * S, cutNow = y / S
      ROW.forEach((v, i) => {
        const inside = v > cutNow
        bars.set(i, X(i), ((v + LOW) / 2) * S, 0, 0.22, (v - LOW) * S, 0.3, inside ? c.blue : f.dim(c.muted, 0.35))
        if (inside) bars.set(10 + i, X(i), ((v + cutNow) / 2) * S, 0, 0.24, (v - cutNow) * S, 0.32, v > 1 ? c.green : c.amber)
        nums[i](v.toFixed(1).replace('-', '\u2212'), c.text, X(i), LOW * S, 0.15, 0, 14)
      })
      sheet.set(0, 0, y, 0, 3.2, 0.014, 0.75, c.pink)
      name(`cut at ${cut > 0 ? '+1' : cut < 0 ? '\u22121' : '0'}`, c.pink, -1.35, y, 0.3, 0, -20)
      const end = t > 1.4
      return {
        rows: [['Pixels above the cut', end ? String(above(cut)) : ' ', 'good'], ['Sure pixels, above +1', String(above(1))], ['Pixels above \u22121', String(above(-1))], ['Stability', `3 ÷ 7 = ${(above(1) / above(-1)).toFixed(3)}`, 'bad']],
        say: { zero: 'The mask itself has five pixels.', high: 'A little higher, and only three stay.', low: 'A little lower, and there are seven.' }[mode],
      }
    }
  },
})

// ---- Part 5: walk inland from the shore
export const inland = (r: number, k: number) => Math.min(r, 4 - r, k, 6 - k) + 1
export const createCenter = film({
  view: { yaw: -0.5, pitch: 0.58 }, modes: ['one', 'two', 'three'], length: 2.2, speed: 7,
  build(f) {
    const land = f.boxes(35, 0.06), sea = f.boxes(1, 0.02), pinned = f.balls(1), rods = f.rods(1), name = f.name(true), D = 0.33
    return (mode, t, c) => {
      const level = { one: 1, two: 2, three: 3 }[mode]!
      sea.set(0, 0, -0.42, 0, 2.9, 0.03, 2.2, f.dim(c.blue, 0.5))
      let n = 0
      for (let r = 0; r < 5; r++) for (let k = 0; k < 7; k++) {
        const d = Math.min(level, inland(r, k)), h = d * 0.24
        if (inland(r, k) >= level) n++
        land.set(r * 7 + k, (k - 3) * D, -0.4 + h / 2, (r - 2) * D, D * 0.94, h, D * 0.94, d === level && inland(r, k) >= level ? c.amber : f.dim(c.green, 0.5 - d * 0.12))
      }
      if (level === 3 && t > 0.9) { const y = -0.4 + 0.72; pinned.set(0, -D, y + 0.42, 0, 0.17, 0.17, 0.17, c.pink); rods.line(at(-D, y, 0), at(-D, y + 0.4, 0), 0.016, c.pink); name('click here', c.pink, -D, y + 0.42, 0, 0, -24) }
      return {
        rows: [['Steps from the shore', level === 3 ? '3' : `${level} or more`], ['Pixels that are so far in', String(n)], ['Size of the mask', '5 × 7 = 35 pixels']],
        say: { one: 'Every pixel of the mask is land.', two: 'The outer ring falls behind.', three: 'The first of the deepest pixels gets the click.' }[mode],
      }
    }
  },
})

// ---- Part 6: a video with and without a memory
export const createMemory = film({
  view: { yaw: -0.75, pitch: 0.28 }, modes: ['sam', 'sam2'], length: 8, speed: 14,
  build(f) {
    const plates = f.boxes(7, 0.03), glass = Object.assign(plates.mesh.material, { transparent: true, opacity: 0.32, depthWrite: false }), things = f.balls(7), marks = f.balls(7), bank = f.boxes(4, 0.06), rods = f.rods(12), now = f.name(true), store = f.name(true), KEEP = 3
    return (mode, t, c) => {
      glass.opacity = f.stage.palette.light ? 0.4 : 0.32
      const memory = mode === 'sam2', n = Math.min(7, Math.floor(t / 1.1) + 1), X = (i: number) => -1.25 + i * 0.4, spot = (i: number) => ({ y: 0.42 + Math.sin(i * 0.9) * 0.2, z: -0.2 + Math.cos(i * 0.7) * 0.22 })
      for (let i = 0; i < n; i++) {
        const s = spot(i), last = i === n - 1
        plates.set(i, X(i), 0.4, 0, 0.03, 0.85, 1.05, f.dim(last ? c.text : c.muted, last ? 0.55 : 0.6))
        things.set(i, X(i) + 0.05, s.y, s.z, 0.2, 0.2, 0.2, c.green)
        if (!memory || i === 0) marks.set(i, X(i) + 0.1, s.y + 0.18, s.z, 0.11, 0.11, 0.11, c.pink)
      }
      const recent = Array.from({ length: Math.min(KEEP, n - 1) }, (_, k) => n - 2 - k).filter((i) => i > 0)
      if (memory) {
        const slots = [0, ...recent]
        slots.forEach((i, k) => {
          if (n === 1) return
          const p = at(-0.75 + k * 0.5, -0.7, 0.35), s = spot(i)
          bank.set(k, p.x, p.y, p.z, 0.34, 0.24, 0.34, k ? c.blue : c.pink)
          rods.line(at(X(i) + 0.05, s.y - 0.1, s.z), p, 0.006, k ? f.dim(c.blue, 0.3) : f.dim(c.pink, 0.3))
          rods.line(p, at(X(n - 1), 0, 0.2), 0.012, k ? c.blue : c.pink)
        })
        if (n > 1) store('memory', c.blue, 0, -0.82, 0.5, 0, 20)
      }
      now(`frame ${n}`, c.text, X(n - 1), 0.85, 0, 0, -22)
      return {
        rows: [['Frames seen', `${n} of 7`], ['Clicks from a person', memory ? '1' : String(n), memory ? 'good' : 'bad'], ['The model remembers', memory ? 'click, last frames' : 'nothing', memory ? 'good' : 'bad']],
        say: memory ? 'Each new frame first asks the memory.' : 'Every frame is a new, unknown picture.',
      }
    }
  },
})
