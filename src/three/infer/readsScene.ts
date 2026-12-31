import { Color, Vector3 } from 'three'
import { Stage, ease } from '../stage'
import { paint, pin, sway, tag, tint, type OptimControls, type OptimOptions } from '../optim/kit'
import { Cells } from './cells'
import { LAYERS } from './numbers'
import { BATCHES, SLOW, stepMs, type Batch } from './part2'

/** `layer`: how many layers are read in this step. `steps`: finished steps since the batch was chosen. */
export interface ReadsStatus { batch: Batch; layer: number; steps: number }
const ACROSS = 13, DEEP = 8, G = 0.13, HIGH = 0.045, SPACE = 0.22, REST = 0.9
/** The weights that a step reads are as large as the notes of 28 conversations, so they get 28 places. */
const WEIGHTS = 28 / DEEP
const LEFT = -((WEIGHTS + ACROSS) * G + SPACE) / 2, NOTES = LEFT + WEIGHTS * G + SPACE
const py = (l: number) => (l - (LAYERS - 1) / 2) * HIGH, ROOF = py(LAYERS - 1) + 0.07
const cx = (n: number) => NOTES + (Math.floor(n / DEEP) + 0.5) * G, cz = (n: number) => ((DEEP - 1) / 2 - (n % DEEP)) * G

/** One decode step reads layer after layer: the weights of the layer once, and the notes of every conversation. */
export function createReadsScene(host: HTMLElement, o: OptimOptions<ReadsStatus>): OptimControls {
  let still = o.still, playing = !still, batch: Batch = still ? '104' : '1', clock = 0, steps = 0, chosen = false, told = ''
  const stage = new Stage(host, { fov: 30, distance: 5.2, yaw: -0.5, pitch: 0.36, pitchRange: [-0.1, 1.3], fit: [1.44, 1.16] }), { root } = stage
  const weights = new Cells(root, LAYERS, 0.03), notes = new Cells(root, ACROSS * DEEP * LAYERS, 0.05), words = new Cells(root, ACROSS * DEEP, 0.14)
  const names = [tag('Weights, read once', 'is-focus'), tag('', 'is-focus'), tag('One new token each', 'is-focus')]
  o.labels.replaceChildren(...names)
  let c = tint(stage)
  const col = new Color(), long = () => batch === 'long', time = () => stepMs(batch) * SLOW
  const order: Batch[] = ['1', '28', '104', 'long']

  function draw() {
    const front = Math.min(1, clock / time()) * LAYERS, over = clock >= time(), { chats } = BATCHES[batch]
    const layer = over ? LAYERS : Math.floor(front), now = `${batch} ${layer} ${steps}`
    for (let l = 0; l < LAYERS; l++) {
      const live = !over && l === layer, read = over || l < layer, dim = (read ? 0.1 : 0.62) + 0.08 * (l % 2)
      weights.set(l, LEFT + (WEIGHTS * G) / 2, py(l), 0, WEIGHTS * G * 0.96, HIGH * 0.84, DEEP * G * 0.97, live ? col.copy(c.amber).lerp(c.text, 0.55) : col.copy(c.amber).lerp(c.bg, dim))
      for (let n = 0; n < ACROSS * DEEP; n++) {
        const i = n * LAYERS + l
        if (n >= chats) { notes.hide(i); continue }
        if (live) col.copy(c.violet).lerp(c.text, 0.55); else col.copy(c.violet).lerp(c.bg, Math.min(0.8, dim + 0.12 * ((long() ? n : n + Math.floor(n / DEEP)) % 2)))
        if (long()) notes.set(i, NOTES + (n + 0.5) * G, py(l), 0, G * 0.86, HIGH * 0.84, DEEP * G * 0.97, col)
        else notes.set(i, cx(n), py(l), cz(n), G * 0.86, HIGH * 0.84, G * 0.86, col)
      }
    }
    // when the last layer is done, every conversation has its next token
    const up = still ? 1 : ease(Math.min(1, (clock - time()) / 0.35))
    for (let n = 0; n < ACROSS * DEEP; n++) {
      if (!over || n >= chats) { words.hide(n); continue }
      words.set(n, long() ? NOTES + (n + 0.5) * G : cx(n), ROOF + 0.09 * up, long() ? 0 : cz(n), G * 0.6, G * 0.6, G * 0.6, c.green)
    }
    names[2].style.opacity = over ? '1' : '0'
    if (now !== told) { told = now; o.onStatus({ batch, layer, steps }) }
  }
  function begin(next = batch) {
    batch = next
    clock = still ? time() + 1 : 0
    steps = still ? 1 : 0
    told = ''
    names[1].textContent = batch === '1' ? 'Notes of one conversation' : `Notes of ${BATCHES[batch].chats} ${long() ? 'long chats' : 'conversations'}`
    draw()
    if (still) [weights, notes, words].forEach((x) => x.jump())
    stage.invalidate()
  }
  const swing = { t: 0 }
  function update(dt: number) {
    let busy = playing || stage.dragging
    if (playing) {
      const was = clock
      clock += dt
      if (was < time() && clock >= time()) steps++
      if (clock >= time() + REST) {
        if (!chosen && steps >= 2) begin(order[(order.indexOf(batch) + 1) % order.length])
        else clock = 0
      }
      draw()
      sway(stage, dt, swing)
    }
    for (const x of [weights, notes, words]) busy = x.move(dt || 1 / 60, 16) || busy
    root.rotation.set(stage.pitch, stage.yaw, 0)
    root.updateMatrixWorld()
    const used = long() ? ACROSS : Math.ceil(BATCHES[batch].chats / DEEP), mid = NOTES + (used * G) / 2
    pin(names[0], stage, new Vector3(LEFT + (WEIGHTS * G) / 2, py(0), (DEEP * G) / 2), 0, 28)
    pin(names[1], stage, new Vector3(batch === '1' ? mid + 0.25 : mid, py(0), (DEEP * G) / 2), 0, batch === '1' || batch === '28' ? 54 : 28)
    pin(names[2], stage, new Vector3(mid, ROOF + 0.1, -(DEEP * G) / 2), 0, -20)
    return busy
  }
  function paintAll() {
    c = tint(stage)
    names.forEach((el, i) => paint(el, [c.amber, c.violet, c.green][i]))
    draw()
    if (still) [weights, notes, words].forEach((x) => x.jump())
  }
  begin()
  stage.start((dt) => update(Math.max(0, dt)), paintAll)
  return {
    again() { begin() },
    choose(mode) { chosen = true; begin(mode as Batch) },
    setPlaying(on) { playing = on; still = o.still && !on; stage.invalidate() },
    dispose() { stage.dispose(); o.labels.replaceChildren() },
  }
}
