import { Vector3 } from 'three'
import { paint, tag } from '../optim/kit'
import { Cells } from '../infer/cells'
import { dropped, REQUESTS, TALK, type Rule } from './v32'
import { player, see, type Pin } from './v32_kit'

const H = 0.2, FLOOR = -0.92, HERE = -0.25, AWAY = -1.35

/** The text that the model reads, as a pile that grows with each request. Dropped thoughts slide off to the left. */
export const createNotesScene = player({
  stage: { fov: 30, distance: 5.2, yaw: 0.3, pitch: 0.2, pitchRange: [-0.05, 1.1], fit: [1.8, 1.16] },
  first: 'v32', speed: 6, waits: () => [1.5, 1.8, 1.8],
  build({ root }) {
    const slabs = new Cells(root, TALK.length, 0.1), names = TALK.map(([n]) => tag(n)), request = tag('', 'is-focus'), bin = tag('no longer seen', 'is-focus')
    const y = TALK.map(() => FLOOR)
    let top = FLOOR
    return {
      cells: [slabs],
      pins: [...names.map((el, i): Pin => [el, () => new Vector3(HERE + 0.5, y[i], 0.2), 64, 0]), [request, () => new Vector3(HERE, top, 0), 0, -20], [bin, () => new Vector3(AWAY + 0.1, FLOOR, 0.2), 6, 22]],
      place({ mode, step, c }) {
        const hue = { user: c.amber, thought: c.blue, call: c.green, answer: c.violet }
        let n = 0, gone = 0
        TALK.forEach(([, kind, from], i) => {
          const off = dropped(mode as Rule, i, step), here = from <= step && !off
          if (from > step) slabs.hide(i)
          else {
            y[i] = FLOOR + (off ? gone++ : n++) * (H + 0.025) + H / 2
            slabs.set(i, off ? AWAY : HERE, y[i], 0, off ? 0.62 : 0.95, H * 0.92, 0.42, off ? hue[kind].clone().lerp(c.bg, 0.65) : hue[kind])
          }
          see(names[i], here); paint(names[i], hue[kind])
        })
        top = FLOOR + n * (H + 0.025)
        request.textContent = `request ${REQUESTS[step]} reads`
        see(bin, gone > 0); paint(bin, c.muted); paint(request, c.text)
      },
    }
  },
})
