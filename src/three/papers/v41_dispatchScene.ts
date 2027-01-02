import { FRAMES, places } from './v41data'
import { stepper, waits } from './v4kit'

const NX = 32, NY = 8, P = 0.088, D = 0.17

/** A wall of 256 places, like windows of a house at night. Bright: an answer is being written here. */
export const createDispatchScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: -0.3, pitch: 0.1, pitchRange: [-0.4, 1.2], fit: [1.5, 0.96] },
  cells: [[NX * NY, 0.1]],
  names: ['is-focus'],
  modes: { all: waits(FRAMES - 1, 0.2), batch: waits(FRAMES - 1, 0.2), group: waits(FRAMES - 1, 0.2), any: waits(FRAMES - 1, 0.2) },
  first: 'all',
  tour: 1.4,
  speed: 9,
  place({ c, cells, mode, step, dim, name }) {
    const on = places(mode, step), hue = mode === 'any' ? c.green : c.amber
    on.forEach((yes, i) => cells[0].set(i, ((i % NX) - (NX - 1) / 2) * P, ((NY - 1) / 2 - Math.floor(i / NX)) * D, yes ? 0.05 : 0, P * 0.78, D * 0.8, yes ? 0.14 : 0.03, yes ? hue : dim(c.muted, 0.72)))
    name(0, `${on.filter(Boolean).length} of 256 in use`, hue, 0, (NY / 2) * D, 0, 0, -24)
  },
}))
