import { ASKS, LAYERS, listOf } from './v41data'
import { stepper, waits } from './v4kit'

const LOW = -0.3, R = 1.16, IN = 0.72, BEADS = 12
/** The layers stand in an open ring, from layer 0 at the front left, clockwise. */
const angle = (l: number) => ((l + 0.5) / LAYERS) * Math.PI * 1.86 + Math.PI * 1.57
const on = (l: number, r: number) => [Math.sin(angle(l)) * -r, Math.cos(angle(l)) * r] as const

/** 40 layers in a ring, and the lists inside it. One layer asks, and beads show the way to its list. */
export const createCabinetsScene = stepper(() => ({
  camera: { fov: 30, distance: 4, yaw: 0, pitch: 0.86, pitchRange: [0.3, 1.5], fit: [1.5, 1.42] },
  cells: [[LAYERS, 0.1], [LAYERS, 0.08], [BEADS, 0.5]],
  names: ['is-focus', 'is-focus', '', ''],
  modes: { own: waits(ASKS.length - 1, 1), shared: waits(ASKS.length - 1, 1.3) },
  first: 'own',
  tour: 1.6,
  speed: 7,
  place({ c, cells, mode, step, dim, name }) {
    const own = mode === 'own', ask = ASKS[Math.min(step, ASKS.length - 1)], src = listOf(ask, own)
    for (let l = 0; l < LAYERS; l++) {
      const [x, z] = on(l, R), list = listOf(l, own), hue = l < 2 ? c.muted : l < 20 ? c.blue : c.violet, h = l === ask ? 0.3 : 0.16
      cells[0].set(l, x, LOW + h / 2, z, 0.1, h, 0.1, l === ask ? c.pink : list === src && !own ? hue : dim(hue, 0.45))
      if (list === l) { const [a, b] = on(l, IN), w = own ? 0.085 : 0.2, t = l >= 20 ? 0.3 : 0.15; cells[1].set(l, a, LOW + t / 2, b, w, t, w, l === src ? c.amber : dim(c.amber, 0.5)) } else cells[1].hide(l)
    }
    const [ax, az] = on(ask, R), [bx, bz] = on(src, IN)
    for (let i = 0; i < BEADS; i++) { const u = (i + 1) / (BEADS + 1); cells[2].set(i, ax + (bx - ax) * u, LOW + 0.12 + Math.sin(Math.PI * u) * (own ? 0.05 : 0.22), az + (bz - az) * u, 0.035, 0.035, 0.035, c.pink) }
    name(0, `layer ${ask}`, c.pink, ax, LOW + 0.3, az, 0, -18)
    if (!own) name(1, `list of layer ${src}`, c.amber, bx, LOW, bz, bx > 0 ? -24 : 24, bz > 0 ? -34 : 22)
    name(2, 'layer 0', c.muted, ...[on(0, R)[0], LOW, on(0, R)[1]] as const, 0, 22)
    if (ask !== 39) name(3, 'layer 39', c.violet, ...[on(39, R)[0], LOW, on(39, R)[1]] as const, 0, 22)
  },
}))
