import { CylinderGeometry, Group, LineBasicMaterial, LineSegments, Mesh, MeshStandardMaterial, IcosahedronGeometry, SphereGeometry, WireframeGeometry, type Color } from 'three'
import { approach } from '../stage'
import { STARTS, strengths } from './v4data'
import { stepper, waits } from './v4kit'

/** What a matrix makes of a ball: three directions with their strengths. Each step of equation 28 changes only the strengths. */
export const createEvenScene = stepper(() => {
  const skin = new Mesh(new SphereGeometry(1, 48, 32), new MeshStandardMaterial({ transparent: true, opacity: 0.42, roughness: 0.5, depthWrite: false }))
  const goal = new LineSegments(new WireframeGeometry(new IcosahedronGeometry(1, 2)), new LineBasicMaterial({ transparent: true, opacity: 0.16 }))
  const rod = new CylinderGeometry(0.017, 0.017, 2, 10), rods = STARTS.map(() => new Mesh(rod, new MeshStandardMaterial({ roughness: 0.4 })))
  rods[0].rotation.z = Math.PI / 2
  rods[2].rotation.x = Math.PI / 2
  const now = [...STARTS], want = [...STARTS], flat = (v: number) => Math.max(0.006, v)
  const paint = (m: Mesh, k: Color) => (m.material as MeshStandardMaterial).color.copy(k)
  return {
    camera: { fov: 30, distance: 4, yaw: -0.6, pitch: 0.34, pitchRange: [-1.2, 1.2], fit: [1.42, 1.3] },
    cells: [[6, 0.5]],
    names: ['', '', ''],
    modes: { mix: waits(10, 0.8), fast: waits(10, 0.8), calm: waits(10, 0.8) },
    first: 'mix',
    speed: 6,
    build(root) { const all = new Group(); all.add(goal, ...rods, skin); root.add(all) },
    place({ c, cells, mode, step, name }) {
      const hue = [c.amber, c.blue, c.green], s = strengths(mode, step)
      s.forEach((v, k) => {
        want[k] = v
        paint(rods[k], hue[k])
        const p = [0, 0, 0]
        for (const side of [0, 1]) { p[k] = side ? -v : v; cells[0].set(k * 2 + side, p[0], p[1], p[2], 0.06, 0.06, 0.06, hue[k]) }
        p[k] = Math.max(v, 0.2)
        name(k, v < 0.01 ? v.toFixed(3) : v.toFixed(2), hue[k], p[0], p[1], p[2], k === 1 ? 0 : k ? -22 : 22, k === 1 ? -18 : 14)
      })
      paint(skin, c.violet)
      ;(goal.material as LineBasicMaterial).color.copy(c.text)
    },
    frame(dt, still) {
      const k = still ? 1 : approach(dt, 6)
      let busy = false
      want.forEach((w, i) => { if (Math.abs(w - now[i]) > 0.0004) { now[i] += (w - now[i]) * k; busy = true } else now[i] = w; rods[i].scale.y = flat(now[i]) })
      skin.scale.set(flat(now[0]), flat(now[1]), flat(now[2]))
      return busy
    },
  }
})
