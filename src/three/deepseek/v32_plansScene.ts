import { BufferAttribute, BufferGeometry, Color, type MeshStandardMaterial, Points, PointsMaterial, Vector3 } from 'three'
import { ball, paint, tag } from '../optim/kit'
import { DAY2, PLANS } from './v32'
import { chance, player, see } from './v32_kit'

const SIDE = 34, GAP = 0.056, LAYERS = Math.ceil(PLANS / SIDE ** 2), RIGHT = 20_731
const spot = (i: number) => new Vector3((i % SIDE) - (SIDE - 1) / 2, Math.floor(i / SIDE ** 2) - (LAYERS - 1) / 2, (Math.floor(i / SIDE) % SIDE) - (SIDE - 1) / 2).multiplyScalar(GAP)

/** A block of 37,251 tidy plans, one point each. The rules switch points off until one is left. */
export const createPlansScene = player({
  stage: { fov: 30, distance: 5.6, yaw: 0.6, pitch: 0.42, pitchRange: [-0.2, 1.4], fit: [1.55, 1.62] },
  first: 'v1', speed: 3, waits: () => [0.1],
  build({ root }) {
    const shape = new BufferGeometry(), place = new Float32Array(PLANS * 3), hue = new Float32Array(PLANS * 3), luck = new Float32Array(PLANS)
    for (let i = 0; i < PLANS; i++) { new Vector3(chance(i, 7) - 0.5, chance(i, 11) - 0.5, chance(i, 13) - 0.5).multiplyScalar(GAP * 0.8).add(spot(i)).toArray(place, i * 3); luck[i] = chance(i, 41) }
    shape.setAttribute('position', new BufferAttribute(place, 3)).setAttribute('color', new BufferAttribute(hue, 3))
    const cloud = new Points(shape, new PointsMaterial({ size: 0.026, vertexColors: true, transparent: true, opacity: 0.9 })), star = ball(0.055)
    star.position.copy(spot(RIGHT))
    root.add(cloud, star)
    const name = tag('', 'is-focus'), level = [1, 1], want = [1, 1]                  // how bright: plans that pass day 2, and plans that do not
    let on = new Color(), off = new Color()
    const draw = () => {
      const a = off.clone().lerp(on, level[0]), b = off.clone().lerp(on, level[1])
      for (let i = 0; i < PLANS; i++) (luck[i] < DAY2 ? a : b).toArray(hue, i * 3)
      shape.attributes.color.needsUpdate = true
      cloud.material.opacity = 0.34 + 0.56 * level[0]
    }
    return {
      pins: [[name, () => spot(RIGHT), 0, -22]],
      place({ mode, c }) {
        on = c.blue; off = c.muted.clone().lerp(c.bg, 0.55)
        want[0] = mode === 'v3' ? 0 : 1; want[1] = mode === 'v1' ? 1 : 0
        ;(star.material as MeshStandardMaterial).color.copy(c.green); star.visible = mode === 'v3'
        name.textContent = 'the right plan'; see(name, mode === 'v3'); paint(name, c.green)
        draw()
      },
      glide(a) {
        if (level[0] === want[0] && level[1] === want[1]) return false
        for (const i of [0, 1]) level[i] = Math.abs(want[i] - level[i]) < 0.01 ? want[i] : level[i] + (want[i] - level[i]) * a
        draw()
        return true
      },
    }
  },
})
