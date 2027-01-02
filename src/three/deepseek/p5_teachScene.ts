import { BufferAttribute, BufferGeometry, DoubleSide, Mesh, MeshStandardMaterial, Vector3 } from 'three'
import { ball, paint, tag, Trail } from '../optim/kit'
import { far, LEARN, TARGET } from './p_sums'
import { player } from './v32_kit'

const CORNER = [new Vector3(-1.25, 0, 0.85), new Vector3(1.25, 0, 0.85), new Vector3(0, 0, -1.15)], N = 36
const point = (q: number[], lift = 0) => {
  const s = q.map((v) => Math.max(0.012, v)), t = s[0] + s[1] + s[2], v = new Vector3()
  q.forEach((w, i) => v.addScaledVector(CORNER[i], w))
  return v.setY(-0.55 + (1 - Math.exp(-1.3 * far(s.map((w) => w / t)))) * 1.25 + lift)
}
/** Every point of the triangle is one way to share 1 between three tokens. The height is the distance from the teacher's shares. */
export const createTeachScene = player({
  stage: { fov: 30, distance: 6, yaw: 0.3, pitch: 0.62, pitchRange: [0.1, 1.4], fit: [1.8, 1.3] },
  first: 'n0', live: true, waits: (m) => [m === 'n0' ? 0.5 : 1.8],
  build({ root }) {
    const pos: number[] = [], index: number[] = [], id = (i: number, j: number) => (i * (2 * N + 3 - i)) / 2 + j
    for (let i = 0; i <= N; i++) for (let j = 0; j <= N - i; j++) {
      pos.push(...point([i / N, j / N, (N - i - j) / N]).toArray())
      if (i + j < N) index.push(id(i, j), id(i + 1, j), id(i, j + 1))
      if (i + j < N - 1) index.push(id(i + 1, j), id(i + 1, j + 1), id(i, j + 1))
    }
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(pos), 3))
    g.setIndex(index); g.computeVertexNormals()
    const sheet = new Mesh(g, new MeshStandardMaterial({ side: DoubleSide, roughness: 0.6, transparent: true, opacity: 0.8 }))
    const wires = [0.2, 0.4, 0.6, 0.8].flatMap((v) => [0, 1].map((axis) => new Trail(Array.from({ length: 31 }, (_, i) => { const u = ((1 - v) * i) / 30, r = 1 - v - u; return point(axis ? [u, v, r] : [v, u, r], 0.006) }), 0.004)))
    const path = new Trail(LEARN.map((q) => point(q, 0.05)), 0.014), me = ball(0.065), goal = ball(0.05)
    root.add(sheet, ...wires.map((w) => w.mesh), path.mesh, me, goal)
    goal.position.copy(point(TARGET, 0.02))
    const names = ['token 1', 'token 2', 'token 3'].map((t) => tag(t)), teacher = tag('teacher', 'is-focus')
    return {
      pins: [[names[0], () => point([1, 0, 0]), -34, 0], [names[1], () => point([0, 1, 0]), 6, 26], [names[2], () => point([0, 0, 1]), 0, -18], [teacher, () => goal.position, 0, 24]],
      place({ mode, k, c }) {
        const walked = Number(mode.slice(1)) * k, i = Math.min(LEARN.length - 2, Math.floor(walked)), u = walked - i
        me.position.copy(point(LEARN[i].map((v, n) => v + (LEARN[i + 1][n] - v) * u), 0.06))
        path.show(walked)
        sheet.material.color.copy(c.blue); wires.forEach((w) => w.mesh.material.color.copy(c.blue).lerp(c.text, 0.35))
        path.mesh.material.color.copy(c.amber); me.material.color.copy(c.amber); goal.material.color.copy(c.green)
        names.forEach((n) => paint(n, c.muted)); paint(teacher, c.green)
      },
    }
  },
})
