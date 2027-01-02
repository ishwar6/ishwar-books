import { Color, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, Vector3, type BufferGeometry, type Group } from 'three'
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js'
import { approach } from '../stage'

const m = new Matrix4(), q = new Quaternion(), p = new Vector3(), s = new Vector3()

/** Many boxes, or other bodies of size 1, in one draw call. Set where each one should be; `move` glides it there. */
export class Cells {
  mesh: InstancedMesh
  private now: Float32Array
  private want: Float32Array
  private colour: Color[]
  private goal: Color[]
  constructor(root: Group, private n: number, radius = 0.12, shape?: BufferGeometry) {
    this.mesh = new InstancedMesh(shape ?? new RoundedBoxGeometry(1, 1, 1, 2, radius), new MeshStandardMaterial({ roughness: 0.5 }), n)
    this.mesh.frustumCulled = false
    this.now = new Float32Array(n * 6)
    this.want = new Float32Array(n * 6)
    this.colour = Array.from({ length: n }, () => new Color())
    this.goal = Array.from({ length: n }, () => new Color())
    root.add(this.mesh)
  }
  /** Centre and size. A size of 0 hides the box. */
  set(i: number, x: number, y: number, z: number, w: number, h: number, d: number, c: Color) {
    const o = i * 6
    if (!this.now[o + 3] && w) { this.now.set([x, y, z], o); this.colour[i].copy(c) }   // a new box grows in its own place
    this.want.set([x, y, z, w, h, d], o)
    this.goal[i].copy(c)
  }
  hide(i: number) { this.want.fill(0, i * 6 + 3, i * 6 + 6) }
  /** Puts every box in its place at once. */
  jump() { this.now.set(this.want); this.goal.forEach((c, i) => this.colour[i].copy(c)); this.draw() }
  move(dt: number, speed = 9) {
    const k = approach(dt, speed)
    let busy = false
    for (let i = 0; i < this.now.length; i++) {
      const d = this.want[i] - this.now[i]
      if (Math.abs(d) > 0.0005) { this.now[i] += d * k; busy = true } else this.now[i] = this.want[i]
    }
    for (let i = 0; i < this.n; i++) {
      const a = this.colour[i], b = this.goal[i]
      if (Math.abs(a.r - b.r) + Math.abs(a.g - b.g) + Math.abs(a.b - b.b) > 0.004) { a.lerp(b, k); busy = true } else a.copy(b)
    }
    this.draw()
    return busy
  }
  private draw() {
    for (let i = 0; i < this.n; i++) {
      const o = i * 6, v = this.now
      this.mesh.setMatrixAt(i, m.compose(p.set(v[o], v[o + 1], v[o + 2]), q, s.set(Math.max(1e-4, v[o + 3]), Math.max(1e-4, v[o + 4]), Math.max(1e-4, v[o + 5]))))
      this.mesh.setColorAt(i, this.colour[i])
    }
    this.mesh.instanceMatrix.needsUpdate = true
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true
  }
}
