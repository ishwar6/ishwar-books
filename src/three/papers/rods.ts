import { CylinderGeometry, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, Vector3, type Color, type Group } from 'three'

const UP = new Vector3(0, 1, 0), m = new Matrix4(), q = new Quaternion(), a = new Vector3(), b = new Vector3(), mid = new Vector3(), s = new Vector3()

/** Straight rods between two points, in one draw call. The paper scenes draw links and paths with them. */
export class Rods {
  mesh: InstancedMesh
  constructor(root: Group, n: number) {
    this.mesh = new InstancedMesh(new CylinderGeometry(1, 1, 1, 8), new MeshStandardMaterial({ roughness: 0.6 }), n)
    this.mesh.frustumCulled = false
    for (let i = 0; i < n; i++) this.hide(i)
    root.add(this.mesh)
  }
  set(i: number, from: number[], to: number[], radius: number, c: Color) {
    a.fromArray(from); b.fromArray(to)
    const long = a.distanceTo(b)
    mid.addVectors(a, b).multiplyScalar(0.5)
    q.setFromUnitVectors(UP, b.sub(a).normalize())
    this.mesh.setMatrixAt(i, m.compose(mid, q, s.set(radius, long, radius)))
    this.mesh.setColorAt(i, c)
    this.mesh.instanceMatrix.needsUpdate = true
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true
  }
  hide(i: number) { this.mesh.setMatrixAt(i, m.makeScale(0, 0, 0)); this.mesh.instanceMatrix.needsUpdate = true }
}
