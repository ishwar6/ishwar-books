import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshStandardMaterial, Vector3 } from 'three'

/** A landscape on a grid. `at(u, v)` gives the point for two numbers from 0 to 1; `shade(u, v, y)` gives its colour. */
export class Sheet {
  mesh: Mesh<BufferGeometry, MeshStandardMaterial>
  constructor(private nu: number, private nv: number) {
    const count = (nu + 1) * (nv + 1), index: number[] = []
    for (let i = 0; i < nu; i++) for (let j = 0; j < nv; j++) {
      const a = i * (nv + 1) + j, b = a + nv + 1
      index.push(a, b, b + 1, a, b + 1, a + 1)
    }
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(new Float32Array(count * 3), 3)).setAttribute('color', new BufferAttribute(new Float32Array(count * 3), 3))
    g.setIndex(index)
    this.mesh = new Mesh(g, new MeshStandardMaterial({ vertexColors: true, side: DoubleSide, roughness: 0.75 }))
    this.mesh.frustumCulled = false
  }
  draw(at: (u: number, v: number) => Vector3, shade: (u: number, v: number, y: number) => Color) {
    const { position, color } = this.mesh.geometry.attributes
    let k = 0
    for (let i = 0; i <= this.nu; i++) for (let j = 0; j <= this.nv; j++, k++) {
      const u = i / this.nu, v = j / this.nv, p = at(u, v), c = shade(u, v, p.y)
      position.setXYZ(k, p.x, p.y, p.z)
      color.setXYZ(k, c.r, c.g, c.b)
    }
    position.needsUpdate = color.needsUpdate = true
    this.mesh.geometry.computeVertexNormals()
  }
}
