import { CircleGeometry, ConeGeometry, CylinderGeometry, DoubleSide, Group, Mesh, MeshBasicMaterial, MeshStandardMaterial, type BufferGeometry } from 'three'

/** Parts for the RoPE scenes. Text runs upward, and a pair (x1, x2) lies flat: x1 to the right, x2 away from the reader. Seen from above, turns go counter-clockwise. */
export function turnKit(made: BufferGeometry[]) {
  const rod = new CylinderGeometry(1, 1, 1, 12), tip = new ConeGeometry(1, 1, 18)
  made.push(rod, tip)
  /** A flat arrow from the pole outward. Turn it with `g.rotation.y`. */
  function arrow(long: number, thick: number) {
    const g = new Group(), m = new MeshStandardMaterial({ roughness: 0.45, transparent: true }), a = new Mesh(rod, m), b = new Mesh(tip, m), head = Math.min(long * 0.4, thick * 6.5)
    a.rotation.z = b.rotation.z = -Math.PI / 2
    a.scale.set(thick, long - head, thick)
    a.position.x = (long - head) / 2
    b.scale.set(thick * 2.7, head, thick * 2.7)
    b.position.x = long - head / 2
    g.add(a, b)
    return { g, m }
  }
  function bar(thick: number, long: number) {
    const m = new Mesh(rod, new MeshStandardMaterial({ roughness: 0.6 }))
    m.scale.set(thick, long, thick)
    return m
  }
  /** A flat slice of a circle. `set(start, size)` in radians; a negative size goes clockwise. */
  function slice(radius: number, opacity: number) {
    const m = new Mesh<BufferGeometry, MeshBasicMaterial>(new CircleGeometry(radius, 2), new MeshBasicMaterial({ transparent: true, opacity, side: DoubleSide, depthWrite: false }))
    m.rotation.x = -Math.PI / 2
    let shown = NaN
    return {
      m,
      set(start: number, size: number) {
        m.rotation.z = size < 0 ? start + size : start
        if (Math.abs(Math.abs(size) - shown) < 0.002) return
        shown = Math.abs(size)
        m.geometry.dispose()
        m.geometry = new CircleGeometry(radius, 64, 0, Math.max(0.002, Math.min(2 * Math.PI, shown)))
      },
    }
  }
  return { arrow, bar, slice }
}
