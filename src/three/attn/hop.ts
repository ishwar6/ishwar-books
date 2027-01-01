import { Vector3 } from 'three'

/** Points of a bow from a to b that rises `lift` above both ends. */
export function hop(a: Vector3, b: Vector3, lift: number, n = 28) {
  return Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n, p = a.clone().lerp(b, t)
    p.y += 4 * lift * t * (1 - t)
    return p
  })
}
/** A place on the way, t from 0 to 1. */
export function along(path: Vector3[], t: number, out: Vector3) {
  const at = Math.min(0.9999, Math.max(0, t)) * (path.length - 1), i = Math.floor(at)
  return out.copy(path[i]).lerp(path[i + 1], at - i)
}
