import { areaIds, levelOf, topics, topicsIn, type AreaId } from '../../components/map/plan'

export type Vec3 = [number, number, number]
export type Box = { x: number; y: number; w: number; h: number }

/** Height of one step of "read this first". */
const STEP = 0.66
/** Areas with many links between them are neighbours. The first one, which most others need, is the centre. */
const RING: AreaId[] = ['training', 'interp', 'pretrain', 'vision', 'retrieval', 'agents', 'inference', 'hardware']
const CENTRE: AreaId = 'attention'
const WIDE = 4.1, DEEP = 3.1

const radiusOf = (area: AreaId) => 0.2 + 0.25 * Math.sqrt(topicsIn(area).length)

/** Each area is a round plate on the floor: x, z and radius. */
export const plates = (() => {
  const gap = (Math.PI * 2 - RING.reduce((s, a) => s + (radiusOf(a) * 2) / 3.6, 0)) / RING.length
  const out = { [CENTRE]: { x: 0, z: 0, r: radiusOf(CENTRE) } } as Record<AreaId, { x: number; z: number; r: number }>
  let angle = -2.5
  for (const area of RING) {
    const r = radiusOf(area), half = r / 3.6
    angle += half + gap / 2
    out[area] = { x: Math.cos(angle) * WIDE, z: Math.sin(angle) * DEEP, r }
    angle += half + gap / 2
  }
  return out
})()

/** A topic stands above the plate of its area. The more it needs, the higher it stands. */
export const positions: Vec3[] = (() => {
  const at = new Map<string, Vec3>()
  for (const area of areaIds) {
    const { x, z, r } = plates[area], list = topicsIn(area)
    list.forEach((t, i) => {
      const a = i * 2.39996 + 0.6, d = (r - 0.16) * Math.sqrt((i + 0.4) / list.length)
      at.set(t.id, [x + Math.cos(a) * d, levelOf(t) * STEP, z + Math.sin(a) * d])
    })
  }
  return topics.map((t) => at.get(t.id)!)
})()

export const FLOOR = -0.22

/** A point after the turn of the map (yaw) and its tilt (pitch), in world units. */
export function turn([x, y, z]: Vec3, yaw: number, pitch: number): Vec3 {
  const x1 = x * Math.cos(yaw) + z * Math.sin(yaw), z1 = z * Math.cos(yaw) - x * Math.sin(yaw)
  return [x1, y * Math.cos(pitch) - z1 * Math.sin(pitch), z1 * Math.cos(pitch) + y * Math.sin(pitch)]
}
export function turnBack([x, y, z]: Vec3, yaw: number, pitch: number): Vec3 {
  const y1 = y * Math.cos(pitch) + z * Math.sin(pitch), z1 = z * Math.cos(pitch) - y * Math.sin(pitch)
  return [x * Math.cos(yaw) - z1 * Math.sin(yaw), y1, z1 * Math.cos(yaw) + x * Math.sin(yaw)]
}

const hits = (a: Box, b: Box, gap = 3) => Math.abs(a.x - b.x) < (a.w + b.w) / 2 + gap && Math.abs(a.y - b.y) < (a.h + b.h) / 2 + gap

export type Label = { x: number; y: number; w: number; h: number; /** distance from the point to the edge of the label */ off: number; last?: number; floor?: boolean }
/** Where each label goes, best ones first: beside its point, or nowhere when every place is taken. */
export function placeLabels(labels: Label[], taken: Box[], width: number, height: number): (Box & { spot: number } | null)[] {
  return labels.map((l) => {
    const dx = l.w / 2 + l.off, dy = l.h / 2 + l.off
    const spots: [number, number][] = l.floor
      ? [[0, 0], [0, 22], [0, -22], [-dx * 0.6, 12], [dx * 0.6, 12], [-dx * 0.6, -18], [dx * 0.6, -18], [0, 44], [0, -44], [-dx, 0], [dx, 0], [-dx, 34], [dx, 34], [-dx, -40], [dx, -40], [0, -66]]
      : [[dx, 0], [-dx, 0], [0, -dy], [0, dy], [dx * 0.8, -dy], [-dx * 0.8, -dy], [dx * 0.8, dy], [-dx * 0.8, dy]]
    const order = spots.map((_, i) => i)
    if (l.last !== undefined) order.sort((a, b) => Number(b === l.last) - Number(a === l.last))   // a label that still fits stays where it is
    for (const spot of order) {
      let x = l.x + spots[spot][0]
      const y = l.y + spots[spot][1]
      if (l.floor) x = Math.min(width - l.w / 2 - 6, Math.max(l.w / 2 + 6, x))
      const box = { x, y, w: l.w, h: l.h }
      if (x - l.w / 2 < 4 || x + l.w / 2 > width - 4 || y - l.h / 2 < 4 || y + l.h / 2 > height - 4) continue
      if (taken.some((t) => hits(t, box))) continue
      taken.push(box)
      return { ...box, spot }
    }
    return null
  })
}
