import graph from '../data/graph.json'
import learning from '../data/learning-paths.json'
import placed from '../generated/topic-positions.json'

export type GroupId = keyof typeof graph.groups
export type Topic = { id: string; label: string; group: GroupId; route: string; blurb: string }
export type Vec3 = [number, number, number]

export const topics = graph.nodes as Topic[]
export const groups = graph.groups as Record<GroupId, { label: string; color: string }>
const indexOf = new Map(topics.map((t, i) => [t.id, i]))
export const edges = graph.edges.map(([a, b]) => [indexOf.get(a)!, indexOf.get(b)!] as const)
export const neighbors = topics.map((_, i) => new Set(edges.flatMap(([a, b]) => (a === i ? [b] : b === i ? [a] : []))))

/** The learning paths, with their stops as places in `topics`. */
export const paths = learning.map((p) => {
  const stops = p.topics.map((id) => indexOf.get(id)!)
  return { ...p, stops, color: groups[topics[stops[0]].group].color }
})

/** `writings/x#part` in the graph file is `/writings/x/#part` on the site. */
export const topicHref = (t: Topic) => {
  const [route, hash] = t.route.split('#')
  return `/${route.replace(/\/$/, '')}/${hash ? `#${hash}` : ''}`
}

/** Worked out by scripts/topic-positions.mjs when the content is built. */
export const positions = placed as Vec3[]

export const START = Math.max(0, topics.findIndex((t) => t.id === 'self-attention'))
/** The turn of the globe that brings a topic to the front, a little above the centre. */
export const facing = ([x, y, z]: Vec3) => ({ yaw: 0.12 - Math.atan2(x, z), pitch: Math.max(-0.7, Math.min(0.7, Math.asin(y / Math.hypot(x, y, z)) * 0.75)) })
/** The camera both the first drawing (SVG) and the live scene use, so one can replace the other unseen. */
export const VIEW = { fov: 32, distance: 4.5, ...facing(positions[START]) }

export const radius = (i: number) => 0.024 + Math.min(0.03, neighbors[i].size * 0.0045)

/** Where a point lands on screen for a turn of the globe: x and y in world units at the globe's centre, and depth. */
export function project([x, y, z]: Vec3, yaw = VIEW.yaw, pitch = VIEW.pitch) {
  const x1 = x * Math.cos(yaw) + z * Math.sin(yaw), z1 = z * Math.cos(yaw) - x * Math.sin(yaw)
  const y2 = y * Math.cos(pitch) - z1 * Math.sin(pitch), z2 = z1 * Math.cos(pitch) + y * Math.sin(pitch)
  const s = VIEW.distance / (VIEW.distance - z2)
  return { x: x1 * s, y: -y2 * s, z: z2, s }
}
