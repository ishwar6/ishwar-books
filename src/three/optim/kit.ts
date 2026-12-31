import { BufferAttribute, BufferGeometry, Color, DoubleSide, Mesh, MeshBasicMaterial, MeshStandardMaterial, SphereGeometry, Vector3 } from 'three'
import type { SceneControls, Stage } from '../stage'

/** `once`: play to the end and rest there. `first`: the mode to begin with. */
export interface OptimOptions<S> { labels: HTMLElement; still: boolean; once?: boolean; first?: string; onStatus(s: S): void }
export interface OptimControls extends SceneControls { again(): void; choose(mode: string): void }

export const tint = (stage: Stage) => ({ ...stage.palette, amber: new Color(stage.palette.light ? '#c96a00' : '#ffb84d'), pink: new Color(stage.palette.light ? '#b42370' : '#ff9ecf') })

/** `still` is for people who prefer less motion: a scene then shows its finished state at once. */

/** A name that follows a point of the scene. */
export function tag(text: string, className = '') {
  const el = document.createElement('span')
  el.className = `tg-label ${className}`
  el.textContent = text
  return el
}
export function pin(el: HTMLElement, stage: Stage, local: Vector3, dx = 0, dy = 0) {
  const p = stage.toScreen(local.clone().applyMatrix4(stage.root.matrixWorld)), half = el.offsetWidth / 2 + 6
  const x = Math.min(stage.width - half, Math.max(half, p.x + dx)), y = Math.min(stage.height - 14, Math.max(14, p.y + dy))
  el.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`
  return { x, y, half }
}
export const paint = (el: HTMLElement, c: Color) => el.style.setProperty('--c', `#${c.getHexString()}`)

const SIDES = 6
/** A line with thickness through every point. `show(n)` draws only its first n pieces. */
export class Trail {
  mesh: Mesh<BufferGeometry, MeshBasicMaterial>
  constructor(points: Vector3[], radius: number) {
    const pos = new Float32Array(points.length * SIDES * 3), index: number[] = [], a = new Vector3(), b = new Vector3(), along = new Vector3()
    points.forEach((p, i) => {
      along.copy(points[Math.min(points.length - 1, i + 1)]).sub(points[Math.max(0, i - 1)])
      if (along.lengthSq() < 1e-12) along.set(1, 0, 0)
      along.normalize()
      a.set(0, 1, 0)
      if (Math.abs(along.y) > 0.9) a.set(1, 0, 0)
      b.crossVectors(along, a).normalize()
      a.crossVectors(b, along)
      for (let s = 0; s < SIDES; s++) {
        const t = (s / SIDES) * Math.PI * 2, c = Math.cos(t) * radius, d = Math.sin(t) * radius
        pos.set([p.x + a.x * c + b.x * d, p.y + a.y * c + b.y * d, p.z + a.z * c + b.z * d], (i * SIDES + s) * 3)
        if (i < points.length - 1) { const u = i * SIDES + s, v = i * SIDES + ((s + 1) % SIDES); index.push(u, u + SIDES, v, v, u + SIDES, v + SIDES) }
      }
    })
    const g = new BufferGeometry().setAttribute('position', new BufferAttribute(pos, 3))
    g.setIndex(index)
    this.mesh = new Mesh(g, new MeshBasicMaterial({ side: DoubleSide }))
    this.mesh.frustumCulled = false
  }
  show(pieces: number) { this.mesh.geometry.setDrawRange(0, Math.max(0, Math.floor(pieces)) * SIDES * 6) }
  dispose() { this.mesh.removeFromParent(); this.mesh.geometry.dispose(); this.mesh.material.dispose() }
}

export function ball(radius: number) {
  const m = new Mesh(new SphereGeometry(radius, 24, 16), new MeshStandardMaterial({ roughness: 0.35 }))
  return m
}
/** Slow sway, so depth stays readable without anyone turning the scene. */
export function sway(stage: Stage, dt: number, clock: { t: number }, size = 0.06) {
  if (stage.dragging || stage.sinceTouch < 2) return
  clock.t += dt
  stage.yaw += Math.cos(clock.t * 0.3) * dt * size
}
