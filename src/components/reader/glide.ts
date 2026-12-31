import { prefersStill } from '../useScene'

/** One step of a critically damped spring: starts gently, arrives without overshoot, and accepts a new goal at any time. */
function damp(x: number, goal: number, v: number, time: number, dt: number): [number, number] {
  const w = 2 / time, k = w * dt, e = 1 / (1 + k + 0.48 * k * k + 0.235 * k * k * k)
  const d = x - goal, t = (v + w * d) * dt
  return [goal + (d + t) * e, (v - w * t) * e]
}

/** Moves a scrolling pane to a place. A new goal bends the movement; stop() leaves the pane to the reader's hand. */
export class Glide {
  private frame = 0
  private x = 0; private y = 0; private vx = 0; private vy = 0
  private gx = 0; private gy = 0
  private last = 0
  constructor(private el: HTMLElement) {}

  get moving() { return this.frame !== 0 }
  /** Where the pane will rest. */
  get top() { return this.moving ? this.gy : this.el.scrollTop }

  to(top: number, left = this.el.scrollLeft, instant = false) {
    const el = this.el
    this.gy = Math.min(Math.max(0, top), el.scrollHeight - el.clientHeight)
    this.gx = Math.min(Math.max(0, left), el.scrollWidth - el.clientWidth)
    if (instant || prefersStill()) {
      this.stop()
      el.scrollTo({ top: this.gy, left: this.gx, behavior: 'instant' })
      return
    }
    if (!this.moving) { this.x = el.scrollLeft; this.y = el.scrollTop; this.vx = this.vy = 0; this.last = 0 }
    if (Math.abs(this.gy - this.y) < 1 && Math.abs(this.gx - this.x) < 1) return
    // far away: start one screen before the goal, so the text does not race past
    const d = this.gy - this.y
    if (Math.abs(d) > 2.5 * el.clientHeight) {
      this.y = this.gy - Math.sign(d) * 0.7 * el.clientHeight
      this.vy = 0
      el.animate([{ opacity: 0.15 }, { opacity: 1 }], { duration: 260, easing: 'ease-out' })
    }
    if (!this.frame) this.frame = requestAnimationFrame(this.tick)
  }

  stop() { cancelAnimationFrame(this.frame); this.frame = 0 }

  private tick = (now: number) => {
    const dt = this.last ? Math.min(0.05, (now - this.last) / 1000) : 1 / 60
    this.last = now
    ;[this.y, this.vy] = damp(this.y, this.gy, this.vy, 0.17, dt)
    ;[this.x, this.vx] = damp(this.x, this.gx, this.vx, 0.17, dt)
    const done = Math.abs(this.gy - this.y) < 0.4 && Math.abs(this.gx - this.x) < 0.4
    this.el.scrollTo({ top: done ? this.gy : this.y, left: done ? this.gx : this.x, behavior: 'instant' })
    this.frame = done ? 0 : requestAnimationFrame(this.tick)
  }
}
