// Hand-drawn figures for the paper series, in the style of a whiteboard. roughjs draws the wobbly lines (it is already
// in node_modules, because mermaid uses it). The output is plain SVG with classes (sk-l1, sk-f1, sk-t ...), and the
// site's CSS gives the colours, so every figure follows the dark, dim and light themes.
// A figure is 600 units wide and its text is 19.5 or larger, so it can be read on a phone without a sideways scroll.
import { createRequire } from 'node:module'
const rough = createRequire(import.meta.url)('roughjs/bundled/rough.cjs.js')
const gen = rough.generator()
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
const W = 600

/** Colours: 1 blue, 2 orange, 3 green, 4 violet, 0 plain, 'bad' red. */
export class Sketch {
  constructor(height, label) { this.h = height; this.label = label; this.out = []; this.seed = 7 }
  put(shape, cls, extra = '') {
    for (const p of gen.toPaths(shape)) this.out.push(`<path class="${cls}" d="${p.d.replace(/-?\d+\.\d+/g, (n) => String(+(+n).toFixed(1)))}"${extra}/>`)
    return this
  }
  opts(o = {}) { return { roughness: 1.1, bowing: 1.2, seed: this.seed++, stroke: 'x', ...o } }
  line(x1, y1, x2, y2, c = 0, { dash, thick } = {}) {
    return this.put(gen.line(x1, y1, x2, y2, this.opts()), `sk-l${c}${dash ? ' sk-dash' : ''}${thick ? ' sk-thick' : ''}`)
  }
  curve(points, c = 0, o = {}) { return this.put(gen.curve(points, this.opts({ roughness: 0.8 })), `sk-l${c}${o.dash ? ' sk-dash' : ''}${o.thick ? ' sk-thick' : ''}`) }
  head(x, y, angle, c = 0) {
    for (const a of [2.6, -2.6]) this.put(gen.line(x, y, x + 13 * Math.cos(angle + a), y + 13 * Math.sin(angle + a), this.opts({ roughness: 0.6 })), `sk-l${c}`)
    return this
  }
  arrow(x1, y1, x2, y2, c = 0, { bend = 0, dash, thick } = {}) {
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2, d = Math.hypot(x2 - x1, y2 - y1) || 1
    const cx = mx - ((y2 - y1) / d) * bend, cy = my + ((x2 - x1) / d) * bend
    if (bend) this.curve([[x1, y1], [cx, cy], [x2, y2]], c, { dash, thick })
    else this.line(x1, y1, x2, y2, c, { dash, thick })
    return this.head(x2, y2, bend ? Math.atan2(y2 - cy, x2 - cx) + (bend > 0 ? -0.25 : 0.25) * Math.sign(bend) * Math.sign(bend) : Math.atan2(y2 - y1, x2 - x1), c)
  }
  text(x, y, s, { size = 20, c, anchor = 'middle', bold } = {}) {
    this.out.push(`<text class="sk-t${c !== undefined ? ` sk-c${c}` : ''}${bold ? ' sk-b' : ''}" x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}">${esc(s)}</text>`)
    return this
  }
  /** Lines of text around a centre. A line that starts with * is bold, one that starts with ~ is small and quiet. */
  lines(x, cy, lines, { size = 20, c } = {}) {
    const step = size * 1.28, y0 = cy - ((lines.length - 1) * step) / 2 + size * 0.34
    lines.forEach((l, i) => this.text(x, +(y0 + i * step).toFixed(1), l.replace(/^[*~]/, ''), l[0] === '~' ? { size: 19.5, c: 'q' } : { size, bold: l[0] === '*', c }))
    return this
  }
  box(x, y, w, h, c, lines = [], { size, hatch, r = 12, dash } = {}) {
    const d = `M${x + r} ${y}L${x + w - r} ${y}Q${x + w} ${y} ${x + w} ${y + r}L${x + w} ${y + h - r}Q${x + w} ${y + h} ${x + w - r} ${y + h}L${x + r} ${y + h}Q${x} ${y + h} ${x} ${y + h - r}L${x} ${y + r}Q${x} ${y} ${x + r} ${y}Z`
    this.out.push(`<path class="sk-f${c}" d="${d}"/>`)
    if (hatch) this.put(gen.rectangle(x + 3, y + 3, w - 6, h - 6, this.opts({ stroke: 'none', fill: 'x', fillStyle: 'hachure', hachureGap: 9, fillWeight: 1 })), `sk-l${c} sk-hatch`)
    this.put(gen.path(d, this.opts()), `sk-l${c}${dash ? ' sk-dash' : ''}`)
    return this.lines(x + w / 2, y + h / 2, lines, { size })
  }
  shape(points, c) {
    this.out.push(`<path class="sk-f${c}" d="M${points.map((p) => p.join(' ')).join('L')}Z"/>`)
    return this.put(gen.polygon(points, this.opts()), `sk-l${c}`)
  }
  circle(x, y, d, c, s, size = 20) {
    this.out.push(`<circle class="sk-f${c}" cx="${x}" cy="${y}" r="${d / 2}"/>`)
    this.put(gen.circle(x, y, d, this.opts()), `sk-l${c}`)
    return s === undefined ? this : this.text(x, y + size * 0.34, s, { size, bold: true })
  }
  cross(x, y, r = 10) { return this.line(x - r, y - r, x + r, y + r, 'bad', { thick: true }).line(x + r, y - r, x - r, y + r, 'bad', { thick: true }) }
  tick(x, y, r = 10) { return this.line(x - r, y, x - r * 0.25, y + r * 0.8, 3, { thick: true }).line(x - r * 0.25, y + r * 0.8, x + r * 1.2, y - r, 3, { thick: true }) }
  svg() { return `<svg viewBox="0 0 ${W} ${this.h}" role="img" aria-label="${esc(this.label).replace(/"/g, '&quot;')}">${this.out.join('')}</svg>` }
}
