// Prints a page as plain text, without drawings and with long code cut short, to write or review its map. Usage: node code/maps/read.mjs content/papers/vit/part-4-results.md [...]
import fs from 'node:fs'
import matter from 'gray-matter'
const TAG = /<\/?(?:a|abbr|b|blockquote|br|button|code|dd|del|details|div|dl|dt|em|figcaption|figure|g|h[1-6]|hr|i|img|kbd|li|mark|ol|p|picture|pre|s|section|small|source|span|strong|sub|summary|sup|table|tbody|td|tfoot|th|thead|tr|u|ul|video)(?:\s[^<>]*)?\/?>/gi
// Code and maths stay as they are: a "<" in them is not a tag.
const prose = (t) => t.replace(/<svg\b([^>]*)>[\s\S]*?<\/svg>/g, (_, a) => { const l = a.match(/aria-label="([^"]*)"/)?.[1]; return l ? `[figure: ${l}]` : '' })
  .replace(/<style[\s\S]*?<\/style>|<script[\s\S]*?<\/script>|<!--[\s\S]*?-->/g, '').split(/(\$\$[\s\S]*?\$\$|`[^`\n]+`)/)
  .map((s, i) => i % 2 ? s : s.replace(TAG, ' ').replace(/!\[([^\]]*)\]\([^)]*\)/g, '[picture: $1]').replace(/\]\([^)]*\)/g, ']').replace(/[ \t]+/g, ' ')).join('')
const short = (b) => { const l = b.trim().split('\n'); return '\n' + (l.length > 9 ? [...l.slice(0, 7), `... ${l.length - 8} more lines of code`, l.at(-1)].join('\n') : l.join('\n')) + '\n' }
export function read(f) {
  const { data, content } = matter(fs.readFileSync(f, 'utf8')), out = []
  let text = [], code = null, mark = ''
  const flush = () => { out.push(prose(text.join('\n'))); text = [] }
  for (const line of content.split('\n')) {
    const fence = line.match(/^[\s>]*(`{3,}|~{3,})/)?.[1]
    if (code) { code.push(line); if (fence && fence[0] === mark[0] && fence.length >= mark.length && /^[\s>]*[`~]+\s*$/.test(line)) { out.push(short(code.join('\n'))); code = null } }
    else if (fence) { flush(); code = [line]; mark = fence }
    else text.push(line)
  }
  if (code) out.push(code.join('\n'))
  flush()
  return `\n===== ${f} =====\n# ${data.title}\n${data.description ?? ''}\n${out.join('\n').replace(/(\n[ >]*){3,}/g, '\n\n')}`
}
if (process.argv[1] === import.meta.filename) for (const f of process.argv.slice(2)) console.log(read(f))
