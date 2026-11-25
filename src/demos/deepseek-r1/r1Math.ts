/* The maths of the DeepSeek-R1 demo, ported line by line from our Python package code/papers/deepseek-r1/minir1/:
   template.py (Table 1), rewards.py (the accuracy and format rules of §2.2.2), grpo.py (Eq. 1 to 3), and the pass@k
   and cons@k functions of ../r1_part7_passk.py. code/papers/deepseek-r1/demo/check_browser.mjs compares every
   function here with Python on saved cases.
   Python's re and str work on Unicode, so the regular expressions use Unicode classes: \w is [\p{L}\p{N}_],
   \d is \p{Nd}, \s and str.strip() use Python's own whitespace set. Exact rationals (Python's Fraction) use BigInt. */

/* ---------------- Table 1: the template ---------------- */

export const TEMPLATE =
  'A conversation between User and Assistant. The user asks a question, and the Assistant solves it. ' +
  'The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. ' +
  'The reasoning process and answer are enclosed within <think> </think> and <answer> </answer> tags, ' +
  'respectively, i.e., <think> reasoning process here </think> <answer> answer here </answer>. ' +
  'User: {prompt}. Assistant:'
/** Our one addition: the prompt ends with the opening tag, so a 0.5B model starts inside <think>. */
export const PREFILL = ' <think>'

// Python's str.isspace() set (bidi WS, B, S and category Zs); JavaScript's \s differs at \x1c-\x1f, \x85 and ﻿.
const WS = '\\t\\n\\v\\f\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000'
const S = `[${WS}]`
const D = '\\p{Nd}'
const W = '[\\p{L}\\p{N}_]'
const STRIP = new RegExp(`^${S}+|${S}+$`, 'gu')

/** Python's str.strip() with no argument. */
export const pyStrip = (s: string) => s.replace(STRIP, '')

export function makePrompt(question: string): string {
  return TEMPLATE.replace('{prompt}', pyStrip(question).replace(/\.+$/, '')) + PREFILL
}

/* ---------------- exact rationals (Python's Fraction) ---------------- */

export type Q = { n: bigint; d: bigint }
const gcd = (a: bigint, b: bigint): bigint => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a }
export function q(n: bigint, d: bigint = 1n): Q {
  if (d === 0n) throw new Error('ZeroDivisionError')
  if (d < 0n) { n = -n; d = -d }
  const g = gcd(n, d) || 1n
  return { n: n / g, d: d / g }
}
export const qEq = (a: Q, b: Q) => a.n === b.n && a.d === b.d
export const qDiv = (a: Q, b: Q) => q(a.n * b.d, a.d * b.n)
export function qStr(a: Q): string { return a.d === 1n ? String(a.n) : `${a.n}/${a.d}` }
export function qNum(a: Q): number { return Number(a.n) / Number(a.d) }

/** Any Unicode decimal digit to its value (0 to 9): Nd digits come in runs of ten, from 0 to 9. */
function digitValue(ch: string): number {
  if (ch >= '0' && ch <= '9') return ch.charCodeAt(0) - 48
  const cp = ch.codePointAt(0)!
  let k = 0
  while (k < 9 && /\p{Nd}/u.test(String.fromCodePoint(cp - k - 1))) k++
  return k % 10
}
const asciiDigits = (s: string) => Array.from(s).map((c) => (/\p{Nd}/u.test(c) ? String(digitValue(c)) : c)).join('')

/** Fraction('12'), Fraction('-3.75'), Fraction('7/4'), Fraction('1e3'): Python's string form of Fraction. */
export function fractionFromString(text: string): Q {
  const m = new RegExp(`^${S}*([-+]?)(?=${D}|\\.${D})(${D}*|${D}+(?:_${D}+)*)(?:(?:${S}*/${S}*(${D}+(?:_${D}+)*))?|` +
    `(?:\\.(${D}*|${D}+(?:_${D}+)*))?(?:[eE]([-+]?${D}+(?:_${D}+)*))?)${S}*$`, 'u').exec(text)
  if (!m) throw new Error(`ValueError: Invalid literal for Fraction: ${JSON.stringify(text)}`)
  const [, sign, num, den, dec, exp] = m
  const clean = (s: string) => asciiDigits(s.replace(/_/g, ''))
  let n = BigInt(clean(num) || '0'), d = 1n
  if (den !== undefined) d = BigInt(clean(den))
  else {
    if (dec) { const f = clean(dec); n = n * 10n ** BigInt(f.length) + BigInt(f || '0'); d = 10n ** BigInt(f.length) }
    if (exp) { const e = Number(clean(exp)); if (e >= 0) n *= 10n ** BigInt(e); else d *= 10n ** BigInt(-e) }
  }
  return q(sign === '-' ? -n : n, d)
}

/** Fraction(float(x)): the exact value of the nearest double, as Python gives it. */
export function fractionFromDouble(x: number): Q {
  if (!Number.isFinite(x)) throw new Error('OverflowError: cannot convert Infinity to integer ratio')
  if (x === 0) return q(0n)
  const buf = new DataView(new ArrayBuffer(8))
  buf.setFloat64(0, x)
  const hi = buf.getUint32(0), lo = buf.getUint32(4)
  const sign = hi >>> 31 ? -1n : 1n
  const e = (hi >>> 20) & 0x7ff
  let mant = (BigInt(hi & 0xfffff) << 32n) | BigInt(lo)
  let exp: number
  if (e === 0) exp = -1074
  else { mant |= 1n << 52n; exp = e - 1075 }
  return exp >= 0 ? q(sign * mant * 2n ** BigInt(exp)) : q(sign * mant, 2n ** BigInt(-exp))
}

/* ---------------- §2.2.2: the two rule-based rewards (rewards.py) ---------------- */

const ANSWER_RE = /<answer>([\s\S]*?)<\/answer>/g
const TAG_RE = /<\/?(think|answer)>/g
// One number: '-3', '12.5', '1/2', '-7/4', '1e3'. The lookarounds stop it from starting or ending inside a word.
const NUMBER_RE = new RegExp(`(?<![\\p{L}\\p{N}_.])(-?${D}+(?:\\.${D}+)?(?:[eE][-+]?${D}+)?)(?:${S}*/${S}*(${D}+(?:\\.${D}+)?))?(?!${W}|\\.${D})`, 'gu')
const OPERATOR_RE = new RegExp(`${D}${S}*(?:[-+*×÷^])${S}*\\(?-?${D}`, 'u')     // '10 - 2', '3 * 4', '2^3': an expression
const FRAC_RE = /\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}/gu
const UNIT_RE = /\\text\{[^{}]*\}|\\[$%,!]|[$%]/gu
const THOUSANDS_TEST = new RegExp(`${D},${D}{3}(?!${D})`, 'u')
const THOUSANDS_RE = new RegExp(`(${D}),(${D}{3})(?!${D})`, 'gu')

/** The text inside the last <answer> ... </answer> pair, or null when there is no such pair. */
export function extractAnswer(completion: string): string | null {
  const found = [...completion.matchAll(ANSWER_RE)]
  return found.length ? pyStrip(found[found.length - 1][1]) : null
}

/** What is inside the last \boxed{...}, counting braces so that '\boxed{\frac{1}{2}}' works. null if unclosed. */
export function extractBoxed(text: string): string | null {
  const start = text.lastIndexOf('\\boxed')
  const i = start >= 0 ? text.indexOf('{', start) : -1
  if (i < 0) return null
  let depth = 0
  for (let j = i; j < text.length; j++) {
    depth += text[j] === '{' ? 1 : text[j] === '}' ? -1 : 0
    if (depth === 0) return text.slice(i + 1, j)
  }
  return null
}

export type Trace = { label: string; text: string }[]

/** The final value of an answer as an exact fraction, or null when it is not one number. With a trace, each step
 *  of rewards.py's to_number is written down so the page can show it. Throws where Python raises. */
export function toNumber(input: string, trace?: Trace): Q | null {
  const note = (label: string, text: string) => trace?.push({ label, text })
  let text = input
  if (text.includes('\\boxed')) {
    const b = extractBoxed(text)                          // the box is the final answer
    if (b === null) { note('\\boxed{...} is never closed', 'no number'); return null }
    text = b
    note('inside the last \\boxed{...}', text)
  }
  const parts = text.split('=')
  if (parts.length > 1) { text = parts[parts.length - 1]; note("after the last '='", text) }
  const before = text
  text = text.replace(FRAC_RE, '$1/$2')                    // \frac{a}{b} -> a/b
  text = text.replace(UNIT_RE, ' ')                        // unit text, dollar and per cent signs
  while (THOUSANDS_TEST.test(text)) text = text.replace(THOUSANDS_RE, '$1$2')   // 1,250,000 -> 1250000
  if (text !== before) note('without \\frac, units, $, % and thousands commas', text)
  if (OPERATOR_RE.test(text)) { note('a sum or a power left unworked', 'no single number'); return null }
  const found = [...text.matchAll(NUMBER_RE)]
  if (!found.length) { note('numbers found', 'none'); return null }
  const a = found[found.length - 1][1], b = found[found.length - 1][2] ?? ''   // the last number of the final expression
  note('the last number', b ? `${a}/${b}` : a)
  const value = a.toLowerCase().includes('e') ? fractionFromDouble(Number(asciiDigits(a))) : fractionFromString(a)
  if (b && Number(asciiDigits(b)) === 0) { note('divides by zero', 'no number'); return null }
  return b ? qDiv(value, fractionFromString(b)) : value
}

/** 1 when the number in the <answer> tags equals the known answer, else 0 (the accuracy reward). */
export function accuracyReward(completion: string, gold: string): number {
  const answer = extractAnswer(completion)
  if (answer === null) return 0                           // no answer tags: nothing to check
  const value = toNumber(answer)
  return value !== null && qEq(value, fractionFromString(gold)) ? 1 : 0
}

export type FormatCheck = { reward: number; tags: { tag: string; start: number; end: number }[]; reason: string }

/** 1 when the completion is exactly <think> ... </think> <answer> ... </answer>: each tag once, in this order, both
 *  blocks non-empty, nothing before, between or after them (the format reward). The reason says which check failed. */
export function formatCheck(completion: string): FormatCheck {
  const tags = [...completion.matchAll(TAG_RE)].map((m) => ({ tag: m[0], start: m.index!, end: m.index! + m[0].length }))
  const fail = (reason: string) => ({ reward: 0, tags, reason })
  if (tags.map((t) => t.tag).join('') !== '<think></think><answer></answer>') return fail('A tag is missing, repeated or out of order.')
  const [t1, t2, a1, a2] = tags
  if (pyStrip(completion.slice(0, t1.start))) return fail('There is text before <think>.')
  if (pyStrip(completion.slice(t2.end, a1.start))) return fail('There is text between </think> and <answer>.')
  if (pyStrip(completion.slice(a2.end))) return fail('There is text after </answer>.')
  if (!pyStrip(completion.slice(t1.end, t2.start))) return fail('The think block is empty.')
  if (!pyStrip(completion.slice(a1.end, a2.start))) return fail('The answer block is empty.')
  return { reward: 1, tags, reason: 'Each tag once, in order, nothing outside, no empty block.' }
}
export const formatReward = (completion: string) => formatCheck(completion).reward

/* ---------------- §2.2.1: GRPO (grpo.py) ---------------- */

/** Eq. 3: A_i = (r_i - mean) / (std + 1e-4), std with n - 1 as torch.std and TRL. 0 for every answer when all are equal. */
export function groupAdvantages(r: number[]): { adv: number[]; mean: number; std: number } {
  const n = r.length
  const mean = r.reduce((s, x) => s + x, 0) / n
  const std = Math.sqrt(r.reduce((s, x) => s + (x - mean) ** 2, 0) / (n - 1))
  return { adv: r.map((x) => (x - mean) / (std + 1e-4)), mean, std }
}

export type TokenTerms = { ratio: number; clipped: boolean; surrogate: number; kl: number; loss: number }

/** One token of Eq. 1 with Eq. 2: the ratio, the clip, the pessimistic min, the k3 KL and the token's loss. */
export function tokenTerms(logp: number, old: number, ref: number, A: number, eps: number, beta: number): TokenTerms {
  const ratio = Math.exp(logp - old)                                   // pi_theta / pi_theta_old
  const clippedRatio = Math.min(Math.max(ratio, 1 - eps), 1 + eps)     // clip(ratio, 1 - eps, 1 + eps)
  const surrogate = Math.min(ratio * A, clippedRatio * A)              // the pessimistic one of the two
  const logR = ref - logp                                              // log(pi_ref / pi_theta)
  const kl = Math.exp(logR) - logR - 1                                 // Eq. 2, always >= 0
  const clipped = (ratio < 1 - eps && A < 0) || (ratio > 1 + eps && A > 0)
  return { ratio, clipped, surrogate, kl, loss: -(surrogate - beta * kl) }
}

export type AnswerLogps = { logp: number[]; old: number[]; ref: number[] }
export type LossOut = {
  loss: number; perAnswer: number[]; surrogate: number[]; klMean: number[]
  klSum: number; clippedSum: number; tokens: number
}

/** grpo_loss of grpo.py: per token -(min(ratio A, clip(ratio) A) - beta KL), averaged over the tokens of each answer
 *  (1/|o_i|), then over the answers (1/G). Also the token sums the training loop logs (KL and clipped share). */
export function grpoLoss(answers: AnswerLogps[], adv: number[], eps: number, beta: number): LossOut {
  const out: LossOut = { loss: 0, perAnswer: [], surrogate: [], klMean: [], klSum: 0, clippedSum: 0, tokens: 0 }
  answers.forEach((a, i) => {
    let l = 0, s = 0, k = 0
    const T = a.logp.length
    for (let t = 0; t < T; t++) {
      const x = tokenTerms(a.logp[t], a.old[t], a.ref[t], adv[i], eps, beta)
      l += x.loss; s += x.surrogate; k += x.kl
      out.klSum += x.kl; out.clippedSum += x.clipped ? 1 : 0
    }
    out.tokens += T
    const m = Math.max(T, 1)
    out.perAnswer.push(l / m); out.surrogate.push(s / m); out.klMean.push(k / m)
  })
  out.loss = out.perAnswer.reduce((s, x) => s + x, 0) / answers.length
  return out
}

/* ---------------- §3: pass@k and cons@k (r1_part7_passk.py) ---------------- */

/** The unbiased pass@k of Chen et al. (2021), product form: 1 - prod_{i=n-c+1}^{n} (1 - k / i). */
export function passAtK(n: number, c: number, k: number): number {
  if (n - c < k) return 1
  let allWrong = 1
  for (let i = n - c + 1; i <= n; i++) allWrong *= 1 - k / i
  return 1 - allWrong
}

/** Majority vote over k final answers (null = no answer, does not vote). ties 'fraction': 1/t credit when gold is
 *  among t tied winners; 'first': the earliest of the winners counts. */
export function consAtK(answers: (string | null)[], gold: string, ties: 'fraction' | 'first' = 'fraction'): number {
  const counts = new Map<string, number>(), first = new Map<string, number>()
  answers.forEach((a, i) => {
    if (a === null) return
    counts.set(a, (counts.get(a) ?? 0) + 1)
    if (!first.has(a)) first.set(a, i)
  })
  if (!counts.size) return 0
  const top = Math.max(...counts.values())
  const winners = [...counts.keys()].filter((a) => counts.get(a) === top)
  if (ties === 'first') return winners.reduce((b, a) => (first.get(a)! < first.get(b)! ? a : b)) === gold ? 1 : 0
  return (winners.includes(gold) ? 1 : 0) / winners.length
}
