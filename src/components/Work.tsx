import type { CSSProperties, ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { competitions, papers } from '../lib/content'
import { Arrow, Titled } from './icons'

/* ---- numbers, each copied from the page its card opens ---- */
/** Qubits times Toffoli gates for each version of my circuit (competitions/.../part-1, "A circuit of my own"). */
const CIRCUIT = [1008852, 466083, 412492, 292061, 189846, 170609, 161558]
const BEST_PUBLIC = 60076
/** Users at once, and tokens a second from the server (writings/llm-inference-8-vllm-on-colab). */
const SERVER = [[1, 61], [2, 111], [4, 195], [8, 307], [16, 441], [32, 534], [64, 625], [128, 668]]
/** Tokens in the text, then milliseconds for the next token without and with a cache (code/writings/llm-inference/results/p2_timing_stdout.txt). */
const CACHE = [[128, 13.0, 9.6], [512, 25.6, 9.3], [1024, 46.6, 9.6], [2048, 93.0, 9.9], [4096, 202.3, 11.0], [8192, 486.3, 12.2]]

const size = (v: number) => ({ '--v': v }) as CSSProperties
const short = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1e3)}K`)

function Circuit() {
  return (
    <div className="chart columns" role="img" aria-label={`Cost of my circuit (qubits times slow gates), version by version, from ${CIRCUIT[0].toLocaleString('en')} down to ${CIRCUIT.at(-1)!.toLocaleString('en')}. The best public circuit costs ${BEST_PUBLIC.toLocaleString('en')}.`}>
      <div className="bars">
        {CIRCUIT.map((c, i) => <span key={i} style={size(c / CIRCUIT[0])} className={i === CIRCUIT.length - 1 ? 'on' : ''}><b>{short(c)}</b><i /></span>)}
        <em style={size(BEST_PUBLIC / CIRCUIT[0])} />
      </div>
      <div className="legend right"><span>Qubits × slow gates, by version</span><span className="dash">Best public circuit, {short(BEST_PUBLIC)}</span></div>
      <div className="ticks">{CIRCUIT.map((_, i) => <span key={i}>v{i}</span>)}</div>
    </div>
  )
}

function Server() {
  return (
    <div className="chart columns" role="img" aria-label="Tokens a second from one server as users grow from 1 to 128: 61, 111, 195, 307, 441, 534, 625 and 668.">
      <div className="bars">
        {SERVER.map(([users, all]) => <span key={users} style={size(all / 668)} className={users === 8 ? 'on' : ''}><b>{all}</b><i /></span>)}
      </div>
      <div className="legend"><span>Tokens a second, by users at once</span></div>
      <div className="ticks">{SERVER.map(([users]) => <span key={users}>{users}{users === 1 && ' user'}</span>)}</div>
    </div>
  )
}

function Cache() {
  return (
    <div className="chart columns pairs" role="img" aria-label="Time to write one more token, by length of the text. Without a cache it grows from 13 ms at 128 tokens to 486 ms at 8,192. With a cache it stays between 9.3 and 12.2 ms.">
      <div className="bars">
        {CACHE.map(([n, none, kept]) => <div key={n}><span style={size(none / 486.3)}><b>{Math.round(none)}</b><i /></span><span style={size(kept / 486.3)} className="on"><b>{Math.round(kept)}</b><i /></span></div>)}
      </div>
      <div className="legend"><span>Milliseconds for one more token</span><span className="swatch">Without the cache</span><span className="swatch on">With the cache</span></div>
      <div className="ticks">{CACHE.map(([n], i) => <span key={n}>{n.toLocaleString('en')}{i === 0 && ' tokens'}</span>)}</div>
    </div>
  )
}

function Card({ to, title, children, text }: { to: string; title: string; children: ReactNode; text: string }) {
  return (
    <Link to={to} className="work-card">
      <div className="work-show">{children}</div>
      <h3><Titled>{title}</Titled></h3>
      <p>{text}</p>
    </Link>
  )
}

const readable = papers.filter((p) => p.reader)
const quantum = competitions.find((c) => c.slug === 'google-quantum-circuit-compilation')
const running = competitions.filter((c) => c !== quantum && c.status === 'active')

/** Things I built or measured, each with its real result. */
export default function Work() {
  return (
    <>
      <div className="work-grid">
        <Card to="/writings/llm-inference-8-vllm-on-colab" title="An LLM server on a free GPU" text="With 8 users at once the server wrote 307 tokens a second, five times as many as for one user. The typical user's own stream slowed by a quarter.">
          <Server />
        </Card>
        <Card to="/writings/llm-inference-2-kv-cache" title="What the KV cache saves" text="At 8,192 tokens my test model needed 486 ms to write the next token. With its notes kept in memory it needed 12.2 ms.">
          <Cache />
        </Card>
        {quantum && (
          <Card to={`/${quantum.route}/part-1#a-circuit-of-my-own`} title="Quantum circuits for a Google contest" text="I wrote a program that builds one of the three circuits. Its cost fell from 1,008,852 to 161,558 in two days, and it is still 2.7 times the best public one.">
            <Circuit />
          </Card>
        )}
        <Card to={`/${readable.find((p) => p.slug === 'transformer')?.route ?? 'papers'}/read`} title="A reader for research papers" text={`My explanation sits beside the paper, and the two move together, one passage at a time. ${readable.length} papers work this way.`}>
          <img src={`${import.meta.env.BASE_URL}img/home/paper-reader.webp`} alt="A page of the Transformer paper with highlighted lines, beside the notes that explain them" width={1180} height={560} loading="lazy" />
        </Card>
      </div>
      {running.map((c) => (
        <Link key={c.slug} to={`/${c.route}`} className="work-row">
          <h3>{c.title}</h3>
          <p>{c.host} {c.type.toLowerCase()} on {c.platform}. {c.myStatus}</p>
          <Arrow />
        </Link>
      ))}
    </>
  )
}
