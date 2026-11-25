/* The demo's data files, in public/demos/deepseek-r1/. Every number in them comes from a saved result of the series
   or from the paper; code/papers/deepseek-r1/demo/README.md lists which script makes each file and from what. */

const BASE = '/demos/deepseek-r1/'
const cache = new Map<string, Promise<unknown>>()
export function load<T>(name: string): Promise<T> {
  if (!cache.has(name)) {
    cache.set(name, fetch(BASE + name).then((r) => {
      if (!r.ok) throw new Error(`Could not load ${name} (${r.status})`)
      return r.json()
    }).catch((e) => { cache.delete(name); throw e }))
  }
  return cache.get(name) as Promise<T>
}

/* rewards.json: real answers from the Part 8 runs, with the rewards the run logged (export_run.py) */
export type Preset = { label: string; question: string; gold: string; text: string; acc: number; fmt: number; source: string }

/* run.json: the Part 8 training logs, saved groups and held-out evaluation (export_run.py) */
export type Answer = { text: string; acc: number; fmt: number }
export type Group = { step: number; question: string; gold: string; answers: Answer[] }
export type EvalSum = { n: number; acc: number; fmt: number; length: number }
export type HeldOut = { question: string; gold: string; before: Answer & { length: number }; after: Answer & { length: number } }
export type RunData = {
  cfg: { model: string; questions: number; G: number; max_new_tokens: number; lr: number; eps: number; beta: number; minutes: number }
  keys: string[]; log: number[][]; before: EvalSum; after: EvalSum; samples: Group[]; heldout: HeldOut[]
}
export type Runs = { instruct: RunData; base: RunData }

/* grpo.json: one real GRPO update per saved group, with per-token log-probabilities (grpo_step.py) */
export type GrpoAnswer = Answer & { tokens: string[]; old: number[]; new: Record<string, number[]> }
export type GrpoGroup = Omit<Group, 'answers'> & {
  prompt: string; prompt_tokens: number; answers: GrpoAnswer[]
  updates: Record<string, { grad_norm: number; loss_at_update: number; loss_after: number; clipped_after: number; kl_after: number; seq_change: number[] }>
}
export type Grpo = { model: string; eps: number; beta: number; lrs: string[]; groups: GrpoGroup[] }

/* think.json: Part 4's 320 saved answers on 20 MATH-500 problems (export_run.py) */
export type ThinkAnswer = { model: 'base' | 'distill'; idx: number; sample: number; tokens: number; truncated: boolean; pred: string | null; correct: boolean; wait: number; check: number; alt: number }
export type ThinkSummary = {
  pass1: number; cons: number; passk: number; k: number; n: number; truncated: number; len_mean: number; len_correct: number
  len_wrong: number; hist_edges: number[]; hist_correct: number[]; hist_wrong: number[]; has_wait: number; per_problem: number[]
  reflect_total: Record<string, number>; reflect_per_answer: Record<string, number>; grpo_pos_len: number; grpo_neg_len: number
}
export type Think = {
  problems: { idx: number; problem: string; answer: string; level: number; subject: string }[]
  summary: { base: ThinkSummary; distill: ThinkSummary }; answers: ThinkAnswer[]; texts: Record<string, string>; settings: string
}

/* paper.json: the paper's tables, every number checked on its page (export_paper.py) */
export type PaperTable = { page: number; title: string; bench: string[]; rows: { model: string; ds: boolean; v: (number | null)[] }[] }
export type Paper = {
  source: string; table2: PaperTable; table5: PaperTable; table6: PaperTable
  table4: { page: number; title: string; models: string[]; ds: boolean[]; rows: { bench: string; v: (number | null)[] }[] }
}

export const LOG_KEYS = ['step', 'reward', 'acc', 'fmt', 'length', 'kl', 'clipped', 'zero_std_groups', 'seconds'] as const
export type LogKey = typeof LOG_KEYS[number]
export function column(run: RunData, key: LogKey): number[] {
  const i = run.keys.indexOf(key)
  return run.log.map((r) => r[i])
}
