/** The numbers of the 3D scene of DeepSeek Part 1. They are the published sizes, in billions of parameters, as in the table of the article. */
export type ModelId = 'llm67' | 'v2' | 'v3' | 'v4flash' | 'v4pro' | 'v41flash'
/** `total` and `active` are in billions. `read` is the active size while the model reads a prompt, when it differs. `tables`: lookup tables stored beside the backbone. */
export interface ModelSize { name: string; short: string; total: number; active: number; read?: number; tables?: number; source: string }
export const MODELS: Record<ModelId, ModelSize> = {
  llm67: { name: 'DeepSeek LLM 67B', short: '67B', total: 67, active: 67, source: 'DeepSeek LLM paper' },
  v2: { name: 'DeepSeek-V2', short: 'V2', total: 236, active: 21, source: 'V2 abstract' },
  v3: { name: 'DeepSeek-V3', short: 'V3', total: 671, active: 37, source: 'V3 abstract' },
  v4flash: { name: 'DeepSeek-V4-Flash', short: 'V4-Flash', total: 284, active: 13, source: 'V4 abstract' },
  v4pro: { name: 'DeepSeek-V4-Pro', short: 'V4-Pro', total: 1600, active: 49, source: 'V4 abstract' },
  v41flash: { name: 'DeepSeek-V4.1-Flash', short: 'V4.1-Flash', total: 552, active: 16, read: 8, tables: 196, source: 'V4.1-Flash abstract' },
}
export const ORDER: ModelId[] = ['llm67', 'v2', 'v3', 'v4flash', 'v4pro', 'v41flash']
/** 671 -> "671B", 1600 -> "1.6T" */
export const size = (b: number) => (b >= 1000 ? `${(b / 1000).toFixed(1)}T` : `${b}B`)
/** The share of the stored weights that works on one token, as in the article: one decimal place. */
export const share = (active: number, total: number) => (active === total ? '100%' : `${((active / total) * 100).toFixed(1)}%`)
