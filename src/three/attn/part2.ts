export type Design = 'mha' | 'gqa' | 'mqa' | 'mla'
export const TEXT = ['The', 'cat', 'sat', 'on', 'the', 'mat']
/** `size`: head-sized vectors that one word leaves in the toy model with 8 heads. MLA has the sizes of DeepSeek-V2: a note of 4 heads and a position key of half a head. */
export const STORE: Record<Design, { size: number; sees: string; model: string; real: string }> = {
  mha: { size: 16, sees: 'its own key', model: 'Llama 2 7B', real: '512 KiB' },
  gqa: { size: 4, sees: 'the key of its group', model: 'Llama 3.1 8B', real: '128 KiB' },
  mqa: { size: 2, sees: 'one key for all', model: 'Falcon 7B', real: '8 KiB' },
  mla: { size: 4.5, sees: 'its own view of a note', model: 'DeepSeek-V3', real: '68.6 KiB' },
}
export const STEP = 30, PLACES = 13
export const score = (apart: number) => Math.cos((apart * STEP * Math.PI) / 180)
