/** Numbers of DeepSeek Part 7, the same as in the article (code/deepseek/results/part7_fits.json and part7_serving.json). */
export type ModelId = 'v3' | 'v4f' | 'd14'
/** `gb`: the real file size. `kv`: the cache of one 32,768-token conversation, in GB. */
export const MODELS: Record<ModelId, { name: string; kv: number; files: { id: string; gb: number }[] }> = {
  v3: { name: 'V3 / R1, 671B', kv: 2.3, files: [{ id: 'BF16', gb: 1342.3 }, { id: 'FP8', gb: 688.6 }, { id: 'Q4_K_M', gb: 404.9 }, { id: 'Q2_K_XL', gb: 251.1 }, { id: 'IQ1_S', gb: 185.5 }] },
  v4f: { name: 'V4-Flash, 284B', kv: 0.12, files: [{ id: 'Official', gb: 166.9 }, { id: 'Q2_K_XL', gb: 96.8 }, { id: 'IQ1_S', gb: 82.5 }] },
  d14: { name: 'Distill 14B', kv: 6.44, files: [{ id: 'BF16', gb: 29.5 }, { id: 'Q4_K_M', gb: 9.0 }] },
}
export const MACHINES = [
  { tag: '24 GB', name: '24 GB GPU', gb: 24 },
  { tag: '128 GB', name: '128 GB Mac', gb: 128 },
  { tag: '512 GB', name: '512 GB Mac', gb: 512 },
  { tag: '640 GB', name: '8 H100 GPUs', gb: 640 },
  { tag: '1,128 GB', name: '8 H200 GPUs', gb: 1128 },
]
/** Our rule: weights plus cache may fill 90% of the machine. */
export const SHARE = 0.9
export const need = (m: ModelId, file: number) => MODELS[m].files[file].gb + MODELS[m].kv
export const fits = (m: ModelId, file: number) => MACHINES.map((x) => need(m, file) <= x.gb * SHARE)

/** One layer of V3 has 256 routed experts, and a token uses 8. Sizes are the 4-bit files (Q4_K_M); the ceiling is for 819 GB/s. */
export const EXPERTS = 256, PICK = 8, TOKENS = 6
export const READ = {
  moe: { name: 'DeepSeek-V3, 671B', lit: PICK, file: 404.9, read: 22.7, ceiling: 36.0 },
  dense: { name: 'Dense 70B distill', lit: EXPERTS, file: 42.5, read: 41.9, ceiling: 19.5 },
}
export type ReadMode = keyof typeof READ
