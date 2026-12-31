/** The numbers of DeepSeek Part 8. Each one is in the article: `results/part8_vl2_tiles.json` and `results/part8_ocr_calc.json`. */
export type Picture = 'photo' | 'screen' | 'receipt' | 'phone'
/** `cols` x `rows`: the grid of 384-pixel tiles that the released DeepSeek-VL2 code chooses for an image of this size. */
export const PICTURES: Record<Picture, { name: string; size: string; w: number; h: number; cols: number; rows: number }> = {
  photo: { name: 'Small photo', size: '384 x 384', w: 384, h: 384, cols: 1, rows: 1 },
  screen: { name: 'Screenshot', size: '1920 x 1080', w: 1920, h: 1080, cols: 4, rows: 2 },
  receipt: { name: 'Tall receipt', size: '1000 x 3000', w: 1000, h: 3000, cols: 2, rows: 4 },
  phone: { name: 'Phone photo', size: '3024 x 4032', w: 3024, h: 4032, cols: 3, rows: 3 },
}
/** One tile after the 2 x 2 squeeze: 14 x 14 tokens. The thumbnail has 14 new-line tokens more, and one separator follows it. */
export const TILE = 196, THUMB = 210, SEPARATOR = 1, LINE = 14
/** Vision tokens after the thumbnail, `tiles` tiles and `lines` finished rows of tiles. */
export const tokensSoFar = (thumb: boolean, tiles: number, lines: number) => (thumb ? THUMB + SEPARATOR : 0) + tiles * TILE + lines * LINE
export const tokensOf = (cols: number, rows: number) => THUMB + SEPARATOR + rows * 14 * (cols * 14 + 1)

export type Mode = 'tiny' | 'small' | 'base' | 'large'
/** DeepSeek-OCR: patches = (side / 16)^2, vision tokens = patches / 16. `precision`: Table 2 of the paper, pages of 900 to 1,000 text tokens. */
export const MODES: Record<Mode, { name: string; side: number; patches: number; tokens: number; precision?: string }> = {
  tiny: { name: 'Tiny', side: 512, patches: 1024, tokens: 64, precision: '85.9%' },
  small: { name: 'Small', side: 640, patches: 1600, tokens: 100, precision: '96.8%' },
  base: { name: 'Base', side: 1024, patches: 4096, tokens: 256 },
  large: { name: 'Large', side: 1280, patches: 6400, tokens: 400 },
}
/** Page 10 of the DeepSeek-OCR paper, counted with the DeepSeek-V2-Lite tokenizer. */
export const TEXT_TOKENS = 995
/** Places in the decoder's input: a new-line token after each of the g rows of g tokens, and one separator (released code). */
export const placesOf = (m: Mode) => { const g = Math.sqrt(MODES[m].tokens); return g * (g + 1) + 1 }
export const ratio = (m: Mode) => TEXT_TOKENS / MODES[m].tokens
