/** "From 1 to 128 conversations": milliseconds for one decode step of Qwen2.5-0.5B, 512 tokens of context. */
export const STEP: Record<string, number> = { '1': 10.0, '8': 11.9, '32': 15.1, '128': 29.3 }
/** real milliseconds that the scene shows, and how many times slower */
export const SPAN = 200, SLOW = 20
