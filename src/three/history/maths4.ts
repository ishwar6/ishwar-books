/** The numbers of the scenes of source part 4. Nothing here needs three.js. */
export const POINTS = [[1, 2], [2, 4], [3, 5]]
export const LINES: Record<string, { w: number; b: number; name: string }> = { flat: { w: 0, b: 11 / 3, name: 'y = 3.67' }, two: { w: 2, b: 0, name: 'y = 2x' }, best: { w: 1.5, b: 2 / 3, name: 'y = 1.5x + 0.67' } }
export const errors = (id: string) => POINTS.map(([x, y]) => y - (LINES[id].w * x + LINES[id].b))

/** Five stored flowers: petal length and width in cm. The new one is 4.6 long and 1.6 wide. */
export const NEW = [4.6, 1.6]
export const FLOWERS: [string, string, number, number][] = [['A', 'versicolor', 4.5, 1.5], ['B', 'versicolor', 4.7, 1.4], ['C', 'virginica', 4.8, 1.8], ['D', 'virginica', 5.1, 1.9], ['E', 'setosa', 1.4, 0.2]]
export const away = (i: number) => Math.hypot(FLOWERS[i][2] - NEW[0], FLOWERS[i][3] - NEW[1])
export const votes = (k: number, kind: string) => FLOWERS.slice(0, k).filter((f) => f[1] === kind).length
