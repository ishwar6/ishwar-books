import type { ReactNode } from 'react'
import { FLOWERS, LINES, away, errors, votes } from '../../three/history/maths4'
import { Lesson, num } from './Lesson'

const scenes = () => import('../../three/history/p4')

function Ruler() {
  return (
    <Lesson load={async () => (await scenes()).createRulerScene} title="Squares that you can see" group="Line" modes={[['flat', 'Flat'], ['two', 'y = 2x'], ['best', 'Best line']]}
      label="Three points and a ruler. A short bar joins each point to the ruler, straight up or down. On each bar stands a square whose side is the error. With a flat ruler the squares are large, with the line y = 2x only one is left, and with the best line three tiny squares remain."
      rows={(m, k) => [['Line', LINES[m].name, 'opt-words'], ...errors(m).map((e, i): [string, string] => [`Error at x = ${i + 1}`, num(Math.abs(e) < 1e-9 ? 0 : e, 2)]), ['Sum of the squares', k ? errors(m).reduce((s, e) => s + e * e, 0).toFixed(2) : '...', m === 'best' && k ? 'good' : undefined]]}
      say={(m) => m === 'flat' ? 'A flat line at the average height. Two errors are large, and squares make them count even more.' : m === 'two' ? 'Two points are hit exactly. The third one pays for it.' : 'No point is hit, and still all the squares together are smallest.'}
      note="The points are (1, 2), (2, 4) and (3, 5). Turn the picture to see the squares from the front." />
  )
}

function Near() {
  return (
    <Lesson load={async () => (await scenes()).createNearScene} title="The circle grows, then they vote" group="Number of neighbours" modes={[['k1', 'k = 1'], ['k3', 'k = 3'], ['k5', 'k = 5']]}
      label="A new flower in the middle and five stored flowers around it. A circle grows from the new flower until it holds k stored ones. Each flower inside adds one block to the pile of votes of its species."
      rows={(m, k) => [['Inside the circle', `${k} of ${m[1]}`], ['Last one reached', k ? `${FLOWERS[k - 1][0]}, at ${away(k - 1).toFixed(2)} cm` : '...', 'opt-words'], ['Versicolor', votes(k, 'versicolor')], ['Virginica', votes(k, 'virginica')], ['Setosa', votes(k, 'setosa')]]}
      say={(m, _, last) => !last ? 'The circle grows to the next flower.' : m === 'k1' ? 'One neighbour decides: versicolor.' : m === 'k3' ? 'Two against one: versicolor.' : 'Two against two, and one for setosa: a tie.'}
      note="The map shows petal length and width. E is really 3.49 cm away; it is drawn closer, in its true direction." />
  )
}

function Lift() {
  return (
    <Lesson load={async () => (await scenes()).createLiftScene} title="Lift the points, then cut flat" group="View" modes={[['flat', 'Flat'], ['lift', 'Lifted'], ['cut', 'Cut']]}
      label="A group of points in the middle of a ring of other points. In the first view all lie in one plane. Then each point rises by the sum of its two squares, so the ring stands high above the middle. A flat sheet between them separates the two groups."
      rows={(m) => [['Points', '40 and 80'], ['Right with a straight cut', m === 'flat' ? '80 of 120' : m === 'lift' ? '...' : '120 of 120', m === 'flat' ? 'bad' : m === 'cut' ? 'good' : undefined], ['Support vectors', m === 'cut' ? 4 : '...']]}
      say={(m) => m === 'flat' ? 'No straight line can put the ring on one side. Calling every point blue is as good as it gets.' : m === 'lift' ? 'Each point rises by x₁² + x₂². The middle stays low and the ring goes up.' : 'Now one flat cut is enough. The four large points are the support vectors.'}
      note="The 120 points and the border of our run. The real lift has three new numbers; their sum of squares is enough to see it." />
  )
}

/** The 3D scenes of source part 4 of the history section. Every key starts with ds_h4_. */
export const SCENES: Record<string, () => ReactNode> = { ds_h4_ruler: Ruler, ds_h4_near: Near, ds_h4_lift: Lift }
