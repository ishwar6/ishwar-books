import type { ReactNode } from 'react'
import { COLS, ROWS } from '../../three/papers/ag_data'
import { Steps } from '../PaperSteps'

function Table() {
  return <Steps load={async () => (await import('../../three/papers/dd_tableScene')).createTableScene} first="row" pick="Who asks" options={[['row', 'A customer'], ['col', 'The CFO']]}
    label="A table of 16 orders with 8 columns, drawn as tiles. A customer needs one order, and one row of tiles rises. The CFO needs the amount of every order, and one column of tiles rises."
    panel={({ mode, step, done }) => {
      const row = mode === 'row'
      return {
        title: 'One table, two questions',
        rows: [['Rows needed', step ? (row ? 1 : ROWS) : '…'], ['Columns needed', step ? (row ? COLS : 1) : '…'], ['With 100 million orders', step ? (row ? 'still one row' : 'up to 100 million') : '…', done ? (row ? 'good' : 'bad') : undefined]],
        say: !step ? (row ? '“Show me this order.”' : '“What did we earn in all?”') : row ? 'The work stays small, however large the table is.' : 'The work grows with the table, but only one column is needed.',
        note: 'A tiny table of our own. The two questions touch the same data in two directions. This is why one system rarely serves both of them well at a large scale.',
      }
    }} />
}

/** The 3D scene of the book about data systems. */
export const SCENES: Record<string, () => ReactNode> = { pp_dd_table: Table }
