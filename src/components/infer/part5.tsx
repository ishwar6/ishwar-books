import type { ReactNode } from 'react'
import type { RadixStatus } from '../../three/infer/radixScene'
import { KIB, LAYERS, LENGTH } from '../../three/infer/part5'
import { Key, Modes, Scene } from '../SceneBox'

function Radix() {
  return (
    <Scene<RadixStatus> load={async () => (await import('../../three/infer/radixScene')).createRadixScene} label="In front, a tree of tokens. Behind it, the GPU memory, where each token has one column through 24 layers. Three requests arrive. The tree splits twice, new tokens get new columns, and the old columns stay where they are. In the other mode every request gets its own copy of all columns.">
      {(now, act, ready) => {
        const tree = (now?.way ?? 'tree') === 'tree'
        return (
          <>
            <h4>The tree and the memory behind it</h4>
            <Modes label="How the notes are stored" options={[['tree', 'One tree'], ['copies', 'A copy each']]} on={now?.way ?? 'tree'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th><Key c="green">Reused</Key></th><td>{now?.reused ?? 0} of {LENGTH}</td></tr>
                <tr><th><Key c="amber">Computed</Key></th><td>{now?.computed ?? 0}</td></tr>
                <tr><th>Columns in memory</th><td>{now?.slots ?? 0}</td></tr>
                <tr><th>Their size</th><td>{(now?.slots ?? 0) * KIB} KiB</td></tr>
              </tbody>
            </table>
            <Modes label="Go to a request" options={[['1', 'Request 1'], ['2', 'Request 2'], ['3', 'Request 3']]} on={String(now?.n ?? 1)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-result">
              {!now?.done ? <>&nbsp;</> : tree ? <>24 tokens asked for, <b>11</b> stored</> : <>24 tokens asked for, <b>24</b> stored</>}
            </p>
            <p className="opt-note">Invented token IDs, sizes of Qwen2.5-0.5B. One small box is the key and value of one token in one of {LAYERS} layers, 512 bytes. The six handbook tokens stand for thousands.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of LLM Inference Part 5. Key: the name in {{SCENE:key|caption}}. */
export const SCENES: Record<string, () => ReactNode> = { radix: Radix }
