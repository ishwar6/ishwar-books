import type { ReactNode } from 'react'
import type { FitStatus } from '../../three/deepseek/p7_fitScene'
import type { ReadStatus } from '../../three/deepseek/p7_readScene'
import { EXPERTS, fits, MACHINES, MODELS, need, READ, SHARE, TOKENS, type ModelId } from '../../three/deepseek/p7'
import { Modes, Scene } from '../SceneBox'

const gb = (x: number) => x.toLocaleString('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const list = (a: string[]) => (a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a[a.length - 1]}`)
function Fit() {
  return (
    <Scene<FitStatus> load={async () => (await import('../../three/deepseek/p7_fitScene')).createFitScene} label="A blue block on the left is the memory that a model needs. Five cubes drawn as frames stand beside it, to the same scale by volume: a 24 GB GPU, a 128 GB Mac, a 512 GB Mac, eight H100 GPUs with 640 GB and eight H200 GPUs with 1,128 GB. A green copy of the block sits inside each machine that it fits.">
      {(now, act, ready) => {
        const model = now?.model ?? 'v3', file = now?.file ?? 0, m = MODELS[model], ok = fits(model, file), yes = MACHINES.filter((_, i) => ok[i]).map((x) => x.name)
        return (
          <>
            <h4>Does it fit?</h4>
            <Modes label="Model" options={(Object.keys(MODELS) as ModelId[]).map((id) => [`m:${id}`, MODELS[id].name])} on={`m:${model}`} pick={(id) => act((c) => c.choose(id))} ready={ready} />
            <Modes label="File" options={m.files.map((f, i) => [`f:${i}`, f.id])} on={`f:${file}`} pick={(id) => act((c) => c.choose(id))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Weights, {m.files[file].id}</th><td>{gb(m.files[file].gb)} GB</td></tr>
                <tr><th>Cache, 32K tokens</th><td>{m.kv} GB</td></tr>
                <tr><th>Need</th><td>{gb(need(model, file))} GB</td></tr>
                <tr><th>Machines that fit</th><td className={yes.length ? 'good' : 'bad'}>{yes.length} of {MACHINES.length}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : yes.length ? `It fits: ${list(yes)}.` : 'It fits none of these five. Eight MI300X GPUs (1,536 GB) hold it.'}</p>
            <p className="opt-note">Real file sizes from Hugging Face. A machine fits when weights plus cache take at most {SHARE * 100}% of its memory. The volume of each cube is its memory. This is a memory test, not a speed claim.</p>
          </>
        )
      }}
    </Scene>
  )
}

const SAY = { moe: 'The bigger file reads fewer bytes for each token.', dense: 'Almost the whole file is read for every token.' }
function Read() {
  return (
    <Scene<ReadStatus> load={async () => (await import('../../three/deepseek/p7_readScene')).createReadScene} label="A wall of 256 small blocks, 16 by 16, stands for the experts of one layer. Six tokens are written one after another. For a mixture of experts, each token lights 8 blocks and pushes them forward. For a dense model, the whole wall lights for every token.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'moe', r = READ[mode]
        return (
          <>
            <h4>What does one token read?</h4>
            <Modes label="Model" options={[['moe', 'Experts: V3'], ['dense', 'Dense: 70B']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Blocks lit, token {now?.token ?? 1} of {TOKENS}</th><td>{r.lit} of {EXPERTS}</td></tr>
                <tr><th>File at 4 bits</th><td>{r.file} GB</td></tr>
                <tr><th>Read for one token</th><td className={mode === 'moe' ? 'good' : 'bad'}>{r.read} GB</td></tr>
                <tr><th>Ceiling at 819 GB/s</th><td className={mode === 'moe' ? 'good' : 'bad'}>{r.ceiling.toFixed(1)} tok/s</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[mode] : <>&nbsp;</>}</p>
            <p className="opt-note">{r.name}, Q4_K_M file. The wall is one layer of 256 experts and stands for the whole model. The 8 lit blocks are picked at random here. A real router picks them by score, in each of 58 layers. A dense model has no experts: its wall only shows that all weights are read.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of DeepSeek Part 7. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p7_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p7_fit: Fit, ds_p7_read: Read }
