import type { ReactNode } from 'react'
import type { GridStatus } from '../../three/attn/gridScene'
import type { RingStatus } from '../../three/attn/ringScene'
import type { ShelfStatus } from '../../three/attn/shelfScene'
import { GEMMA, LAYERS, looks, REAL, shelfBytes, SLOTS, STORY, T, W, type Pattern } from '../../three/attn/part3'
import { Modes, Scene } from '../SceneBox'

const SEES: Record<Pattern, string> = { full: 'every earlier word', window: `the last ${W} words`, mixed: `${W} words, or all in layer 6`, chosen: `${W} words it picks` }
const SAY: Record<Pattern, string> = { full: 'The block grows with the square.', window: 'A thin band: it grows with the length.', mixed: 'Five thin bands and one full wall.', chosen: 'As few looks as the window, anywhere.' }
function Grid() {
  return (
    <Scene<GridStatus> load={async () => (await import('../../three/attn/gridScene')).createGridScene} label="Six plates, one for each layer. Every row is a word and every cell is an earlier word that it reads. With full attention the plates fill into a solid block, with a window only a thin band is left, with mixed layers five bands stand before one full plate, and with chosen words the cells are spread out.">
      {(now, act, ready) => {
        const p = now?.pattern ?? 'full', rows = now?.rows ?? 0
        return (
          <>
            <h4>Who looks at whom?</h4>
            <Modes label="Pattern" options={[['full', 'Full'], ['window', 'Window'], ['mixed', 'Mixed'], ['chosen', 'Chosen']]} on={p} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Each word reads</th><td>{SEES[p]}</td></tr>
                <tr><th>Words so far</th><td>{rows} of {T}</td></tr>
                <tr><th>Looks in {LAYERS} layers</th><td className={p === 'full' ? 'bad' : 'good'}>{looks(p, rows).toLocaleString('en')}</td></tr>
                <tr><th>One head at 128K tokens</th><td>{REAL[p]}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? SAY[p] : <>&nbsp;</>}</p>
            <p className="opt-note">A toy with {T} words. The last line uses real sizes: a window of 1,024 or 2,048 chosen words, averaged over the layers. The chosen words here are an illustration, and the quick scoring that finds them is not counted.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Ring() {
  return (
    <Scene<RingStatus> load={async () => (await import('../../three/attn/ringScene')).createRingScene} label="A round table with eight places. Each new word sits down at the place given by its number modulo eight. In the ring it replaces the word that sat there. In the list nobody leaves, and the rows of words get longer.">
      {(now, act, ready) => {
        const ring = (now?.mode ?? 'ring') === 'ring', i = now?.i ?? 0, old = i - SLOTS
        return (
          <>
            <h4>Eight places at the table</h4>
            <Modes label="Cache" options={[['ring', 'Ring'], ['list', 'Normal cache']]} on={ring ? 'ring' : 'list'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>New word</th><td>{i}: “{STORY[i]}”</td></tr>
                <tr><th>{ring ? 'Its place' : 'It is added'}</th><td>{ring ? `${i} mod ${SLOTS} = ${i % SLOTS}` : 'at the end'}</td></tr>
                <tr><th>It replaces</th><td>{ring && old >= 0 ? `${old}: “${STORY[old]}”` : 'nothing'}</td></tr>
                <tr><th>Words in memory</th><td className={ring ? 'good' : 'bad'}>{ring ? Math.min(i + 1, SLOTS) : i + 1}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : ring ? 'Always 8, for any length.' : `${STORY.length} words, and it keeps growing.`}</p>
            <p className="opt-note">A window of 8 words. Each block stands for the key and the value of one word. Mistral 7B uses the same rule with 4,096 places.</p>
          </>
        )
      }}
    </Scene>
  )
}

const size = (b: number) => (b < 2 ** 30 ? `${Math.round(b / 2 ** 20).toLocaleString('en')} MiB` : `${(b / 2 ** 30).toFixed(1)} GiB`)
function Shelf() {
  return (
    <Scene<ShelfStatus> load={async () => (await import('../../three/attn/shelfScene')).createShelfScene} label="A floor with one tower for each of the 62 layers of Gemma 3 27B. The height is the number of tokens that the layer stores. As the text grows, ten towers at the back grow with it and the 52 in front stay flat. With all layers global, all 62 grow into one block.">
      {(now, act, ready) => {
        const all = now?.mode === 'all', n = now?.n ?? 1024, b = shelfBytes(all, n)
        return (
          <>
            <h4>What do {GEMMA.layers} layers store?</h4>
            <Modes label="Layers" options={[['mixed', 'Gemma 3'], ['all', 'All global']]} on={all ? 'all' : 'mixed'} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Tokens so far</th><td>{n.toLocaleString('en')}</td></tr>
                <tr><th>10 layers at the back</th><td>{size(b.back)}</td></tr>
                <tr><th>52 layers in front</th><td className={all ? 'bad' : 'good'}>{size(b.front)}</td></tr>
                <tr><th>Together</th><td>{size(b.back + b.front)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : all ? 'Every layer keeps every token.' : 'Six times less, and 96% of it is at the back.'}</p>
            <p className="opt-note">Calculated from the published settings of Gemma 3 27B, with 2 bytes per number. The height counts the stored tokens. The lowest towers are drawn a little higher, so that you can see them.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of Attention Part 3. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_grid: Grid, attn_ring: Ring, attn_shelf: Shelf }
