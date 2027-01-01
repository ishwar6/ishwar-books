import type { ReactNode } from 'react'
import type { GridStatus } from '../../three/attn/gridScene'
import type { RingStatus } from '../../three/attn/ringScene'
import type { ShelfStatus } from '../../three/attn/shelfScene'
import type { FamilyStatus } from '../../three/attn/familyScene'
import type { SwinStatus } from '../../three/attn/swinScene'
import type { ScoutStatus } from '../../three/attn/scoutScene'
import type { LessonStatus } from '../../three/attn/lessonScene'
import type { CutoffStatus } from '../../three/attn/cutoffScene'
import { chosen, FT, GEMMA, INDEX_W, indexScore, LAYERS, LEAST, LESSON_STEPS, lessonRun, LINE, litCount, looks, MEASURED, OLD, quiet, readSome, REAL, ROW, shelfBytes, SLOTS, STORY, SWIN_LAYERS, T, VIEW, W, type Cut, type Family, type Pattern } from '../../three/attn/part3'
import { Modes, Scene } from '../SceneBox'
import { num } from './Lab'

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

const WHO: Record<Family, [string, string, string, string]> = {   // who picks, words read and scored at 131,072 words, the last line
  strided: ['a fixed rule', '724', 'none', 'Near words, and every fourth word further back.'],
  bigbird: ['a fixed rule and a draw', '512', 'none', 'Near words, the first word and one random word.'],
  hash: ['a hash of each word', 'its own bucket', 'one hash for each word', 'Only words with the same hash.'],
  blocks: ['the model, by block', '49,152', '32 blocks', 'Its own block, and the best other block.'],
  tokens: ['the model, word by word', '2,048', '131,072 words', 'Every word is scored, and the best four are read.'],
  notes: ['the model, by note', '640', '32,768 notes', 'The last four words, and the best note of four words.'],
}
function Kin() {
  return (
    <Scene<FamilyStatus> load={async () => (await import('../../three/attn/familyScene')).createFamilyScene} label="A plate of 16 words by 16 words. Each line is a word, and each place on the line is an earlier word. A tall block is a word that is read in full, a flat tile is a quick score, and an empty place is never touched. The pattern changes from fixed steps to random links, to buckets, to whole blocks, to single words and to notes of four words.">
      {(now, act, ready) => {
        const f = now?.family ?? 'strided', [who, reads, scores, say] = WHO[f]
        return (
          <>
            <h4>Six ways to skip words</h4>
            <Modes label="The model does not choose" options={[['strided', 'Strided'], ['bigbird', 'BigBird'], ['hash', 'Hash']]} on={f} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <Modes label="The model chooses" options={[['blocks', 'Blocks'], ['tokens', 'Words'], ['notes', 'Notes']]} on={f} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Who picks</th><td>{who}</td></tr>
                <tr><th>Read in full, {now?.rows ?? 0} of {FT} words</th><td>{now?.reads ?? 0}</td></tr>
                <tr><th>Quick scores</th><td>{now?.scores ?? 0}</td></tr>
                <tr><th>Real size: read</th><td>{reads}</td></tr>
                <tr><th>Real size: scored</th><td>{scores}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? say : <>&nbsp;</>}</p>
            <p className="opt-note">The choices in this toy are an illustration. The last two rows are the most for one word in a text of 131,072 words, with the settings in the table of this page. BigBird reads in both directions. Here it looks only back, like the others.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Swin() {
  return (
    <Scene<SwinStatus> load={async () => (await import('../../three/attn/swinScene')).createSwinScene} label="Five plates of 16 by 16 patches, one above the other. The picture is at the bottom, and one patch after layer 4 is at the top. With shifted windows the patches that it depends on grow from 16 to 64, 144 and 256. With fixed windows they stay the same 16.">
      {(now, act, ready) => {
        const m = now?.mode ?? 'shifted', s = now?.step ?? 0
        return (
          <>
            <h4>What does one patch depend on?</h4>
            <Modes label="Windows" options={[['shifted', 'Shifted'], ['fixed', 'Fixed']]} on={m} pick={(x) => act((c) => c.choose(x))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Layers back</th><td>{s} of {SWIN_LAYERS}</td></tr>
                <tr><th>Patches it depends on</th><td className={m === 'shifted' ? 'good' : 'bad'}>{litCount(m, s)}</td></tr>
                <tr><th>Patches read in each layer</th><td>16</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : m === 'shifted' ? 'Four cheap layers, and it reaches the whole picture.' : 'It never leaves its own window.'}</p>
            <p className="opt-note">A toy picture of 16 × 16 patches with windows of 4 × 4. The gaps show the borders of the windows. In the shifted model, layers 2 and 4 move them by 2 patches.</p>
          </>
        )
      }}
    </Scene>
  )
}

const STEP = ['Score', 'Pick', 'Read']
const sumOf = (i: number) => `${OLD[i].m.map((m, j) => `${INDEX_W[j]} × ${Math.max(0, m)}`).join(' + ')} = ${indexScore(i)}`
function Scout() {
  return (
    <Scene<ScoutStatus> load={async () => (await import('../../three/attn/scoutScene')).createScoutScene} label="A row of eight earlier words, A to H. A small scout walks over them and gives each one a score. Then the words with the best scores stay and the others sink. At the end the large attention gives its own shares to the words that stayed, and mixes their values into one result.">
      {(now, act, ready) => {
        const k = now?.k ?? 2, step = now?.step ?? 0, word = now?.word ?? 0, set = chosen(k), { shares, out } = readSome(set), all = readSome(OLD.map((_, i) => i))
        const shown = step ? set[set.length - 1] : word
        return (
          <>
            <h4>The scout ranks, the attention reads</h4>
            <Modes label="Words to read" options={[['2', 'Best 2'], ['3', 'Best 3']]} on={String(k)} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <p className="opt-step">Step {step + 1} of 3: {STEP[step]}</p>
            <table>
              <tbody>
                <tr><th>Score of {OLD[shown].name}</th><td>{sumOf(shown)}</td></tr>
                <tr><th>Chosen</th><td>{step ? set.map((i) => OLD[i].name).join(', ') : 'not yet'}</td></tr>
                <tr><th>Shares</th><td className="opt-words">{now?.done ? set.map((i, n) => `${OLD[i].name} ${Math.round(shares[n] * 100)}%`).join(', ') : 'not yet'}</td></tr>
                <tr><th>Result</th><td className="opt-words">{now?.done ? `${set.map((i, n) => `${num(shares[n], 1)} × ${OLD[i].v}`).join(' + ')} = ${num(out, 1)}` : 'not yet'}</td></tr>
                <tr><th>If it read all 8</th><td>{num(all.out, 1)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : k === 2 ? 'The scout left B out, and the result is far off.' : 'B is third for the scout, but first for the attention.'}</p>
            <p className="opt-note">A, B and C have the numbers of this page. The other five words and the scores of the large attention are made up. The values are A 1, B 10 and C 3.</p>
          </>
        )
      }}
    </Scene>
  )
}

const RUNS = { learns: lessonRun('learns'), dead: lessonRun('dead') }
function Teach() {
  return (
    <Scene<LessonStatus> load={async () => (await import('../../three/attn/lessonScene')).createLessonScene} label="Two rows of bars over eight words. The lower row shows the matches of the scout; a match above zero is its score. The upper row shows its shares as solid bars, inside the outlines of the real attention. Training pushes them up or down until the solid bars fill their outlines. In the dead mode all matches hang below zero, no push arrives, and nothing moves.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'learns', s = RUNS[mode][now?.at ?? 0], dead = mode === 'dead'
        return (
          <>
            <h4>The scout copies the real attention</h4>
            <Modes label="Scout" options={[['learns', 'It learns'], ['dead', 'Dead']]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Training step</th><td>{now?.at ?? 0} of {LESSON_STEPS}</td></tr>
                <tr><th>Loss</th><td className={!now?.done ? '' : dead ? 'bad' : 'good'}>{num(s.loss, 3)}</td></tr>
                <tr><th>Loss of a perfect copy</th><td>{num(LEAST, 3)}</td></tr>
                <tr><th>Push on “{LINE[0]}”</th><td>{num(s.push[0], 3)}</td></tr>
                <tr><th>Its best 3 words catch</th><td>{s.caught === null ? 'no best 3' : `${Math.round(s.caught * 100)}%`}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : dead ? `Stuck at ln ${LINE.length} = ${num(Math.log(LINE.length), 3)}, a flat guess.` : 'The guess fits, and no push is left.'}</p>
            <p className="opt-note">A toy with made-up target shares. Here each score is trained alone. In a real scout, one change of the weights moves the scores of many words at once.</p>
          </>
        )
      }}
    </Scene>
  )
}

function Cutoff() {
  return (
    <Scene<CutoffStatus> load={async () => (await import('../../three/attn/cutoffScene')).createCutoffScene} label="A growing row of words with a frame around the words that are visible. The bar of the first word holds 90 percent of the attention. When the frame moves past the first word, that bar disappears and the bars of all the other words shoot up. If the first word stays visible, nothing changes.">
      {(now, act, ready) => {
        const mode: Cut = now?.mode ?? 'window', n = now?.n ?? 3, q = quiet(mode, n), cut = q.first === null
        return (
          <>
            <h4>What does a quiet head do?</h4>
            <Modes label="Visible words" options={[['window', `Last ${VIEW}`], ['keep', `First + last ${VIEW - 1}`]]} on={mode} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Words so far</th><td>{n} of {ROW}</td></tr>
                <tr><th>Share of the first word</th><td className={cut ? 'bad' : ''}>{cut ? 'cut off' : `${Math.round(q.first! * 100)}%`}</td></tr>
                <tr><th>All the others together</th><td className={cut ? 'bad' : 'good'}>{Math.round(q.rest * 100)}%</td></tr>
                <tr><th>Real test: perplexity</th><td className={mode === 'window' ? 'bad' : 'good'}>{MEASURED[mode]}</td></tr>
                <tr><th>With full attention</th><td>17.39</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{!now?.done ? <>&nbsp;</> : mode === 'window' ? 'Nothing to report, and yet it shouts.' : 'The first word keeps the head quiet.'}</p>
            <p className="opt-note">The head is a toy with made-up scores. The perplexity is measured on Qwen2.5-0.5B with 1,024 visible tokens: the last 1,024, or the first one and the last 1,023.</p>
          </>
        )
      }}
    </Scene>
  )
}

/** The 3D scenes of source 3 of the attention series. Key: the name in {{SCENE:attn_key|caption}}; it starts with attn_. */
export const SCENES: Record<string, () => ReactNode> = { attn_grid: Grid, attn_ring: Ring, attn_shelf: Shelf, attn_kin: Kin, attn_swin: Swin, attn_scout: Scout, attn_lesson: Teach, attn_cutoff: Cutoff }
