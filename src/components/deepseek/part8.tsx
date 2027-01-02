import type { ReactNode } from 'react'
import type { OcrStatus } from '../../three/deepseek/p8_ocrScene'
import type { TilesStatus } from '../../three/deepseek/p8_tilesScene'
import { LINE, MODES, PICTURES, TEXT_TOKENS, THUMB, TILE, placesOf, ratio, tokensOf, type Mode, type Picture } from '../../three/deepseek/p8'
import { Modes, Scene } from '../SceneBox'
import { total } from '../../three/deepseek/p_sums'
import { V32Scene } from './v32_panel'

const num = (n: number) => n.toLocaleString('en-US')

function Tiles() {
  return (
    <Scene<TilesStatus> load={async () => (await import('../../three/deepseek/p8_tilesScene')).createTilesScene} label="An image is cut into square tiles, and one small thumbnail of the whole image is added. The thumbnail and then each tile move to the right and become flat slabs in a stack of tokens. A thin slab of new-line tokens follows each row of tiles. The stack is to scale: a small photo makes a short stack of 421 tokens, a phone photo a tall stack of 2,017.">
      {(now, act, ready) => {
        const picture = now?.picture ?? 'screen', p = PICTURES[picture], total = tokensOf(p.cols, p.rows)
        return (
          <>
            <h4>How many tokens is an image?</h4>
            <Modes label="Image" options={(Object.keys(PICTURES) as Picture[]).map((id) => [id, PICTURES[id].name])} on={picture} pick={(m) => act((c) => c.choose(m))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Image size</th><td>{p.size}</td></tr>
                <tr><th>Grid of 384-pixel tiles</th><td>{p.cols} x {p.rows}</td></tr>
                <tr><th>Tiles, with the thumbnail</th><td>{p.cols * p.rows + 1}</td></tr>
                <tr><th>Tokens in the stack</th><td className={now?.done ? 'good' : undefined}>{num(now?.tokens ?? 0)} of {num(total)}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `${THUMB} + 1 + ${p.cols * p.rows} x ${TILE} + ${p.rows} x ${LINE} = ${num(total)} vision tokens.` : <>&nbsp;</>}</p>
            <p className="opt-note">Violet: the thumbnail, 196 tokens and 14 new-line tokens, then 1 separator. Blue: one tile, 196 tokens. Amber: the 14 new-line tokens of one row of tiles. The grids come from the released DeepSeek-VL2 code, run in <code>part8_vl2_tiles.py</code>.</p>
          </>
        )
      }}
    </Scene>
  )
}

const STEPS = ['The page is cut into patches of 16 x 16 pixels.', 'Every 16 patches become one vision token.']
function Ocr() {
  return (
    <Scene<OcrStatus> load={async () => (await import('../../three/deepseek/p8_ocrScene')).createOcrScene} label="On the left, a page lies flat as a fine grid of patches. Above it, a much coarser grid of green vision tokens rises: one token for every 16 patches. The green tokens then shrink to the size of one token and move to the right, above a blue square of 995 text tokens of the same page. The green square is much smaller than the blue one.">
      {(now, act, ready) => {
        const mode = now?.mode ?? 'small', m = MODES[mode], r = ratio(mode)
        return (
          <>
            <h4>One page as text and as a picture</h4>
            <Modes label="Mode" options={(Object.keys(MODES) as Mode[]).map((id) => [id, MODES[id].name])} on={mode} pick={(x) => act((c) => c.choose(x))} ready={ready} />
            <table>
              <tbody>
                <tr><th>Page side</th><td>{num(m.side)} pixels</td></tr>
                <tr><th>Patches</th><td>{num(m.patches)}</td></tr>
                <tr><th>Vision tokens</th><td className="good">{m.tokens}</td></tr>
                <tr><th>With new-line tokens and separator</th><td>{placesOf(mode)}</td></tr>
                <tr><th>Text tokens on the page</th><td>{TEXT_TOKENS}</td></tr>
                <tr><th>Average precision, 14 pages</th><td>{m.precision ?? 'not in Table 2'}</td></tr>
              </tbody>
            </table>
            <p className="opt-result">{now?.done ? `${TEXT_TOKENS} / ${m.tokens} = ${r.toFixed(mode === 'small' ? 2 : 1)} times fewer tokens, by the paper's count.` : STEPS[now?.step ?? 0]}</p>
            <p className="opt-note">The page is page 10 of the DeepSeek-OCR paper, counted with the DeepSeek-V2-Lite tokenizer. Precision is from Table 2 of the paper, for pages of 900 to 1,000 text tokens; it has no rows for 256 or 400 tokens. One square on the right is one token, text or vision.</p>
          </>
        )
      }}
    </Scene>
  )
}

const VOTE_SAY: Record<string, string> = {
  pass6: 'Seven corners count. Only the corner with three wrong answers is lost.',
  maj6: 'Four corners count, and they are the big ones. The vote beats a single answer.',
  pass4: 'Still seven corners. Three tries find the answer most of the time.',
  maj4: 'The same four corners, but now they are small. The vote is worse than a single answer.',
}
const Votes = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p8_votesScene')).createVotesScene} first="maj6" title="Three answers, eight outcomes" group="Rule and chance"
    label="A cube. Each direction is one of three answers, wrong on one side and right on the other. So each corner is one outcome, and the box on it is as big as its chance. Green boxes count. For Pass at 3 seven corners are green, for Maj at 3 only four."
    options={[['pass6', 'Pass@3, 0.6'], ['maj6', 'Maj@3, 0.6'], ['pass4', 'Pass@3, 0.4'], ['maj4', 'Maj@3, 0.4']]}
    rows={(m) => { const p = Number(m.slice(-1)) / 10, t = total(m.slice(0, -1), p); return [['One answer is right', p.toFixed(1)], ['Corners that count', m.startsWith('pass') ? '7 of 8' : '4 of 8'], ['Green boxes together', t.toFixed(3), t > p ? 'good' : 'bad']] }}
    say={(m) => VOTE_SAY[m]}
    note="The volume of a box is the chance of its outcome. All eight together make 1. As in the text, there is only one possible wrong answer." />
)

const STONE: Record<string, { lean: string; reward: string; say: string }> = {
  right: { lean: 'no error', reward: '1', say: 'Every step holds, so the far side is reached. The reward is 1.' },
  wrong: { lean: 'error at step 1', reward: '0', say: 'The first step is off by 2ab. The walk ends here, and later steps cannot save it.' },
  hole: { lean: 'no error, one hole', reward: '0', say: 'The checker may cross the hole for now. But with a hole in it, this is not a proof.' },
}
const Stones = () => (
  <V32Scene load={async () => (await import('../../three/deepseek/p8_stonesScene')).createStonesScene} first="right" title="A proof is a path with no gaps" group="Proof"
    label="Five stones climb from the goal over steps 1, 2 and 3 to the word proved. A ball walks over them. In the right proof it reaches the end, which turns green. With a wrong first step the stone sinks and the ball stops. With a hole the ball gets over, but the last stone stays grey."
    options={[['right', 'Correct'], ['wrong', 'Wrong step'], ['hole', 'A hole']]}
    rows={(m, step) => { const end = step >= (m === 'wrong' ? 2 : 5); return [['The checker says', end ? STONE[m].lean : '', 'opt-words'], ['Reward', end ? STONE[m].reward : '', m === 'right' ? 'good' : 'bad']] }}
    say={(m) => STONE[m].say}
    note="The three runs of our small checker. The hole is a step left as “sorry”. In the run, the hole is step 1, too." />
)

/** The 3D scenes of DeepSeek Part 8. Key: the name in {{SCENE:key|caption}}; every key starts with ds_p8_. */
export const SCENES: Record<string, () => ReactNode> = { ds_p8_tiles: Tiles, ds_p8_ocr: Ocr, ds_p8_votes: Votes, ds_p8_stones: Stones }
