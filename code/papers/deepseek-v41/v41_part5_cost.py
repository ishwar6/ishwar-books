"""Part 5: what the windows cost on disk, and what it costs to make them again. Our own count from the published settings.
We assume that an entry of a window takes as many bytes as a global entry of V4: 584. The paper gives no number for this."""
from common import Log, save
from testlib import config

if __name__ == '__main__':
    log = Log('v41_part5_cost'); o = config('V4-Flash'); o = o.get('text_config', o); c = config('V4.1-Flash')['text_config']
    L4, L, W, E, G = o['num_hidden_layers'], c['num_hidden_layers'], c['sliding_window'], 584, 3514
    one = L4 * W * E; log(f'V4-Flash, one copy of all windows: {L4} layers x {W} tokens x {E} bytes = {one / 1e6:.1f} MB, as much as the global memory of {one / G:,.0f} tokens')
    log(f'each turn stores 2 copies: {2 * one / 1e6:.1f} MB'); rows = []
    log(f'{"new tokens in a turn":>21}{"global memory":>15}{"windows":>10}{"share of the windows":>22}')
    for n in (200, 1000, 1829, 5000, 20000):
        g = n * G; rows.append([n, g, 2 * one, 2 * one / (g + 2 * one)]); log(f'{n:>21,}{g / 1e6:>12.1f} MB{2 * one / 1e6:>7.1f} MB{100 * rows[-1][3]:>21.0f}%')
    log(f'to make the windows again, exactly: {L} x {W} = {L * W:,} tokens. Bounded: {W} tokens, {L} times fewer')
    save('v41_part5_cost', {'one': one, 'rows': rows, 'exact': L * W})
