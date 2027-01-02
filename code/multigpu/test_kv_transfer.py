"""The prefill time of DeepSeek-V3, against a sum by hand. Fails on the version before January 2027, which used the model
width 7,168 for attention and saved 42.0 ms. Run after kv_transfer.py: python code/multigpu/test_kv_transfer.py"""
import json
from common import RES

# By hand for 8,192 tokens: weights 2 x 37e9 x 8,192 = 606.2e12, attention 61 x 8,192^2 x 128 x (192 + 128) = 167.7e12.
# Together 773.9e12 operations, over 32 GPUs x 989e12 x 0.5 = 15.824e15 per second: 48.91 ms.
HAND = {1024: 4.954, 8192: 48.906, 32768: 322.778}
rows = json.loads((RES / 'kv_transfer.json').read_text())['rows']


def test_deepseek_prefill():
    got = {r['tokens']: r['prefill_ms'] for r in rows if r['model'].startswith('DeepSeek')}
    for T, ms in HAND.items():
        assert abs(got[T] - ms) < 1e-3 * ms, f'{T} tokens: {got[T]:.2f} ms, by hand {ms}'


def test_page_math_agrees():
    page = json.loads((RES / 'page_math.json').read_text())['dsv3_prefill']
    for key, T in (('ms_1024', 1024), ('ms', 8192), ('ms_32768', 32768)):
        assert abs(page[key] - HAND[T]) < 1e-3 * HAND[T], (key, page[key])


def test_one_gpu_has_one_card():
    assert not any(k.startswith('8 x') for r in rows if '(1 GPU)' in r['model'] for k in r)


if __name__ == '__main__':
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            try:
                f(); print('ok    ', name)
            except AssertionError as e:
                bad += 1; print('FAILED', name, e)
    raise SystemExit(bad)
