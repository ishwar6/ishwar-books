"""Shared by the assemblers of the LLM inference series and the attention series.
add(text, part) fills two kinds of placeholders:
  {{SK:key|caption}}     a hand-drawn sketch from code/inference/results/sketches_p<part>.json (written by p<part>.mjs)
  {{SCENE:key|caption}}  the place of a 3D scene (drawn by src/components/InferenceScenes.tsx; the caption stands alone without 3D)
check(text, part) runs the English check of the paper series and refuses em dashes and banned words."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))


def add(s, part, here=HERE):
    path = os.path.join(here, 'results', f'sketches_p{part}.json')
    F = json.load(open(path)) if os.path.exists(path) else {}
    used = []

    def rep(m):
        used.append(m[1])
        return f'<figure class="fig sketch">{F[m[1]]}<figcaption>{m[2]}</figcaption></figure>'
    s = re.sub(r'\{\{SK:(\w+)\|([^}]*)\}\}', rep, s)
    s = re.sub(r'\{\{SCENE:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="scene3d"><div class="scene3d-box" data-scene="{m[1]}"></div><figcaption>{m[2]}</figcaption></figure>', s)
    unused = sorted(set(F) - set(used))
    assert not unused, f'unused sketches: {unused}'
    return s


def check(s, part, name='inference'):
    from assemble import ste_report, EM_DASH, BANNED
    assert EM_DASH not in s, 'em dash found'
    for w in BANNED + ['plain English', 'simple words', 'in simple terms', "let's dive", 'simply put']:
        assert w.lower() not in s.lower(), f'banned: {w!r}'
    return ste_report(s, f'{name} {part}')
