"""Shared by the page tests: read a page, check that it says something, load saved results."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))


class Page:
    def __init__(self, part): self.part = part; self.s = open(os.path.join(H, f'part{part}.md')).read()

    def says(self, *words):
        for w in words: assert w in self.s, f'part {self.part} does not say: {w}'

    def done(self): print(f'part {self.part}: all equations and numbers hold')


load = lambda name: json.load(open(os.path.join(H, 'results', f'{name}.json')))
CONFIGS = os.path.join(H, '..', '..', 'deepseek', 'results', 'part6_configs')   # the published settings files
config = lambda name: json.load(open(os.path.join(CONFIGS, (name if name.startswith('deepseek') else f'DeepSeek-{name}') + '.json')))
