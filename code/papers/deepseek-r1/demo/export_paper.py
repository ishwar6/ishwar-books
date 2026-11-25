"""The paper's own numbers for the demo (tabs 1, 5 and 6), checked against the text of the paper.

Every number below is typed from DeepSeek-R1 v1 (arXiv 2501.12948v1). The script checks that each one is printed on
the stated page of ../paper_v1.txt (the text layer of the PDF), and that each quoted phrase is there too, then writes
public/demos/deepseek-r1/paper.json. A number or a phrase that is not on its page stops the script.
Run: python3 code/papers/deepseek-r1/demo/export_paper.py"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
TEXT = open(os.path.join(HERE, '..', 'paper_v1.txt'), encoding='utf-8', errors='replace').read()
PAGES = {int(m.group(2)): m for m in re.finditer(r'=== PAGE (\d+) \(0-based; printed page (\d+)\) ===', TEXT)}


def page(n):
    """The text of printed page n."""
    m = PAGES[n]
    nxt = PAGES.get(n + 1)
    return TEXT[m.end():nxt.start() if nxt else len(TEXT)]


def flat(s):
    return re.sub(r'\s+', ' ', s.replace('-\n', '').replace('‐', '-'))


checked = []


def need_numbers(p, values, what):
    tokens = set(re.findall(r'-?\d+(?:\.\d+)?', page(p)))
    for v in values:
        if v is None:
            continue
        s = f'{v:g}' if isinstance(v, float) and not str(v).endswith('.0') else str(v)
        s = str(v) if isinstance(v, int) else (s if '.' in s else f'{v:.1f}')
        assert s in tokens, f'{what}: {s} is not on page {p}'
        checked.append(s)


def need_phrase(p, phrase):
    text = page(p)
    joined = [flat(text), re.sub(r'\s+', ' ', text.replace('-\n', '-'))]          # a word broken at a line end, or a hyphen
    assert any(flat(phrase) in t for t in joined), f'phrase not on page {p}: {phrase!r}'
    checked.append(phrase)


BENCH = ['AIME 2024 pass@1', 'AIME 2024 cons@64', 'MATH-500 pass@1', 'GPQA Diamond pass@1', 'LiveCodeBench pass@1',
         'Codeforces rating']

# Table 2, page 7: R1-Zero against OpenAI's o1 models
table2 = dict(page=7, title='Table 2', bench=BENCH, rows=[
    dict(model='OpenAI-o1-mini', ds=False, v=[63.6, 80.0, 90.0, 60.0, 53.8, 1820]),
    dict(model='OpenAI-o1-0912', ds=False, v=[74.4, 83.3, 94.8, 77.3, 63.4, 1843]),
    dict(model='DeepSeek-R1-Zero', ds=True, v=[71.0, 86.7, 95.9, 73.3, 50.0, 1444]),
])
# Table 5, page 14: the distilled models
table5 = dict(page=14, title='Table 5', bench=BENCH, rows=[
    dict(model='GPT-4o-0513', ds=False, v=[9.3, 13.4, 74.6, 49.9, 32.9, 759]),
    dict(model='Sonnet 3.5 (Anthropic)', ds=False, v=[16.0, 26.7, 78.3, 65.0, 38.9, 717]),
    dict(model='OpenAI-o1-mini', ds=False, v=[63.6, 80.0, 90.0, 60.0, 53.8, 1820]),
    dict(model='QwQ-32B-Preview', ds=False, v=[50.0, 60.0, 90.6, 54.5, 41.9, 1316]),
    dict(model='R1-Distill-Qwen-1.5B', ds=True, v=[28.9, 52.7, 83.9, 33.8, 16.9, 954]),
    dict(model='R1-Distill-Qwen-7B', ds=True, v=[55.5, 83.3, 92.8, 49.1, 37.6, 1189]),
    dict(model='R1-Distill-Qwen-14B', ds=True, v=[69.7, 80.0, 93.9, 59.1, 53.1, 1481]),
    dict(model='R1-Distill-Qwen-32B', ds=True, v=[72.6, 83.3, 94.3, 62.1, 57.2, 1691]),
    dict(model='R1-Distill-Llama-8B', ds=True, v=[50.4, 80.0, 89.1, 49.0, 39.6, 1205]),
    dict(model='R1-Distill-Llama-70B', ds=True, v=[70.0, 86.7, 94.5, 65.2, 57.5, 1633]),
])
# Table 6, page 15: RL or distillation on the same 32B base (no Codeforces column)
table6 = dict(page=15, title='Table 6', bench=BENCH[:5], rows=[
    dict(model='QwQ-32B-Preview', ds=False, v=[50.0, 60.0, 90.6, 54.5, 41.9]),
    dict(model='R1-Zero-Qwen-32B (RL)', ds=True, v=[47.0, 60.0, 91.6, 55.0, 40.2]),
    dict(model='R1-Distill-Qwen-32B (distilled)', ds=True, v=[72.6, 83.3, 94.3, 62.1, 57.2]),
])
# Table 4, page 13: DeepSeek-R1 against other models, the maths and code rows and two knowledge rows
T4_MODELS = ['Sonnet 3.5 (Anthropic)', 'GPT-4o-0513', 'DeepSeek-V3', 'OpenAI-o1-mini', 'OpenAI-o1-1217', 'DeepSeek-R1']
table4 = dict(page=13, title='Table 4', models=T4_MODELS, ds=[False, False, True, False, False, True], rows=[
    dict(bench='AIME 2024 pass@1', v=[16.0, 9.3, 39.2, 63.6, 79.2, 79.8]),
    dict(bench='MATH-500 pass@1', v=[78.3, 74.6, 90.2, 90.0, 96.4, 97.3]),
    dict(bench='CNMO 2024 pass@1', v=[13.1, 10.8, 43.2, 67.6, None, 78.8]),
    dict(bench='Codeforces percentile', v=[20.3, 23.6, 58.7, 93.4, 96.6, 96.3]),
    dict(bench='LiveCodeBench pass@1 (CoT)', v=[38.9, 32.9, 36.2, 53.8, 63.4, 65.9]),
    dict(bench='GPQA Diamond pass@1', v=[65.0, 49.9, 59.1, 60.0, 75.7, 71.5]),
    dict(bench='MMLU pass@1', v=[88.3, 87.2, 88.5, 85.2, 91.8, 90.8]),
    dict(bench='SWE Verified resolved', v=[50.8, 38.8, 42.0, 41.6, 48.9, 49.2]),
])
for t in (table2, table5, table6):
    for r in t['rows']:
        need_numbers(t['page'], r['v'], f"{t['title']} {r['model']}")
for r in table4['rows']:
    need_numbers(13, r['v'], f"Table 4 {r['bench']}")

# The pipeline (tab 1): phrases and numbers of §2 and §3, with their pages
facts = [
    (6, 'jumping from an initial 15.6% to an impressive 71.0%'),
    (7, 'DeepSeek-R1-Zero’s performance escalates from 71.0% to 86.7%'),
    (8, 'ranges from generating hundreds to thousands of reasoning tokens'),
    (9, 'poor readability, and language mixing'),
    (9, 'we collect thousands of cold-start data to fine-tune the DeepSeek-V3-Base'),
    (10, 'calculated as the proportion of target language words in the CoT'),
    (10, 'about 600k reasoning related training samples'),
    (11, 'approximately 200k training samples that are unrelated to reasoning'),
    (11, 'We fine-tune DeepSeek-V3-Base for two epochs using the above curated dataset of about 800k samples'),
    (11, 'For helpfulness, we focus exclusively on the final summary'),
    (11, 'For harmlessness, we evaluate the entire response of the model'),
    (11, 'Qwen2.5-Math-1.5B, Qwen2.5-Math-7B, Qwen2.5-14B, Qwen2.5-32B, Llama-3.1-8B, and Llama-3.3-70B-Instruct'),
    (11, 'we apply only SFT and do not include an RL stage'),
    (12, 'we use a sampling temperature of 0.6 and a top-p value of 0.95'),
    (12, 'using 64 samples, denoted as cons@64'),
    (12, 'We set the maximum generation length to 32,768 tokens'),
    (14, 'training for over 10K steps, resulting in DeepSeek-R1-Zero-Qwen-32B'),
    (5, 'foregoes the critic model that is typically the same size as the policy model'),
]
for p, phrase in facts:
    need_phrase(p, phrase.replace('top-p value', 'top-\U0001d45dvalue'))
need_numbers(13, [37, 671], 'Table 4 parameters')

out = dict(source='DeepSeek-R1 v1, arXiv 2501.12948v1 (22 January 2025); every number checked on its page of paper_v1.txt',
           table2=table2, table4=table4, table5=table5, table6=table6,
           facts=[dict(page=p, text=t) for p, t in facts])
path = os.path.join(ROOT, 'public', 'demos', 'deepseek-r1', 'paper.json')
json.dump(out, open(path, 'w'), indent=1, ensure_ascii=False)
print(f'checked {len(checked)} numbers and phrases against paper_v1.txt; wrote {os.path.relpath(path, ROOT)}')
