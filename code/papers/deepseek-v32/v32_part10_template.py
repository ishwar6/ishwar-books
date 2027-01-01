"""Part 10b: one small real model, one exam, two ways to ask.
Qwen2.5-0.5B-Instruct answers 30 small sums, many times, at temperature 1.0 (the paper's setting).
boxed: the template that the paper prints. official: the answer format of the HLE code (explanation, exact answer, confidence)."""
import random, re, statistics
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

log = Log('v32_part10_template')
NAME, DEV = 'Qwen/Qwen2.5-0.5B-Instruct', 'mps' if torch.backends.mps.is_available() else 'cpu'
RUNS, random_ = 20, random.Random(1)
BOXED = '{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}.'
OFFICIAL = ('Your response should be in the following format:\nExplanation: {your explanation for your answer choice}\n'
            'Answer: {your chosen answer}\nConfidence: {your confidence score between 0% and 100% for your answer}')   # a system message, as in the HLE code
Q = []
while len(Q) < 30:
    a, b, c = random_.randint(11, 99), random_.randint(11, 99), random_.randint(2, 9)
    Q.append((f'Tom has {a} marbles. He gets {b} more and then loses {c}. How many marbles does he have?', a + b - c))


def grade(text, truth):
    """The last number of the final answer must be the right one. The same rule for both templates."""
    part = re.findall(r'\\boxed\{([^}]*)', text) or re.findall(r'Answer:\**\s*([^\n]*)', text) or [text]
    nums = re.findall(r'-?\d+', part[-1].replace(',', ''))
    return bool(nums) and int(nums[-1]) == truth


def no_final(text):
    return not (re.search(r'\\boxed\{', text) or re.search(r'Answer:', text))


# the grader is tested before it is used
assert grade(r'so \boxed{42}', 42) and not grade(r'42, so \boxed{41}', 42) and grade('Answer: 42 marbles\nConfidence: 90%', 42)
assert grade(r'\boxed{1,042}', 1042) and not grade('I do not know', 42) and not grade('Answer: 24\nConfidence: 42%', 42)

res, lost = {}, {}
with heavy('v32 part10 template'), torch.no_grad():
    tok = AutoTokenizer.from_pretrained(NAME, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(DEV).eval()
    for name in ('boxed', 'official'):
        chats = [[{'role': 'user', 'content': BOXED.format(question=q)}] if name == 'boxed' else
                 [{'role': 'system', 'content': OFFICIAL}, {'role': 'user', 'content': q}] for q, _ in Q]
        prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in chats]
        torch.manual_seed(0); right = []; miss = 0
        for _ in range(RUNS):
            x = tok(prompts, return_tensors='pt', padding=True).to(DEV)
            y = model.generate(**x, max_new_tokens=200, do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
            out = tok.batch_decode(y[:, x.input_ids.shape[1]:], skip_special_tokens=True)
            right.append([grade(o, t) for o, (_, t) in zip(out, Q)]); miss += sum(map(no_final, out))
        res[name], lost[name] = right, miss

log(f'{NAME}, 30 sums, {RUNS} runs for each template, temperature 1.0')
log(f'example: {Q[0][0]}  ({Q[0][1]})')
S = {}
for name, right in res.items():
    s = [100 * sum(r) / 30 for r in right]; S[name] = s
    log()
    log(f'-- {name} template')
    log('scores of the runs: ' + ' '.join(f'{v:.0f}' for v in s))
    log(f'mean {statistics.mean(s):.1f}, lowest {min(s):.1f}, highest {max(s):.1f}, standard deviation {statistics.stdev(s):.1f}')
    log(f'answers without a marked final answer: {lost[name]} of {30 * RUNS}')
log()
log(f'same model, same questions, other template: {statistics.mean(S["boxed"]) - statistics.mean(S["official"]):+.1f} points for boxed')
save('v32_part10_template', {'scores': S, 'lost': lost})
