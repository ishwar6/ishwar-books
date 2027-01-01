"""Page 2: a predictor and an assistant. Qwen2.5-0.5B comes in two versions of the same size: the base model, which only learned to
continue text, and the instruct version, which its makers trained further with examples and preferences. Same questions, greedy answers.
Then GPT-2 small gets one task with no example and with three (in-context learning).
Small 2024 models, not GPT-3 and not ChatGPT: this shows the kind of difference, not its size."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save

ASK = ['How do I bake bread?', 'Explain the moon landing to a 6 year old in a few sentences.']


def go(m, tok, ids, n=70):
    out = m.generate(**ids, max_new_tokens=n, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True).strip()


if __name__ == '__main__':
    log, out = Log('h3_assist'), []
    with heavy('h3_assist'), torch.no_grad():
        for name in ('Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct'):
            tok, m = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
            log(f'-- {name}, {sum(p.numel() for p in m.parameters()) / 1e6:.0f} million parameters')
            for q in ASK:
                if 'Instruct' in name:
                    ids = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, return_tensors='pt', return_dict=True)
                else:
                    ids = tok(q, return_tensors='pt')
                a = go(m, tok, ids); out.append([name, q, a])
                log('>>> ' + q)
                for x in a.split('\n'):
                    if x.strip(): log(x)
                log()
    save('h3_assist', out)
