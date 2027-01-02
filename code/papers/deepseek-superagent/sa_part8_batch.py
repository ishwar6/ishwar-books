"""How much longer does a model call take when it reads more messages at once? Measured with a small open model on this Mac.
The Router's long text is already in the cache. Each call reads b new messages and then writes 8 tokens.
Our measurement, not DeepSeek's: another model, another machine.   python sa_part8_batch.py"""
import copy, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save
log = Log('sa_part8_batch')
NAME, OUT, REPEAT = 'Qwen/Qwen2.5-1.5B-Instruct', 8, 25
HEAD = 'You are the router of a software team. Read new messages and decide which worker gets each one. ' * 100
MESSAGE = 'Message {} in thread {}. Alice writes: the page sometimes goes blank when I switch sessions, the console shows a null pointer, please find the cause and fix it, and tell us here when the pull request is ready. '

with heavy('sa_part8'), torch.no_grad():
    tok = AutoTokenizer.from_pretrained(NAME, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16, local_files_only=True).to('mps').eval()
    head = tok(HEAD, return_tensors='pt').input_ids.to('mps')
    saved = model(head, logits_to_keep=1).past_key_values

    def call(b):
        """One call: read b messages after the saved text, then write OUT tokens one by one. Returns seconds and tokens read."""
        new = tok(''.join(MESSAGE.format(i, i) for i in range(b)), return_tensors='pt').input_ids.to('mps')
        cache = copy.deepcopy(saved); torch.mps.synchronize(); t = time.perf_counter()
        x = new
        for _ in range(OUT):
            x = model(x, past_key_values=cache, logits_to_keep=1).logits[:, -1].argmax(-1, keepdim=True)
            x.item()                                       # wait until the chip has finished
        return time.perf_counter() - t, new.shape[1]

    rows = []
    for b in (1, 2, 4, 8, 16, 32): call(b)                     # warm up each size
    for b in (1, 2, 4, 8, 16, 32):
        R = [call(b) for _ in range(REPEAT)]; rows.append([b, R[0][1], min(r[0] for r in R)])
log(f'Our measurement: {NAME} on this Mac, {head.shape[1]:,} tokens in the cache, {OUT} tokens written, fastest of {REPEAT}.')
log('')
log(f'  {"messages in the call":>21}{"new tokens":>12}{"one call":>12}{"for each message":>18}')
for b, n, t in rows: log(f'  {b:21d}{n:12d}{t * 1000:9.0f} ms{t / b * 1000:15.0f} ms')
b, _, t = rows[-1]; log(f'{b} times the messages, {t / rows[0][2]:.1f} times the time')
save('sa_part8_batch', dict(model=NAME, head=int(head.shape[1]), out=OUT, rows=rows))
