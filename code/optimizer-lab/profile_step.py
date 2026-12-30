"""Where does the data-aware step spend its time? Times forward+backward and optimizer.step
separately (with MPS sync) on the 64.4M model, random tokens. Usage: .venv/bin/python profile_step.py"""
import time, torch
from model import GPT, GPTConfig
from optimizers import build_optimizer

dev = "mps"
def run(label, steps=40, **kw):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=8192, block_size=256, n_layer=12, n_head=8, n_embd=640)
    model = GPT(cfg).to(dev); model.train()
    opt = build_optimizer("muon", model, lr=0.01, weight_decay=0.1, aux_lr=0.02, row_norm=True, **kw)
    x = torch.randint(0, 8192, (64, 256), device=dev); y = torch.randint(0, 8192, (64, 256), device=dev)
    fb, st = [], []
    for i in range(steps):
        torch.mps.synchronize(); t0 = time.perf_counter()
        out = model(x, y); loss = out[1] if isinstance(out, tuple) else out
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.mps.synchronize(); t1 = time.perf_counter()
        opt.step()
        torch.mps.synchronize(); t2 = time.perf_counter()
        if i >= 5: fb.append(t1 - t0); st.append(t2 - t1)
    med = lambda v: sorted(v)[len(v) // 2]
    print(f"{label:28s} fwd+bwd median {med(fb)*1000:7.1f} ms  mean {sum(fb)/len(fb)*1000:7.1f} | step median {med(st)*1000:6.1f} ms  mean {sum(st)/len(st)*1000:6.1f} | total mean {(sum(fb)+sum(st))/len(fb)*1000:7.1f}")

run("base")
run("newton-cheap every 20", input_rule="newton", input_damp=0.1, input_every=20, input_sub=4096)
run("newton-cheap every 1000", input_rule="newton", input_damp=0.1, input_every=1000, input_sub=4096)
run("base again")
