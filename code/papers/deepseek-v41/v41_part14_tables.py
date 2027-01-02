"""Part 14: we count in the paper's own tables. Who wins in Tables 1 and 3, what Figure 6 says in percent, how much the framework around the model matters, and how
wide the chance error of a score is. The tables are typed from the paper, and the test compares each number with the PDF."""
import math
import numpy as np
from common import Log, save

T1 = {'AGIEval': (83.9, 84.4, 83.4), 'MMLU-Pro': (68.3, 73.5, 74.1), 'C-Eval': (92.1, 93.1, 92.1), 'MultiLoKo': (42.6, 50.9, 45.5), 'Simple-QA verified': (30.1, 55.2, 42.3), 'SuperGPQA': (46.5, 53.9, 53.1), 'BBH': (86.9, 87.5, 86.1), 'BBEH': (25.4, 29.8, 27.2), 'DROP': (88.6, 88.7, 87.9), 'HellaSwag': (85.7, 88.0, 87.2), 'BigCodeBench': (56.8, 59.2, 60.6), 'HumanEval': (69.5, 76.8, 79.4), 'GSM8K': (90.8, 92.6, 93.0), 'MATH': (57.4, 64.5, 61.1), 'MGSM': (85.7, 84.4, 80.2), 'LongBench-V2': (44.7, 51.5, 45.2)}   # V4-Flash, V4-Pro, V4.1-Flash
N = None
T3 = {'GPQA Diamond': (93.4, 94.1, 92.9, 88.1, 92.4, 89.9, 90.9), 'HLE, text only': (N, N, N, 42.0, 42.7, 37.8, 39.1), 'Codeforces': (N, N, N, N, 3348, 3289, 3471), 'MathArena Apex': (N, N, 65.6, N, 65.3, 58.6, 65.6), 'Terminal-Bench 2.1': (89.1, 88.8, 88.3, 88.2, 87.9, 82.7, 90.6), 'Terminal-Bench 3.0': (43.3, 34.4, 17.7, 28.3, 11.8, 7.6, 30.0), 'Terminal-Bench 4.0': (51.8, 39.9, 12.6, 37.9, 12.4, 7.0, 31.2), 'DeepSWE v1.1': (74.0, 73.0, 67.5, 66.9, 62.7, 54.4, 74.2), 'ProgramBench': (37.0, 23.0, 17.5, 19.0, 15.5, N, 20.3), 'NL2Repo-Bench': (75.3, 56.8, 58.0, 58.0, 61.5, 54.2, 65.4), 'CyberGym': (N, 84.5, 80.0, 84.5, 83.3, 76.7, 88.1), 'SEC-Bench Pro': (N, 74.3, N, N, 56.4, 30.9, 62.8), 'ExploitGym': (22.1, 33.7, N, 15.0, 5.4, 1.8, 15.3), 'HLE w/ tools': (63.6, N, 59.8, 62.5, 60.0, 51.5, 63.9), 'Automation-Bench': (50.3, 45.8, 46.7, 48.8, 43.2, 37.7, 54.8), 'Agents’ Last Exam': (28.6, 26.7, 27.6, 28.5, 25.7, 25.2, 31.8), 'Chartography': (84.0, 79.9, 68.1, N, N, N, 78.9), 'BabyVision': (94.1, 88.9, 85.7, N, N, N, 89.6), 'ZeroBench': (52.0, 53.0, 41.0, N, N, N, 49.0)}   # two closed models, K3, GLM-5.3, V4-Pro, V4-Flash, V4.1-Flash
T4 = {'DeepSWE v1.1': (69.8, 65.6, 65.5, 66.2, 74.2, 72.6, 70.5, 67.6), 'Terminal-Bench v2.1': (88.0, 84.1, 85.0, 86.1, 90.3, 90.6, 85.8, 85.8)}
T5 = {'DeepSWE v1.1': (68.4, 68.7, 69.8, 68.6, 68.9), 'Terminal-Bench v2.1': (87.3, 88.4, 88.0, 87.6, 87.8)}
F6 = {'internal documents': (.617, .59, .564), 'internal code': (.1562, .1494, .1443), 'academic texts': (.4929, .4677, .4305)}
count = lambda rows, a, b, same=.3: tuple(sum(f(r[b] - r[a]) for r in rows if r[a] is not None) for f in (lambda d: d > same + 1e-9, lambda d: abs(d) <= same + 1e-9, lambda d: d < -same - 1e-9))
error = lambda p, n: math.sqrt(p * (1 - p) / n)

if __name__ == '__main__':
    log = Log('v41_part14_tables'); r = {'flash': count(T1.values(), 0, 2), 'pro': count(T1.values(), 1, 2)}
    log('Table 1, 16 text tests, V4.1-Flash before post-training       higher  same (0.3)  lower'); [log(f'  against {n:50}{r[k][0]:>6}{r[k][1]:>12}{r[k][2]:>7}') for k, n in (('flash', 'V4-Flash'), ('pro', 'V4-Pro'))]
    log('Figure 6, bits for each byte, less is better'); r['bpb'] = {}
    for n, (a, b, c) in F6.items(): r['bpb'][n] = (100 * (c / a - 1), 100 * (c / b - 1)); log(f'  {n:22}{100 * (c / a - 1):>7.1f}% against V4-Flash{100 * (c / b - 1):>8.1f}% against V4-Pro')
    top = [n for n, v in T3.items() if v[6] >= max(x for x in v if x is not None)]; op = [n for n, v in T3.items() if v[6] >= max(x for x in v[2:] if x is not None)]; r.update(top=len(top), open=len(op), third=count(T3.values(), 4, 6, 0))
    log(f'Table 3, 19 rows: best of all in {len(top)}, best of the open models in {len(op)}. Not the best open one in: {", ".join(n for n in T3 if n not in op)}')
    log(f'  against V4-Pro: higher in {r["third"][0]}, lower in {r["third"][2]}'); [log(f'Table 4, {n}: one model, eight frameworks, from {min(v)} to {max(v)}: {max(v) - min(v):.1f} points') for n, v in T4.items()]
    g = np.random.default_rng(0); r['error'] = 100 * error(.742, 800); sim = g.binomial(800, .742, 100000) / 8; log(f'a true 74.2% measured with 800 tries: between {np.quantile(sim, .025):.1f}% and {np.quantile(sim, .975):.1f}% in 95 of 100 cases. Formula: plus or minus {2 * r["error"]:.1f}'); r['lo'], r['hi'] = float(np.quantile(sim, .025)), float(np.quantile(sim, .975))
    save('v41_part14_tables', r)
