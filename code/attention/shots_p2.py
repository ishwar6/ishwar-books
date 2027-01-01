"""Screenshots added to source 2 in January 2027. Usage: python shots_p2.py   -> public/img/attention/papers/p2-*.png"""
import os, sys
from paper_shots import shot
JOBS = [
    dict(name='p2-gqa-convert', arxiv_id='2305.13245', page=3, anchor='Figure 4: Performance comparison of different check', highlight=['Figure 4: Performance comparison of different check'], figure=True, below=0, fig_top=122),
    dict(name='p2-gqa-mean', arxiv_id='2305.13245', page=2, anchor='Mean pooling appears to work best', highlight=['Mean pooling appears to work best, followed by selecting a single head and then ran- dom initialization', 'results are ordered by the degree to which information is preserved'], above=34, below=43, snap=False),
    dict(name='p2-transmla', arxiv_id='2502.07864', page=2, anchor='we compressed the KV cache of LLaMA-2 by 68.75%', highlight=['we compressed the KV cache of LLaMA-2 by 68.75%, with only a 1.65% performance drop across 6 benchmarks for training free', 'after training with just 6B tokens, its performance was mostly restored'], above=10, below=43, snap=False),
    dict(name='p2-cla-figure2', arxiv_id='2405.12981', page=3, anchor='Schematic of KV cache structures under different attention configurations', highlight=['every group of 2 consecutive layers shares a single KV cache'], figure=True, below=0),
    dict(name='p2-cla-latency', arxiv_id='2405.12981', page=3, anchor='Core Attention Latency: Unlike MQA and GQA', highlight=['CLA has no direct effect on the memory bandwidth consumed by the attention mechanism', 'must be separately re-read from main memory in each attention layer'], above=8, below=52),
    dict(name='p2-gemma4-kv', arxiv_id='2607.02770', page=1, anchor='we share the KV cache with ratios of 20/35', highlight=['we share the KV cache with ratios of 20/35 and 18/42 for the E2B and E4B model'], above=80, below=8, snap=False),
    dict(name='p2-kivi-table1', arxiv_id='2402.02750', page=2, anchor='The results of simulated KV cache group-wise quantization', highlight=['C stands for per-channel quantization and T stands for per-token quantization', '2bit (K - C, V - T)', '2bit (K - T, V - T)'], above=10, below=170),
    dict(name='p2-kivi-figure2', arxiv_id='2402.02750', page=3, anchor='Magnitude of key and value cache for Llama-2-13B and Falcon-7B', highlight=['for key cache, there are a few channels whose magnitudes are very large'], figure=True, below=0, column='full', fig_top=282),
    dict(name='p2-h2o-table2', arxiv_id='2306.14048', page=7, anchor='Results of different sparsification methods', highlight=['Experiments are conducted with OPT-30B with 20% KV cache budget', 'Local w.o. H2', 'Local w. H2'], above=8, below=141, column='full', snap=False),
    dict(name='p2-snapkv-figure1', arxiv_id='2404.14469', page=1, anchor='The graph shows the simplified workflow of SnapKV', highlight=['the selected prefix and observation windows constitute the new KV cache utilized for the generation'], figure=True, below=0),
    dict(name='p2-glm5-mla', arxiv_id='2602.15763', page=3, anchor='in our experiments with Muon optimizer, we find that MLA', highlight=['MLA with a 576-dimension latent KV-cache cannot match the performance of GQA with 8 query groups'], above=46, below=14, snap=False),
    dict(name='p2-glm5-table1', arxiv_id='2602.15763', page=4, anchor='Evaluation results for GQA-8 and variants of MLA', highlight=['Evaluation results for GQA-8 and variants of MLA', 'GQA-8', 'MLA + Muon Split'], above=8, below=72, snap=False),
    dict(name='p2-ml4-penalty', arxiv_id='mistral-large-4', page=5, anchor='models that perform equally well on language-modeling loss', highlight=['models that perform equally well on language-modeling loss can nevertheless perform very differently on downstream agentic tasks'], above=22, below=32, snap=False),
    dict(name='p2-ml4-score', arxiv_id='mistral-large-4', page=3, anchor='SWE-bench Verified [25] scores measured after midtraining', highlight=['decreased as we moved from full attention to SWA, and regressed further when applying CLA'], above=82, below=10, snap=False),
    dict(name='p2-msa2-shared', arxiv_id='2612.07395', page=2, anchor='The Main Branch adopts a shared-KV MQA', highlight=['all 128 query heads read a single cached vector serving as both the key and the value'], above=3, below=34, snap=False),
]
only = sys.argv[1:]
for j in JOBS:
    if not only or j['name'] in only: shot(**j)
