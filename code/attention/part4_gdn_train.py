"""part4_train.py, unchanged, but with the triangular solve of part4_fastgdn.py in place of the slow reference kernel.
usage: OUT=results/part4_runs/fast_gdn.json python part4_gdn_train.py gdn hybrid      (same options as part4_train.py)"""
import sys
src = open('part4_train.py').read().replace(
    'from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule',
    'from part4_fastgdn import fast_kernel as torch_chunk_gated_delta_rule')
exec(compile(src, 'part4_train.py', 'exec'))
