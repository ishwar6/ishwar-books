"""What the open models of 2025 and 2026 use for attention, from their own config files or reports.
Every row has the URL it comes from. Bytes per token use the formula of the series, 2 bytes per number:
  grouped-query layer  2 x H_kv x d_h x 2        (key and value)
  keys equal values    1.25 x H_kv x d_h x 2     (Gemma 4 global layers: one vector, plus the quarter that RoPE turns)
  MLA layer            (d_c + d_r) x 2           (one latent and one position key, shared by all heads)
Only layers that keep every token count. Window layers and linear or Mamba layers keep a fixed memory instead,
given apart in MiB (window: layers x W tokens x bytes; state: layers x heads x d_k x d_v x 2).
Index keys of sparse attention and short convolution states are left out.
usage: python part4_models.py [folder with the downloaded config files, to check the numbers]"""
import json, sys, os

HF = 'https://huggingface.co/%s/blob/main/config.json'
MiB = 2 ** 20


def gqa(layers, kv, d):
    return layers * 2 * kv * d * 2


def mla(layers, dc=512, dr=64):
    return layers * (dc + dr) * 2


def state(layers, heads, dk, dv):
    return layers * heads * dk * dv * 2


M = []
def add(name, lab, kind, attention, heads, kv_heads, position, context, grows, fixed_mib, src, note='', check=None):
    M.append(dict(name=name, lab=lab, kind=kind, attention=attention, heads=heads, kv_heads=kv_heads,
                  position=position, context=context, bytes_per_token=grows, fixed_mib=round(fixed_mib, 1), source=src, note=note, check=check or {}))

# ---- every layer sees every token (grouped-query or MLA)
add('Llama 3.3 70B', 'Meta', 'full', '80 full GQA layers', 64, 8, 'RoPE, llama3 scaling', 131072, gqa(80, 8, 128), 0,
    'https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py', 'context from the Llama 3 paper (128K)')
add('Qwen3-235B-A22B', 'Qwen', 'full', '94 full GQA layers', 64, 4, 'RoPE', 40960, gqa(94, 4, 128), 0, HF % 'Qwen/Qwen3-235B-A22B',
    '131,072 with YaRN per the model card', check=dict(num_hidden_layers=94, num_key_value_heads=4, head_dim=128))
add('GLM-4.5', 'Z.ai', 'full', '92 full GQA layers', 96, 8, 'partial RoPE (half)', 131072, gqa(92, 8, 128), 0, HF % 'zai-org/GLM-4.5',
    check=dict(num_hidden_layers=92, num_key_value_heads=8, head_dim=128))
add('MiniMax-M2', 'MiniMax', 'full', '62 full GQA layers', 48, 8, 'RoPE', 196608, gqa(62, 8, 128), 0, HF % 'MiniMaxAI/MiniMax-M2',
    'went back from a linear hybrid; see the MiniMax post', check=dict(num_hidden_layers=62, num_key_value_heads=8, head_dim=128))
add('Mistral Medium 3.5 128B', 'Mistral', 'full', '88 full GQA layers', 96, 8, 'RoPE, YaRN', 262144, gqa(88, 8, 128), 0,
    HF % 'mistralai/Mistral-Medium-3.5-128B', check=dict(num_hidden_layers=88, num_key_value_heads=8, head_dim=128))
add('Granite 4.2 30B', 'IBM', 'full', '64 full GQA layers', 32, 8, 'RoPE', 131072, gqa(64, 8, 128), 0, HF % 'ibm-granite/granite-4.2-30b',
    'Granite 4.0-H was a Mamba hybrid; 4.1 and 4.2 are plain attention again', check=dict(num_hidden_layers=64, num_key_value_heads=8))
add('Kimi K2', 'Moonshot', 'MLA', '61 MLA layers', 64, 'latent 512+64', 'RoPE, YaRN', 131072, mla(61), 0, HF % 'moonshotai/Kimi-K2-Instruct',
    'K2-Thinking to K2.7: same layers, 262,144 tokens', check=dict(num_hidden_layers=61, kv_lora_rank=512, qk_rope_head_dim=64))
# ---- window layers and global layers
add('Gemma 3 27B', 'Google', 'window + global', '52 window (1,024) + 10 global', 32, 16, 'RoPE', 131072, gqa(10, 16, 128),
    gqa(52, 16, 128) * 1024 / MiB, 'https://github.com/google-deepmind/gemma/blob/main/gemma/gm/nn/_gemma.py', 'context from the Gemma 3 report')
add('gpt-oss-120b', 'OpenAI', 'window + global', '18 window (128) + 18 full', 64, 8, 'RoPE, YaRN', 131072, gqa(18, 8, 64),
    gqa(18, 8, 64) * 128 / MiB, HF % 'openai/gpt-oss-120b', check=dict(num_hidden_layers=36, num_key_value_heads=8, head_dim=64, sliding_window=128))
add('Olmo 3.1 32B', 'Ai2', 'window + global', '48 window (4,096) + 16 full', 40, 8, 'RoPE, YaRN', 65536, gqa(16, 8, 128),
    gqa(48, 8, 128) * 4096 / MiB, HF % 'allenai/Olmo-3.1-32B-Instruct', check=dict(num_hidden_layers=64, num_key_value_heads=8, sliding_window=4096))
add('Gemma 4 31B', 'Google', 'window + global', '50 window (1,024) + 10 global', 32, '16 local, 4 global', 'RoPE local, p-RoPE 0.25 global', 262144,
    int(10 * 4 * 512 * 1.25 * 2), gqa(50, 16, 256) * 1024 / MiB, HF % 'google/gemma-4-31B-it',
    'global layers reuse keys as values (report, Section 2); our reading: the value is the key before p-RoPE turns a quarter of it, so 1.25 vectors are stored, 37.5% less than 2, as the report says', check=dict(num_hidden_layers=60, num_key_value_heads=16, num_global_key_value_heads=4, global_head_dim=512, sliding_window=1024))
add('MiMo-V2.5-Pro', 'Xiaomi', 'window + global', '60 window (128) + 10 full', 128, 8, 'RoPE', 1048576, 10 * 8 * (192 + 128) * 2,
    60 * 8 * (192 + 128) * 2 * 128 / MiB, HF % 'XiaomiMiMo/MiMo-V2.5-Pro', 'keys of 192 and values of 128', check=dict(num_hidden_layers=70, num_key_value_heads=8, head_dim=192, v_head_dim=128))
# ---- sparse attention
add('DeepSeek-V3.2', 'DeepSeek', 'MLA + sparse', '61 MLA layers, DSA top 2,048', 128, 'latent 512+64', 'RoPE, YaRN', 163840, mla(61), 0,
    HF % 'deepseek-ai/DeepSeek-V3.2', 'index keys not counted', check=dict(num_hidden_layers=61, kv_lora_rank=512, index_topk=2048))
add('GLM-5', 'Z.ai', 'MLA + sparse', '78 MLA layers, DSA top 2,048', 64, 'latent 512+64', 'RoPE', 202752, mla(78), 0, HF % 'zai-org/GLM-5',
    'GLM-5.2 and 5.3: 1,048,576 tokens', check=dict(num_hidden_layers=78, kv_lora_rank=512, index_topk=2048))
add('Mistral Large 4', 'Mistral', 'MLA + sparse', '72 MLA layers, DSA top 2,048; 9 reuse a cache', 64, 'latent 512+64', 'RoPE; every 4th layer none', 1048576,
    mla(54) + mla(9, 512, 0), 0, HF % 'mistralai/Mistral-Large-4-1T-A52B', '63 layers store: 54 with a position key, 9 without',
    check=dict(num_hidden_layers=72, kv_lora_rank=512, index_topk=2048))
add('MiniMax-M3', 'MiniMax', 'sparse', '60 GQA layers, 57 sparse (16 blocks of 128)', 64, 4, 'RoPE', 1048576, gqa(60, 4, 128), 0,
    HF % 'MiniMaxAI/MiniMax-M3', 'index keys not counted', check=dict(num_hidden_layers=60, num_key_value_heads=4, head_dim=128))
add('DeepSeek-V4-Flash', 'DeepSeek', 'compressed + sparse', '43 layers, entries for 4 or 128 tokens, window 128', 64, '1 shared', 'RoPE, YaRN', 1048576,
    3514, 0, 'https://arxiv.org/abs/2606.19348', 'DeepSeek\'s own packed number (FP8 parts), not our 2-byte formula')
add('DeepSeek-V4.1-Flash', 'DeepSeek', 'compressed + sparse', '40 layers, cache kept in 4 of them', 64, '1 shared', 'RoPE, YaRN', 1048576,
    890, 0, HF % 'deepseek-ai/DeepSeek-V4.1-Flash', 'DeepSeek\'s own packed number, from its V4.1 paper', check=dict(num_hidden_layers=40, kv_source_layer_ids=[2, 8, 14, 20]))
# ---- linear attention with a few attention layers
add('MiniMax-M1', 'MiniMax', 'linear hybrid', '70 lightning + 10 softmax', 64, 8, 'RoPE', 1000000, gqa(10, 8, 128), state(70, 64, 128, 128) / MiB,
    HF % 'MiniMaxAI/MiniMax-M1-80k', 'context 1M per the M1 paper', check=dict(num_hidden_layers=80, num_key_value_heads=8, head_dim=128))
add('Qwen3-Next-80B-A3B', 'Qwen', 'linear hybrid', '36 Gated DeltaNet + 12 gated attention', 16, 2, 'partial RoPE (quarter)', 262144, gqa(12, 2, 256),
    state(36, 32, 128, 128) / MiB, HF % 'Qwen/Qwen3-Next-80B-A3B-Instruct', check=dict(num_hidden_layers=48, num_key_value_heads=2, head_dim=256, linear_num_value_heads=32))
add('Kimi Linear 48B', 'Moonshot', 'linear hybrid', '20 KDA + 7 MLA (no position)', 32, 'latent 512+64', 'none in MLA', 1048576, mla(7),
    state(20, 32, 128, 128) / MiB, HF % 'moonshotai/Kimi-Linear-48B-A3B-Instruct', check=dict(num_hidden_layers=27, kv_lora_rank=512))
add('Qwen3.5-397B-A17B', 'Qwen', 'linear hybrid', '45 Gated DeltaNet + 15 gated attention', 32, 2, 'partial RoPE (quarter)', 262144, gqa(15, 2, 256),
    state(45, 64, 128, 128) / MiB, HF % 'Qwen/Qwen3.5-397B-A17B', check=dict(num_hidden_layers=60, num_key_value_heads=2, head_dim=256, linear_num_value_heads=64))
add('Qwen3.8-2.4T-A95B', 'Qwen', 'linear hybrid', '69 Gated DeltaNet + 23 gated attention', 64, 4, 'partial RoPE (quarter)', 262144, gqa(23, 4, 256),
    state(69, 128, 128, 128) / MiB, HF % 'Qwen/Qwen3.8-2.4T-A95B', check=dict(num_hidden_layers=92, num_key_value_heads=4, head_dim=256, linear_num_value_heads=128))
add('Kimi K3', 'Moonshot', 'linear hybrid', '69 KDA + 24 gated MLA (no position)', 96, 'latent 512+64', 'none in MLA', 1048576, mla(24),
    state(69, 96, 128, 128) / MiB, HF % 'moonshotai/Kimi-K3', 'Kimi K3.1-Pro: the 24 MLA layers become sparse (top 2,048)', check=dict(num_hidden_layers=93, kv_lora_rank=512))
add('GLM-5.3-Flash', 'Z.ai', 'linear + sparse', '34 KDA + 11 sparse MLA (no position)', 64, 'latent 512', 'none in MLA', 1048576, mla(11, 512, 0),
    state(34, 64, 128, 128) / MiB, HF % 'zai-org/GLM-5.3-Flash', check=dict(num_hidden_layers=45, kv_lora_rank=512, qk_rope_head_dim=0))
add('Qwen4-35B-A3B', 'Qwen', 'linear + sparse', '30 Gated DeltaNet + 10 sparse (QSA)', 16, 2, 'partial RoPE (quarter)', 1048576, gqa(10, 2, 256),
    state(30, 32, 128, 128) / MiB, HF % 'Qwen/Qwen4-35B-A3B', 'index keys not counted', check=dict(num_hidden_layers=40, num_key_value_heads=2, head_dim=256, indexer_budget=2048))
# ---- Mamba-2 with a few attention layers
add('Granite 4.0-H Small', 'IBM', 'Mamba hybrid', '36 Mamba-2 + 4 attention', 32, 8, 'none', 131072, gqa(4, 8, 128), state(36, 128, 128, 64) / MiB,
    HF % 'ibm-granite/granite-4.0-h-small', check=dict(num_hidden_layers=40, num_key_value_heads=8, position_embedding_type='nope'))
add('Nemotron 3 Nano 30B-A3B', 'NVIDIA', 'Mamba hybrid', '23 Mamba-2 + 6 attention (+23 MoE)', 32, 2, 'none', 262144, gqa(6, 2, 128),
    state(23, 64, 128, 64) / MiB, HF % 'nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16', check=dict(num_key_value_heads=2, head_dim=128, mamba_num_heads=64))
add('Nemotron 3 Ultra 550B-A55B', 'NVIDIA', 'Mamba hybrid', '48 Mamba-2 + 12 attention (+48 MoE)', 64, 2, 'none', 262144, gqa(12, 2, 128),
    state(48, 256, 128, 64) / MiB, HF % 'nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16', check=dict(num_key_value_heads=2, head_dim=128, mamba_num_heads=256))
add('Jamba2 Mini', 'AI21', 'Mamba hybrid', '28 Mamba + 4 attention', 32, 8, 'none', 262144, gqa(4, 8, 128), 28 * 8192 * 16 * 2 / MiB, HF % 'ai21labs/AI21-Jamba2-Mini',
    'Mamba-1 state: 28 layers x 8,192 channels x 16 numbers (short convolutions not counted)', check=dict(num_hidden_layers=32, num_key_value_heads=8, attn_layer_period=8))


def checked(folder):
    bad = 0
    for m in M:
        if not m['check']: continue
        repo = m['source'].split('huggingface.co/')[1].split('/blob')[0].replace('/', '_')
        d = json.load(open(os.path.join(folder, repo + '.json')))
        d = d.get('text_config', d) if 'num_hidden_layers' not in d or 'text_config' in d and 'num_hidden_layers' in d['text_config'] else d
        for k, v in m['check'].items():
            if d.get(k) != v:
                bad += 1; print('  differs:', m['name'], k, d.get(k), 'not', v)
    return bad


if __name__ == '__main__':
    if len(sys.argv) > 1:
        print('checked against the config files:', 'all fields agree' if checked(sys.argv[1]) == 0 else 'see above')
    for m in M: m.pop('check')
    json.dump({'convention': __doc__.split('usage')[0].strip(), 'models': M}, open('results/part4_models.json', 'w'), indent=1)
    for m in sorted(M, key=lambda m: -m['bytes_per_token']):
        print('%-27s %-20s %9s B/token  fixed %7.1f MiB  context %9s  %s' % (m['name'], m['kind'], f"{m['bytes_per_token']:,}", m['fixed_mib'], f"{m['context']:,}", m['attention']))
