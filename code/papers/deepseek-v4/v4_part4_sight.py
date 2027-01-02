"""Part 4: which token works on which card? We build the compressor of CSA with the V4 code of the transformers library, tiny and with random
weights. First we check our own equations 9 to 12 against it, before the library normalizes the cards. Then we change one token at a time
and look which of OUR cards change. This tests the wiring, not the quality: nothing is trained.
It needs transformers 5.18.0. Later releases have no class DeepseekV4CSACompressor (checked: 5.27.1)."""
import torch, transformers
from transformers import DeepseekV4Config
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4CSACompressor
from common import Log, save

torch.manual_seed(0); M, D, C, N, WIN = 4, 64, 32, 24, 3
cfg = DeepseekV4Config(hidden_size=D, head_dim=C, num_attention_heads=4, num_hidden_layers=1, layer_types=['compressed_sparse_attention'], mlp_layer_types=['moe'], q_lora_rank=16,
                       o_groups=2, o_lora_rank=16, index_n_heads=4, index_head_dim=16, index_topk=64, sliding_window=WIN, max_position_embeddings=256, vocab_size=64, n_routed_experts=8,
                       moe_intermediate_size=32, attn_implementation='eager', rope_parameters=None)
log = Log('v4_part4_sight')


def cards(H, W_kv, W_z, B):
    """Equations 9 to 12. The library stores the two series side by side: first the one for the next card (b), then the one for this card (a)."""
    kv, z = H @ W_kv, H @ W_z
    Cb, Ca, Zb, Za = kv[:, :C], kv[:, C:], z[:, :C], z[:, C:]
    Bb, Ba, out = B[:, :C], B[:, C:], []
    for i in range(len(H) // M):
        now, old = slice(M * i, M * (i + 1)), slice(M * (i - 1), M * i)
        zs = torch.cat([Za[now] + Ba, Zb[old] + Bb if i else torch.full((M, C), -torch.inf)])
        cs = torch.cat([Ca[now], Cb[old] if i else torch.zeros(M, C)])
        S = zs.softmax(0)                                            # for each of the C numbers, the 8 weights add up to 1
        assert torch.allclose(S.sum(0), torch.ones(C))
        out.append((S * cs).sum(0))
    return torch.stack(out)


if __name__ == '__main__':
    with torch.no_grad():
        comp = DeepseekV4CSACompressor(cfg).eval(); comp.position_bias.normal_()
        H = torch.randn(1, N, D); pos = torch.arange(N)[None]
        seen = {}
        comp.kv_norm.register_forward_hook(lambda m, i, o: seen.__setitem__('x', i[0]))
        try:
            comp(H, torch.randn(1, N, 16), pos, None, 0)
        except Exception as e:
            print('after the cards were made:', type(e).__name__, e)
        mine = cards(H[0], comp.kv_proj.weight.T, comp.gate_proj.weight.T, comp.position_bias)
        err = (mine - seen['x'][0]).abs().max().item()
        log(f'our equations 9 to 12 against transformers {transformers.__version__}: largest difference {err:.1e}')
        log(f'({len(mine)} cards of {C} numbers, random weights, before the cards are normalized)')
        row = []
        for j in range(N):
            H2 = H.clone(); H2[0, j] += 1
            d = (cards(H2[0], comp.kv_proj.weight.T, comp.gate_proj.weight.T, comp.position_bias) - mine).abs().amax(1) > 1e-6
            row.append(d.nonzero()[:, 0].tolist())
        log('we change one token, and look which of our cards change (both counted from 1)')
        for i in range(N // M):
            assert all(r == row[M * i] for r in row[M * i:M * (i + 1)])
            log(f'  tokens {M * i + 1:>2} to {M * (i + 1):>2}: ' + ' and '.join(f'card {c + 1}' for c in row[M * i]))
        save('v4_part4_sight', {'err': err, 'touch': row})
