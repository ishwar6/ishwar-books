---
title: "Real Weights in Our Own Code"
description: "We copy 254 tensors of a released English-to-German model into our Transformer. Five sentences come out word for word the same, one funny mistake included."
part: 7.3
covers: "§6.1 (decoding), checked against MarianMT"
date: 2026-10-18
tags: [transformer, pytorch, from-scratch, attention, training, beam-search]
---

A copy of a piano is easy to test. Give it to a pianist, play the same piece on both, and listen.

Our piano is [the Transformer that we wrote ourselves](tr-layers-and-the-whole-model.md), and the piece is a set of trained weights. If one mask, one scale or one transpose is wrong, we should hear it. This page copies the weights of a released translator into our code. Then it writes sentences in two ways: **greedy**, which takes the best next word, and **beam search**, which keeps several sentences open.

## Loading a released model: Marian

A from-scratch model that only matches single layers could still be wrong as a whole. The strongest test is to load real trained weights and get real translations. We use `Helsinki-NLP/opus-mt-en-de`, an English to German model with the paper's base shape: 6 + 6 layers, $$d_{\text{model}} = 512$$, 8 heads, $$d_{ff} = 2048$$. It was trained with the Marian toolkit; the `transformers` library runs it as `MarianMTModel`.

Marian differs from the paper in four small ways. Our `Config` has a setting for each one, so the same code runs both. (The extra vector is always added. It starts at zero, and the loader fills it.)

| Difference | The paper | Marian | Our switch |
|---|---|---|---|
| Biases in $$W^Q, W^K, W^V, W^O$$ | none in the formulas | yes | `bias=True` |
| Extra vector added to the logits | not mentioned | `final_logits_bias` | `final_logits_bias=True` |
| Feed-forward activation | ReLU | swish | `activation='swish'` |
| Position table layout | sin, cos, sin, cos, ... | all sines, then all cosines | `pos_layout='sin_then_cos'` |

The loader maps every tensor by name. Marian calls the query matrix of layer 3 `model.encoder.layers.3.self_attn.q_proj.weight`; we call it `encoder.layers.3.self_attn.W_q.weight`. A table holds the part names and a few lines handle the layer norms:

```python
LAYER_PARTS = {
    'self_attn.q_proj': 'self_attn.W_q',
    'self_attn.k_proj': 'self_attn.W_k',
    'self_attn.v_proj': 'self_attn.W_v',
    'self_attn.out_proj': 'self_attn.W_o',
    'encoder_attn.q_proj': 'cross_attn.W_q',          # decoder only: queries from the decoder
    'encoder_attn.k_proj': 'cross_attn.W_k',          # keys and values from the encoder output
    'encoder_attn.v_proj': 'cross_attn.W_v',
    'encoder_attn.out_proj': 'cross_attn.W_o',
    'self_attn_layer_norm': 'add_norm_1.norm',        # after self-attention
    'fc1': 'ffn.W_1',
    'fc2': 'ffn.W_2',
}
```

```python
def our_name(marian_name):
    """Map one Marian tensor name to our tensor name. Returns None for tensors we do not copy (with the reason)."""
    if marian_name == 'model.shared.weight':
        return 'embedding.table.weight'                       # the one shared table (§3.4)
    if marian_name in ('model.encoder.embed_tokens.weight', 'model.decoder.embed_tokens.weight', 'lm_head.weight'):
        return None                                           # the same table again (tied); checked below
    if marian_name.endswith('embed_positions.weight'):
        return None                                           # fixed sinusoids, not learned; checked below
    if marian_name == 'final_logits_bias':
        return 'logits_bias'                                  # difference 2
    m = re.match(r'model\.(encoder|decoder)\.layers\.(\d+)\.(.+)\.(weight|bias)$', marian_name)
    if not m:
        raise KeyError(marian_name)
    stack, i, part, kind = m.groups()
    if part == 'final_layer_norm':                            # the norm after the feed-forward network
        part_ours = 'add_norm_2.norm' if stack == 'encoder' else 'add_norm_3.norm'
    elif part == 'encoder_attn_layer_norm':                   # decoder only: the norm after cross-attention
        part_ours = 'add_norm_2.norm'
    else:
        part_ours = LAYER_PARTS[part]
    return f'{stack}.layers.{i}.{part_ours}.{kind}'
```

Both libraries store an `nn.Linear` weight as (output size, input size), so each tensor copies with no transpose. After the copy, the loader checks that every one of our learned tensors was filled. It also checks that the three tied copies in Marian are really one table, and that Marian's position table equals ours.

```text
== 1. Copy the weights
Marian tensors: 259, copied into our model: 254
not copied: encoder/decoder embed_tokens and lm_head (the same table as model.shared),
            encoder/decoder embed_positions (fixed sinusoids, not learned)
our sin_then_cos table vs Marian's position table, max abs difference: 3.4e-05
parameters: ours 73,886,208, Marian 74,410,496
gap: 524,288 = 2 x 512 x 512, the two fixed position tables that Marian stores as (frozen) parameters
```

Of the 259 tensors, 254 are copied. The other five are explained: three are the shared table again, and two are position tables that our code computes. Our table differs from Marian's by at most 0.000034, because the two compute the sines with different float precision. The parameter counts differ by exactly the two position tables.

Now the real test. We send five English sentences through both models and compare three things. First, the encoder output. Second, the logits when both decoders read the same German words, which is called teacher forcing. Third, complete translations that each model writes alone. There, one early difference could change every later word.

```text
== 2. Encoder output
src (5, 15) -> memory (5, 15, 512); max abs difference on real tokens: 1.91e-06
size of the numbers: max abs value 9.03

== 3. Decoder logits (teacher forcing with Marian's own German translation)
target (5, 15) -> logits (5, 15, 58101); max abs difference: 2.67e-05
same top token at 100.0% of 55 positions

== 4. Greedy translation: ours vs MarianMTModel.generate(num_beams=1)
EN    The cat sat on the mat.
ours  Die Katze saß auf der Matte.
        (same as MarianMTModel)
EN    Attention is all you need.
ours  Achtung ist alles, was du brauchst.
        (same as MarianMTModel)
EN    The weather is nice today, so we will walk to the station.
ours  Das Wetter ist heute schön, so dass wir zum Bahnhof gehen.
        (same as MarianMTModel)
EN    I have read this book twice.
ours  Ich habe dieses Buch zweimal gelesen.
        (same as MarianMTModel)
EN    Neural networks learn from examples.
ours  Neuronale Netzwerke lernen aus Beispielen.
        (same as MarianMTModel)
identical: 5 of 5
```

After six encoder layers, the outputs agree to 0.0000019, on numbers as large as 9. After six more decoder layers and a projection onto 58,101 tokens, the logits agree to 0.000027. The top token is the same at all 55 real positions. And when each model writes alone, all five translations are identical, word for word.

"Achtung ist alles, was du brauchst" is a fun error. "Achtung" means attention in the sense of "watch out!". Both models make it, because both are the same model. Our code reproduces the trained network, including its mistakes.

## Writing a sentence: greedy decoding and beam search {§6.1}

The model predicts one token at a time. To write a whole sentence, we give it the start token and pick a next token. We add that token to the input and repeat until the model writes the end token.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="Writing a sentence: encode once, then the decoder picks the next token, the token joins the input, and it repeats until the end token."><path class="sk-f1" d="M26 48L238 48Q250 48 250 60L250 120Q250 132 238 132L26 132Q14 132 14 120L14 60Q14 48 26 48Z"/><path class="sk-l1 sk-hatch" d="M17.2 50.7 C17.2 50.7, 17.2 50.7, 17.2 50.7 M17.2 50.7 C17.2 50.7, 17.2 50.7, 17.2 50.7 M15.2 66.5 C21.7 61.4, 24.4 58.6, 29.9 51.4 M16.1 65.1 C20.2 61.8, 23.5 58.7, 27.7 51.7 M17.8 80 C27.2 69.9, 36.1 57.5, 41.3 52 M16.3 79.1 C22.5 70.6, 30.1 62.8, 40.7 51.1 M15.4 91.2 C28.2 80.5, 41.1 66.9, 51.3 49.4 M16.4 92.5 C27.6 79.4, 38.6 68.9, 52.7 50.7 M17.2 104.8 C27.5 92.3, 36.1 80.1, 64 52.7 M17.8 105.1 C34.9 87.3, 52.7 66.7, 64.5 51.8 M17.8 118.1 C32.1 101.8, 49 84.4, 74.7 50.2 M17.5 119.4 C36.9 95.7, 57 73.4, 77 51.5 M20.9 128.8 C39.6 103.4, 60.4 78, 88.2 49.3 M20.6 129.9 C37 110.4, 52.1 92, 88.1 49.9 M32.5 130.1 C44 113, 62.2 96.2, 98.9 53.4 M31.3 128.9 C49.1 109.5, 64.7 89.9, 100.6 52.2 M45.3 129 C58.3 111, 74.6 93.1, 112.4 50.2 M43.7 129 C68.5 101.7, 91.5 73.6, 113.2 50.8 M54.2 129.5 C78.4 108.4, 95 82.9, 122.6 49.4 M56.8 128.6 C72.3 111.3, 86.8 93.9, 125.1 51.3 M66.2 128.9 C89.7 103.7, 113.5 77.2, 137 49.2 M68.7 129.4 C90.8 103.7, 112.5 78.5, 135.7 51.9 M78.7 127.2 C106.4 99.3, 132.7 69.7, 148.4 52.7 M79.5 128.8 C105.2 98.3, 133.7 68.7, 148.2 50.9 M91.1 130.9 C107.5 112.3, 125.6 95.5, 162.3 50 M90.7 130.6 C115.9 101.1, 142.2 73.1, 160.1 50.7 M103.3 131.8 C126.7 103.3, 152 76, 172.8 53 M104.5 129.9 C117.4 112.9, 133.7 96.6, 171.3 51.7 M115.7 127.8 C143.6 99.1, 169.2 67, 183.8 52.3 M115.7 129.4 C135.8 107.8, 153.7 86.1, 183.3 52 M127.3 128.5 C145.2 111.1, 163 89.1, 195.1 51 M128.7 128.6 C149.9 104.4, 172.6 79.3, 195.9 51.1 M138.9 127.5 C160.2 106.1, 183.8 79.8, 209.9 52.5 M139.3 128.3 C157.9 109, 176.1 86.7, 208.3 51.8 M149.5 129.5 C177.1 99.6, 199.5 73.9, 220.3 51.2 M151.3 128.5 C168.9 110.8, 184.2 92, 221 51.6 M162.9 130.9 C183.9 102.8, 207.4 76.6, 233 50.5 M162.8 130.8 C182.6 106.2, 202.1 84.3, 231.9 52.4 M173.5 130.6 C192.4 111.5, 213.1 87.6, 245.3 49.3 M174.5 129.5 C193.7 108.2, 211.7 87.8, 243.6 50.6 M187.9 127.7 C210.9 104.4, 231.2 78.7, 246.5 59.8 M187.9 130.5 C207.3 105.5, 229.1 82.7, 248 59.6 M197.4 127.9 C210.7 118.4, 220.3 103.9, 247.4 72.5 M198.2 129.2 C211.1 116.6, 222.3 103.7, 246.2 73.6 M211.2 129 C218.3 120.2, 228.6 107, 245.2 89 M211.3 130.3 C223.4 112.8, 237.5 99.9, 246.3 87.8 M222 129.7 C228.8 126.1, 231.4 119.7, 248.9 102.9 M223.2 128.4 C230.6 120.9, 238.9 111.3, 247 100.4 M235.1 128.5 C239.2 127.6, 241.5 122.9, 247.2 115.5 M234.6 130.2 C238.6 125.2, 241.9 120, 246.6 115.1"/><path class="sk-l1" d="M26.8 49.7 C67.9 45.8, 112.3 46.6, 237.7 49.1 M25.8 47.1 C105.1 46.4, 182.9 47.8, 238.3 47.1 M238 48 C247.8 46.1, 250 50.7, 250.9 58.5 M237.8 48.4 C244.8 49.2, 248.8 52.7, 251.1 61.4 M250.3 58.1 C248.8 74.8, 250.1 89.1, 248 122 M250.3 60.3 C250.2 73.6, 249.4 85.5, 249 119.9 M250 120 C250.7 126, 244.6 134.1, 236.8 131.7 M251.1 118.5 C251.3 128.3, 245.7 132.1, 237.9 134 M236.8 132.3 C155.8 131.2, 72.5 132.8, 27.9 133.5 M238.5 132.9 C179.9 132.2, 119.8 131.7, 26 131.9 M26 132 C20.1 131.9, 16 125.9, 15.5 118.1 M24.3 130.4 C18.9 133.3, 13.9 128.9, 12.6 118.8 M12.6 118.5 C13.8 103.2, 14.6 84.1, 14.8 61.8 M14.2 119.5 C13.8 102.8, 13.1 86.5, 13.9 59.2 M14 60 C15.1 49.8, 19.6 47.1, 24.6 47.9 M15.2 60.9 C15.4 50.1, 17.1 46.4, 26 47.5 M26 48 C26 48, 26 48, 26 48 M26 48 C26 48, 26 48, 26 48"/><text class="sk-t sk-b" x="132" y="84" font-size="20" text-anchor="middle">encoder</text><text class="sk-t sk-cq" x="132" y="109.6" font-size="19.5" text-anchor="middle">runs once</text><text class="sk-t" x="132" y="28" font-size="20" text-anchor="middle">English sentence</text><path class="sk-l1 sk-thick" d="M255.7 90.7 C272 88.5, 284.5 90.6, 330.9 89.5 M256.2 90.4 C285 89.4, 314.9 90.3, 330.9 90.9"/><path class="sk-l1" d="M329.4 89.9 C327.3 91.9, 325.7 92.9, 318.1 97.5 M330.2 89.9 C327.4 91, 325.2 92.6, 318.5 96.9"/><path class="sk-l1" d="M330.6 89.5 C327.9 89, 326.2 87.7, 318.6 83.4 M330.3 90.4 C327.7 88.9, 325.2 87.2, 318.7 83.4"/><path class="sk-f2" d="M348 48L574 48Q586 48 586 60L586 120Q586 132 574 132L348 132Q336 132 336 120L336 60Q336 48 348 48Z"/><path class="sk-l2" d="M348.3 49.5 C391.5 49.4, 437.7 50.6, 574.4 46.8 M347.3 48.2 C406.2 48.3, 463.8 47.5, 574 48 M574 48 C581.4 48.5, 587.1 51.1, 584 58.8 M574.8 47.4 C581.5 46, 588 51.8, 583.9 58.3 M587.5 60.4 C584.1 81.2, 583.8 104.8, 586.3 121.9 M585.8 61 C586.4 73.9, 586.4 87.9, 586.2 120.4 M586 120 C585.9 128.4, 583.2 134, 573.3 130.4 M586.6 118.9 C586.6 129.7, 580.3 133.4, 572.5 131.3 M575 131.6 C511.3 132.9, 447.8 131.5, 349.8 131.4 M574.3 132.8 C524.8 132.1, 476 132.4, 348.5 132.4 M348 132 C339.9 132.9, 337.9 128.1, 337.2 120.4 M346.5 130.6 C337.6 130.1, 334.6 128.1, 335.2 119.5 M334.9 118.8 C337.2 97.5, 334 77.1, 333.9 59.4 M336.9 119.9 C334.8 101.9, 336 81.3, 336.4 60.5 M336 60 C334.4 52.1, 341.3 49.9, 349.3 46.7 M334.6 58 C336.8 50.4, 342.5 46.9, 346.7 48.4 M348 48 C348 48, 348 48, 348 48 M348 48 C348 48, 348 48, 348 48"/><text class="sk-t sk-b" x="461" y="84" font-size="20" text-anchor="middle">decoder</text><text class="sk-t sk-cq" x="461" y="109.6" font-size="19.5" text-anchor="middle">runs once per token</text><path class="sk-l2" d="M460.1 138.6 C460.3 146.6, 461.3 158.9, 462.9 187.2 M460.5 137.4 C460.1 152, 459.4 163.7, 461.5 185.8"/><path class="sk-l2" d="M460.2 185.8 C460.3 183.1, 457.6 182.2, 453.9 174.7 M461 186.3 C458.7 182.8, 457.1 179.5, 454.6 174.7"/><path class="sk-l2" d="M461.3 185.4 C462.1 184.4, 463.6 180.8, 467.7 175.6 M461.1 186 C463.3 182.5, 465 178.7, 467.4 174.6"/><path class="sk-f2" d="M348 192L574 192Q586 192 586 204L586 250Q586 262 574 262L348 262Q336 262 336 250L336 204Q336 192 348 192Z"/><path class="sk-l2" d="M347.7 193.3 C394 192, 439.4 189.8, 575.2 192.3 M348.6 191.3 C425.2 192.3, 502.8 193.1, 573.7 191.1 M574 192 C583.4 190.4, 583.8 195.5, 585.6 203.1 M575.9 190.5 C582.1 191.9, 586.1 194.9, 585.7 204.3 M584.3 202.3 C584.9 215.6, 587.5 228.3, 584.2 251.8 M585.4 203.5 C584.6 214.8, 585.3 225.3, 585.1 250.9 M586 250 C585.1 256.3, 581.4 263.9, 573.8 263.5 M586.1 249.3 C586 256.1, 583.9 259.7, 576.3 263.5 M573.5 260.8 C487.2 264.7, 403.9 264, 349.8 263.1 M574 262.8 C494.3 263.9, 413.5 263, 347.1 262.8 M348 262 C342.1 264, 337.8 255.9, 336.9 248.4 M346.7 260.9 C339.3 262.1, 338.3 257.3, 335.8 250.2 M335.3 249.2 C334.3 231.7, 335.8 215.3, 335.4 205.4 M335.3 250.2 C335.3 233.7, 336.1 216.1, 336.9 203.6 M336 204 C336 193.9, 340.9 192.4, 347.5 193.9 M336.3 203.6 C336.2 194.8, 340.8 191.4, 350.5 193.4 M348 192 C348 192, 348 192, 348 192 M348 192 C348 192, 348 192, 348 192"/><text class="sk-t sk-b" x="461" y="233.8" font-size="20" text-anchor="middle">most likely token</text><path class="sk-l2" d="M328.4 227.4 C313.6 226.2, 298.7 224.9, 254.4 225.5 M331.1 227.5 C302.6 226.2, 275.7 226.5, 256.1 227.9"/><path class="sk-l2" d="M256.6 226.7 C258.3 225.2, 260.4 223.8, 267 220.7 M255.7 226.9 C260.6 224.2, 264.7 221.5, 267.4 220.5"/><path class="sk-l2" d="M256.1 226.3 C259 227.6, 261 229.4, 267.5 233.5 M255.9 226.6 C258.4 228.2, 260.4 230, 267.5 233.8"/><path class="sk-f0" d="M26 192L238 192Q250 192 250 204L250 250Q250 262 238 262L26 262Q14 262 14 250L14 204Q14 192 26 192Z"/><path class="sk-l0" d="M25.2 193.2 C68 195.6, 109.7 193.7, 236.2 193.8 M26 192.3 C73.9 192.2, 123 192.8, 237.4 192.1 M238 192 C245 192.8, 248.9 196, 251.1 203.5 M236.5 194 C246.8 193.7, 248.2 193.9, 251.5 206.3 M249.6 204.7 C248.4 220.3, 249.5 240.7, 250.5 251.7 M249 204.2 C250.1 214.9, 251.6 227.5, 250.3 249.2 M250 250 C248.3 258.6, 248 263.9, 238.3 262.3 M249.5 249.6 C249.4 257.5, 246.5 261, 238.9 260.8 M239.8 263.8 C179.9 262.6, 122 262.7, 27.9 261 M237.8 262.7 C177 263.7, 113.6 263.6, 25.6 261.4 M26 262 C17.8 260.6, 15.7 258.2, 14.6 250.7 M24.9 261.2 C19 264, 15 256.5, 14.4 250.8 M13.7 249.5 C13.6 240.2, 15.6 228, 15 203 M14 250.5 C14.6 231.2, 12.8 214.1, 13.1 204.9 M14 204 C15.7 196.1, 18.6 190.8, 28.1 192.8 M16 205.1 C13.7 195.1, 17.1 191.9, 27.2 194.4 M26 192 C26 192, 26 192, 26 192 M26 192 C26 192, 26 192, 26 192"/><text class="sk-t" x="132" y="233.8" font-size="20" text-anchor="middle">is it the end?</text><path class="sk-l3" d="M77.8 268.3 C81.8 279.3, 80.7 289.2, 79.3 322.3 M80.4 267.5 C78.6 280.4, 79.2 293.9, 79.8 321.8"/><path class="sk-l3" d="M80.3 321.7 C78.2 319.6, 77.9 317.5, 73.5 310.3 M80.3 322.3 C78.5 319.4, 76.7 316.2, 73.4 310.7"/><path class="sk-l3" d="M79.9 321.3 C81.5 319.3, 82.3 317.6, 87.4 311.3 M79.6 322 C81.9 319, 83.8 315.4, 87 310.6"/><text class="sk-t sk-c3 sk-b" x="94" y="302" font-size="20" text-anchor="start">yes</text><path class="sk-f3" d="M26 328L162 328Q174 328 174 340L174 382Q174 394 162 394L26 394Q14 394 14 382L14 340Q14 328 26 328Z"/><path class="sk-l3" d="M24.4 329.2 C51.4 330.4, 81 328.8, 160.8 327.4 M25.4 327.3 C68 329.7, 110 330.1, 161 327 M162 328 C171 326.8, 174 332.4, 172.2 339.8 M161.5 329.1 C171.4 326.5, 175.4 334.1, 172.3 339.2 M174.8 338.6 C173.1 354.9, 172.7 368.1, 172.4 383.6 M174.8 340.9 C174.4 350, 174.4 361.3, 173.2 381.7 M174 382 C176 388.5, 170.2 395.8, 162.8 393 M173 382 C172.7 390.9, 169 394.3, 161.6 395.1 M162.2 395.2 C112.9 392, 64.4 393, 28.1 394.8 M161.5 394.8 C130.4 393, 98.8 393.7, 26 393.8 M26 394 C20 393.7, 15.5 388, 14.2 380.7 M25.2 393.5 C15.7 392.8, 13.7 387.6, 15 383.5 M14.1 381.8 C15 368.3, 12.9 356.5, 12.1 341 M14.6 382.8 C13.7 372.9, 13.8 362.3, 13.6 339.9 M14 340 C13 329.9, 18.3 329.7, 26.3 327.6 M13.3 338.3 C13.1 331.4, 20.4 328.4, 25.9 326.4 M26 328 C26 328, 26 328, 26 328 M26 328 C26 328, 26 328, 26 328"/><text class="sk-t sk-b" x="94" y="367.8" font-size="20" text-anchor="middle">done</text><path class="sk-l2" d="M201.6 268.1 C211.9 280.8, 226.5 291.2, 262.2 324 M199.8 268.7 C222 285.8, 241.8 303.5, 261.4 322.9"/><path class="sk-l2" d="M262.1 321.6 C260.1 321.7, 256.7 321.5, 249.7 319.8 M262.1 322 C257.6 321.3, 252.6 320.2, 249.2 320"/><path class="sk-l2" d="M261.7 321.2 C261 319.3, 260.8 317.5, 257.4 309.1 M262.2 321.7 C260.5 317.3, 259.1 312.9, 258.1 309.8"/><text class="sk-t sk-c2 sk-b" x="248" y="294" font-size="20" text-anchor="start">no</text><path class="sk-f0" d="M222 328L448 328Q460 328 460 340L460 382Q460 394 448 394L222 394Q210 394 210 382L210 340Q210 328 222 328Z"/><path class="sk-l0" d="M220.1 328.9 C268.2 324.9, 310.9 327.7, 447.8 328.9 M222.8 328.4 C311.3 330.1, 401.3 330.2, 448.7 328.1 M448 328 C454.7 329.1, 461.1 332.8, 459.8 340.2 M448.5 328.1 C458.1 328.4, 459.5 333.2, 460.1 341.2 M462 341 C459.8 350.7, 462.2 358.3, 460.7 383.5 M460.3 339.4 C460.8 352.3, 459.3 363.3, 460.4 382.2 M460 382 C461.2 390.9, 454.4 395.7, 449.3 396.1 M458.4 382.4 C458.1 392.3, 453.6 395.6, 446.2 392.3 M446.7 394.2 C390.8 393.2, 330.7 391.1, 223.8 392.6 M447.4 394.6 C365.2 394.3, 280.9 393.8, 222.5 394.3 M222 394 C213.7 394.7, 211.4 390.2, 209.9 383 M221.4 393.8 C213.4 394.7, 208.4 391.9, 211.6 384.2 M210.4 382.2 C212.3 367.9, 210.7 355.5, 209.6 338.6 M209.1 380.9 C210 370.5, 209.7 358.5, 210.1 339 M210 340 C210.6 332.2, 214 328.1, 220.6 326.4 M211 339.8 C208.5 331.7, 214.7 328.8, 220.6 327.4 M222 328 C222 328, 222 328, 222 328 M222 328 C222 328, 222 328, 222 328"/><text class="sk-t" x="335" y="367.8" font-size="20" text-anchor="middle">add it to the input</text><path class="sk-l2" d="M464.9 360.9 C488.6 363.1, 515.8 363.2, 595.1 360.3 M463.1 360.6 C493.3 359.7, 521.5 359.1, 593.1 360.8"/><path class="sk-l2" d="M593.8 360.1 C594.1 307.5, 594.7 250.9, 592.4 91.5 M593.6 361.8 C593.7 295.3, 593.2 230.9, 593.6 89.6"/><path class="sk-l2" d="M595.5 90.6 C594.2 90, 593.1 89.5, 589.8 90.1 M596 90.1 C594.3 89.7, 593.1 89.8, 590 89.8"/><path class="sk-l2" d="M590.6 90.3 C592.1 88.4, 594.5 86.8, 601.4 82.7 M590.1 89.8 C592.8 87.7, 596.2 86.5, 601.3 82.9"/><path class="sk-l2" d="M590.1 89.9 C592.8 90.7, 595.1 92.2, 601.8 97.1 M590.2 90.3 C593.6 92.4, 597.1 94.1, 601.5 97"/></svg><figcaption>In short: the encoder runs one time, and the decoder runs again for each new token.</figcaption></figure>

> [!DEFINITION] Greedy decoding
> At each step, take the single most likely next token. It is fast, but an early choice can never be undone, even if it leads to a poor sentence.

```python
@torch.no_grad()
def greedy_decode(model, src_ids, bos_id, eos_id, max_len=64):
    """Encode once, then add the most probable next token, one step at a time, until every row has eos.
    src_ids: (b, n). Returns (b, <= max_len + 1) ids that start with bos_id."""
    model.eval()
    memory, src_mask = model.encode(src_ids)
    b = src_ids.size(0)
    out = torch.full((b, 1), bos_id, dtype=torch.long, device=src_ids.device)   # (b, 1): start token
    done = torch.zeros(b, dtype=torch.bool, device=src_ids.device)
    for _ in range(max_len):
        logits = model.decode(out, memory, src_mask)          # (b, t, vocab): we re-run the whole prefix
        next_id = logits[:, -1].argmax(-1)                    # (b,): best token after the last position
        next_id = torch.where(done, torch.full_like(next_id, model.cfg.pad_id), next_id)  # pad finished rows
        out = torch.cat([out, next_id.unsqueeze(1)], dim=1)
        done = done | (next_id == eos_id)
        if bool(done.all()):
            break
    return out
```

Our loop runs the decoder on the whole prefix at each step. That repeats work: real systems keep the keys and values of earlier positions in a cache. We keep the slow version because it has fewer moving parts, and the outputs are the same.

> [!PAPER] · §6.1
> [![Section 6.1: beam search with a beam size of 4 and length penalty alpha = 0.6, and a maximum output length of input length + 50](/img/papers/transformer/p7-beam.png)](/img/papers/transformer/p7-beam.png)
>
> **What it says:** "We used beam search with a beam size of 4 and length penalty $$\alpha = 0.6$$". The maximum output length is "input length + 50".
>
> **What it means:**
>
> Beam search keeps the 4 best partial sentences, not only one. At each step it extends each of them by every possible token, scores all the new candidates, and keeps the best 4 again. A choice that looks second best now can win two words later.
>
> The score of a sentence is the sum of the log-probabilities of its tokens. Each new token can only lower the sum, so longer sentences tend to score lower. The length penalty divides the score by $$((5 + |Y|)/6)^{\alpha}$$, where $$|Y|$$ is the length, so that a good long sentence can beat a short one.

> [!DEFINITION] Beam search
> A search that keeps the $$k$$ best partial outputs at every step (the beam). With $$k = 1$$ it is greedy decoding. The paper uses $$k = 4$$.

Our `beam_search` in `model.py` is a simple version of this for one sentence, with the paper's beam of 4 and α of 0.6. It differs in three details. It writes at most 64 tokens, it counts the start token in the length, and it stops when four sentences are finished. Such choices can change the result. On two of our sentences:

```text
== 5. Our beam search (beam 4, length penalty alpha 0.6, as in §6.1)
EN    The weather is nice today, so we will walk to the station.
beam  Das Wetter ist heute schön, also gehen wir zum Bahnhof.
EN    I have read this book twice.
beam  Ich habe dieses Buch zweimal gelesen.
```

For the short sentence, beam search finds the greedy answer again. For the long one, it finds a different sentence: "also gehen wir zum Bahnhof" ("so we go to the station") in place of "so dass wir zum Bahnhof gehen" ("so that we go to the station"). The beam version is closer to the English meaning. One example proves nothing about quality, but it shows that the two searches can disagree.

> [!TIP] Try it yourself
> The released model starts every output with its padding token. What would go wrong if our decoder also hid padding in the target?
>
> <details><summary>Show the answer</summary>
>
> It would hide the start token. The first position would have nothing that it may look at, and the later positions would miss the start signal too.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Every tensor has a partner.** We copied 254 of the 259. The other five are the shared table again and the fixed positions.
> - **The numbers agree:** encoder outputs to $$1.9 \times 10^{-6}$$ and logits to $$2.7 \times 10^{-5}$$.
> - **All five translations are identical,** with the wrong "Achtung" for "attention" too.
> - **Greedy and beam search can disagree.** On one of our two test sentences they did.

## Check yourself

<details><summary>Why does this test say more than the tests of single layers?</summary>

It runs all blocks together, with trained weights. An error between the blocks would show.

</details>

<details><summary>What does the test not prove?</summary>

That our code can learn. It checks the forward pass only, and only with these settings and sentences.

</details>

<details><summary>Why do the two parameter counts differ by 524,288?</summary>

Marian stores two tables of positions, $$2 \times 512 \times 512$$ numbers. Our code computes them.

</details>

**Next:** the last proof: [our code learns something from nothing](tr-train-a-small-transformer.md).

## The paper and the code

`tx_part7_marian.py` runs the comparison. The loader is `scratch/load_marian.py`.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.1 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts and the package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

