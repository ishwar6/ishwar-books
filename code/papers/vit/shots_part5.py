"""Highlighted excerpts of the ViT paper for Part 5 (Sections 4.4 to 4.6, Figures 5 to 14, Tables 6 and 8, Appendix B.1.2 and
D.2 to D.8), and of the two papers that explain its methods: attention rollout (Abnar and Zuidema) and BERT's 80/10/10 rule."""
from paper_shots import run

JOBS = [
    # ---- Section 4.4 Scaling study (page 8 of the PDF = index 7) and Figure 5 (page 7 = index 6)
    dict(name='p5-scaling-models', page=7, anchor='We perform a controlled scaling study of different models',
         highlight=['7 ResNets', '6 Vision Transformers', '5 hybrids', 'total dowsampling ratio in the ResNet backbone'],
         end='in the ResNet backbone).', above=30, column='full'),
    dict(name='p5-scaling-findings', page=7, anchor='Figure 5 contains the transfer performance versus total',
         highlight=['Vision Transformers dominate ResNets on the performance/compute trade-off', 'less compute to attain the same performance',
                    'hybrids slightly outperform ViT at small computational budgets', 'appear not to saturate within the range tried'],
         end='motivating future scaling efforts.', above=4, column='full'),
    dict(name='p5-figure5', page=6, anchor='Figure 5: Performance versus pre-training compute for different architectures',
         highlight=['Vision Transformers generally outperform ResNets with the same computational budget', 'the gap vanishes for larger models'],
         figure=True, column='full', below=0),
    # ---- Section 4.5 Inspecting Vision Transformer (page 8 = index 7), Figure 6, Figure 7 (page 9 = index 8)
    dict(name='p5-inspect-filters', page=7, anchor='To begin to understand how the Vision Transformer processes',
         highlight=['top principal components of the the learned embedding filters', 'plausible basis functions for a low-dimensional representation'],
         end='structure within each patch.', above=4),
    dict(name='p5-inspect-pos', page=7, anchor='After the projection, a learned position embedding is added',
         highlight=['closer patches tend to have more similar position embeddings', 'row-column structure appears',
                    'sinusoidal structure is sometimes apparent for larger grids', 'hand-crafted 2D-aware embedding variants do not yield improvements'],
         end='improvements (Appendix D.4).', above=4),
    dict(name='p5-inspect-dist', page=7, anchor='Self-attention allows ViT to integrate information across the entire',
         highlight=['average distance in image space across which information is integrated', 'analogous to receptive field size in CNNs'],
         end='receptive field size in CNNs.', above=4),
    dict(name='p5-inspect-heads', page=7, anchor='We find that some heads attend to most of the image already',
         highlight=['some heads attend to most of the image already in the lowest layers', 'consistently small attention distances in the low layers',
                    'less pronounced in hybrid models', 'attention distance increases with network depth', 'semantically relevant for classification'],
         end='relevant for classification (Figure 6).', above=4, column='full'),
    dict(name='p5-figure6', page=7, anchor='Figure 6: Representative ex', highlight=['attention from the output token to the input space'],
         figure=True, below=0),
    dict(name='p5-figure7', page=8, anchor='Figure 7: Left: Filters of the initial linear embedding',
         highlight=['Filters of the initial linear embedding of RGB values of ViT-L/32', 'cosine similarity between the position embedding',
                    'mean attention distance across images for one of 16 heads at one layer'], figure=True, column='full', below=0),
    # ---- Section 4.6 Self-supervision (pages 8 and 9 = index 7, 8)
    dict(name='p5-selfsup-a', page=7, anchor='Transformers show impressive performance on NLP tasks',
         highlight=['large scale self-supervised pre-training'], end='self-supervised pre-training (Devlin', above=4, column='full'),
    dict(name='p5-selfsup-b', page=8, anchor='We also perform a preliminary exploration on masked patch',
         highlight=['masked patch prediction for self-supervision', '79.9% accuracy on ImageNet', 'improvement of 2% to training from scratch',
                    '4% behind supervised pre-training', 'contrastive pre-training'], end='to future work.', above=4, column='full'),
    # ---- Appendix B.1.2 (page 14 = index 13)
    dict(name='p5-b12-setup', page=13, anchor='We employ the masked patch prediction objective for preliminary',
         highlight=['corrupt 50% of patch embeddings', '[mask] embedding (80%)', 'random other patch embedding (10%)', 'keeping them as is (10%)',
                    '3-bit, mean color (i.e., 512 colors in total)'], end='respective patch representations.', above=4, column='full'),
    dict(name='p5-b12-targets', page=13, anchor='We trained our self-supervised model for 1M steps',
         highlight=['1M steps (ca. 14 epochs) with batch size 4096 on JFT', 'predicting only the mean, 3bit color', '4 × 4 downsized version of the 16 × 16 patch',
                    'regression on the full patch using L2', 'L2 was slightly worse', '15% corruption rate'], end='on our few-shot metrics.', above=4, column='full'),
    dict(name='p5-b12-returns', page=13, anchor='Lastly, we would like to remark that our instantiation',
         highlight=['diminishing returns on downstream performance after 100k pretraining steps', 'similar gains when pretraining on ImageNet'],
         end='pretraining on ImageNet.', above=4, column='full'),
    # ---- Table 6 (page 15 = index 14)
    dict(name='p5-table6', page=14, anchor='Table 6: Detailed results of model scaling experiments',
         highlight=['Table 6: Detailed results of model scaling experiments'], figure=True, column='full', below=0, dpi=150, fig_top=198),
    # ---- D.2 Transformer shape, Figure 8 (page 16 = index 15)
    dict(name='p5-d2', page=15, anchor='We ran ablations on scaling different dimensions of the Transformer',
         highlight=['8 layers, D = 1024, DMLP = 2048 and a patch size of 32', 'scaling the depth results in the biggest improvements',
                    'diminishing returns are already visible after 16 layers', 'scaling the width of the network seems to result in the smallest changes',
                    'without introducing parameters', 'compute might be a better predictor of performance than the number of parameters'],
         end='results in robust improvements.', above=4, column='full'),
    dict(name='p5-figure8', page=15, anchor='Figure 8: Scaling different model dimensions of the Vision Transformer',
         highlight=['Figure 8: Scaling different model dimensions'], figure=True, column='full', below=0, fig_top=140),
    # ---- D.3 Head type and class token, Figure 9 (pages 16 and 17 = index 15, 16)
    dict(name='p5-d3-a', page=15, anchor='In order to stay as close as possible to the original Transformer model',
         highlight=['additional [class] token, which is taken as image representation', 'small multi-layer perceptron (MLP) with tanh'],
         end='in the single hidden layer.', above=4, column='full'),
    dict(name='p5-d3-b', page=15, anchor='This design is inherited from the Transformer model for text',
         highlight=['globally average-pooling (GAP) them, followed by a linear classifier', 'performed very poorly', 'neither due to the extra token, nor to the GAP operation'],
         end='nor to the GAP operation. Instead,', above=4, column='full'),
    dict(name='p5-d3-c', page=16, anchor='the difference in performance is fully explained by the requirement',
         highlight=['fully explained by the requirement for a different learning-rate'], end='see Figure 9.', above=4, column='full'),
    dict(name='p5-figure9', page=16, anchor='Figure 9: Comparison of class-token and global average pooling classifiers',
         highlight=['Both work similarly well, but require different learning-rates'], figure=True, column='full', below=0),
    # ---- D.4 Positional embedding, Table 8 (pages 17 and 18 = index 16, 17), Figure 10
    dict(name='p5-table8', page=16, anchor='Table 8: Results of the ablation study on positional embeddings',
         highlight=['Table 8: Results of the ablation study on positional embeddings'], figure=True, column='full', below=0, fig_top=80),
    dict(name='p5-d4-bullets', page=16, anchor='We ran ablations on different ways of encoding spatial information',
         highlight=['Providing no positional information', 'bag of patches', '1-dimensional positional embedding', 'raster order',
                    '2-dimensional positional embedding', 'X-embedding, and Y -embedding, each with size D/2', 'Relative positional embeddings',
                    'offset pq −pk', 'bias term'], end='before applying the softmax.', above=4, column='full'),
    dict(name='p5-d4-place-a', page=16, anchor='In addition to different ways of encoding spatial information, we also tried',
         highlight=['three different cases'], end='to the inputs right after', above=4, column='full'),
    dict(name='p5-d4-place-b', page=17, anchor='the stem of them model and before feeding the inputs',
         highlight=['at the beginning of each layer', 'shared between layers'], end='(shared between layers).', above=4, column='full'),
    dict(name='p5-d4-result', page=17, anchor='Table 8 summarizes the results from this ablation study',
         highlight=['large gap between the performances of the model with no positional embedding', 'little to no difference between different ways of encoding',
                    '14 × 14 as opposed to 224 × 224', 'depends on the training hyperparameters (Figure 10)'],
         end='training hyperparameters (Figure 10).', above=4, column='full'),
    dict(name='p5-figure10', page=17, anchor='Figure 10: Position embeddings of models trained with different hyperparameters',
         highlight=['Figure 10: Position embeddings of models trained with different hyperparameters'], figure=True, column='full', below=0),
    # ---- Figure 11 (page 18 = index 17)
    dict(name='p5-figure11', page=17, anchor='Figure 11: Size of attended area by head and network depth',
         highlight=['128 example images', 'weighted by the attention weight', 'Image width is 224 pixels'], figure=True, column='full', below=0),
    # ---- D.5 Empirical computational costs, Figure 12 (pages 18 and 19 = index 17, 18)
    dict(name='p5-d5-a', page=17, anchor='We are also interested in real-world speed of the architectures',
         highlight=['not always well predicted by theoretical FLOPs'], end='cache sizes. For this purpose,', above=4, column='full'),
    dict(name='p5-d5-b', page=18, anchor='we perform timing of inference speed for the main models',
         highlight=['TPUv3 accelerator', 'bi-quadratic scaling of ViT with image size only barely starts happening',
                    'largest batch-size each model can fit onto a core', 'clear advantage in terms of memory-efficiency'],
         end='over ResNet models.', above=4, column='full'),
    dict(name='p5-figure12', page=18, anchor='Figure 12: Left: Real wall-clock timings of various architectures',
         highlight=['ViT models have speed comparable to similar ResNets', 'ViT models are clearly more memory-efficient'], figure=True, column='full', below=0),
    # ---- D.6 Axial attention, footnote 3, Figure 13 (pages 19 and 20 = index 18, 19)
    dict(name='p5-d6-a', page=18, anchor='Axial Attention (Huang et al., 2020; Ho et al., 2019) is a simple',
         highlight=['each along a single axis of the input tensor', 'a row and column attention, augmented by relative positional encoding',
                    'We have implemented AxialResNet as a baseline'], end='AxialResNet as a baseline', above=4, column='full'),
    dict(name='p5-d6-b', page=18, anchor='Moreover, we have modified ViT to process inputs in the 2-dimensional shape',
         highlight=['row-self-attention plus an MLP followed by a column-self-attention plus an MLP'], end='column-self-attention plus an MLP.', above=4, column='full'),
    dict(name='p5-d6-c', page=18, anchor='Figure 13, present the performance of Axial ResNet',
         highlight=['do better than their ViT-B counterpart in terms of performance'], end='but it comes at', above=4, column='full'),
    dict(name='p5-d6-d', page=19, anchor='the cost of more compute. This is because in Axial-ViT models',
         highlight=['replaced by two Axial Transformer blocks', 'extra MLP per Axial-ViT block', 'extremely slow on TPUs'],
         end='on TPUs (Figure 13, right).', above=4, column='full'),
    dict(name='p5-footnote3', page=18, anchor='implementation is based on the open-sourced PyTorch implementation',
         highlight=['very slow on TPUs', 'carefully optimized implementation'], end='carefully optimized implementation.', above=4, column='full'),
    dict(name='p5-figure13', page=19, anchor='Figure 13: Performance of Axial-Attention based models',
         highlight=['Figure 13: Performance of Axial-Attention based models'], figure=True, column='full', below=0),
    # ---- D.7 Attention distance, D.8 Attention maps (page 20 = index 19), Figure 14 (page 21 = index 20)
    dict(name='p5-d7', page=19, anchor='To understand how ViT uses self-attention to integrate information',
         highlight=['highly variable across heads in lower layers', 'As depth increases, attention distance increases for all heads',
                    'most heads attend widely across tokens'], end='attend widely across tokens.', above=4, column='full'),
    dict(name='p5-d8', page=19, anchor='To compute maps of the attention from the output token to the input space',
         highlight=['Attention Rollout (Abnar & Zuidema, 2020)', 'averaged attention weights of ViT-L/16 across all heads',
                    'recursively multiplied the weight matrices of all layers'], end='through all layers.', above=4, column='full'),
    dict(name='p5-figure14', page=20, anchor='Figure 14: Further example attention maps as in Figure 6',
         highlight=['Figure 14: Further example attention maps'], figure=True, column='full', below=0, dpi=110),
    # ---- cited papers
    dict(name='p5-rollout-eq', arxiv_id='2005.00928', page=2, anchor='At the implementation level, to compute the',
         highlight=['we recursively multiply the attention weights matrices in all the layers below', 'to compute input attention we set j = 0'],
         end='input attention we set j = 0.', above=4),
    dict(name='p5-rollout-residual', arxiv_id='2005.00928', page=2, anchor='To compute how information propagates from the input layer',
         highlight=['we add an identity matrix to the attention matrix and re-normalize the weights'], end='updated by residual connections.', above=4),
    dict(name='p5-bert-801010', arxiv_id='1810.04805', page=3, anchor='Although this allows us to obtain a bidirec',
         highlight=['the [MASK] token 80% of the time', 'a random token 10% of the time', 'the unchanged i-th token 10% of the time'],
         end='procedure in Appendix C.2.', above=4),
]



def figure6():
    """Figure 6 sits in a text wrap on page 8, so the generic crop includes the paragraphs beside it; cut the right column only."""
    import os
    import pymupdf as fitz
    from paper_shots import pdf, find, OUT, YELLOW
    pg = pdf('2010.11929')[7]
    cap = find(pg, 'Figure 6: Representative ex')[0]
    for r in find(pg, 'attention from the output token to the input space'):
        pg.add_highlight_annot(r).set_colors(stroke=YELLOW)
    top = min(fitz.Rect(w[:4]).y0 for w in pg.get_text('words') if w[4] in ('Input', 'Attention') and w[0] > 0.6 * pg.rect.width)
    bottom = next(fitz.Rect(b[:4]) for b in pg.get_text('blocks') if fitz.Rect(b[:4]).intersects(cap)).y1   # the whole caption block
    capblk = next(fitz.Rect(b[:4]) for b in pg.get_text('blocks') if fitz.Rect(b[:4]).intersects(cap))
    x0 = min(min(fitz.Rect(i['bbox']).x0 for i in pg.get_image_info()), capblk.x0) - 6
    x1 = max(w[2] for w in pg.get_text('words') if (w[3] - w[1]) < 3 * (w[2] - w[0])) + 10
    pix = pg.get_pixmap(clip=fitz.Rect(x0, top - 6, x1, bottom + 4), dpi=190, annots=True)
    pix.save(os.path.join(OUT, 'p5-figure6.png'))
    print(f'p5-figure6 (custom right-column crop): {pix.width}x{pix.height}')


if __name__ == '__main__':
    run(JOBS)
    figure6()
    from PIL import Image
    from paper_shots import OUT
    for name in ('p5-inspect-filters', 'p5-inspect-pos', 'p5-inspect-dist'):     # Figure 6 stands beside these lines: keep the text only
        im = Image.open(f'{OUT}/{name}.png')
        if im.width > 800: im.crop((0, 0, 745, im.height)).save(f'{OUT}/{name}.png')
