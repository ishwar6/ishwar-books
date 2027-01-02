"""Highlighted excerpts for Part 6: the ViT conclusion (Section 5) and acknowledgements, the sentence in
Section 4.6 that leaves contrastive pre-training to future work, and one or two crops from each later paper
discussed in the part (DETR, DeiT, AugReg, Scaling ViT, ViT-22B, Swin, BEiT, MAE, DINO, CLIP, ViTDet, SAM,
ConvNeXt, MLP-Mixer). Every arXiv id was checked against its abstract page before use."""
from paper_shots import run

JOBS = [
    # ---------------------------------------------------------------- the ViT paper, page 9 (index 8)
    dict(name='p6-conclusion-1', page=8, anchor='We have explored the direct application of Transformers to image recognition',
         highlight=['direct application of Transformers to image recognition', 'do not introduce image-specific inductive biases',
                    'apart from the initial patch extraction step', 'interpret an image as a sequence of patches',
                    'standard Transformer encoder as used in NLP'],
         column='full', above=4, end='standard Transformer encoder as used in NLP.'),
    dict(name='p6-conclusion-2', page=8, anchor='This simple, yet scalable, strategy works surprisingly well',
         highlight=['simple, yet scalable, strategy works surprisingly well', 'pre-training on large datasets',
                    'matches or exceeds the state of the art on many image classification datasets', 'relatively cheap to pre-train'],
         column='full', above=4, end='relatively cheap to pre-train.'),
    dict(name='p6-challenges', page=8, anchor='While these initial results are encouraging, many challenges remain',
         highlight=['many challenges remain', 'detection and segmentation', 'Carion et al. (2020)',
                    'continue exploring self-supervised pre-training methods',
                    'still large gap between self-supervised and large-scale supervised pre-training',
                    'further scaling of ViT would likely lead to improved performance'],
         column='full', above=4, end='improved performance.'),
    # ---------------------------------------------------------------- DETR (the paper Section 5 points to)
    # ---------------------------------------------------------------- DeiT
    dict(name='p6-deit', arxiv_id='2012.12877', page=0, anchor='Recently, neural networks purely based on attention',
         highlight=['training on Imagenet only', 'single computer in less than 3 days', '83.1%', 'distillation token',
                    'learns from the teacher through attention', '85.2%'],
         column='full', above=4, end='We share our code and models.'),
    # ---------------------------------------------------------------- How to train your ViT (AugReg)
    dict(name='p6-augreg', arxiv_id='2106.10270', page=0, anchor='Vision Transformers (ViT) have been shown to attain highly competitive',
         highlight=['weaker inductive bias', 'model regularization or data augmentation', 'AugReg',
                    'same performance as models trained on an order of magnitude more training data',
                    'not publicly available JFT-300M dataset'],
         column='full', above=4, end='available JFT-300M dataset.'),
    # ---------------------------------------------------------------- Scaling Vision Transformers (ViT-G)
    # ---------------------------------------------------------------- ViT-22B
    dict(name='p6-vit22b', arxiv_id='2302.05442', page=0, anchor='The scaling of Transformers has driven breakthrough capabilities',
         highlight=['upwards of 100B parameters', 'the largest dense ViT contains 4B parameters', '22B-parameter ViT (ViT-22B)',
                    'increasing performance with scale', 'scaling in vision'],
         column='full', above=4, end='key steps towards getting there.'),
    # ---------------------------------------------------------------- Swin
    dict(name='p6-swin', arxiv_id='2103.14030', page=0, anchor='This paper presents a new vision Transformer, called',
         highlight=['general-purpose backbone for computer vision', 'hierarchical Transformer', 'Shifted windows',
                    'linear computational complexity with respect to image size', '87.3 top-1 accuracy', '58.7 box AP', '53.5 mIoU'],
         above=4, end='Transformer-based models as vision backbones.'),
    dict(name='p6-swin-fig1', arxiv_id='2103.14030', page=0, anchor='The proposed Swin Transformer builds hierarchical',
         highlight=['hierarchical feature maps by merging image patches', 'linear computation complexity',
                    'single low resolution', 'quadratic computation complexity to input image size'], figure=True, below=2),
    # ---------------------------------------------------------------- BEiT
    dict(name='p6-beit', arxiv_id='2106.08254', page=0, anchor='We introduce a self-supervised vision representation model',
         highlight=['Bidirectional Encoder representation from Image Transformers', 'masked image modeling task',
                    'visual tokens', 'recover the original visual tokens based on the corrupted image patches'],
         column='full', above=4, end='competitive results with previous pre-training methods.'),
    dict(name='p6-beit-fig1', arxiv_id='2106.08254', page=1, anchor='Overview of BEIT pre-training. Before pre-training, we learn an',
         highlight=['image tokenizer', 'two views, i.e., image patches, and visual tokens', 'special mask embedding [M]',
                    'predicting the visual tokens of the original image'], figure=True, column='full', below=2),
    # ---------------------------------------------------------------- MAE
    dict(name='p6-mae', arxiv_id='2111.06377', page=0, anchor='This paper shows that masked autoencoders (MAE) are',
         highlight=['mask random patches of the input image and reconstruct the missing pixels',
                    'operates only on the visible subset of patches', 'lightweight decoder', '75%', '87.8%'],
         above=4, end='promising scaling behavior.'),
    dict(name='p6-mae-fig1', arxiv_id='2111.06377', page=0, anchor='Our MAE architecture. During pre-training, a large',
         highlight=['75%', 'encoder is applied to the small subset of visible patches',
                    'small decoder', 'reconstructs the original image in pixels', 'the decoder is discarded'], figure=True, below=2),
    # ---------------------------------------------------------------- DINO
    dict(name='p6-dino', arxiv_id='2104.14294', page=0, anchor='In this paper, we question if self-supervised learning',
         highlight=['explicit information about the semantic segmentation of an image',
                    'does not emerge as clearly with supervised ViTs, nor with convnets', '78.3% top-1',
                    'self-distillation with no labels', '80.1% top-1'],
         above=4, end='linear evaluation with ViT-Base.'),
    dict(name='p6-dino-fig1', arxiv_id='2104.14294', page=0, anchor='Self-attention from a Vision Transformer with 8',
         highlight=['trained with no supervision', 'self-attention of', 'the [CLS] token on the heads of the last layer',
                    'unsupervised object segmentations'], figure=True, column='full', below=2),
    # ---------------------------------------------------------------- CLIP
    dict(name='p6-clip', arxiv_id='2103.00020', page=0, anchor='State-of-the-art computer vision systems are',
         highlight=['predicting which caption goes with which image', '400 million (image, text) pairs', 'zero-shot transfer',
                    'match the accuracy of the original ResNet-50 on ImageNet zero-shot'],
         above=4, end='million training examples it was trained on.'),
    dict(name='p6-clip-fig1', arxiv_id='2103.00020', page=1, anchor='Summary of our approach. While standard image models jointly train',
         highlight=['jointly trains an image encoder and a text encoder to predict the correct pairings',
                    'zero-shot linear classifier'], figure=True, column='full', fig_top=186, below=36),
    # ---------------------------------------------------------------- ViTDet
    # ---------------------------------------------------------------- Segment Anything
    # ---------------------------------------------------------------- ConvNeXt
    # ---------------------------------------------------------------- MLP-Mixer
    # ---------------------------------------------------------------- the equations of Part 6
    dict(name='p6-deit-eq', arxiv_id='2012.12877', page=5, anchor='We introduce a variant of distillation where we take the hard decision',
         highlight=['hard decision of the teacher as a true label'], end='The teacher prediction', column='full', above=4),
    dict(name='p6-swin-eq', arxiv_id='2103.14030', page=3, anchor='where the former is quadratic to patch number',
         highlight=['the former is quadratic to patch number', 'the latter is linear when'], above=62, below=36),
    dict(name='p6-swin-fig2', arxiv_id='2103.14030', page=1, anchor='Figure 2. An illustration of the shifted window approach',
         highlight=['the window partitioning is shifted', 'crosses the boundaries of the previous windows'], figure=True, below=0),
    dict(name='p6-22b-parallel', arxiv_id='2302.05442', page=1, anchor='applies the Attention and MLP blocks in parallel',
         highlight=['in parallel, instead of sequentially as in the standard Transformer'], below=40, column='full', above=4),
    dict(name='p6-22b-qk', arxiv_id='2302.05442', page=1, anchor='In scaling ViT beyond prior works, we observed divergent',
         highlight=['divergent training loss after a few thousand steps', 'extremely large values in attention logits', 'applies LayerNorm'],
         below=130, column='full', above=4),
    dict(name='p6-clip-code', arxiv_id='2103.00020', page=4, anchor='Figure 3. Numpy-like pseudocode',
         highlight=['core of an implementation of CLIP'], figure=True, below=14, fig_top=232),
    dict(name='p6-dino-loss', arxiv_id='2104.14294', page=2, anchor='we learn to match these distributions by minimizing',
         highlight=['minimizing the cross-entropy loss'], below=40, above=4),
]

STAMPED = {'p6-deit': 60, 'p6-augreg': 60, 'p6-vit22b': 60, 'p6-beit': 60,
           'p6-dino-fig1': 20}   # crops that catch arXiv's rotated side stamp -> the smallest white gap (px) that separates it


def trim_stamp(name, min_gap=60):
    """Cut away the rotated arXiv stamp at the left edge: drop everything left of the wide white gap before the text."""
    import os
    from PIL import Image
    from paper_shots import OUT
    p = os.path.join(OUT, name + '.png')
    im = Image.open(p).convert('RGB')
    g = im.convert('L').point(lambda v: 255 if v < 200 else 0)
    W, H = im.size
    ink = [g.crop((x, 0, x + 1, H)).getbbox() is not None for x in range(W)]
    x = 0
    while x < W and not ink[x]:
        x += 1
    while x < W and ink[x]:                 # the stamp
        x += 1
    start = x
    while x < W and not ink[x]:             # the white gap
        x += 1
    if x - start > min_gap:
        right = max(i for i in range(W) if ink[i])
        im.crop((max(0, x - 24), 0, min(W, right + 24), H)).save(p)
        print(f'{name}: trimmed the side stamp, now {min(W, right + 24) - max(0, x - 24)}x{H}')


if __name__ == '__main__':
    import os
    run(JOBS)
    for n, gap in STAMPED.items():
        if not os.environ.get('ONLY') or n in os.environ['ONLY'].split(','):
            trim_stamp(n, gap)
