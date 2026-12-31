"""Crop DeepSeek's own figures for the explainer: trim the white margin, keep at most 1100 px wide, save as PNG.

The figures are the essay's: the official English versions from DeepSeek Harness's X Article (figNN_*_en.jpg),
and the Chinese original only for the results table (fig13, which the English article gives as text).
Never use third-party re-renders of these figures.

    python crop_figures.py /path/to/research/dsh-superagent/figures
"""
import os
import sys

from PIL import Image, ImageChops

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', '..', 'public', 'img', 'papers', 'deepseek-superagent')
MAX_W, PAD = 1100, 16

FIGS = {   # source file -> published name
    'fig01_cross_channel_task_en.jpg': 'fig01-cross-channel.png',
    'fig02_proactive_fix_en.jpg': 'fig02-proactive-fix.png',
    'fig03_overall_architecture_en.jpg': 'fig03-architecture.png',
    'fig04_two_layer_architecture_en.jpg': 'fig04-two-level.png',
    'fig05_two_stage_filtering_en.jpg': 'fig05-filtering.png',
    'fig06_threads_en.jpg': 'fig06-threads.png',
    'fig07_subscription_direct_delivery_en.jpg': 'fig07-pass-through.png',
    'fig08_chain_of_recall_en.jpg': 'fig08-chain-of-recall.png',
    'fig09_speculative_execution_en.jpg': 'fig09-acting-ahead.png',
    'fig10_async_react_loop_en.jpg': 'fig10-async-react.png',
    'fig11_compute_state_environment_separation_en.jpg': 'fig11-separation.png',
    'fig12_ablation_cumulative_completions_en.jpg': 'fig12-completions.png',
    'fig13_ablation_results_table_zh.png': 'fig13-table-zh.png',
    'fig14_router_batching_en.jpg': 'fig14-batching.png',
}


def trim(im):
    """Cut the near-white border, keep a small even margin."""
    rgb = im.convert('RGB')
    bg = Image.new('RGB', rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg).convert('L').point(lambda v: 255 if v > 12 else 0)
    box = diff.getbbox()
    if not box:
        return rgb
    l, t, r, b = box
    return rgb.crop((max(0, l - PAD), max(0, t - PAD), min(rgb.width, r + PAD), min(rgb.height, b + PAD)))


def main(src):
    os.makedirs(OUT, exist_ok=True)
    for name, out in FIGS.items():
        im = trim(Image.open(os.path.join(src, name)))
        if im.width > MAX_W:
            im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
        im.save(os.path.join(OUT, out), optimize=True)
        print(f'{name:<52} -> {out:<28} {im.width}x{im.height}')


if __name__ == '__main__':
    main(sys.argv[1])
