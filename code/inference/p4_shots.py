"""Highlighted paper excerpts for Part 4 of "LLM Inference from the Ground Up" (writings/llm-inference-4-speculative-decoding).
Uses the shared cutter in code/papers/bert/paper_shots.py; writes PNGs to public/img/writings/llm-inference/.
Run: python p4_shots.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots
from paper_shots import shot
paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'llm-inference')

JOBS = [
    dict(name='p4-chen-abstract', arxiv_id='2302.01318', page=0, anchor='We present speculative sampling', above=8,
         highlight=['the latency of parallel scoring of short continuations', 'is comparable to that of sampling a single token'],
         end='making modifications to the model itself'),
    dict(name='p4-leviathan-overview', arxiv_id='2211.17192', page=1, anchor='Let Mp be the target model', above=30,
         highlight=['evaluate all of the guesses', 'will produce at least one new token', 'it can potentially generate many new tokens'],
         end='depending on how well Mq approximates Mp'),
]

if __name__ == '__main__':
    for j in JOBS:
        shot(**j)
    from PIL import Image                                  # cut off the arXiv stamp in the left margin of the first one
    path = os.path.join(paper_shots.OUT, 'p4-chen-abstract.png')
    im = Image.open(path)
    im.crop((70, 0, im.width, im.height)).save(path)
