"""Highlighted excerpts for Part 4: §2.3, §2.3.1, Figure 4. Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p4-three', page=8, anchor='Serving long contexts requires controlling both', highlight=['three multiplicative dimensions', 'the entry size', 'the sequence dimension', 'the layer'], above=6, end='more efficient layers.'),
    dict(name='p4-all', page=9, anchor='CSA2 exploits the three dimensions jointly', highlight=['shares main KV and indexer K across layers', 'cache sharing and index reuse decoupled', 'simplified compressor'], above=6, end='in the Decoder.'),
    dict(name='p4-figure4', page=9, anchor='Figure 4 |', figure=True, highlight=['quantities computed in the current layer', 'reused from the most recent Full Mode layer', 'Top-K indices reused'], below=2),
    dict(name='p4-press', page=9, anchor='CSA2 simplifies both the compressor', highlight=['with overlapping source entries', 'removes this overlap and absolute', 'by projecting main KV entries'], above=6, end='increase the training efficiency.'),
    dict(name='p4-modes', page=10, anchor='Reuse Mode. The layer reuses', highlight=['the most recent available main KV and the latest Top-', 'without computing indexer Q', 'reduces cache storage', 'selected entries to change across layers'], above=6, end='Reuse Modes are unchanged.'),
    dict(name='p4-groups', page=21, anchor='encoder layers use CSA2 with a compression rate', highlight=['three', 'the first layer operates in Full Mode', 'five groups of four layers'], above=4, end='operate in Reuse Mode. For all CSA2'),
]

if __name__ == '__main__':
    run(JOBS)
