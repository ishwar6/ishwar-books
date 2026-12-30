"""Download a pinned TinyStories subset and turn it into token streams.

Order of operations matters for a trustworthy comparison:
  1. split by STORY (train / val / test), 2. drop val/test stories that also
  appear verbatim in train, 3. tokenize each split into its own stream.
Token windows are cut later, inside one split, so no window ever straddles
two splits.

Splits
  train : every story in train shard 0 of 4 (the "reproducible subset")
  val   : first half of the official validation split  -> used for all tuning
  test  : second half of the official validation split -> untouched until the
          final "try to disprove the win" milestone

Tokenizer: GPT-2 BPE from tiktoken, then remapped to the VOCAB_SIZE-1 most
frequent ids in the *train* split plus one <unk> id. This keeps the embedding
table small enough for a ~7M parameter model.

Run:  .venv/bin/python prepare_data.py
"""
import hashlib
import json
import os
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download

REPO = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
FILES = {  # path in repo -> expected sha256
    "data/train-00000-of-00004-2d5a1467fff1081b.parquet":
        "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b",
    "data/validation-00000-of-00001-869c898b519ad725.parquet":
        "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab",
}
VOCAB_SIZE = 8192
OUT = "data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_stories(repo_path, expected_sha):
    path = hf_hub_download(REPO, repo_path, repo_type="dataset",
                           revision=REVISION, local_dir=os.path.join(OUT, "raw"))
    assert sha256(path) == expected_sha, f"checksum mismatch for {repo_path}"
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    return [t.strip() for t in texts if t and t.strip()]


def main():
    os.makedirs(OUT, exist_ok=True)
    train_path, val_path = FILES
    train = load_stories(train_path, FILES[train_path])
    heldout = load_stories(val_path, FILES[val_path])

    # 1-2. Split by story, then remove exact duplicates of train stories.
    half = len(heldout) // 2
    val, test = heldout[:half], heldout[half:]
    train_set = set(train)
    val_set = set(val)
    val_clean = [s for s in val if s not in train_set]
    test_clean = [s for s in test if s not in train_set and s not in val_set]

    # 3. Tokenize each split separately. <|endoftext|> ends every story.
    enc = tiktoken.get_encoding("gpt2")

    def tokenize(stories):
        out = []
        for ids in enc.encode_ordinary_batch(stories, num_threads=8):
            out.extend(ids)
            out.append(enc.eot_token)
        return np.array(out, dtype=np.int64)

    raw = {"train": tokenize(train), "val": tokenize(val_clean), "test": tokenize(test_clean)}

    # Vocabulary comes from train only: the most frequent VOCAB_SIZE-1 GPT-2 ids.
    counts = Counter(raw["train"].tolist())
    kept = np.array([tok for tok, _ in counts.most_common(VOCAB_SIZE - 1)], dtype=np.int64)
    unk = VOCAB_SIZE - 1
    lookup = np.full(enc.n_vocab, unk, dtype=np.uint16)
    lookup[kept] = np.arange(len(kept), dtype=np.uint16)
    np.save(os.path.join(OUT, "vocab_gpt2_ids.npy"), kept)  # new id -> GPT-2 id

    meta = {
        "dataset": REPO, "revision": REVISION, "files": FILES,
        "tokenizer": f"tiktoken {tiktoken.__version__} encoding 'gpt2' (n_vocab={enc.n_vocab}), "
                     f"remapped to top {VOCAB_SIZE - 1} train ids + <unk>",
        "vocab_size": VOCAB_SIZE, "unk_id": unk, "eot_id": int(lookup[enc.eot_token]),
        "distinct_gpt2_ids_in_train": len(counts),
        "splits": {},
    }
    stories = {"train": train, "val": val_clean, "test": test_clean}
    dropped = {"train": 0, "val": len(val) - len(val_clean), "test": len(test) - len(test_clean)}
    for name, ids in raw.items():
        mapped = lookup[ids]
        mapped.tofile(os.path.join(OUT, f"{name}.bin"))
        meta["splits"][name] = {
            "stories": len(stories[name]),
            "stories_dropped_as_duplicates": dropped[name],
            "tokens": int(len(mapped)),
            "unk_fraction": float((mapped == unk).mean()),
        }
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
