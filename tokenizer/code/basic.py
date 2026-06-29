"""Basic byte-level Byte-Pair-Encoding (BPE) tokenizer.

A minimal, from-scratch BPE implementation (minbpe-style). It operates directly
on UTF-8 bytes with no regex pre-tokenization and no special tokens, which makes
it the simplest possible BPE: enough to learn from and to build other modules on
top of (e.g. a regex-splitting tokenizer).

Usage:
    from basic import BasicTokenizer

    tok = BasicTokenizer()
    tok.train(corpus_text, vocab_size=512)
    ids  = tok.encode("hello world")
    text = tok.decode(ids)          # text == "hello world"

    tok.save("my_tokenizer.json")   # persist learned merges
    tok2 = BasicTokenizer()
    tok2.load("my_tokenizer.json")  # reuse without retraining
"""

import json

__all__ = ["BasicTokenizer", "get_stats", "merge"]


def get_stats(ids, counts=None):
    """Count how often each adjacent pair occurs in `ids`.

    Returns a dict mapping (int, int) -> count. Pass an existing `counts` dict
    to accumulate across several sequences.
    """
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):  # iterate consecutive elements
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """Replace every occurrence of `pair` in `ids` with the single token `idx`."""
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


class BasicTokenizer:
    """A byte-level BPE tokenizer.

    Attributes:
        merges: dict (int, int) -> int, learned during training, in creation order.
        vocab:  dict int -> bytes, the byte string each token id expands to.
    """

    def __init__(self):
        self.merges = {}  # (int, int) -> int
        self.vocab = self._build_vocab()  # int -> bytes (base bytes only, until trained)

    def _build_vocab(self):
        """Rebuild the id -> bytes table from the base 256 bytes plus `self.merges`."""
        vocab = {idx: bytes([idx]) for idx in range(256)}
        # merges are applied in creation order so each child's parents already exist
        for (p0, p1), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            vocab[idx] = vocab[p0] + vocab[p1]
        return vocab

    def train(self, text, vocab_size, verbose=False):
        """Learn `vocab_size - 256` merges from `text` (greedy most-frequent-pair)."""
        assert vocab_size >= 256, "vocab_size must be at least 256 (the base bytes)"
        num_merges = vocab_size - 256

        ids = list(text.encode("utf-8"))
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}

        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break  # sequence fully merged; nothing left to do
            pair = max(stats, key=stats.get)  # most frequent adjacent pair
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(f"merge {i + 1}/{num_merges}: {pair} -> {idx} ({vocab[idx]!r})")

        self.merges = merges
        self.vocab = vocab

    def encode(self, text):
        """Encode a string into a list of token ids."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:  # need at least one pair to merge
            stats = get_stats(ids)
            # pick the pair whose merge was learned earliest (lowest id); merges must
            # be replayed in creation order because later merges build on earlier ones
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break  # nothing else can be merged
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        """Decode a list of token ids back into a string."""
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        return text_bytes.decode("utf-8", errors="replace")

    def save(self, path):
        """Save the learned merges to `path` (JSON), in creation order."""
        ordered = sorted(self.merges.items(), key=lambda kv: kv[1])
        data = {"merges": [[p0, p1] for (p0, p1), _ in ordered]}
        with open(path, "w") as f:
            json.dump(data, f)

    def load(self, path):
        """Load merges saved by `save` and rebuild the vocab."""
        with open(path) as f:
            data = json.load(f)
        self.merges = {tuple(pair): 256 + i for i, pair in enumerate(data["merges"])}
        self.vocab = self._build_vocab()


if __name__ == "__main__":
    text = """
A Programmer’s Introduction to Unicode
March 3, 2017 · Coding · 25 Comments

Ｕｎｉｃｏｄｅ! 🅤🅝🅘🅒🅞🅓🅔‽ 🇺‌🇳‌🇮‌🇨‌🇴‌🇩‌🇪! 😄 The very name strikes fear and awe into the hearts of programmers worldwide. We all know we ought to “support Unicode” in our software (whatever that means—like using wchar_t for all the strings, right?). But Unicode can be abstruse, and diving into the thousand-page Unicode Standard plus its dozens of supplementary annexes, reports, and notes can be more than a little intimidating. I don’t blame programmers for still finding the whole thing mysterious, even 30 years after Unicode’s inception.
"""

    tok = BasicTokenizer()
    tok.train(text, vocab_size=276, verbose=True)

    ids = tok.encode("hello world")
    print("encoded:", ids)
    print("decoded:", tok.decode(ids))

    # round-trip sanity check on the full training text
    assert tok.decode(tok.encode(text)) == text
    print("round-trip OK")
