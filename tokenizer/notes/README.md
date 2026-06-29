# Tokenizer — Byte-level BPE (cheat-sheet)

Rehearsal reference for the basic byte-level Byte-Pair-Encoding tokenizer.
Code: [`../code/basic.py`](../code/basic.py). Read top→bottom to refresh; each bullet is a fact worth recalling.

---

## 1. Why tokenize at all
- An LLM eats **integers**, not text. Tokenization = text ⇄ list of ints (token ids).
- It's the **first stage** of the pipeline: `text → tokens → embeddings → transformer`.
- Goal: a **small, fixed vocabulary** that can represent **any** text, with **short** sequences (shorter = cheaper attention, more context per window).
- **BPE** = the standard middle ground between two extremes:
  - char/byte level → tiny vocab, very long sequences.
  - word level → short sequences, huge vocab + unknown-word problem.

## 2. Core idea (one line)
> **Start from UTF-8 bytes, then repeatedly fuse the most frequent adjacent pair into a new token.** Training picks *which* pairs (see §3); encoding *replays* those fusions.

Two-step encode: **(1) text → bytes (0–255), (2) replay learned merges until none apply.**

## 3. How BPE works (the training mechanism)
**Origin:** BPE began as a 1994 *data-compression* trick — "replace the most common byte pair with a new unused symbol, repeat." NLP (Sennrich, 2016) reused it to build **subword** vocabularies. Tokenization is literally compression you keep the codebook for.

**The intuition — grow a vocabulary bottom-up:**
- Start: vocab = the 256 raw bytes; the text is just a sequence of bytes.
- Each round: find the **most frequent adjacent pair**, mint **one new token** for it, and replace every occurrence with that token.
- Frequent substrings get "promoted" into single tokens **in waves**: common letter-pairs first (`th`, `in`, `er`), which then combine into chunks (`ing`, `the`), eventually whole common words.
- Rare strings never win the "most frequent" contest → they stay as small pieces. So **frequency buys shorter tokens**; rare text degrades gracefully down to raw bytes.
- Stop when the vocab hits the target size. Final vocab = 256 bytes **+** every minted merge.

**Tiny training trace** — corpus `"low lower lowest"` (`_` = space):
```
start:   l o w _ l o w e r _ l o w e s t          (raw bytes)
round 1: (l,o) appears 3× → most frequent → mint 256 = "lo"
         → 256 w _ 256 w e r _ 256 w e s t
round 2: (256,w) appears 3× → mint 257 = "low"
         → 257 _ 257 e r _ 257 e s t
round 3: (257,e) appears 2× → mint 258 = "lowe"
         → 257 _ 258 r _ 258 s t
```
After 3 merges `"low"` is a single token and the shared prefix `"lowe"` is one too. A later word like `"lowest"` now costs `lowe`+`s`+`t` (3 tokens) instead of 6 bytes — **the tokenizer learned the structure the corpus repeats.**

**Three forces it balances** (BPE = greedy, frequency-driven compromise):
| Want | Pushes toward |
|---|---|
| short sequences | more merges / bigger vocab |
| small vocab | fewer merges |
| represent *any* text | keep the 256-byte fallback |

**Key property:** every token id is really a **little tree of merges over bytes** — `vocab[id]` is its full byte expansion. **Encoding** rebuilds those trees greedily (in learning order); **decoding** just flattens them back to bytes.

## 4. The data model (state of a trained tokenizer)
| Name | Type | Meaning |
|---|---|---|
| `merges` | `(int,int) → int` | learned rules; key = pair, value = new id. **Insertion order = learning order.** |
| `vocab`  | `int → bytes` | what each id expands to. Ids `0–255` = raw bytes; `256+` = merged. |

Why bytes as the floor: every string encodes to UTF-8 bytes, so there is **never an "unknown token"** — worst case it falls back to single bytes.

## 5. Three primitives
- **`get_stats(ids)`** → dict of every adjacent pair → count. `basic.py:26`
- **`merge(ids, pair, idx)`** → new list with every `pair` replaced by `idx`. `basic.py:38`
- **the loop** → repeatedly pick a pair and `merge`. (Used by both train and encode.)

## 6. The three algorithms
**train(text, vocab_size)** — `basic.py:72`
```
ids = bytes(text)
repeat (vocab_size - 256) times:
    stats = get_stats(ids)
    pair  = max(stats by count)      # ← MOST FREQUENT pair
    ids   = merge(ids, pair, next_id)
    record merges[pair] = next_id
```
**encode(text)** — `basic.py:96`
```
ids = bytes(text)
while len(ids) >= 2:
    pair = min(present pairs by merge id)   # ← EARLIEST-LEARNED pair
    if pair not learned: break
    ids = merge(ids, pair, merges[pair])
```
**decode(ids)** — `basic.py:109`
```
bytes = concat(vocab[id] for id in ids)
return bytes.decode("utf-8", errors="replace")
```

## 7. ⭐ Key insights (the stuff that's easy to get wrong)
- **`max` vs `min` — different jobs:**
  - **train uses `max`** = pick the pair that is **most frequent** in the corpus.
  - **encode uses `min`** = pick the pair with the **smallest merge id** = the one **learned earliest**. It is **NOT** about frequency in the input (the counts from `get_stats` are ignored during encode — only *which* pairs exist matters).
- **Why earliest-first is mandatory:** merges are built on top of each other (e.g. `ll→256`, then `256+o→257`). You must form `256` before `257` can ever appear, so you replay merges **in creation order**. Lowest id first guarantees you reproduce exactly what training would have done.
- **The indirect link:** because training merges the most-frequent pair each step, a **low id ≈ "was very frequent early in training."** So id encodes order, and order came from frequency — but encode keys on **order**, not frequency.
- **Compression is learned, not automatic.** You only shrink where a rule exists. Gains require **(a) big enough vocab** and **(b) training text that resembles the input.**

## 8. Worked example — encode, by hand
Suppose training learned `ll→256` and `llo→257`.
```
"hello" → [104,101,108,108,111]      bytes
        → [104,101, 256 ,111]        apply ll→256
        → [104,101, 257 ]            apply llo→257   (5 tokens → 3)
```
Real run, default tokenizer (`vocab_size=276`, trained on the Unicode article):
```
encode("hello world") = [104,101,108,108,111,32,119, 273 ,108,100]   (11 → 10)
```
Only `273 = "or"` fired. "hello world" barely shrank because the 20 merges came from a Unicode essay — only `"or"` overlapped. **This is the worst case, and exactly what theory predicts** (see §3: off-domain text → little compression).

## 9. Gotchas
- **Short input:** `encode("")` / `encode("a")` would crash on `min()` of an empty set → guarded by `while len(ids) >= 2`. `basic.py:98`
- **No regex pre-tokenization (yet):** merges can **cross word/space boundaries** — e.g. this tokenizer learned `"e "`, `", "`, `"t "`. So `"dog"` and `"dog."` can tokenize unrelatedly. Real BPE (GPT-2/4) splits on a regex *first* to stop this.
- **`decode` uses `errors="replace"`:** an arbitrary id sequence may not be valid UTF-8; invalid bytes become `�` instead of raising.
- **No special tokens** (`<|endoftext|>`) — needed later to mark document boundaries.

## 10. Cost / scaling (flagged for the optimization step)
- `train` and `encode` call `get_stats` over the **whole** sequence on **every** merge → roughly `O(n · merges)`. Fine for learning, slow on large corpora.
- Optimization later: incremental pair counts, only re-scan around touched positions, regex chunking so merges run per-chunk.

## 11. Code map (`../code/basic.py`)
| Symbol | Line |
|---|---|
| `get_stats` | 26 |
| `merge` | 38 |
| `class BasicTokenizer` | 52 |
| `_build_vocab` | 64 |
| `train` | 72 |
| `encode` | 96 |
| `decode` | 109 |
| `save` / `load` | 114 / 121 |

API: `t = BasicTokenizer(); t.train(text, vocab_size); ids = t.encode(s); t.decode(ids); t.save(p); t.load(p)`

## 12. Open threads / next modules
- **RegexTokenizer** — GPT-style regex split before merging (the big next step).
- **Special tokens**, **scaling/perf** (see §10), bigger vocab on `shakespeare.txt`.

---
*If you can explain §3 from memory, re-derive §6, explain §7 in your own words, and redo §8 by hand without looking — you've got the foundation.*
