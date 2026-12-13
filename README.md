# BPE-Tokenizer

A learning-by-building implementation of byte-pair encoding (BPE): explicit
weighted pair counting and greedy merges in Python, alongside a Hugging Face
native trainer for practical vocabulary sizes. Written by Mamadou as the
tokenization foundation for experiments with discrete text representations.

The original learning script is preserved in [`learning/tokeniser.py`](learning/tokeniser.py).
An import-safe version exposes the same algorithm without loading WikiText at
import time. The native trainer is a separate implementation of BPE; it is not
presented as an optimization written from scratch by the author.

The companion project,
[Discrete-Text-Representations](https://github.com/mamadoufoune6-spec/Discrete-Text-Representations),
uses the same saved 32,000-entry BPE artifact in VQ-VAE/RVQ-VAE reconstruction
experiments. The earlier
[autoregressive project](https://github.com/mamadoufoune6-spec/BPE-Autoregressive-Transformer)
remains separate.

## Motivation and mathematical foundations

BPE builds a vocabulary between characters/bytes and whole words. Frequent
symbol pairs become reusable tokens, allowing common fragments to have short
representations without requiring every word to appear in a fixed dictionary.

Hugging Face's `ByteLevel(add_prefix_space=False, use_regex=True)` first maps
UTF-8 bytes to printable symbols and divides text into pre-tokens. For each
distinct pre-token w, the implementation keeps its frequency f(w) and current
symbol sequence s(w). At each iteration it counts adjacent pairs:

$$C(a,b)=\sum_w f(w)\sum_{i=1}^{|s(w)|-1}
  \mathbf{1}\{s_i(w)=a,\ s_{i+1}(w)=b\}.$$

It chooses a maximum-frequency pair, merges its non-overlapping occurrences
from left to right, appends the concatenated token to the vocabulary and
repeats until the requested size or no remaining pair. Merges stay inside
pre-token boundaries. The original tie policy chooses the **last** equally
frequent pair encountered in insertion order; the packaged Python version
preserves this behavior.

Training stores frequencies once but recomputes all pair counts and scans
all distinct pre-tokens at each merge. If L is the current total length of
distinct pre-token sequences, counting/scanning costs roughly O(L) per merge;
Python list slicing adds allocations and copying. This explains its scaling
limitations. The compiled trainer removes much Python overhead and manages
its own training bookkeeping; this repository does not reimplement those internals.

The custom initial alphabet consists of **observed byte symbols**, not raw
Unicode characters. The native trainer starts with all 256 byte symbols.
Consequently their vocabularies and merges need not match: alphabet and tie
policies differ. Requested sizes are upper targets, not guarantees on tiny data.

## Structure

```text
src/bpe_tokenizer.py   Import-safe original Python algorithm; encoder/decoder
src/train_bpe.py       Local-text or WikiText CLI, Python/native backend
src/fast_tokeniser.py  Existing native WikiText trainer
src/corpus.py          Pinned dataset loader, optional external cache
learning/              Exact original script and corpus loader
artifacts/             Existing 32,000-entry tokenizer JSON and provenance
examples/              Small illustrative text, not a benchmark corpus
tests/                 Algorithm equivalence and encode/decode checks
docs/                  Review, provenance and verification records
```

## Installation

Tested with Python 3.12. From a clone of this repository:

```sh
python -m venv .venv
# Activate: Windows PowerShell .\.venv\Scripts\Activate.ps1
# Activate: Linux/macOS source .venv/bin/activate
python -m pip install -r requirements.txt
```

`tokenizers` supplies byte pre-tokenization, BPE model serialization and the
native trainer. `datasets` supplies WikiText. PyTorch is needed only by the
unchanged legacy script's imports: install `requirements-learning.txt` to run it.
No dataset download occurs for local-text training or the unit tests.

## Usage

Train the readable Python implementation on local UTF-8 text:

```sh
python src/train_bpe.py --text examples/sample.txt --backend python --vocab-size 200 --output runs/python.json
```

Train the compiled alternative (minimum vocabulary size 256):

```sh
python src/train_bpe.py --text examples/sample.txt --backend native --vocab-size 512 --output runs/native.json
```

Train on the pinned official WikiText-2 training split:

```sh
python src/train_bpe.py --wikitext --backend native --vocab-size 32000 --output runs/wikitext_32000.json
```

WikiText is downloaded on explicit use if absent; revision and settings are
recorded in [`artifacts/README.md`](artifacts/README.md). To reuse a compatible
existing Arrow cache, set `TEXT_REPRESENTATIONS_CACHE` to its datasets directory.
Outputs refuse to overwrite existing files. Training neither reads nor fits
vocabulary on validation/test text.

Encode/decode with the included tokenizer, without training:

```python
import sys
sys.path.insert(0, 'src')
from tokenizers import Tokenizer
from bpe_tokenizer import encoder, decoder

tokenizer = Tokenizer.from_file('artifacts/tokenizer_fast_32000.json')
text = 'Hello, world!'
ids = encoder(text, tokenizer)
assert decoder(ids, tokenizer) == text
```

Tokenizer JSON contains vocabulary, IDs, ordered merges and pipeline settings.
Keep it together with downstream checkpoints: IDs depend on the exact tokenizer.
Always use `encoder` with the observed-alphabet custom model: it rejects unseen
bytes. Calling the underlying `.encode` directly bypasses that guard.

## Existing observations

Earlier local console measurements on WikiText-2 recorded approximately
**121.3 seconds for 807 Python merges to 1,000 entries**, and **1.33 seconds
for native training to 32,000 entries**. Native timing excluded dataset setup
and Python imports. These were separate runs with different alphabet/vocabulary
settings, not a controlled speed comparison; no speedup ratio is claimed.
Full raw benchmark logs are not included, and these timings were not rerun
during packaging. They are historical observations rather than a portable
performance guarantee.

The earlier observed byte-symbol alphabet had 193 entries; raw Unicode text
had 1,013 distinct characters. Those measure different representations and
are not contradictory. See [`docs/REVIEW.md`](docs/REVIEW.md) for caveats.

## Verification and limitations

```sh
python -m unittest discover -s tests -v
```

Tests compare packaged merges/vocabulary against functions extracted from the
exact original script, check weighted/repeated pairs, persistence, missing-byte
rejection and Unicode/whitespace round trips with the saved native artifact.
CLI training was also checked on the small local example. See
[`docs/VERIFICATION.md`](docs/VERIFICATION.md) for the performed checks.

This is an educational implementation, without claims of a new BPE algorithm,
exhaustive fuzz testing or production performance. The Python algorithm scans
extensively; arbitrary unseen Unicode requires a complete byte alphabet, as
used by the native alternative. The legacy script loads WikiText on import,
uses global state and defaults to 200 entries; use the import-safe API for
integration. No language model or text-generation metric is evaluated here.
