# Implementation review

The greedy weighted-pair method is correct on the targeted cases inspected.
Pair frequencies include pre-token multiplicity; repeated-symbol merges are
non-overlapping; ordered merges are supplied to Hugging Face's BPE model.
Frequencies stay fixed while current symbol splits change after each merge.

Confirmed integration limitations in the original learning script:

- `learning/tokeniser.py` loads the training corpus on import and retains
  mutable globals. The import-safe `src/bpe_tokenizer.py` scopes these values
  to one training call, preserving counting, merge order and tie selection.
- Its observed-byte alphabet cannot encode arbitrary unseen UTF-8 bytes.
  The existing explicit encoder guard is retained; `.encode` alone bypasses it.
- Full recounts, Python loops and list copying are expensive at large sizes.
  The native trainer remains a clearly labeled alternative, not an algorithm rewrite.

The legacy file is preserved byte for byte, including unused Torch imports.
Packaged API input validation additionally rejects empty training text and a
vocabulary target below the observed alphabet. No claim of identical native
and Python vocabularies is made. Exact original hashes are in provenance.json.
