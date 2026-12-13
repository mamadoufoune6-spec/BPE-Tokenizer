# Verification — 13 December 2026

Verified using the existing Python 3.12.10 environment with tokenizers 0.23.3.
No dependencies were installed and no dataset was downloaded.

Commands run from the repository root:

```sh
python -m unittest discover -s tests -v
python src/train_bpe.py --text examples/sample.txt --backend python --vocab-size 200 --output runs/python.json
python src/train_bpe.py --text examples/sample.txt --backend native --vocab-size 256 --output runs/native.json
```

All four tests passed. The CLIs saved valid tokenizer JSONs with 49 and 256
entries respectively. The small Python corpus exhausts available merges before
200 entries; this is expected. Tests cover exact agreement with original learning
functions on weighted/repeated/tied examples, observed-byte rejection,
serialization, and the saved native artifact's Unicode/whitespace round trips.

Original archived source files were checked byte for byte against the workspace
originals. Local Markdown links and Python syntax were checked. The 32,000-entry
artifact hash matches the companion project's recorded training tokenizer.
See [verification.json](verification.json) for a machine-readable record.

The historical full WikiText tokenizer training was not rerun. These checks are
targeted validation, not exhaustive testing or a new performance benchmark.
