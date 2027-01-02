# Hamming Auto IVF probing

This experiment calibrates the initial probe budget of binary vectors, in the way
of [auto-ivf-dot](../auto-ivf-dot/README.md) and
[auto-ivf-effort](../auto-ivf-effort/README.md).

## Data

| Corpus | Rows | Bits | Partitions | Queries | Used for |
| --- | ---: | ---: | ---: | --- | --- |
| `cohere-10M-1024` | 9,996,000 | 1,024 | 2,441 | 4,000 held-out rows | selection and test |
| `msmarco-8.8M-1024` | 8,841,823 | 1,024 | 2,159 | 6,980 questions | selection and test |
| `dbpedia-1M-1536`, `-256`, `-128`, `-64` | 996,000 | 1,536 to 64 | 244 | 4,000 held-out rows | selection and test |
| `nq-2.7M-1024` | 2,681,468 | 1,024 | 655 | 3,452 questions | test only |
| `dbpedia-1M-512` | 996,000 | 512 | 244 | 4,000 held-out rows | test only |

- `cohere-10M-1024`: the column `emb_ubinary` of
  [CohereLabs/wikipedia-2023-11-embed-multilingual-v3-int8-binary](https://huggingface.co/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3-int8-binary),
  every fourth of the first 400 English files.
- `dbpedia-1M-1536`: the signs of the embeddings of
  [Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M),
  packed with `np.packbits(embeddings > 0, axis=1)`. The others keep the first bits,
  because these embeddings can be shortened.
- `msmarco-8.8M-1024` and `nq-2.7M-1024`: the signs of all passages of MS MARCO and
  Natural Questions in
  [CohereLabs/beir-embed-english-v3](https://huggingface.co/datasets/CohereLabs/beir-embed-english-v3),
  and of the questions of the dev split (MS MARCO) and the test split (NQ).

## Protocol

- One IVF_FLAT index with `ceil(rows / 4096)` partitions and default training.
- Hamming distances have many ties: every row as near as the k-th one counts as
  found, up to k rows.
- The queries of a corpus of the selection are split in two halves with NumPy seed
  2249. The first half selects, the second half tests. The other corpora test with all
  their queries.
- For every k, the margin, floor and cap with the fewest partitions (the mean of each
  corpus counts the same) that reach a recall of 96% on every corpus. The target
  leaves room for 95% on other queries.
- For efforts 0.1 and 0.25, the smallest fraction of this budget that reaches 81% and
  91% on every corpus, at the same k as the other metrics.

Two kinds of data turned out to be necessary. Without the 64 and 128-bit codes, recall
fell to 87% on them. Without MS MARCO, where only held-out rows selected, recall on its
questions fell to 92% (k = 100): a question lies farther from the passages than
another passage does.

```bash
python measure.py cohere-10M-1024.npz cohere/*.npy
for bits in 1536 512 256 128 64; do
    python measure.py --bits $bits dbpedia-1M-$bits.npz dbpedia/*.npy
done
python measure.py --queries msmarco-questions.npy msmarco-8.8M-1024.npz msmarco/*.npy
python measure.py --queries nq-questions.npy nq-2.7M-1024.npz nq/*.npy
python calibrate.py {cohere-10M,msmarco-8.8M}-1024.npz \
    dbpedia-1M-{1536,256,128,64}.npz \
    --check nq-2.7M-1024.npz dbpedia-1M-512.npz --output calibration.json
```

The `.npy` files hold the packed vectors. Run the commands in the repository's
`python/` environment; 16 GiB of memory are enough.

## Result

| k | margin | floor | cap |
| ---: | ---: | ---: | ---: |
| 1 | 0.2175 | 60 | 196 |
| 2–10 | 0.2225 | 40 | 404 |
| 11–100 | 0.235 | 43 | 404 |
| 101–200 | 0.2325 | 50 | 404 |
| 201–500 | 0.235 | 58 | 436 |
| 501–1,000 | 0.235 | 65 | 527 |
| 1,001–10,000 | 0.3125 | 95 | 613 |
| 10,001–100,000 | 0.5025 | 124 | 931 |

The fractions for the lower efforts and all results of the test queries are in
[calibration.json](calibration.json). There, `fixed` is the smallest fixed number of
partitions with the same mean recall, and `rows` the share of the rows searched.

Recall and mean number of partitions at default effort, for the corpora that took no
part in the selection:

| k | `nq-2.7M-1024` (of 655) | `dbpedia-1M-512` (of 244) |
| ---: | ---: | ---: |
| 1 | 98.7% / 111 | 99.3% / 65 |
| 10 | 97.7% / 140 | 98.7% / 49 |
| 100 | 98.6% / 160 | 99.2% / 54 |
| 200 | 98.7% / 158 | 99.2% / 59 |
| 500 | 98.7% / 167 | 99.2% / 66 |
| 1,000 | 98.4% / 176 | 98.9% / 72 |
| 10,000 | 98.5% / 335 | 98.2% / 113 |
| 100,000 | 99.7% / 614 | 97.6% / 194 |

For the test half of the corpora of the selection:

| k | `cohere-10M-1024` (of 2,441) | `msmarco-8.8M-1024` (of 2,159) | `dbpedia-1M-1536` (of 244) | `-256` | `-128` | `-64` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 96.3% / 125 | 96.7% / 119 | 99.1% / 68 | 98.2% / 64 | 96.0% / 61 | 98.4% / 60 |
| 10 | 97.1% / 179 | 95.9% / 174 | 98.5% / 54 | 98.2% / 49 | 95.6% / 44 | 98.4% / 40 |
| 100 | 98.8% / 198 | 95.8% / 191 | 98.8% / 60 | 98.4% / 54 | 95.8% / 48 | 98.0% / 43 |
| 200 | 98.7% / 196 | 95.7% / 190 | 98.8% / 64 | 98.3% / 58 | 96.1% / 53 | 98.2% / 50 |
| 500 | 98.5% / 210 | 95.8% / 204 | 98.7% / 71 | 98.1% / 65 | 96.2% / 60 | 98.2% / 58 |
| 1,000 | 98.2% / 231 | 95.8% / 228 | 98.5% / 77 | 97.7% / 71 | 96.0% / 66 | 98.4% / 65 |
| 10,000 | 97.5% / 410 | 95.9% / 391 | 97.7% / 126 | 97.1% / 111 | 96.1% / 100 | 98.2% / 95 |
| 100,000 | 95.9% / 856 | 96.3% / 842 | 98.4% / 216 | 97.0% / 187 | 96.7% / 168 | 96.2% / 129 |

All 31 values of k:

| Effort | Nominal target | Selection corpora, test half | meet the target | Other corpora | meet the target |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 80% | 80.57%–96.30% | 186 / 186 | 89.07%–97.54% | 62 / 62 |
| 0.25 | 90% | 90.16%–98.12% | 186 / 186 | 95.00%–99.34% | 62 / 62 |
| 0.5 | 95% | 93.35%–99.81% | 184 / 186 | 97.62%–99.98% | 62 / 62 |

The two misses at default effort are 128 bits at k = 2 (93.4%) and k = 5 (94.7%).

These are routing results: IVF_FLAT adds no error of its own. They do not
establish recall for other corpora, partition sizes or kinds of binary codes.
