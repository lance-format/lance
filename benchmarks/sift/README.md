# Benchmarks on SIFT/GIST-1M dataset

Dataset URI: http://corpus-texmex.irisa.fr/

Run the scripts from this directory with PyLance and the benchmark dependencies installed:

```sh
python3 -m venv venv
. ./venv/bin/activate
pip install -r requirements.txt
```

## SIFT-1M

Download `sift.tar.gz` from the [source page](http://corpus-texmex.irisa.fr/) and unzip.

```sh
wget ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
tar -xzf sift.tar.gz
```

### Generate datasets

Run `./run_all.sh` to benchmark 512, 1024 and 2048 IVF partitions and write
`lance_sift1m_stats.csv`. The CI entry point `./test_dataset.sh` downloads the
archive and runs a single 256-partition benchmark, writing `benchmark.csv`.

For a manual run, prepare separate base and query datasets. The benchmark
samples 1,000 queries by default and computes their exact neighbors in the
base dataset before timing IVF_PQ searches.

#### Database vectors

```sh
./datagen.py ./sift/sift_base.fvecs ./.lancedb/sift1m.lance -d 128
```

#### Query vectors

```sh
./datagen.py ./sift/sift_query.fvecs ./.lancedb/sift_query.lance -d 128 -n 1000
```

### Create index

```sh
# -i is ivf partitions and -p is pq subvectors
./index.py ./.lancedb/sift1m.lance -i 256 -p 16
```

### Run benchmark

```sh
# -k is how many results to fetch and -q is the query vectors
./metrics.py ./.lancedb/sift1m.lance results-sift.csv -i 256 -p 16 -q ./.lancedb/sift_query.lance -k 1
```

The results with mean query time and recall@1 are stored in `results-sift.csv`.

---

## GIST-1M

Download `gist.tar.gz` from the [source page](http://corpus-texmex.irisa.fr/) and unzip.

```sh
wget ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz
tar -xzf gist.tar.gz
```

### Generate datasets

Generate Lance datasets using the `datagen.py` script.

#### Database vectors

```sh
./datagen.py ./gist/gist_base.fvecs ./.lancedb/gist1m.lance -g 1024 -m 50000 -d 960
```

#### Query vectors

```sh
./datagen.py ./gist/gist_query.fvecs ./.lancedb/gist_query.lance -g 1024 -m 50000 -d 960 -n 1000
```

### Create index

```sh
# -i is ivf partitions and -p is pq subvectors
./index.py ./.lancedb/gist1m.lance -i 256 -p 120
```

### Run benchmark

```sh
# -k is how many results to fetch and -q is the query vectors
./metrics.py ./.lancedb/gist1m.lance results-gist.csv -i 256 -p 120 -q ./.lancedb/gist_query.lance -k 1
```

The results with mean query time and recall@1 are stored in `results-gist.csv`.
