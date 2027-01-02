# Hd-Vila dataset

## Datasets

* [HD-VILA-100M](https://github.com/microsoft/XPretrain/tree/main/hd-vila-100m)


## Prepare dataset

Make a Python venv

```sh
python3 -m venv venv
. ./venv/bin/activate
pip install -r requirements.txt
```

Run the generator with one or more local HD-VILA metadata files and a new
output directory. The input files reference videos that must be accessible
to yt-dlp on the Ray workers.

```sh
python datagen.py --limit 10 --output hd-vila.lance part.jsonl
```

Ray Data transforms metadata batches into Arrow tables containing the video
bytes. [Lance Ray](https://github.com/lance-format/lance-ray) writes those
tables with `lance_ray.write_lance`. Use `--batch` and `--concurrency` to
control the number of metadata rows per batch and concurrent download tasks.
