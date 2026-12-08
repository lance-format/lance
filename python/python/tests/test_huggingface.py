# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest

datasets = pytest.importorskip("datasets")
pil = pytest.importorskip("PIL")


def test_write_hf_dataset(tmp_path: Path):
    hf_ds = datasets.load_dataset(
        "cornell-movie-review-data/rotten_tomatoes",
        split="train[:50]",
    )

    ds = lance.write_dataset(hf_ds, tmp_path)
    assert ds.count_rows() == 50

    assert ds.schema == hf_ds.features.arrow_schema


def test_write_selected_hf_rows(tmp_path: Path):
    source = datasets.Dataset.from_dict(
        {"id": [0, 1, 2, 3, 4], "value": ["a", None, "c", "d", "e"]}
    )
    selected = source.select([4, 1, 4, 0])
    ds = lance.write_dataset(selected, tmp_path, max_rows_per_file=2)

    expected = pa.table(
        {"id": [4, 1, 4, 0], "value": ["e", None, "e", "a"]},
        schema=source.features.arrow_schema,
    )
    assert ds.to_table().equals(expected, check_metadata=True)


def test_selected_hf_rows_stream_large_payloads():
    from lance.types import _coerce_reader

    payloads = [b"a" * 32_768, b"b" * 32_768]
    source = datasets.Dataset.from_dict({"payload": payloads})
    selected = source.select([1, 0] * 300)

    with _coerce_reader(selected) as reader:
        first = reader.read_next_batch()
        assert first.num_rows < len(selected)
        assert first.column("payload")[0].as_py() == payloads[1]
        assert first.num_rows + sum(batch.num_rows for batch in reader) == len(selected)


@pytest.mark.cuda
def test_image_hf_dataset(tmp_path: Path):
    import lance.torch.data

    ds = datasets.Dataset.from_dict(
        {"i": [np.zeros(shape=(16, 16, 3), dtype=np.uint8)]},
        features=datasets.Features({"i": datasets.Image()}),
    )

    ds = lance.write_dataset(ds, tmp_path)

    dataset = lance.torch.data.LanceDataset(
        ds,
        columns=["i"],
        batch_size=8,
    )
    batch = next(iter(dataset))
    assert len(batch) == 1
    assert all(
        (isinstance(img, pil.Image.Image) and np.all(np.array(img) == 0))
        for img in batch
    )


def test_iterable_dataset(tmp_path: Path):
    # IterableDataset yields dict of arrays

    def gen():
        yield {"text": "Good", "label": 0}
        yield {"text": "Bad", "label": 1}

    arrow_schema = pa.schema([("text", pa.string()), ("label", pa.int64())])
    features = datasets.Features.from_arrow_schema(arrow_schema)

    iter_ds = datasets.IterableDataset.from_generator(gen, features=features)
    # streaming batch size is controlled by max_rows_per_group
    ds1 = lance.write_dataset(iter_ds, tmp_path / "ds1.lance")
    assert ds1.count_rows() == 2
    assert ds1.schema == iter_ds.features.arrow_schema

    # to manually control streaming batch size
    ds2 = lance.write_dataset(
        pa.Table.from_arrays([[], []], schema=arrow_schema), tmp_path / "ds2.lance"
    )
    for batch in iter_ds.iter(batch_size=1):
        # shouldn't fail
        ds2 = lance.write_dataset(batch, tmp_path / "ds2.lance", mode="append")

    assert len(ds1) == len(ds2)
    assert ds1.schema == ds2.schema
