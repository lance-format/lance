# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import io
import math
from datetime import date, datetime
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


@pytest.mark.parametrize(
    ("mode", "file_format"),
    [(None, "PNG"), ("RGB", "PNG"), ("L", "PNG"), ("RGBA", "ICNS")],
)
def test_image_hf_dataset_with_null_image(tmp_path: Path, mode, file_format):
    pytest.importorskip("torch")
    import lance.torch.data
    from PIL import Image

    gray = np.array([[0, 42]], dtype=np.uint8)
    path = tmp_path / f"color.{file_format.lower()}"
    Image.new("RGB", (2, 1), (100, 50, 25)).save(path, format=file_format)
    source = datasets.Dataset.from_dict(
        {"i": [gray, None, str(path)]},
        features=datasets.Features({"i": datasets.Image(mode=mode)}),
    )
    ds = lance.write_dataset(source, tmp_path / "images", max_rows_per_file=2)
    dataset = lance.torch.data.LanceDataset(ds, columns=["i"], batch_size=2)
    images = [image for batch in dataset for image in batch]

    assert len(images) == 3
    assert images[1] is None
    for idx in (0, 2):
        expected = source[idx]["i"]
        assert isinstance(images[idx], Image.Image)
        assert images[idx].mode == expected.mode
        np.testing.assert_array_equal(images[idx], expected)


@pytest.mark.parametrize(("mode", "decode"), [(None, True), ("L", True), (None, False)])
@pytest.mark.parametrize(
    "orientation", [None, "description_only", 1, 2, 3, 4, 5, 6, 7, 8]
)
@pytest.mark.parametrize("file_format", ["JPEG", "PNG", "TIFF"])
def test_image_hf_dataset_exif_orientation(
    tmp_path: Path, mode, decode, orientation, file_format
):
    pytest.importorskip("torch")
    from lance.torch.data import LanceDataset
    from PIL import Image

    # Distinct colors and a non-square shape reveal both flips and rotations.
    pixels = np.array(
        [
            [[240, 0, 0], [0, 240, 0], [0, 0, 240]],
            [[0, 240, 240], [240, 0, 240], [240, 240, 0]],
        ],
        dtype=np.uint8,
    )
    exif = Image.Exif()
    if orientation == "description_only":
        exif[270] = "Example image"
    elif orientation is not None:
        exif[274] = orientation
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(
        buffer,
        format=file_format,
        exif=exif if orientation is not None else b"",
    )
    encoded = buffer.getvalue()
    path = tmp_path / f"image.{file_format.lower()}"
    path.write_bytes(encoded)
    source = datasets.Dataset.from_dict(
        {"i": [{"bytes": encoded, "path": None}, None, str(path)]},
        features=datasets.Features({"i": datasets.Image(mode=mode, decode=decode)}),
    )
    ds = lance.write_dataset(source, tmp_path / "images", max_rows_per_file=2)
    images = [
        image
        for batch in LanceDataset(ds, columns=["i"], batch_size=2)
        for image in batch
    ]
    assert len(images) == 3
    assert images[1] is None
    for idx in (0, 2):
        actual = images[idx]
        # Keep the loader's existing lazy raw-image behavior for decode=False.
        expected = source[idx]["i"] if decode else Image.open(io.BytesIO(encoded))
        if mode is None and (
            not decode or orientation in (None, "description_only", 1)
        ):
            # No transpose is needed; the original lazy Pillow image is kept.
            assert actual.fp is not None
        assert actual.size == expected.size
        assert actual.mode == expected.mode
        np.testing.assert_array_equal(actual, expected)
        # A missing orientation and orientation=1 both mean no further transform.
        assert actual.getexif().get(274, 1) == expected.getexif().get(274, 1)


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


def test_iterable_dataset_without_features(tmp_path: Path):
    def gen():
        for i in range(3):
            yield {"id": i, "vec": [float(i), 1.0]}

    iter_ds = datasets.IterableDataset.from_generator(gen)
    assert iter_ds.features is None

    ds = lance.write_dataset(iter_ds, tmp_path / "gen.lance")
    assert ds.to_table().to_pylist() == list(gen())

    # A map that adds a column also leaves the features unknown.
    mapped = iter_ds.map(lambda row: {"double": row["id"] * 2})
    assert mapped.features is None
    schema = pa.schema(
        [("id", pa.int32()), ("vec", pa.list_(pa.float32(), 2)), ("double", pa.int64())]
    )
    ds = lance.write_dataset(mapped, tmp_path / "mapped.lance", schema=schema)
    assert ds.schema == schema
    assert ds.to_table()["double"].to_pylist() == [0, 2, 4]


def test_iterable_dataset_repeated_local_hour(tmp_path: Path):
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("America/New_York")
    times = [
        datetime(2024, 11, 3, 0, 30, tzinfo=zone),
        datetime(2024, 11, 3, 1, 30, tzinfo=zone),
        datetime.fromisoformat("2024-11-03T01:30:00-05:00"),
        datetime(2024, 11, 3, 2, 30, tzinfo=zone),
    ]

    def events():
        for instant in times:
            yield {"recorded_at": instant}

    ds = lance.write_dataset(
        datasets.IterableDataset.from_generator(events),
        tmp_path,
        max_rows_per_file=2,
        max_rows_per_group=2,
    )
    result = ds.to_table()["recorded_at"]
    assert result.type == pa.timestamp("us", tz="America/New_York")
    assert result.cast(pa.int64()).to_pylist() == [
        int(instant.timestamp()) * 1_000_000 for instant in times
    ]


def test_iterable_dataset_without_features_keeps_later_columns(tmp_path: Path):
    def gen(prefix_rows):
        for i in range(prefix_rows):
            yield {"id": i}
        yield {"id": prefix_rows, "payload": "keep", "weight": 1}
        yield {"id": prefix_rows + 1, "weight": 2, "label": "train"}

    # A column first seen within the batch that sets the schema is kept.
    source = datasets.IterableDataset.from_generator(gen, gen_kwargs={"prefix_rows": 1})
    ds = lance.write_dataset(source, tmp_path / "first.lance")
    assert ds.to_table().to_pylist() == [
        {"id": 0, "payload": None, "weight": None, "label": None},
        {"id": 1, "payload": "keep", "weight": 1, "label": None},
        {"id": 2, "payload": None, "weight": 2, "label": "train"},
    ]

    # One first seen after it can't join the schema, so the write fails. The
    # error reaches the caller through the Rust reader as an OSError.
    source = datasets.IterableDataset.from_generator(
        gen, gen_kwargs={"prefix_rows": 1000}
    )
    with pytest.raises(
        OSError, match=r"gained fields \['payload', 'weight', 'label'\]"
    ):
        lance.write_dataset(source, tmp_path / "later.lance")


UNFIT = r"column 'meta' has values that do not fit its "


@pytest.mark.parametrize(
    "first_value, late_value, error",
    [
        ({"a": 0}, {"a": 1, "payload": "keep"}, r"gained fields \['meta.payload'\]"),
        (
            [{"a": 0}],
            [{"a": 1, "payload": "keep"}],
            r"gained fields \['meta\[\].payload'\]",
        ),
        (0, 1.5, UNFIT + r"type int64,"),
        ({"a": 0}, (1.5,), UNFIT + r"type struct<a: int64>,"),
        ([{"a": 0}], [(1.5,)], UNFIT + r"type list<item: struct<a: int64>>,"),
        (
            date(2025, 1, 1),
            datetime(2025, 1, 1, 12, 30),
            UNFIT + r"type date32\[day\],",
        ),
        (np.float32(0.5), 1e40, UNFIT + r"type float,"),
        (
            {"a": {"b": 0}},
            ({"b": 1, "payload": 42},),
            r"gained fields \['meta.a.payload'\]",
        ),
    ],
    ids=[
        "struct_field",
        "list_struct_field",
        "fraction_in_int_column",
        "fraction_in_tuple_struct",
        "fraction_in_list_of_tuple_structs",
        "time_of_day_in_date_column",
        "overflow_in_float32_column",
        "struct_field_in_tuple_struct",
    ],
)
def test_iterable_dataset_without_features_rejects_lossy_later_rows(
    tmp_path: Path, first_value, late_value, error
):
    # The first 1000 rows set the inferred schema. A later row that it can't
    # hold fails the write instead of losing a field or changing a value.
    def gen():
        for i in range(1000):
            yield {"id": i, "meta": first_value}
        yield {"id": 1000, "meta": late_value}

    source = datasets.IterableDataset.from_generator(gen)
    with pytest.raises(OSError, match=error):
        lance.write_dataset(source, tmp_path / "later.lance")


@pytest.mark.parametrize("prefix_rows", [0, 1000])
def test_iterable_dataset_without_features_rejects_time_lost_in_a_batch(
    tmp_path: Path, prefix_rows
):
    # A date before a datetime in the same batch makes Arrow infer a date
    # column for both, in the batch that sets the schema or in a later one.
    # The first batch is read before the Rust reader, so its error is raised
    # as is.
    def gen():
        for _ in range(prefix_rows):
            yield {"meta": date(2025, 1, 1)}
        yield {"meta": date(2025, 1, 1)}
        yield {"meta": datetime(2025, 1, 1, 12, 30)}

    source = datasets.IterableDataset.from_generator(gen)
    error = ValueError if prefix_rows == 0 else OSError
    with pytest.raises(error, match=UNFIT + r"type date32\[day\],"):
        lance.write_dataset(source, tmp_path / "dates.lance")


def test_iterable_dataset_without_features_keeps_later_empty_rows(tmp_path: Path):
    def gen():
        for i in range(1000):
            yield {"id": i}
        yield {}
        yield {}

    ds = lance.write_dataset(
        datasets.IterableDataset.from_generator(gen), tmp_path / "empty.lance"
    )
    assert ds.to_table().slice(1000).to_pylist() == [{"id": None}, {"id": None}]


def test_iterable_dataset_without_features_fills_later_sparse_rows(tmp_path: Path):
    # Later rows may still leave out fields, widen integers to floats and dates
    # to timestamps, write a struct as a tuple, and hold NaN.
    def gen():
        for i in range(1000):
            yield {
                "id": i,
                "meta": {"a": i, "b": "x"},
                "pair": {"a": i, "b": i},
                "score": 0.5,
                "ratio": np.float32(0.25),
                "when": datetime(2025, 1, 1, 12, 30),
            }
        yield {
            "id": 1000,
            "meta": {"a": 1000},
            "pair": (1000, 1001),
            "score": 2,
            "ratio": float("nan"),
            "when": date(2025, 1, 2),
        }
        yield {"id": 1001}

    ds = lance.write_dataset(
        datasets.IterableDataset.from_generator(gen), tmp_path / "sparse.lance"
    )
    rows = ds.to_table().slice(1000).to_pylist()
    assert math.isnan(rows[0].pop("ratio"))
    assert rows == [
        {
            "id": 1000,
            "meta": {"a": 1000, "b": None},
            "pair": {"a": 1000, "b": 1001},
            "score": 2.0,
            "when": datetime(2025, 1, 2),
        },
        {
            "id": 1001,
            "meta": None,
            "pair": None,
            "score": None,
            "ratio": None,
            "when": None,
        },
    ]


def test_iterable_dataset_with_images(tmp_path: Path):
    images = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(3)]
    hf_ds = datasets.Dataset.from_dict(
        {"image": images + [None]},
        features=datasets.Features({"image": datasets.Image()}),
    )
    iter_ds = hf_ds.to_iterable_dataset()

    ds = lance.write_dataset(iter_ds, tmp_path)
    assert ds.schema == iter_ds.features.arrow_schema
    assert ds.to_table().equals(hf_ds.data.table)


def test_iterable_dataset_nullable_rows_with_schema(tmp_path: Path):
    def gen():
        yield {"value": None}
        yield {"value": 5}

    schema = pa.schema([("value", pa.int64())])
    ds = lance.write_dataset(
        datasets.IterableDataset.from_generator(gen), tmp_path, schema=schema
    )
    assert ds.to_table()["value"].to_pylist() == [None, 5]


def _resumed(iter_ds, consumed):
    it = iter(iter_ds)
    for _ in range(consumed):
        next(it)
    iter_ds.load_state_dict(iter_ds.state_dict())
    return iter_ds


def test_iterable_dataset_keeps_iteration_state(tmp_path: Path):
    # A write starts where iterating the dataset would: after a loaded
    # checkpoint, and in the order of the selected epoch.
    def gen():
        for i in range(10):
            yield {"id": i}

    features = datasets.Features({"id": datasets.Value("int64")})
    source = _resumed(datasets.IterableDataset.from_generator(gen, features), 4)
    ds = lance.write_dataset(source, tmp_path / "gen.lance")
    assert ds.to_table()["id"].to_pylist() == list(range(4, 10))

    images = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(10)]
    hf_ds = datasets.Dataset.from_dict(
        {"id": list(range(10)), "image": images},
        features=datasets.Features(
            {"id": datasets.Value("int64"), "image": datasets.Image()}
        ),
    )
    source = _resumed(hf_ds.to_iterable_dataset(num_shards=2), 4)
    ds = lance.write_dataset(source, tmp_path / "images.lance")
    assert ds.to_table().equals(hf_ds.data.table.slice(4))

    shuffled = hf_ds.to_iterable_dataset(num_shards=2).shuffle(seed=1, buffer_size=4)
    shuffled.set_epoch(1)
    expected = [row["id"] for row in shuffled]
    ds = lance.write_dataset(shuffled, tmp_path / "shuffled.lance")
    assert ds.to_table()["id"].to_pylist() == expected


FORMATS = ["arrow", "pandas", "polars", "numpy", "torch"]


@pytest.mark.parametrize("format_type", FORMATS)
@pytest.mark.parametrize("arrow_backed", [False, True])
def test_formatted_iterable_dataset(tmp_path: Path, format_type, arrow_backed):
    # The output format selects what iterating the dataset yields. It must not
    # change the rows a write stores.
    if format_type not in ("arrow", "numpy"):
        pytest.importorskip(format_type)
    rows = [
        {"id": i, "score": i + 0.1, "text": str(i), "vec": [i + 0.5, None]}
        for i in range(5)
    ]
    features = datasets.Features(
        {
            "id": datasets.Value("int64"),
            "score": datasets.Value("float64"),
            "text": datasets.Value("string"),
            "vec": datasets.List(datasets.Value("float64")),
        }
    )
    if arrow_backed:
        source = datasets.Dataset.from_list(rows, features).to_iterable_dataset()
    else:
        source = datasets.IterableDataset.from_generator(lambda: iter(rows), features)

    ds = lance.write_dataset(source.with_format(format_type), tmp_path)

    assert ds.schema == features.arrow_schema
    assert ds.to_table().to_pylist() == rows


@pytest.mark.parametrize("format_type", ["arrow", "numpy"])
def test_formatted_iterable_dataset_without_features(tmp_path: Path, format_type):
    rows = [{"id": i, "score": i + 0.1} for i in range(5)]
    source = datasets.IterableDataset.from_generator(lambda: iter(rows))
    ds = lance.write_dataset(source.with_format(format_type), tmp_path)
    assert ds.to_table().to_pylist() == rows


@pytest.mark.parametrize("format_type", FORMATS)
def test_formatted_iterable_dataset_keeps_empty_rows(tmp_path: Path, format_type):
    if format_type not in ("arrow", "numpy"):
        pytest.importorskip(format_type)
    rows = [{"id": 0}, {}, {"id": 2}]
    source = datasets.IterableDataset.from_generator(lambda: iter(rows))
    ds = lance.write_dataset(source.with_format(format_type), tmp_path)
    assert ds.to_table()["id"].to_pylist() == [0, None, 2]


@pytest.mark.parametrize("format_type", FORMATS)
@pytest.mark.parametrize("rows_before", [0, 1000])
def test_formatted_iterable_dataset_rejects_lossy_values(
    tmp_path: Path, format_type, rows_before
):
    # Converted to Arrow one row at a time, the datetime becomes a date.
    if format_type not in ("arrow", "numpy"):
        pytest.importorskip(format_type)
    day = date(2025, 1, 1)
    rows = [{"values": [day]}] * rows_before
    rows.append({"values": [day, datetime(2025, 1, 1, 12, 30)]})
    source = datasets.IterableDataset.from_generator(lambda: iter(rows))
    with pytest.raises((ValueError, OSError), match="do not fit"):
        lance.write_dataset(source.with_format(format_type), tmp_path)


@pytest.mark.parametrize("format_type", ["arrow", "numpy"])
@pytest.mark.parametrize("arrow_backed", [False, True])
def test_formatted_iterable_dataset_keeps_iteration_state(
    tmp_path: Path, format_type, arrow_backed
):
    features = datasets.Features({"id": datasets.Value("int64")})

    def source():
        if arrow_backed:
            ds = datasets.Dataset.from_dict({"id": list(range(10))}, features)
            return ds.to_iterable_dataset(num_shards=2)
        return datasets.IterableDataset.from_generator(
            lambda: ({"id": i} for i in range(10)), features
        )

    resumed = _resumed(source().with_format(format_type), 4)
    if format_type == "arrow" and not arrow_backed:
        # Its checkpoint cannot be applied to the Python examples.
        with pytest.raises((ValueError, OSError), match="Cannot write a resumed"):
            lance.write_dataset(resumed, tmp_path / "resumed.lance")
    else:
        ds = lance.write_dataset(resumed, tmp_path / "resumed.lance")
        assert ds.to_table()["id"].to_pylist() == list(range(4, 10))

    shuffled = source().shuffle(seed=1, buffer_size=4)
    shuffled.set_epoch(1)
    expected = [row["id"] for row in shuffled]
    formatted = shuffled.with_format(format_type)
    formatted.set_epoch(1)
    ds = lance.write_dataset(formatted, tmp_path / "shuffled.lance")
    assert ds.to_table()["id"].to_pylist() == expected


def test_formatted_iterable_dataset_with_images(tmp_path: Path):
    images = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(3)]
    hf_ds = datasets.Dataset.from_dict(
        {"image": images}, features=datasets.Features({"image": datasets.Image()})
    )
    for format_type in ("arrow", "numpy"):
        source = hf_ds.to_iterable_dataset().with_format(format_type)
        ds = lance.write_dataset(source, tmp_path / format_type)
        assert ds.to_table().equals(hf_ds.data.table)


def test_write_hf_dataset_with_indices_mapping(tmp_path: Path):
    # select, filter, shuffle and train_test_split keep the full backing table
    # and record the chosen rows in an indices mapping.
    hf_ds = datasets.Dataset.from_dict({"id": list(range(10))})
    split = hf_ds.train_test_split(test_size=0.3, seed=0)["test"]
    for i, view in enumerate(
        [
            hf_ds.select([7, 2, 5]),
            hf_ds.filter(lambda row: row["id"] % 3 == 0),
            hf_ds.shuffle(seed=42),
            split,
            hf_ds.select([]),
        ]
    ):
        ds = lance.write_dataset(view, tmp_path / f"ds{i}.lance")
        assert ds.to_table()["id"].to_pylist() == list(view["id"])


def test_write_hf_dataset_with_explicit_schema(tmp_path: Path):
    source = datasets.Dataset.from_dict({"id": [0, 1, 2, 3, 4]})
    selected = source.select([4, 1, 4, 0])
    schema = pa.schema([("id", pa.int32())])
    expected = pa.table({"id": [4, 1, 4, 0]}, schema=schema)

    ds = lance.write_dataset(selected, tmp_path, schema=schema, max_rows_per_file=2)
    assert ds.to_table().equals(expected, check_metadata=True)

    ds = lance.write_dataset(selected, tmp_path, schema=schema, mode="append")
    expected_append = pa.concat_tables([expected, expected])
    assert ds.to_table().equals(expected_append, check_metadata=True)


def test_write_batches_from_module_named_datasets(tmp_path: Path):
    # A project module whose name contains "datasets" is not Hugging Face.
    class Batches:
        __module__ = "myproject.datasets"

        def __iter__(self):
            yield pa.record_batch({"id": [0, 1]})
            yield pa.record_batch({"id": [2]})

    schema = pa.schema([pa.field("id", pa.int64())])
    ds = lance.write_dataset(Batches(), tmp_path, schema=schema)
    assert ds.to_table() == pa.table({"id": [0, 1, 2]})
