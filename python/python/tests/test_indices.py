# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
import math
import os
import pathlib

import lance
import numpy as np
import pyarrow as pa
import pytest
from lance.file import LanceFileReader, LanceFileWriter
from lance.indices import IndicesBuilder, IvfModel, PqModel
from lance.torch import preferred_device

DIMENSION = 128
NUM_SUBVECTORS = 8
NUM_FRAGMENTS = 3
SMALL_ROWS_PER_FRAGMENT = 100
SMALL_NUM_ROWS = SMALL_ROWS_PER_FRAGMENT * NUM_FRAGMENTS
SMALL_NUM_PARTITIONS = round(np.sqrt(SMALL_NUM_ROWS))
PQ_ROWS_PER_FRAGMENT = 512
PQ_NUM_ROWS = PQ_ROWS_PER_FRAGMENT * NUM_FRAGMENTS
MOSTLY_NULL_ROWS_PER_FRAGMENT = 2000
MOSTLY_NULL_NUM_ROWS = MOSTLY_NULL_ROWS_PER_FRAGMENT * NUM_FRAGMENTS
MOSTLY_NULL_NUM_PARTITIONS = round(np.sqrt(MOSTLY_NULL_NUM_ROWS))
TRAINING_SAMPLE_RATE = 2
TRAINING_MAX_ITERS = 2


def make_ds(
    num_rows: int,
    rows_per_frag: int,
    tmpdir: pathlib.Path,
    dtype: str,
    name: str = "dataset",
):
    vectors = np.random.default_rng(42).standard_normal((num_rows, DIMENSION))
    vectors = vectors.astype(dtype)
    vectors = vectors.reshape(-1)
    vectors = pa.FixedSizeListArray.from_arrays(vectors, DIMENSION)
    table = pa.Table.from_arrays([vectors], names=["vectors"])
    uri = str(tmpdir / name)

    ds = lance.write_dataset(table, uri, max_rows_per_file=rows_per_frag)
    return ds


@pytest.fixture(
    params=[np.float16, np.float32, np.float64],
    ids=["f16", "f32", "f64"],
)
def small_rand_dataset(tmpdir, request):
    return make_ds(SMALL_NUM_ROWS, SMALL_ROWS_PER_FRAGMENT, tmpdir, request.param)


@pytest.fixture
def small_float32_dataset(tmpdir):
    return make_ds(SMALL_NUM_ROWS, SMALL_ROWS_PER_FRAGMENT, tmpdir, np.float32)


@pytest.fixture(
    params=[np.float16, np.float32, np.float64],
    ids=["f16", "f32", "f64"],
)
def pq_rand_dataset(tmpdir, request):
    return make_ds(
        PQ_NUM_ROWS,
        PQ_ROWS_PER_FRAGMENT,
        tmpdir,
        request.param,
        name="pq_dataset",
    )


@pytest.fixture
def pq_float32_dataset(tmpdir):
    return make_ds(
        PQ_NUM_ROWS,
        PQ_ROWS_PER_FRAGMENT,
        tmpdir,
        np.float32,
        name="pq_dataset",
    )


@pytest.fixture
def mostly_null_dataset(tmpdir):
    values = np.random.default_rng(42).standard_normal(MOSTLY_NULL_NUM_ROWS * DIMENSION)
    values = pa.array(values.astype(np.float32))
    null_mask = pa.array(np.arange(MOSTLY_NULL_NUM_ROWS) % 10 != 0)
    vectors = pa.FixedSizeListArray.from_arrays(
        values,
        DIMENSION,
        mask=null_mask,
    )
    table = pa.Table.from_arrays([vectors], names=["vectors"])

    uri = str(tmpdir / "nulls_dataset")
    ds = lance.write_dataset(
        table,
        uri,
        max_rows_per_file=MOSTLY_NULL_ROWS_PER_FRAGMENT,
    )
    return ds


def make_multivector_dataset(tmpdir):
    dimension = 4
    vector_type = pa.list_(pa.list_(pa.float32(), dimension))
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("embeddings", vector_type),
        ]
    )
    table = pa.Table.from_pylist(
        [
            {"id": 1, "embeddings": [[0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5]]},
            {"id": 2, "embeddings": [[0.8, 0.7, 0.6, 0.5]]},
            {"id": 3, "embeddings": [[0.3, 0.2, 0.1, 0.0], [0.9, 0.8, 0.7, 0.6]]},
            {"id": 4, "embeddings": [[0.4, 0.1, 0.2, 0.3]]},
        ],
        schema=schema,
    )
    ds = lance.write_dataset(
        table,
        pathlib.Path(tmpdir) / "multivector_fragment_ivf",
        max_rows_per_file=2,
    )
    return ds, dimension


def test_ivf_centroids(tmpdir, small_rand_dataset):
    ivf = IndicesBuilder(small_rand_dataset, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
    )

    assert ivf.distance_type == "l2"
    assert len(ivf.centroids) == SMALL_NUM_PARTITIONS

    ivf.save(str(tmpdir / "ivf"))
    reloaded = IvfModel.load(str(tmpdir / "ivf"))
    assert reloaded.distance_type == "l2"
    assert ivf.centroids == reloaded.centroids


def test_ivf_centroids_hamming(tmpdir):
    num_rows = SMALL_NUM_ROWS
    vectors = np.random.default_rng(42).integers(
        0,
        256,
        size=(num_rows, DIMENSION),
        dtype=np.uint8,
    )
    vectors_flat = vectors.reshape(-1)
    vectors_arr = pa.FixedSizeListArray.from_arrays(
        pa.array(vectors_flat, type=pa.uint8()), DIMENSION
    )
    table = pa.Table.from_arrays([vectors_arr], names=["vectors"])
    uri = str(tmpdir / "hamming_dataset")
    ds = lance.write_dataset(table, uri, max_rows_per_file=SMALL_ROWS_PER_FRAGMENT)

    ivf = IndicesBuilder(ds, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        distance_type="hamming",
    )

    assert ivf.distance_type == "hamming"
    expected_partitions = round(math.sqrt(num_rows))
    assert len(ivf.centroids) == expected_partitions

    ivf.save(str(tmpdir / "ivf_hamming"))
    reloaded = IvfModel.load(str(tmpdir / "ivf_hamming"))
    assert reloaded.distance_type == "hamming"
    assert ivf.centroids == reloaded.centroids


@pytest.mark.parametrize("distance_type", ["l2", "cosine", "dot"])
def test_ivf_centroids_mostly_null(mostly_null_dataset, distance_type):
    ivf = IndicesBuilder(mostly_null_dataset, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        distance_type=distance_type,
    )

    assert ivf.distance_type == distance_type
    assert len(ivf.centroids) == MOSTLY_NULL_NUM_PARTITIONS


@pytest.mark.cuda
def test_ivf_centroids_cuda(small_rand_dataset):
    ivf = IndicesBuilder(small_rand_dataset, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        accelerator="cuda",
    )

    assert ivf.distance_type == "l2"
    # Can't use SMALL_NUM_PARTITIONS here because
    # CUDA uses math.ceil and CPU uses round to calc. num_partitions
    assert len(ivf.centroids) == math.ceil(np.sqrt(SMALL_NUM_ROWS))


@pytest.mark.cuda
@pytest.mark.parametrize("distance_type", ["l2", "cosine", "dot"])
def test_ivf_centroids_mostly_null_cuda(mostly_null_dataset, distance_type):
    ivf = IndicesBuilder(mostly_null_dataset, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        accelerator="cuda",
        distance_type=distance_type,
    )

    assert ivf.distance_type == distance_type
    assert len(ivf.centroids) == MOSTLY_NULL_NUM_PARTITIONS


def test_ivf_centroids_distance_type(tmpdir, small_float32_dataset):
    def check(distance_type):
        ivf = IndicesBuilder(small_float32_dataset, "vectors").train_ivf(
            sample_rate=TRAINING_SAMPLE_RATE,
            max_iters=TRAINING_MAX_ITERS,
            distance_type=distance_type,
        )
        assert ivf.distance_type == distance_type
        ivf.save(str(tmpdir / "ivf"))
        reloaded = IvfModel.load(str(tmpdir / "ivf"))
        assert reloaded.distance_type == distance_type

    check("l2")
    check("cosine")
    check("dot")


def test_distributed_index_api_rejects_unknown_distance_type(
    tmpdir, small_float32_dataset, small_float32_ivf
):
    from lance.lance import indices

    codebook = pa.FixedSizeListArray.from_arrays(
        pa.array(np.random.default_rng(42).random(DIMENSION * 256).astype(np.float32)),
        DIMENSION,
    )
    message = "Metric type 'manhattan' is not supported"

    with pytest.raises(ValueError, match=message):
        indices.train_ivf_model(
            small_float32_dataset._ds,
            "vectors",
            DIMENSION,
            4,
            "manhattan",
            TRAINING_SAMPLE_RATE,
            TRAINING_MAX_ITERS,
        )
    with pytest.raises(ValueError, match=message):
        indices.train_pq_model(
            small_float32_dataset._ds,
            "vectors",
            DIMENSION,
            NUM_SUBVECTORS,
            "manhattan",
            TRAINING_SAMPLE_RATE,
            TRAINING_MAX_ITERS,
            small_float32_ivf.centroids,
        )
    with pytest.raises(ValueError, match=message):
        indices.transform_vectors(
            small_float32_dataset._ds,
            "vectors",
            DIMENSION,
            NUM_SUBVECTORS,
            "manhattan",
            small_float32_ivf.centroids,
            codebook,
            str(tmpdir / "transformed"),
            [],
        )
    with pytest.raises(ValueError, match=message):
        indices.load_shuffled_vectors(
            [],
            str(tmpdir),
            small_float32_dataset._ds,
            "vectors",
            small_float32_ivf.centroids,
            codebook,
            DIMENSION,
            NUM_SUBVECTORS,
            "manhattan",
        )


def test_num_partitions(small_float32_dataset):
    ivf = IndicesBuilder(small_float32_dataset, "vectors").train_ivf(
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        num_partitions=10,
    )
    assert ivf.num_partitions == 10


def test_num_partitions_float_is_converted(small_float32_dataset):
    builder = IndicesBuilder(small_float32_dataset, "vectors")
    with pytest.warns(UserWarning, match="num_partitions is float"):
        ivf = builder.train_ivf(
            sample_rate=TRAINING_SAMPLE_RATE,
            max_iters=TRAINING_MAX_ITERS,
            num_partitions=10.0,
        )
    assert ivf.num_partitions == 10


@pytest.fixture
def small_rand_ivf(small_rand_dataset):
    dtype = small_rand_dataset.schema.field("vectors").type.value_type.to_pandas_dtype()
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(dtype)
    centroids = pa.FixedSizeListArray.from_arrays(centroids, DIMENSION)
    return IvfModel(centroids, "l2")


@pytest.fixture
def pq_rand_ivf(pq_rand_dataset):
    dtype = pq_rand_dataset.schema.field("vectors").type.value_type.to_pandas_dtype()
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(dtype)
    centroids = pa.FixedSizeListArray.from_arrays(centroids, DIMENSION)
    return IvfModel(centroids, "l2")


@pytest.fixture
def small_float32_ivf(small_float32_dataset):
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(np.float32)
    centroids = pa.FixedSizeListArray.from_arrays(centroids, DIMENSION)
    return IvfModel(centroids, "l2")


def test_gen_pq(tmpdir, pq_rand_dataset, pq_rand_ivf):
    pq = IndicesBuilder(pq_rand_dataset, "vectors").train_pq(
        pq_rand_ivf,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
    )
    assert pq.dimension == DIMENSION
    assert pq.num_subvectors == NUM_SUBVECTORS

    pq.save(str(tmpdir / "pq"))
    reloaded = PqModel.load(str(tmpdir / "pq"))
    assert pq.dimension == reloaded.dimension
    assert pq.codebook == reloaded.codebook

    pq_4bit = IndicesBuilder(pq_rand_dataset, "vectors").train_pq(
        pq_rand_ivf,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        num_bits=4,
    )
    assert pq_4bit.num_bits == 4
    assert len(pq_4bit.codebook) == 16

    pq_4bit.save(str(tmpdir / "pq_4bit"))
    reloaded = PqModel.load(str(tmpdir / "pq_4bit"))
    assert reloaded.num_bits == 4

    legacy_pq_uri = str(tmpdir / "legacy_pq")
    with LanceFileWriter(
        legacy_pq_uri,
        pa.schema(
            [pa.field("codebook", pq.codebook.type)],
            metadata={b"num_subvectors": str(pq.num_subvectors).encode()},
        ),
    ) as writer:
        writer.write_batch(pa.table([pq.codebook], names=["codebook"]))
    assert PqModel.load(legacy_pq_uri).num_bits == 8


def test_ivf_centroids_fragment_ids(tmpdir):
    rows_per_fragment = 32
    vectors = np.concatenate(
        [
            np.zeros((rows_per_fragment, DIMENSION), dtype=np.float32),
            np.full((rows_per_fragment, DIMENSION), 10.0, dtype=np.float32),
        ],
        axis=0,
    )
    vectors = vectors.reshape(-1)
    table = pa.Table.from_arrays(
        [pa.FixedSizeListArray.from_arrays(vectors, DIMENSION)], names=["vectors"]
    )
    ds = lance.write_dataset(
        table,
        pathlib.Path(tmpdir) / "fragment_ivf",
        max_rows_per_file=rows_per_fragment,
    )
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]

    first_ivf = IndicesBuilder(ds, "vectors").train_ivf(
        num_partitions=1,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        fragment_ids=[fragment_ids[0]],
    )
    second_ivf = IndicesBuilder(ds, "vectors").train_ivf(
        num_partitions=1,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        fragment_ids=[fragment_ids[1]],
    )

    first_centroid = first_ivf.centroids.values.to_numpy().reshape(-1, DIMENSION)[0]
    second_centroid = second_ivf.centroids.values.to_numpy().reshape(-1, DIMENSION)[0]

    assert np.allclose(first_centroid, 0.0, atol=1e-4)
    assert np.allclose(second_centroid, 10.0, atol=1e-4)


def test_training_counts_distinct_fragments(tmp_path):
    ds = make_ds(48, 16, tmp_path, np.float32)
    builder = IndicesBuilder(ds, "vectors")
    first, second, third = [fragment.fragment_id for fragment in ds.get_fragments()]
    fragment_ids = [first, second, second, third]

    ivf = builder.train_ivf(sample_rate=2, max_iters=2, fragment_ids=fragment_ids)
    assert ivf.num_partitions == round(math.sqrt(ds.count_rows()))
    with pytest.raises(ValueError, match="64 rows needed and there are 48"):
        builder.train_pq(
            ivf, num_subvectors=1, num_bits=4, sample_rate=4, fragment_ids=fragment_ids
        )


def test_ivf_centroids_multivector_fragment_ids(tmpdir):
    ds, dimension = make_multivector_dataset(tmpdir)
    builder = IndicesBuilder(ds, "embeddings")
    assert builder.dimension == dimension

    centroids = pa.FixedSizeListArray.from_arrays(
        pa.array(
            [
                0.1,
                0.2,
                0.3,
                0.4,
                0.8,
                0.7,
                0.6,
                0.5,
            ],
            type=pa.float32(),
        ),
        dimension,
    )
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]

    index = ds.create_index_uncommitted(
        "embeddings",
        index_type="IVF_HNSW_SQ",
        metric="cosine",
        num_partitions=2,
        fragment_ids=fragment_ids,
        index_uuid="00000000-0000-4000-8000-000000000001",
        ivf_centroids=centroids,
    )

    from lance.bitmap import Bitmap

    assert index.uuid == "00000000-0000-4000-8000-000000000001"
    assert isinstance(index.fragment_ids, Bitmap)
    assert index.fragment_ids == set(fragment_ids)
    assert index.name == "embeddings_idx"


def test_indices_builder_multivector_distributed_dimensions(tmpdir, monkeypatch):
    ds, dimension = make_multivector_dataset(tmpdir)
    builder = IndicesBuilder(ds, "embeddings")
    centroids = pa.FixedSizeListArray.from_arrays(
        pa.array([0.1, 0.2, 0.3, 0.4], type=pa.float32()),
        dimension,
    )
    codebook = pa.FixedSizeListArray.from_arrays(
        pa.array([0.1, 0.2, 0.3, 0.4], type=pa.float32()),
        dimension,
    )
    ivf = IvfModel(centroids, "l2")
    pq = PqModel(2, codebook)

    from lance.lance import indices

    captured_dimensions = {}

    def train_pq_model(*args, **kwargs):
        captured_dimensions["train_pq"] = args[2]
        return codebook

    def transform_vectors(*args):
        captured_dimensions["transform_vectors"] = args[2]

    def load_shuffled_vectors(*args):
        captured_dimensions["load_shuffled_vectors"] = args[6]

    monkeypatch.setattr(indices, "train_pq_model", train_pq_model)
    monkeypatch.setattr(indices, "transform_vectors", transform_vectors)
    monkeypatch.setattr(indices, "load_shuffled_vectors", load_shuffled_vectors)
    monkeypatch.setattr(builder, "_verify_pq_sample_rate", lambda *args: None)

    builder.train_pq(ivf, num_subvectors=2, sample_rate=2)
    builder.transform_vectors(ivf, pq, str(pathlib.Path(tmpdir) / "transformed"))
    builder.load_shuffled_vectors(["sorted"], str(tmpdir), ivf, pq)

    assert captured_dimensions == {
        "train_pq": dimension,
        "transform_vectors": dimension,
        "load_shuffled_vectors": dimension,
    }


def test_pq_fragment_ids(pq_float32_dataset):
    fragment_id = pq_float32_dataset.get_fragments()[0].fragment_id
    ivf = IndicesBuilder(pq_float32_dataset, "vectors").train_ivf(
        num_partitions=4,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        fragment_ids=[fragment_id],
    )

    pq = IndicesBuilder(pq_float32_dataset, "vectors").train_pq(
        ivf,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        fragment_ids=[fragment_id],
    )

    assert pq.dimension == DIMENSION
    assert pq.num_subvectors == NUM_SUBVECTORS


def test_pq_invalid_sub_vectors(
    small_float32_dataset,
    small_float32_ivf,
):
    with pytest.raises(
        ValueError,
        match="must be divisible by num_subvectors .* without remainder",
    ):
        IndicesBuilder(small_float32_dataset, "vectors").train_pq(
            small_float32_ivf,
            sample_rate=TRAINING_SAMPLE_RATE,
            max_iters=TRAINING_MAX_ITERS,
            num_subvectors=5,
        )


def test_gen_pq_mostly_null(mostly_null_dataset):
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(np.float32)
    centroids = pa.FixedSizeListArray.from_arrays(centroids, DIMENSION)
    ivf = IvfModel(centroids, "l2")

    pq = IndicesBuilder(mostly_null_dataset, "vectors").train_pq(
        ivf,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
    )
    assert pq.dimension == DIMENSION
    assert pq.num_subvectors == NUM_SUBVECTORS


@pytest.mark.cuda
def test_assign_partitions(small_rand_dataset, small_rand_ivf):
    builder = IndicesBuilder(small_rand_dataset, "vectors")

    partitions_uri = builder.assign_ivf_partitions(small_rand_ivf, accelerator="cuda")

    partitions = lance.dataset(partitions_uri)
    found_row_ids = set()
    for batch in partitions.to_batches():
        row_ids = batch["row_id"]
        for row_id in row_ids:
            found_row_ids.add(row_id)
        part_ids = batch["partition"]
        for part_id in part_ids:
            assert part_id.as_py() < 100
    assert len(found_row_ids) == small_rand_dataset.count_rows()


@pytest.mark.gpu
def test_assign_partitions_float64_on_accelerator(tmp_path):
    data = np.random.default_rng(0).standard_normal(1024 * 16)
    vectors = pa.FixedSizeListArray.from_arrays(pa.array(data), 16)
    ds = lance.write_dataset(pa.table({"vectors": vectors}), tmp_path)
    builder = IndicesBuilder(ds, "vectors")
    accelerator = preferred_device().type

    ivf = builder.train_ivf(4, accelerator=accelerator)
    partitions_uri = builder.assign_ivf_partitions(ivf, accelerator=accelerator)

    assert lance.dataset(partitions_uri).count_rows() == ds.count_rows()


@pytest.mark.cuda
@pytest.mark.parametrize("distance_type", ["l2", "cosine", "dot"])
def test_assign_partitions_mostly_null(mostly_null_dataset, distance_type):
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(np.float32)
    centroids = pa.FixedSizeListArray.from_arrays(centroids, DIMENSION)
    ivf = IvfModel(centroids, distance_type)

    builder = IndicesBuilder(mostly_null_dataset, "vectors")

    partitions_uri = builder.assign_ivf_partitions(ivf, accelerator="cuda")

    partitions = lance.dataset(partitions_uri)
    found_row_ids = set()
    for batch in partitions.to_batches():
        row_ids = batch["row_id"]
        for row_id in row_ids:
            found_row_ids.add(row_id)
        part_ids = batch["partition"]
        for part_id in part_ids:
            assert part_id.as_py() < 100
    assert len(found_row_ids) == (mostly_null_dataset.count_rows() / 10)


@pytest.fixture
def small_rand_pq(small_rand_dataset, small_rand_ivf):
    dtype = small_rand_dataset.schema.field("vectors").type.value_type.to_pandas_dtype()
    codebook = np.random.default_rng(42).random(DIMENSION * 256).astype(dtype)
    codebook = pa.FixedSizeListArray.from_arrays(codebook, DIMENSION)
    pq = PqModel(NUM_SUBVECTORS, codebook)
    return pq


def test_vector_transform(tmpdir, small_rand_dataset, small_rand_ivf, small_rand_pq):
    fragments = list(small_rand_dataset.get_fragments())

    builder = IndicesBuilder(small_rand_dataset, "vectors")
    uri = str(tmpdir / "transformed")
    builder.transform_vectors(small_rand_ivf, small_rand_pq, uri, fragments=fragments)

    reader = LanceFileReader(uri)
    assert reader.metadata().num_rows == (SMALL_ROWS_PER_FRAGMENT * len(fragments))
    data = next(reader.read_all(batch_size=10000).to_batches())

    row_id = data.column("_rowid")
    assert row_id.type == pa.uint64()

    pq_code = data.column("__pq_code")
    assert pq_code.type == pa.list_(pa.uint8(), 8)

    part_id = data.column("__ivf_part_id")
    assert part_id.type == pa.uint32()

    # We need to close the file to be able to overwrite it on Windows.
    del reader

    # test when fragments = None
    builder.transform_vectors(small_rand_ivf, small_rand_pq, uri, fragments=None)
    reader = LanceFileReader(uri)

    assert reader.metadata().num_rows == SMALL_NUM_ROWS


def test_vector_transform_mismatched_codebook(
    tmpdir, small_rand_dataset, small_rand_ivf
):
    # The dimension comes from the column and the codebook from the caller, and
    # the codebook is sliced with column-derived offsets.
    dtype = small_rand_dataset.schema.field("vectors").type.value_type.to_pandas_dtype()
    codebook = np.random.default_rng(42).random(DIMENSION * 256 * 2).astype(dtype)
    codebook = pa.FixedSizeListArray.from_arrays(codebook, DIMENSION)
    pq = PqModel(NUM_SUBVECTORS, codebook)

    builder = IndicesBuilder(small_rand_dataset, "vectors")
    with pytest.raises(ValueError, match="PQ codebook has"):
        builder.transform_vectors(
            small_rand_ivf, pq, str(tmpdir / "transformed"), fragments=None
        )


def test_vector_transform_cosine(tmpdir, small_rand_dataset, small_rand_pq):
    # A cosine IVF model used to hand Cosine to the PQ quantizer, which has no
    # Cosine kernel and panicked on the first batch.
    dtype = small_rand_dataset.schema.field("vectors").type.value_type.to_pandas_dtype()
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(dtype)
    ivf = IvfModel(pa.FixedSizeListArray.from_arrays(centroids, DIMENSION), "cosine")

    builder = IndicesBuilder(small_rand_dataset, "vectors")
    uri = str(tmpdir / "transformed")
    builder.transform_vectors(ivf, small_rand_pq, uri, fragments=None)

    assert LanceFileReader(uri).metadata().num_rows == SMALL_NUM_ROWS


def test_vector_transform_dot_codes_nearest_codeword(tmpdir, small_float32_dataset):
    # Dot PQ codes must go to the nearest codeword, as in create_index. They
    # went to the codeword with the largest dot product, which scored rows by
    # the wrong codewords once the index was loaded.
    centroids = np.random.default_rng(42).random(DIMENSION * 4).astype(np.float32)
    ivf = IvfModel(pa.FixedSizeListArray.from_arrays(centroids, DIMENSION), "dot")
    codebook = np.random.default_rng(7).random(DIMENSION * 256).astype(np.float32)
    pq = PqModel(NUM_SUBVECTORS, pa.FixedSizeListArray.from_arrays(codebook, DIMENSION))

    builder = IndicesBuilder(small_float32_dataset, "vectors")
    uri = str(tmpdir / "transformed")
    builder.transform_vectors(ivf, pq, uri, fragments=None)
    data = LanceFileReader(uri).read_all().to_table()

    vectors = small_float32_dataset.to_table(with_row_address=True)
    by_addr = dict(
        zip(
            vectors["_rowaddr"].to_pylist(),
            vectors["vectors"].to_numpy(zero_copy_only=False),
        )
    )
    rows = np.stack([by_addr[row_id] for row_id in data["_rowid"].to_pylist()])
    rows = rows.astype(np.float64)
    codes = np.stack(data["__pq_code"].to_numpy(zero_copy_only=False))

    sub_dim = DIMENSION // NUM_SUBVECTORS
    codewords = codebook.astype(np.float64).reshape(NUM_SUBVECTORS, 256, sub_dim)
    for sub in range(NUM_SUBVECTORS):
        sub_rows = rows[:, sub * sub_dim : (sub + 1) * sub_dim]
        dists = ((sub_rows[:, None, :] - codewords[sub][None, :, :]) ** 2).sum(-1)
        chosen = dists[np.arange(len(rows)), codes[:, sub]]
        np.testing.assert_allclose(chosen, dists.min(axis=1), rtol=1e-5)


def test_vector_transform_codebook_of_another_value_type(tmpdir, small_float32_dataset):
    # The column is f32 and the codebook f16: the length check passed and
    # quantization panicked reading the codebook as f32.
    centroids = np.random.default_rng(42).random(DIMENSION * 100).astype(np.float32)
    ivf = IvfModel(pa.FixedSizeListArray.from_arrays(centroids, DIMENSION), "l2")
    codebook = np.random.default_rng(42).random(DIMENSION * 256).astype(np.float16)
    pq = PqModel(NUM_SUBVECTORS, pa.FixedSizeListArray.from_arrays(codebook, DIMENSION))

    builder = IndicesBuilder(small_float32_dataset, "vectors")
    with pytest.raises(ValueError, match="PQ codebook value type"):
        builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"), fragments=None)


@pytest.mark.cuda
def test_vector_transform_with_precomputed_partitions(
    tmpdir, small_rand_dataset, small_rand_ivf, small_rand_pq
):
    fragments = list(small_rand_dataset.get_fragments())
    builder = IndicesBuilder(small_rand_dataset, "vectors")

    partitions = builder.assign_ivf_partitions(small_rand_ivf, accelerator="cuda")

    uri = str(tmpdir / "transformed")
    builder.transform_vectors(
        small_rand_ivf,
        small_rand_pq,
        uri,
        fragments=fragments,
        partition_ds_uri=partitions,
    )

    reader = LanceFileReader(uri)
    assert reader.metadata().num_rows == (SMALL_ROWS_PER_FRAGMENT * len(fragments))
    data = next(reader.read_all(batch_size=10000).to_batches())

    row_id = data.column("_rowid")
    assert row_id.type == pa.uint64()

    pq_code = data.column("__pq_code")
    assert pq_code.type == pa.list_(pa.uint8(), 8)

    part_id = data.column("__ivf_part_id")
    assert part_id.type == pa.uint32()

    # We need to close the file to be able to overwrite it on Windows.
    del reader

    # test when fragments = None
    builder.transform_vectors(small_rand_ivf, small_rand_pq, uri, fragments=None)
    reader = LanceFileReader(uri)

    assert reader.metadata().num_rows == SMALL_NUM_ROWS


def _transformed_rows(uri):
    data = LanceFileReader(uri).read_all().to_table()
    codes = data["__pq_code"].to_pylist()
    return {
        row_id: (part_id, code)
        for row_id, part_id, code in zip(
            data["_rowid"].to_pylist(), data["__ivf_part_id"].to_pylist(), codes
        )
    }


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("change", ["none", "nulls", "drop_fragment", "compact"])
def test_vector_transform_precomputed_partitions_of_any_layout(
    tmpdir, stable_row_ids, change
):
    # The partitions are keyed by row ID, which is not a storage position after
    # a fragment is gone or with stable row IDs, and null vectors have none.
    dim = 16
    values = np.random.default_rng(42).standard_normal((SMALL_NUM_ROWS, dim))
    values = values.astype(np.float32)
    null_mask = pa.array(np.arange(SMALL_NUM_ROWS) % 7 == 0)
    vectors = pa.FixedSizeListArray.from_arrays(
        values.reshape(-1), dim, mask=null_mask if change == "nulls" else None
    )
    uri = str(tmpdir / "dataset")
    ds = lance.write_dataset(
        pa.table({"id": range(SMALL_NUM_ROWS), "vectors": vectors}),
        uri,
        max_rows_per_file=SMALL_ROWS_PER_FRAGMENT,
        enable_stable_row_ids=stable_row_ids,
    )
    if change == "drop_fragment":
        ds.delete(f"id < {SMALL_ROWS_PER_FRAGMENT}")
    elif change == "compact":
        ds.optimize.compact_files()
        assert ds.get_fragments()[0].fragment_id > 0

    # Assign the partitions here, as assign_ivf_partitions needs an accelerator.
    centroids = values[:4]
    rows = ds.to_table(filter="vectors is not null", with_row_id=True)
    row_vectors = values[rows["id"].to_numpy()]
    distances = ((row_vectors[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    expected = dict(zip(rows["_rowid"].to_pylist(), distances.argmin(1).tolist()))
    partitions_uri = str(tmpdir / "partitions")
    lance.write_dataset(
        pa.table(
            {
                "row_id": pa.array(expected.keys(), pa.uint64()),
                "partition": pa.array(expected.values(), pa.uint32()),
            }
        ),
        partitions_uri,
    )

    ivf = IvfModel(pa.FixedSizeListArray.from_arrays(centroids.reshape(-1), dim), "l2")
    codebook = np.random.default_rng(7).standard_normal(dim * 16).astype(np.float32)
    pq = PqModel(4, pa.FixedSizeListArray.from_arrays(codebook, dim), num_bits=4)
    builder = IndicesBuilder(ds, "vectors")
    builder.transform_vectors(
        ivf, pq, str(tmpdir / "precomputed"), partition_ds_uri=partitions_uri
    )
    precomputed = _transformed_rows(str(tmpdir / "precomputed"))
    assert {row_id: part for row_id, (part, _) in precomputed.items()} == expected

    # The transform that assigns the partitions itself writes the same rows.
    builder.transform_vectors(ivf, pq, str(tmpdir / "computed"))
    assert precomputed == _transformed_rows(str(tmpdir / "computed"))


def test_shuffle_vectors(tmpdir, small_rand_dataset, small_rand_ivf, small_rand_pq):
    builder = IndicesBuilder(small_rand_dataset, "vectors")
    uri = str(tmpdir / "transformed_shuffle")
    builder.transform_vectors(small_rand_ivf, small_rand_pq, uri, fragments=None)

    # test shuffle for transformed vectors
    filenames = builder.shuffle_transformed_vectors(
        ["transformed_shuffle"], str(tmpdir), small_rand_ivf, "sorted"
    )

    for fname in filenames:
        full_path = str(tmpdir / fname)
        assert os.path.getsize(full_path) > 0


def test_load_shuffled_vectors(
    tmpdir, small_rand_dataset, small_rand_ivf, small_rand_pq
):
    fragments = list(small_rand_dataset.get_fragments())

    fragments1 = fragments[:1]
    fragments2 = fragments[1:]

    builder = IndicesBuilder(small_rand_dataset, "vectors")

    uri_1 = str(tmpdir / "transformed1")
    builder.transform_vectors(
        small_rand_ivf, small_rand_pq, uri_1, fragments=fragments1
    )
    filenames1 = builder.shuffle_transformed_vectors(
        ["transformed1"], str(tmpdir), small_rand_ivf, "frags1_sorted"
    )

    uri_2 = str(tmpdir / "transformed2")
    builder.transform_vectors(
        small_rand_ivf, small_rand_pq, uri_2, fragments=fragments2
    )
    filenames2 = builder.shuffle_transformed_vectors(
        ["transformed2"], str(tmpdir), small_rand_ivf, "frags2_sorted"
    )

    sorted_filenames = filenames1 + filenames2
    dataset_path = pathlib.Path(tmpdir) / "dataset"
    original_version = small_rand_dataset.version
    original_indices = small_rand_dataset.describe_indices()

    hamming_ivf = IvfModel(small_rand_ivf.centroids, "hamming")
    with pytest.raises(ValueError, match="IVF_PQ does not support the hamming metric"):
        builder.load_shuffled_vectors(
            sorted_filenames, str(tmpdir), hamming_ivf, small_rand_pq
        )

    reopened = lance.dataset(dataset_path)
    assert reopened.version == original_version
    assert reopened.describe_indices() == original_indices
    assert not any(path.is_file() for path in (dataset_path / "_indices").rglob("*"))

    builder.load_shuffled_vectors(
        sorted_filenames, str(tmpdir), small_rand_ivf, small_rand_pq
    )

    final_ds = lance.dataset(dataset_path)
    assert final_ds.version == original_version + 1
    stats = final_ds.stats.index_stats("vectors_idx")
    assert stats["name"] == "vectors_idx"
    assert stats["num_indexed_fragments"] == NUM_FRAGMENTS


def test_indices_builder_nested_vector_column(tmpdir):
    vectors = np.random.default_rng(7).standard_normal((SMALL_NUM_ROWS, DIMENSION))
    vectors = pa.FixedSizeListArray.from_arrays(
        vectors.astype(np.float32).reshape(-1), DIMENSION
    )
    item = pa.StructArray.from_arrays(
        [vectors, pa.array(range(SMALL_NUM_ROWS))], names=["vectors", "id"]
    )
    ds = lance.write_dataset(
        pa.table({"item": item}),
        str(tmpdir / "dataset"),
        max_rows_per_file=SMALL_ROWS_PER_FRAGMENT,
    )

    builder = IndicesBuilder(ds, "item.vectors")
    assert builder.dimension == DIMENSION
    ivf = builder.train_ivf(
        4, sample_rate=TRAINING_SAMPLE_RATE, max_iters=TRAINING_MAX_ITERS
    )
    pq = builder.train_pq(
        ivf,
        NUM_SUBVECTORS,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        num_bits=4,
    )
    builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"))
    filenames = builder.shuffle_transformed_vectors(
        ["transformed"], str(tmpdir), ivf, "sorted"
    )
    builder.load_shuffled_vectors(filenames, str(tmpdir), ivf, pq, "item_idx")

    ds = lance.dataset(str(tmpdir / "dataset"))
    assert ds.stats.index_stats("item_idx")["num_indexed_rows"] == SMALL_NUM_ROWS
    query = vectors[42].values.to_numpy()
    result = ds.to_table(
        columns=["item"],
        nearest={"column": "item.vectors", "q": query, "k": 1, "refine_factor": 50},
    )
    assert result["item"].combine_chunks().field("id").to_pylist() == [42]


def test_indices_builder_int8_vector_column(tmpdir):
    vectors = np.random.default_rng(7).integers(
        -128, 128, (SMALL_NUM_ROWS, DIMENSION), dtype=np.int8
    )
    column = pa.FixedSizeListArray.from_arrays(vectors.reshape(-1), DIMENSION)
    ds = lance.write_dataset(
        pa.table({"id": range(SMALL_NUM_ROWS), "vectors": column}),
        str(tmpdir / "dataset"),
        max_rows_per_file=SMALL_ROWS_PER_FRAGMENT,
    )

    builder = IndicesBuilder(ds, "vectors")
    with pytest.raises(NotImplementedError, match="int8"):
        builder.train_ivf(4, accelerator="cuda", sample_rate=TRAINING_SAMPLE_RATE)
    # create_index refuses these for int8 as well.
    refused = pytest.raises(ValueError, match="does not support the (cosine|dot)")
    for distance_type in ("cosine", "dot"):
        for accelerator in (None, "cuvs"):
            with refused:
                builder.prepare_global_ivf_pq(
                    4,
                    NUM_SUBVECTORS,
                    distance_type=distance_type,
                    accelerator=accelerator,
                )
    with refused:
        builder.train_ivf(4, distance_type="cosine", sample_rate=TRAINING_SAMPLE_RATE)
    dot = builder.train_ivf(4, distance_type="dot", sample_rate=TRAINING_SAMPLE_RATE)
    with refused:
        builder.train_pq(
            dot, NUM_SUBVECTORS, sample_rate=TRAINING_SAMPLE_RATE, num_bits=4
        )
    multivectors = pa.ListArray.from_arrays([0, 1, 2], column[:2])
    ds_multi = lance.write_dataset(
        pa.table({"vectors": multivectors}), str(tmpdir / "multi")
    )
    with pytest.raises(TypeError, match="Multivector column"):
        IndicesBuilder(ds_multi, "vectors")

    ivf = builder.train_ivf(
        4, sample_rate=TRAINING_SAMPLE_RATE, max_iters=TRAINING_MAX_ITERS
    )
    with pytest.raises(NotImplementedError, match="int8"):
        builder.assign_ivf_partitions(ivf, "cuda")
    pq = builder.train_pq(
        ivf,
        NUM_SUBVECTORS,
        sample_rate=TRAINING_SAMPLE_RATE,
        max_iters=TRAINING_MAX_ITERS,
        num_bits=4,
    )
    with refused:
        builder.transform_vectors(dot, pq, str(tmpdir / "refused"))
    builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"))
    filenames = builder.shuffle_transformed_vectors(
        ["transformed"], str(tmpdir), ivf, "sorted"
    )
    with refused:
        builder.load_shuffled_vectors(filenames, str(tmpdir), dot, pq, "int8_idx")
    builder.load_shuffled_vectors(filenames, str(tmpdir), ivf, pq, "int8_idx")

    ds = lance.dataset(str(tmpdir / "dataset"))
    assert ds.stats.index_stats("int8_idx")["num_indexed_rows"] == SMALL_NUM_ROWS
    nearest = {"column": "vectors", "q": vectors[42], "k": 1}
    nearest.update(nprobes=4, refine_factor=SMALL_NUM_ROWS)
    scanner = ds.scanner(columns=["id"], nearest=nearest)
    assert "ANNSubIndex" in scanner.explain_plan()
    assert scanner.to_table()["id"].to_pylist() == [42]


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("compact", [False, True])
def test_load_shuffled_vectors_after_append(
    tmpdir, small_float32_dataset, stable_row_ids, compact
):
    # Rows appended between transform_vectors and load_shuffled_vectors are not
    # in the shuffled files, so the index must not claim their fragment, or
    # vector search never reads those rows. Compaction can merge them into a
    # fragment that also holds shuffled rows.
    uri = str(tmpdir / "appended")
    ds = lance.write_dataset(
        small_float32_dataset.to_table(),
        uri,
        max_rows_per_file=SMALL_ROWS_PER_FRAGMENT,
        enable_stable_row_ids=stable_row_ids,
    )
    builder = IndicesBuilder(ds, "vectors")
    ivf = builder.train_ivf(4, sample_rate=TRAINING_SAMPLE_RATE)
    codebook = np.random.default_rng(42).random(DIMENSION * 256).astype(np.float32)
    pq = PqModel(NUM_SUBVECTORS, pa.FixedSizeListArray.from_arrays(codebook, DIMENSION))
    builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"))
    filenames = builder.shuffle_transformed_vectors(
        ["transformed"], str(tmpdir), ivf, "sorted"
    )

    new_vector = np.full(DIMENSION, 100.0, dtype=np.float32)
    appended = lance.write_dataset(
        pa.table({"vectors": pa.FixedSizeListArray.from_arrays(new_vector, DIMENSION)}),
        uri,
        mode="append",
    )
    if compact:
        appended.optimize.compact_files(target_rows_per_fragment=1_000_000)
        appended = lance.dataset(uri)
        assert len(appended.get_fragments()) == 1
    IndicesBuilder(appended, "vectors").load_shuffled_vectors(
        filenames, str(tmpdir), ivf, pq
    )

    ds = lance.dataset(uri)
    stats = ds.stats.index_stats("vectors_idx")
    if compact:
        assert stats["num_indexed_fragments"] == 0
        assert stats["num_unindexed_rows"] == ds.count_rows()
    else:
        assert stats["num_indexed_fragments"] == NUM_FRAGMENTS
        assert stats["num_unindexed_rows"] == 1
    result = ds.to_table(
        nearest={"column": "vectors", "q": new_vector, "k": 1}, columns=["vectors"]
    )
    np.testing.assert_array_equal(result["vectors"][0].values.to_numpy(), new_vector)


@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_load_shuffled_vectors_with_null_and_nan_vectors(
    tmpdir, small_float32_dataset, stable_row_ids
):
    # The transform leaves out null and NaN vectors, which no search returns, so
    # their fragments are still fully indexed and fast_search sees every row.
    vectors = small_float32_dataset.to_table()["vectors"].to_pylist()
    for fragment in range(NUM_FRAGMENTS):
        vectors[fragment * SMALL_ROWS_PER_FRAGMENT] = None
        vectors[fragment * SMALL_ROWS_PER_FRAGMENT + 1] = [math.nan] * DIMENSION
    uri = str(tmpdir / "nullable")
    ds = lance.write_dataset(
        pa.table({"vectors": pa.array(vectors, pa.list_(pa.float32(), DIMENSION))}),
        uri,
        max_rows_per_file=SMALL_ROWS_PER_FRAGMENT,
        enable_stable_row_ids=stable_row_ids,
    )
    builder = IndicesBuilder(ds, "vectors")
    ivf = builder.train_ivf(4, sample_rate=TRAINING_SAMPLE_RATE)
    codebook = np.random.default_rng(42).random(DIMENSION * 256).astype(np.float32)
    pq = PqModel(NUM_SUBVECTORS, pa.FixedSizeListArray.from_arrays(codebook, DIMENSION))
    builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"))
    filenames = builder.shuffle_transformed_vectors(
        ["transformed"], str(tmpdir), ivf, "sorted"
    )
    builder.load_shuffled_vectors(filenames, str(tmpdir), ivf, pq)

    ds = lance.dataset(uri)
    stats = ds.stats.index_stats("vectors_idx")
    assert stats["num_indexed_fragments"] == NUM_FRAGMENTS
    assert stats["num_unindexed_rows"] == 0
    query = np.asarray(vectors[2], dtype=np.float32)
    result = ds.to_table(
        nearest={"column": "vectors", "q": query, "k": SMALL_NUM_ROWS},
        fast_search=True,
    )
    assert result.num_rows == SMALL_NUM_ROWS - 2 * NUM_FRAGMENTS


def _nested(table, mask=None):
    """Moves the columns of ``table`` into a struct column ``item``."""
    item = pa.StructArray.from_arrays(
        [column.combine_chunks() for column in table.columns],
        names=table.column_names,
        mask=mask,
    )
    return pa.table({"item": item})


def _load_shuffled(tmpdir, table, stable_row_ids, distance_type, column="v"):
    rng = np.random.default_rng(42)
    uri = str(tmpdir / "data")
    ds = lance.write_dataset(
        table, uri, max_rows_per_file=100, enable_stable_row_ids=stable_row_ids
    )
    builder = IndicesBuilder(ds, column)
    ivf = builder.train_ivf(4, sample_rate=2, max_iters=2, distance_type=distance_type)
    codebook = rng.standard_normal(16 * 256).astype(np.float32)
    pq = PqModel(4, pa.FixedSizeListArray.from_arrays(codebook, 16))
    builder.transform_vectors(ivf, pq, str(tmpdir / "transformed"))
    files = builder.shuffle_transformed_vectors(
        ["transformed"], str(tmpdir), ivf, "sorted"
    )
    return uri, ivf, pq, files


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("column", ["v", "item.v"])
def test_load_shuffled_vectors_cosine_zero_vectors_keep_coverage(
    tmpdir, stable_row_ids, column
):
    # Cosine normalization turns a zero vector into NaN, so the transform drops it.
    values = np.random.default_rng(0).standard_normal((300, 16)).astype(np.float32)
    values[::100] = 0
    table = pa.table({"v": pa.FixedSizeListArray.from_arrays(values.ravel(), 16)})
    if column == "item.v":
        table = _nested(table)
    uri, ivf, pq, files = _load_shuffled(
        tmpdir, table, stable_row_ids, "cosine", column
    )
    IndicesBuilder(lance.dataset(uri), column).load_shuffled_vectors(
        files, str(tmpdir), ivf, pq, "v_idx"
    )

    ds = lance.dataset(uri)
    assert ds.stats.index_stats("v_idx")["num_indexed_fragments"] == 3
    query = {"column": column, "q": values[1], "k": 10, "nprobes": 4}
    assert ds.to_table(nearest=query, fast_search=True).num_rows == 10


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("column", ["v", "item.v"])
def test_load_shuffled_vectors_cosine_keeps_appended_vector_with_null_value(
    tmpdir, stable_row_ids, column
):
    # Cosine normalization fills a null value, so the transform would keep this
    # vector, and the fragment it was appended to must stay unindexed.
    values = np.random.default_rng(0).standard_normal((300, 16)).astype(np.float32)
    table = pa.table(
        {
            "v": pa.FixedSizeListArray.from_arrays(values.ravel(), 16),
            "id": np.arange(300),
        }
    )
    new = np.zeros(16, dtype=np.float32)
    new[0] = 1
    mask = np.zeros(16, dtype=bool)
    mask[15] = True
    new_table = pa.table(
        {
            "v": pa.FixedSizeListArray.from_arrays(pa.array(new, mask=mask), 16),
            "id": pa.array([300], pa.int64()),
        }
    )
    if column == "item.v":
        table, new_table = _nested(table), _nested(new_table)
    uri, ivf, pq, files = _load_shuffled(
        tmpdir, table, stable_row_ids, "cosine", column
    )
    appended = lance.write_dataset(new_table, uri, mode="append")
    IndicesBuilder(appended, column).load_shuffled_vectors(
        files, str(tmpdir), ivf, pq, "v_idx"
    )

    query = {"column": column, "q": new, "k": 1, "nprobes": 4, "refine_factor": 100}
    result = lance.dataset(uri).to_table(nearest=query)
    ids = (
        result["item"].combine_chunks().field("id")
        if column == "item.v"
        else result["id"]
    )
    assert ids.to_pylist() == [300]


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("column", ["v", "item.v"])
def test_load_shuffled_vectors_null_and_empty_multivectors_keep_coverage(
    tmpdir, stable_row_ids, column
):
    # The transform flattens multivectors, so null and empty ones add no entries.
    values = np.random.default_rng(0).standard_normal((300, 16)).astype(np.float32)
    vectors = [[row, row] for row in values.tolist()]
    vectors[0], vectors[100], vectors[200] = None, [], None
    table = pa.table({"v": pa.array(vectors, pa.list_(pa.list_(pa.float32(), 16)))})
    if column == "item.v":
        table = _nested(table)
    uri, ivf, pq, files = _load_shuffled(tmpdir, table, stable_row_ids, "dot", column)
    IndicesBuilder(lance.dataset(uri), column).load_shuffled_vectors(
        files, str(tmpdir), ivf, pq, "v_idx"
    )

    ds = lance.dataset(uri)
    assert ds.stats.index_stats("v_idx")["num_indexed_fragments"] == 3
    query = {"column": column, "q": values[1:3], "k": 10, "nprobes": 4}
    assert ds.to_table(nearest=query, fast_search=True).num_rows == 10


@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_load_shuffled_vectors_nested_skipped_vectors_keep_coverage(
    tmpdir, stable_row_ids
):
    # In every fragment, one row has a null parent struct, one a null vector and
    # one a NaN vector. The transform drops all three, so each fragment is still
    # fully indexed and fast_search finds every other row.
    values = np.random.default_rng(0).standard_normal((300, 16)).astype(np.float32)
    values[2::100] = np.nan
    vector_mask = np.zeros(300, dtype=bool)
    vector_mask[1::100] = True
    vectors = pa.FixedSizeListArray.from_arrays(
        values.ravel(), 16, mask=pa.array(vector_mask)
    )
    parent_mask = np.zeros(300, dtype=bool)
    parent_mask[::100] = True
    table = _nested(
        pa.table({"v": vectors, "id": np.arange(300)}), mask=pa.array(parent_mask)
    )
    uri, ivf, pq, files = _load_shuffled(tmpdir, table, stable_row_ids, "l2", "item.v")
    IndicesBuilder(lance.dataset(uri), "item.v").load_shuffled_vectors(
        files, str(tmpdir), ivf, pq, "v_idx"
    )

    ds = lance.dataset(uri)
    stats = ds.stats.index_stats("v_idx")
    assert stats["num_indexed_fragments"] == 3
    assert stats["num_unindexed_rows"] == 0
    query = {"column": "item.v", "q": values[3], "k": 300, "nprobes": 4}
    assert ds.to_table(nearest=query, fast_search=True).num_rows == 300 - 9
