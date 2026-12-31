# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import collections.abc
import gc
import json
import os
import pickle
import random
import re
import shutil
import string
import struct
import subprocess
import sys
import textwrap
import uuid
import weakref
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
import pytest
from conftest import (
    ProgressRecorder,
    assert_progress_memory,
    progress_event_tags,
    stage_progress_values,
)
from lance._dataset.scanner import (
    ColumnOrdering,
    ScannerBuilder,
    VectorSearchQuery,
    _scanner_from_snapshot,
    _snapshot_scanner_builder,
)
from lance.bitmap import Bitmap
from lance.file import LanceFileReader
from lance.indices import IndexConfig, ScalarIndexEvaluation
from lance.optimize import Compaction, CompactionTask
from lance.query import (
    BooleanQuery,
    BoostQuery,
    CheckedIndexedBm25,
    CombinedFieldsQuery,
    DocumentGranularity,
    FullTextOperator,
    MatchQuery,
    MinHashQuery,
    MultiMatchQuery,
    Occur,
    PhraseQuery,
)
from lance.vector import vec_to_table


def create_table(nvec=1000, ndim=128):
    mat = np.random.randn(nvec, ndim)
    price = np.random.rand(nvec) * 100

    def gen_str(n, split="", char_set=string.ascii_letters + string.digits):
        return "".join(random.choices(char_set, k=n))

    meta = np.array([gen_str(100) for _ in range(nvec)])
    doc = [gen_str(10, " ", string.ascii_letters) for _ in range(nvec)]
    tbl = (
        vec_to_table(data=mat)
        .append_column("price", pa.array(price))
        .append_column("meta", pa.array(meta))
        .append_column("doc", pa.array(doc, pa.large_string()))
        .append_column("doc2", pa.array(doc, pa.string()))
        .append_column("id", pa.array(range(nvec)))
    )
    return tbl


def set_language_model_path():
    os.environ["LANCE_LANGUAGE_MODEL_HOME"] = os.path.join(
        os.path.dirname(__file__), "models"
    )


@pytest.fixture()
def lindera_ipadic():
    set_language_model_path()
    model_path = os.path.join(os.path.dirname(__file__), "models", "lindera", "ipadic")
    cwd = os.getcwd()
    try:
        os.chdir(model_path)
        with zipfile.ZipFile("main.zip", "r") as zip_ref:
            zip_ref.extractall()
        os.chdir(cwd)
        yield
    finally:
        shutil.rmtree(os.path.join(model_path, "main"))


@pytest.fixture()
def dataset(tmp_path):
    tbl = create_table()
    yield lance.write_dataset(tbl, tmp_path)


@pytest.fixture()
def indexed_dataset(tmp_path):
    tbl = create_table()
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset = dataset.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=2,
    )
    dataset.create_scalar_index("meta", index_type="BTREE")
    return dataset


@pytest.fixture()
def data_table(indexed_dataset: lance.LanceDataset):
    return indexed_dataset.scanner().to_table()


def _commit_segmented_scalar_index(dataset, column, index_name, family="BTREE"):
    segments = [
        dataset.create_index_uncommitted(
            column=column,
            index_type=family,
            name=index_name,
            fragment_ids=[fragment.fragment_id],
        )
        for fragment in dataset.get_fragments()
    ]
    return dataset.commit_existing_index_segments(index_name, column, segments)


@pytest.fixture(params=[False, True], ids=["physical", "stable"])
def assigned_scalar_dataset(tmp_path, request):
    stable, family = (
        request.param if isinstance(request.param, tuple) else (request.param, "BTREE")
    )
    ds = lance.write_dataset(
        pa.table({"id": range(12), "value": [None, 0, 1, 2] * 3, "payload": range(12)}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", family)
    description = next(d for d in ds.describe_indices() if d.name == "value_idx")
    assert len(ds.get_fragments()) == len(description.segments) == 3
    assert set().union(*(set(s.fragment_ids) for s in description.segments)) == set(
        ds.fragment_ids()
    )
    if family == "BITMAP":
        assert all(s.index_version == int(stable) for s in description.segments)
    return ds


def _assigned_scalar(ds, sql="value >= 1", **overrides):
    args = dict(
        index_name="value_idx",
        expected_snapshot_identity=ds.snapshot_identity,
        scope_fragments=ds.fragment_ids(),
    )
    if "assigned_segments" not in overrides:
        segments = next(
            d for d in ds.describe_indices() if d.name == "value_idx"
        ).segments
        args["assigned_segments"] = [s.uuid for s in segments]
    args.update(overrides)
    return ds.evaluate_assigned_scalar_filter(sql, **args)


def _assigned_addresses(result, size=3, *, method="iter_row_addresses"):
    chunks = list(getattr(result, method)(batch_size=size))
    assert all(
        c.type == pa.uint64() and c.null_count == 0 and 0 < len(c) <= size
        for c in chunks
    )
    addresses = [a for chunk in chunks for a in chunk.to_pylist()]
    assert addresses == sorted(set(addresses))
    return addresses


def _assigned_oracle(ds, sql, scope=None, indexed=False):
    scope = ds.fragment_ids() if scope is None else scope
    return sorted(
        address
        for fragment in ds.get_fragments()
        if fragment.fragment_id in scope
        for batch in fragment.to_batches(
            columns=[], filter=sql, use_scalar_index=indexed, with_row_address=True
        )
        for address in batch["_rowaddr"].to_pylist()
    )


@contextmanager
def _assigned_hidden_payloads(root, temporary):
    def restore(source, hidden):
        if source.exists() or source.is_symlink():
            raise FileExistsError(f"refusing to overwrite restored payload {source}")
        shutil.move(hidden, source)

    with ExitStack() as cleanup:

        def hide(segment):
            source = root / segment
            hidden = temporary / (segment + "-hidden")
            if hidden.exists() or hidden.is_symlink():
                raise FileExistsError(hidden)
            shutil.move(source, hidden)
            cleanup.callback(restore, source, hidden)
            assert not source.exists() and hidden.is_dir()

        yield hide


@pytest.mark.parametrize("error", [RuntimeError, AssertionError])
def test_assigned_scalar_payload_restoration(tmp_path, error):
    root = tmp_path / "_indices"
    for segment in ("a", "b"):
        (root / segment).mkdir(parents=True)
        (root / segment / "marker").write_text(segment)
    with pytest.raises(error, match="injected cleanup failure"):
        with _assigned_hidden_payloads(root, tmp_path) as hide:
            hide("a")
            hide("b")
            raise error("injected cleanup failure")
    for segment in ("a", "b"):
        assert (root / segment / "marker").read_text() == segment
        assert not (tmp_path / (segment + "-hidden")).exists()


@pytest.mark.parametrize(
    "sql,expected",
    [
        ("value = 1", [2, 6, 10]),
        ("value <> 1", [1, 3, 5, 7, 9, 11]),
        ("value > 1", [3, 7, 11]),
        ("value >= 1", [2, 3, 6, 7, 10, 11]),
        ("value < 1", [1, 5, 9]),
        ("value <= 1", [1, 2, 5, 6, 9, 10]),
        ("value BETWEEN 0 AND 1", [1, 2, 5, 6, 9, 10]),
        ("value IN (0, 2)", [1, 3, 5, 7, 9, 11]),
        ("value NOT IN (0, 2)", [2, 6, 10]),
        ("value IS NULL", [0, 4, 8]),
        ("value IS NOT NULL", [1, 2, 3, 5, 6, 7, 9, 10, 11]),
        ("NOT (value = 1)", [1, 3, 5, 7, 9, 11]),
        ("value >= 0 AND value < 2", [1, 2, 5, 6, 9, 10]),
        ("value = 0 OR value = 2", [1, 3, 5, 7, 9, 11]),
        ("value = 99", []),
        ("value IN (0, 0, 2)", [1, 3, 5, 7, 9, 11]),
        ("NOT (value = 0 OR value = 2)", [2, 6, 10]),
        ("value >= 0 OR value IS NULL", list(range(12))),
    ],
)
@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_predicates(assigned_scalar_dataset, sql, expected):
    ds = assigned_scalar_dataset
    result = _assigned_scalar(ds, sql)
    assert isinstance(result, ScalarIndexEvaluation)
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == result.scope_fragments == ds.fragment_ids()
    addresses = _assigned_addresses(result)
    assert (
        addresses
        == _assigned_oracle(ds, sql)
        == _assigned_oracle(ds, sql, indexed=True)
    )
    rows = ds.take_row_addrs(addresses, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == expected
    if sql == "value = 1":
        plan = ds.scanner(filter=sql, use_scalar_index=True).explain_plan()
        assert "ScalarIndexQuery" in plan and "value_idx" in plan
    for size in (1, 2, 64):
        assert _assigned_addresses(result, size) == addresses


@pytest.mark.parametrize(
    "kind,values,sql,expected",
    [
        (pa.int32(), [None, -(2**31), 0, 2**31 - 1], "value >= 0", [2, 3]),
        (pa.int64(), [None, -(2**63), 0, 2**63 - 1], "value >= 0", [2, 3]),
        (pa.uint32(), [None, 0, 2**31, 2**32 - 1], "value > 0", [2, 3]),
        (
            pa.uint64(),
            [None, 0, 2**63, 2**64 - 1],
            "value >= 9223372036854775808",
            [2, 3],
        ),
        (pa.string(), [None, "", "a", "z"], "value >= 'a'", [2, 3]),
        (pa.bool_(), [None, False, True, True], "value = true", [2, 3]),
        (pa.float32(), [None, -0.0, 0.0, 2.5], "value = 0", [1, 2]),
        (pa.float64(), [None, -0.0, 0.0, 2.5], "value = 0", [1, 2]),
    ],
)
def test_assigned_scalar_types(tmp_path, kind, values, sql, expected):
    ds = lance.write_dataset(
        pa.table({"id": range(4), "value": pa.array(values, type=kind)}), tmp_path
    )
    ds.create_scalar_index("value", "BTREE", name="value_idx")
    result = _assigned_scalar(ds, sql)
    assert not result.requires_residual
    addresses = _assigned_addresses(result, 1)
    assert (
        addresses
        == _assigned_oracle(ds, sql)
        == _assigned_oracle(ds, sql, indexed=True)
    )
    assert (
        ds.take_row_addrs(addresses, columns=["id"], missing_row_policy="error")[
            "id"
        ].to_pylist()
        == expected
    )


@pytest.mark.parametrize(
    "sql",
    [
        "TRUE",
        "FALSE",
        "value IN (1, NULL)",
        "value NOT IN (1, NULL)",
        "value = NULL",
        "value + 1 > 1",
        "value >= 0 AND payload > 5",
    ],
)
def test_assigned_scalar_native_refusal_and_residual(
    assigned_scalar_dataset, sql, record_property
):
    ds = assigned_scalar_dataset
    result = _assigned_scalar(ds, sql)
    record_property(
        "native_outcome",
        json.dumps(
            {
                "sql": sql,
                "exact": result.bounds_are_exact,
                "requires_residual": result.requires_residual,
                "evaluated": list(result.evaluated_fragments),
            }
        ),
    )
    # Native optimizer may safely simplify a predicate into an exact plan.
    # Either outcome must retain full predicate semantics; never fake an empty answer.
    if result.requires_residual:
        assert not result.evaluated_fragments
        assert result.to_arrow().num_rows == 2
        with pytest.raises(ValueError, match="exact"):
            result.iter_row_addresses()
        addresses = _assigned_oracle(ds, sql)
    else:
        addresses = _assigned_addresses(result)
    assert addresses == _assigned_oracle(ds, sql, indexed=True)


@pytest.mark.parametrize(
    "sql", ["FALSE AND random() > 0", "TRUE OR now() > TIMESTAMP '2000-01-01'"]
)
def test_assigned_scalar_determinism(assigned_scalar_dataset, sql):
    with pytest.raises(NotImplementedError, match="deterministic"):
        _assigned_scalar(assigned_scalar_dataset, sql)


@pytest.mark.parametrize(
    "sql", ["value IN ()", "unknown_column = 1", "value >", "value = 'not_an_integer'"]
)
def test_assigned_scalar_sql_errors(assigned_scalar_dataset, sql):
    with pytest.raises((ValueError, OSError)):
        _assigned_scalar(assigned_scalar_dataset, sql)


@pytest.mark.parametrize(
    "sql", ["value > (SELECT 1)", "value > $1", "sum(value) OVER () > 0"]
)
def test_assigned_scalar_non_row_forms(assigned_scalar_dataset, sql):
    # Parser rejection may precede the expression visitor. Neither path may
    # execute a non-row-level predicate or silently replace it with a literal.
    with pytest.raises((ValueError, NotImplementedError, OSError)):
        _assigned_scalar(assigned_scalar_dataset, sql)


@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_layouts(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    segments = next(d for d in ds.describe_indices() if d.name == "value_idx").segments
    scope = ds.fragment_ids()
    reference = _assigned_oracle(ds, "value >= 1")
    repeated_scope = list(scope) * 2
    original_scope = repeated_scope.copy()
    normalized = _assigned_scalar(ds, scope_fragments=repeated_scope)
    assert normalized.scope_fragments == scope and repeated_scope == original_scope
    repeated = _assigned_addresses(normalized)
    assert sorted(set(reference + repeated)) == reference
    assert len(reference + repeated) == 2 * len(reference)
    for assignments in (
        [segments],
        [segments[::2], segments[1::2]],
        [[s] for s in reversed(segments)],
    ):
        addresses = []
        completed = Bitmap()
        for group in assignments:
            owned = Bitmap(f for s in group for f in s.fragment_ids)
            assert owned.isdisjoint(completed)
            result = _assigned_scalar(
                ds,
                scope_fragments=owned,
                assigned_segments=[uuid.UUID(s.uuid) for s in group],
            )
            assert not result.requires_residual and result.evaluated_fragments == owned
            addresses += _assigned_addresses(result)
            completed |= owned
        assert completed == scope and sorted(addresses) == reference
    forward = _assigned_scalar(ds).to_arrow()
    reversed_result = _assigned_scalar(
        ds, assigned_segments=[s.uuid for s in reversed(segments)]
    ).to_arrow()
    # Assignment order is context, not a row ranking; native bound columns agree.
    assert forward.replace_schema_metadata(None).equals(
        reversed_result.replace_schema_metadata(None)
    )
    incomplete = _assigned_scalar(ds, assigned_segments=[segments[0].uuid])
    assert incomplete.requires_residual and not incomplete.evaluated_fragments
    assert incomplete.scope_fragments == scope
    with pytest.raises(ValueError, match="exact"):
        incomplete.iter_row_addresses()


@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_empty_and_metadata(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    caller_scope = ds.fragment_ids()
    result = _assigned_scalar(ds, "value = 99", scope_fragments=caller_scope)
    assert caller_scope == ds.fragment_ids()
    caller_scope.clear()
    assert result.scope_fragments == ds.fragment_ids()
    batch = result.to_arrow()
    assert batch.num_rows == 2
    assert batch.schema.remove_metadata() == pa.schema(
        [
            pa.field("mask_domain", pa.uint8(), nullable=False),
            pa.field("lower", pa.binary()),
            pa.field("upper", pa.binary()),
            pa.field("fragments_covered", pa.binary()),
        ]
    )
    assert batch["mask_domain"].to_pylist() == [1, 1]
    assert batch["upper"].null_count == 2
    assert batch["lower"][0].as_py() is None and batch["lower"][1].as_py() is not None
    assert batch["fragments_covered"][0].as_py() is not None
    assert result.bounds_are_exact and not result.requires_residual
    assert _assigned_addresses(result) == []
    metadata = batch.schema.metadata
    assert set(metadata) == {
        b"lance.scalar." + key
        for key in (
            b"contract",
            b"snapshot_identity",
            b"dataset_version",
            b"index_name",
            b"filter",
            b"assigned_segments",
            b"scope_fragments",
        )
    }
    assert metadata[b"lance.scalar.contract"] == b"assigned-scalar-bounds-v1"
    assert (
        metadata[b"lance.scalar.snapshot_identity"].decode()
        == result.snapshot_identity
        == ds.snapshot_identity
    )
    assert metadata[b"lance.scalar.dataset_version"] == str(ds.version).encode()
    assert metadata[b"lance.scalar.index_name"] == b"value_idx"
    assert metadata[b"lance.scalar.filter"] == b"value = 99"
    assert metadata[b"lance.scalar.scope_fragments"].startswith(b"roaring-hex:")
    assert (
        bytes.fromhex(
            metadata[b"lance.scalar.scope_fragments"].split(b":", 1)[1].decode()
        )
        == batch["fragments_covered"][0].as_py()
    )
    assert json.loads(metadata[b"lance.scalar.assigned_segments"]) == [
        s.uuid for s in ds.describe_indices()[0].segments
    ]
    scope = result.scope_fragments
    evaluated = result.evaluated_fragments
    scope.clear()
    evaluated.clear()
    assert result.scope_fragments == result.evaluated_fragments == ds.fragment_ids()
    unknown = _assigned_scalar(ds, assigned_segments=[])
    assert unknown.requires_residual and not unknown.bounds_are_exact
    assert (
        not unknown.evaluated_fragments and unknown.to_arrow()["upper"].null_count < 2
    )
    empty = _assigned_scalar(ds, scope_fragments=[])
    assert empty.bounds_are_exact and not empty.requires_residual
    assert _assigned_addresses(empty) == []


@pytest.mark.parametrize("empty_scope", [False, True])
@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
@pytest.mark.parametrize(
    "bad", ["duplicate", "canonical_duplicate", "unknown", "foreign"]
)
def test_assigned_scalar_bad_assignments(assigned_scalar_dataset, bad, empty_scope):
    ds = assigned_scalar_dataset
    assigned = [s.uuid for s in ds.describe_indices()[0].segments]
    if bad == "duplicate":
        assigned += [assigned[0]]
    elif bad == "canonical_duplicate":
        assigned += [uuid.UUID(assigned[0])]
    elif bad == "unknown":
        assigned += [str(uuid.uuid4())]
    else:
        ds.create_scalar_index("payload", "BTREE", name="other_idx")
        assigned += [
            next(d for d in ds.describe_indices() if d.name == "other_idx")
            .segments[0]
            .uuid
        ]
    with pytest.raises(ValueError):
        _assigned_scalar(
            ds,
            scope_fragments=[] if empty_scope else ds.fragment_ids(),
            assigned_segments=assigned,
        )


@pytest.mark.parametrize(
    "override,error",
    [
        ({"assigned_segments": "uuid"}, TypeError),
        ({"assigned_segments": b"uuid"}, TypeError),
        ({"assigned_segments": iter([])}, TypeError),
        ({"assigned_segments": [1]}, TypeError),
        ({"assigned_segments": ["broken"]}, ValueError),
        ({"scope_fragments": [True]}, TypeError),
        ({"scope_fragments": [-1]}, ValueError),
        ({"scope_fragments": [2**32]}, ValueError),
        ({"scope_fragments": [1.5]}, TypeError),
        ({"scope_fragments": [99]}, ValueError),
        ({"scope_fragments": iter([])}, TypeError),
        ({"index_name": ""}, ValueError),
        ({"index_name": "absent"}, ValueError),
        ({"expected_snapshot_identity": "broken"}, ValueError),
        ({"expected_snapshot_identity": "v1:" + "0" * 64}, ValueError),
    ],
)
def test_assigned_scalar_arguments(assigned_scalar_dataset, override, error):
    with pytest.raises(error):
        _assigned_scalar(assigned_scalar_dataset, **override)


@pytest.mark.parametrize(
    "predicate",
    [b"value = 1", 1, MatchQuery("a", "value"), pa.compute.field("value") == 1],
)
def test_assigned_scalar_filter_type(assigned_scalar_dataset, predicate):
    with pytest.raises(TypeError):
        _assigned_scalar(assigned_scalar_dataset, predicate)


@pytest.mark.parametrize(
    "size,error",
    [
        (True, TypeError),
        (1.5, TypeError),
        ("1", TypeError),
        (0, ValueError),
        (-1, OverflowError),
        (2**100, OverflowError),
    ],
)
@pytest.mark.parametrize(
    "method", ["iter_row_addresses", "iter_candidate_row_addresses"]
)
def test_assigned_scalar_batch_size(assigned_scalar_dataset, size, error, method):
    with pytest.raises(error):
        getattr(_assigned_scalar(assigned_scalar_dataset), method)(batch_size=size)


def test_assigned_scalar_batch_size_membership(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    result = _assigned_scalar(ds)
    expected = _assigned_addresses(result, 1)
    for chunks in (
        result.iter_row_addresses(),
        result.iter_row_addresses(batch_size=sys.maxsize),
    ):
        assert [a for chunk in chunks for a in chunk.to_pylist()] == expected
    for fragment in (2**32 - 1, 2**32 - 2):
        assert fragment not in ds.fragment_ids()
        with pytest.raises(ValueError, match="unknown fragment ID"):
            _assigned_scalar(ds, scope_fragments=[fragment])


def test_assigned_scalar_custom_sequence(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    assigned = [s.uuid for s in ds.describe_indices()[0].segments][::-1]

    class SentinelError(Exception):
        pass

    class FiniteSequence(collections.abc.Sequence):
        def __init__(self, values, failure=None):
            self.values = values
            self.failure = failure
            self.accesses = []

        def __len__(self):
            if self.failure == "len":
                raise SentinelError("sentinel len")
            return len(self.values)

        def __getitem__(self, position):
            if self.failure == "item":
                raise SentinelError("sentinel item")
            self.accesses.append(position)
            return self.values[position]

        def __iter__(self):
            raise AssertionError("binding must use finite indexed access")

    sequence = FiniteSequence(assigned)
    scope = FiniteSequence(list(ds.fragment_ids()))
    result = _assigned_scalar(ds, assigned_segments=sequence, scope_fragments=scope)
    assert _assigned_addresses(result) == _assigned_oracle(ds, "value >= 1")
    assert sequence.accesses == list(range(len(assigned)))
    assert scope.accesses == list(range(len(scope)))
    assert (
        json.loads(result.to_arrow().schema.metadata[b"lance.scalar.assigned_segments"])
        == assigned
    )
    with pytest.raises(ValueError, match="duplicate UUID"):
        _assigned_scalar(
            ds, assigned_segments=FiniteSequence(assigned + [uuid.UUID(assigned[0])])
        )
    for failure in ("len", "item"):
        for keyword, values in (
            ("assigned_segments", assigned),
            ("scope_fragments", list(ds.fragment_ids())),
        ):
            with pytest.raises(SentinelError, match=f"^sentinel {failure}$"):
                _assigned_scalar(ds, **{keyword: FiniteSequence(values, failure)})


@pytest.mark.parametrize("family", ["NGRAM"])
def test_assigned_scalar_unadmitted_family(tmp_path, family):
    ds = lance.write_dataset(pa.table({"value": ["alpha", "beta", None]}), tmp_path)
    ds.create_scalar_index("value", family, name="value_idx")
    with pytest.raises(
        NotImplementedError,
        match="B-tree, Bitmap, LabelList, ZoneMap, and BloomFilter",
    ):
        _assigned_scalar(ds, "value = 'alpha'")


def test_assigned_zonemap_pruning_and_nulls(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": range(8),
                "value": [0, 5, 100, 105, None, 205, 300, 305],
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "ZONEMAP")
    pruned = _assigned_scalar(ds, "value = 105")
    assert pruned.requires_residual and not pruned.bounds_are_exact
    assert pruned.evaluated_fragments == ds.fragment_ids()
    with pytest.raises(ValueError, match="exact"):
        pruned.iter_row_addresses()
    batch = pruned.to_arrow()
    assert batch.num_rows == 2
    assert batch["mask_domain"].to_pylist() == [1, 1]
    assert batch["lower"][0].as_py() is None
    assert batch["lower"][1].as_py() is not None
    assert batch["upper"][0].as_py() is None
    assert batch["upper"][1].as_py() is not None
    assert batch["lower"][1].as_py() != batch["upper"][1].as_py()
    assert batch["fragments_covered"][0].as_py() is not None
    # Decode `upper` AllowList to confirm ZoneMap pruned to only fragment 1 (2 rows).
    raw_upper = batch["upper"][1].as_py()
    (num_entries,) = struct.unpack_from("<I", raw_upper, 0)
    offset = 4
    candidates = []
    for _ in range(num_entries):
        fragment_id, bitmap_size = struct.unpack_from("<II", raw_upper, offset)
        offset += 8
        if bitmap_size == 0:
            row_count = ds.get_fragment(fragment_id).count_rows()
            candidates.extend((fragment_id << 32) | row for row in range(row_count))
        else:
            local = Bitmap._from_bytes(raw_upper[offset : offset + bitmap_size])
            offset += bitmap_size
            candidates.extend((fragment_id << 32) | row for row in local)
    assert offset == len(raw_upper)
    oracle = _assigned_oracle(ds, "value = 105")
    assert len(candidates) == 2
    assert set(oracle).issubset(candidates)
    # Arrow IPC round-trip preserves metadata and conservative bounds.
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    restored = pa.ipc.open_stream(sink.getvalue()).read_next_batch()
    assert restored.equals(batch, check_metadata=True)

    # Standalone IS NULL with default null bitmap is exact.
    nulls = _assigned_scalar(ds, "value IS NULL")
    assert nulls.bounds_are_exact and not nulls.requires_residual
    assert nulls.evaluated_fragments == ds.fragment_ids()
    assert _assigned_addresses(nulls) == _assigned_oracle(ds, "value IS NULL")

    # Mixed conjunct with an unindexed filter clamps exact IS NULL to AtMost.
    mixed = _assigned_scalar(ds, "value IS NULL AND id > 1")
    assert mixed.requires_residual and not mixed.bounds_are_exact
    assert mixed.evaluated_fragments == ds.fragment_ids()
    with pytest.raises(ValueError, match="exact"):
        mixed.iter_row_addresses()

    # Partial assignment remains unpruned unknown (empty evaluated_fragments).
    segments = next(d for d in ds.describe_indices() if d.name == "value_idx").segments
    partial = _assigned_scalar(ds, "value = 105", assigned_segments=[segments[0].uuid])
    assert partial.requires_residual and not partial.evaluated_fragments


def test_assigned_bloomfilter_pruning_and_nulls(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": range(8),
                "value": [0, 5, 100, 105, None, 205, 300, 305],
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BLOOMFILTER")
    pruned = _assigned_scalar(ds, "value = 105")
    assert pruned.requires_residual and not pruned.bounds_are_exact
    assert pruned.evaluated_fragments == ds.fragment_ids()
    with pytest.raises(ValueError, match="exact"):
        pruned.iter_row_addresses()
    batch = pruned.to_arrow()
    assert batch.num_rows == 2
    assert batch["mask_domain"].to_pylist() == [1, 1]
    assert batch["upper"][0].as_py() is None
    raw_upper = batch["upper"][1].as_py()
    assert raw_upper is not None
    (num_entries,) = struct.unpack_from("<I", raw_upper, 0)
    offset = 4
    candidates = []
    for _ in range(num_entries):
        fragment_id, bitmap_size = struct.unpack_from("<II", raw_upper, offset)
        offset += 8
        if bitmap_size == 0:
            row_count = ds.get_fragment(fragment_id).count_rows()
            candidates.extend((fragment_id << 32) | row for row in range(row_count))
        else:
            local = Bitmap._from_bytes(raw_upper[offset : offset + bitmap_size])
            offset += bitmap_size
            candidates.extend((fragment_id << 32) | row for row in local)
    assert offset == len(raw_upper)
    oracle = _assigned_oracle(ds, "value = 105")
    assert len(candidates) < 8
    assert set(oracle).issubset(candidates)

    # Standalone IS NULL with modern null bitmap is exact.
    nulls = _assigned_scalar(ds, "value IS NULL")
    assert nulls.bounds_are_exact and not nulls.requires_residual
    assert nulls.evaluated_fragments == ds.fragment_ids()
    assert _assigned_addresses(nulls) == _assigned_oracle(ds, "value IS NULL")

    # Mixed conjunct with an unindexed filter clamps exact IS NULL to AtMost.
    mixed = _assigned_scalar(ds, "value IS NULL AND id > 1")
    assert mixed.requires_residual and not mixed.bounds_are_exact
    assert mixed.evaluated_fragments == ds.fragment_ids()

    # Non-null mixed conjunct also stays pruned AtMost over the full scope.
    mixed_eq = _assigned_scalar(ds, "value = 105 AND id > 1")
    assert mixed_eq.requires_residual and not mixed_eq.bounds_are_exact
    assert mixed_eq.evaluated_fragments == ds.fragment_ids()

    # Unsupported range predicate and partial assignment remain unknown.
    for result in (
        _assigned_scalar(ds, "value > 100"),
        _assigned_scalar(
            ds,
            "value = 105",
            assigned_segments=[
                next(d for d in ds.describe_indices() if d.name == "value_idx")
                .segments[0]
                .uuid
            ],
        ),
    ):
        assert result.requires_residual and not result.evaluated_fragments


@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_upper_exact(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    ds.delete("id = 2")
    result = _assigned_scalar(ds)
    expected = _assigned_oracle(ds, "value >= 1")
    for size in (1, 2, 4, sys.maxsize):
        assert (
            _assigned_addresses(result, size, method="iter_candidate_row_addresses")
            == expected
            == _assigned_addresses(result, size)
        )
    assert [len(c) for c in result.iter_candidate_row_addresses(batch_size=2)] == [
        2,
        2,
        1,
    ]
    assert not result.requires_residual and result.bounds_are_exact
    rows = ds.take_row_addrs(expected, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == [3, 6, 7, 10, 11]
    for overrides in ({}, {"scope_fragments": []}):
        empty = _assigned_scalar(ds, "value = 99", **overrides)
        assert empty.bounds_are_exact
        assert list(empty.iter_candidate_row_addresses()) == []


@pytest.mark.parametrize("family", ["ZONEMAP", "BLOOMFILTER"])
@pytest.mark.parametrize("stable", [False, True])
def test_assigned_scalar_upper_residual(tmp_path, family, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": [0, 5, 100, 105, None, 205, 300, 305]}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", family)
    for sql in ("value = 105", "value = 105 AND id < 3", "value IS NULL AND id > 3"):
        result = _assigned_scalar(ds, sql)
        assert result.requires_residual and not result.bounds_are_exact
        assert result.evaluated_fragments == result.scope_fragments == ds.fragment_ids()
        before = result.to_arrow()
        candidates = _assigned_addresses(
            result, 1, method="iter_candidate_row_addresses"
        )
        oracle = _assigned_oracle(ds, sql)
        assert set(oracle).issubset(candidates)
        actual = []
        for batch in result.iter_candidate_row_addresses(batch_size=2):
            # Re-evaluate the original SQL as a take projection, without index search.
            rows = ds.take_row_addrs(
                batch,
                columns={"id": "id", "matches": sql},
                missing_row_policy="error",
            )
            actual.extend(rows.filter(pa.compute.field("matches"))["id"].to_pylist())
        assert actual == ds.take_row_addrs(oracle, columns=["id"])["id"].to_pylist()
        if sql == "value = 105":
            assert len(candidates) > len(
                oracle
            )  # Actual false positives, not just flags.
            assert 2 in ds.take_row_addrs(candidates, columns=["id"])["id"].to_pylist()
        assert result.to_arrow().equals(before, check_metadata=True)
        with pytest.raises(ValueError, match="exact"):
            result.iter_row_addresses()
    # Do not assume Bloom filters reject a particular absent hash. Select a
    # native empty upper bound, then independently verify empty SQL membership.
    for absent in range(-32, 0):
        empty = _assigned_scalar(ds, f"value = {absent}")
        assert not empty.bounds_are_exact and empty.requires_residual
        if not list(empty.iter_candidate_row_addresses()):
            assert _assigned_oracle(ds, f"value = {absent}") == []
            assert empty.evaluated_fragments == ds.fragment_ids()
            break
    else:
        pytest.fail("no empty conservative upper bound for the absent-literal fixture")


@pytest.mark.parametrize("family", ["ZONEMAP", "BLOOMFILTER"])
@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("inline", [False, True])
def test_assigned_scalar_upper_unknown(tmp_path, family, stable, inline):
    ds = lance.write_dataset(
        pa.table({"id": range(12), "value": [0, 1, 2, None] * 3}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", family)
    if inline:
        ds.update_config({"lance.deletions.inline_max_bytes": "4096"})
    ds.delete("id IN (1, 5)")
    for fragment in ds.get_fragments():
        deletion_file = fragment.metadata.deletion_file
        if fragment.fragment_id in (0, 1):
            assert deletion_file is not None
            if inline:
                assert deletion_file.inline is not None
                assert deletion_file.file_type == "bitmap"
                assert deletion_file.path(fragment.fragment_id) is None
            else:
                assert deletion_file.inline is None
                assert deletion_file.file_type == "array"
                relative = deletion_file.path(fragment.fragment_id)
                assert relative is not None and (Path(ds.uri) / relative).is_file()
        else:
            assert deletion_file is None
    if inline:
        deletions_dir = Path(ds.uri) / "_deletions"
        assert not deletions_dir.exists() or not any(deletions_dir.iterdir())
    scope = Bitmap(list(ds.fragment_ids())[:2])
    live = _assigned_oracle(ds, "TRUE", scope)
    segments = ds.describe_indices()[0].segments
    with _assigned_hidden_payloads(Path(ds.uri) / "_indices", tmp_path) as hide:
        for segment in segments:
            hide(segment.uuid)
        worker = lance.dataset(
            ds.uri,
            version=ds.version,
            session=lance.Session(index_cache_size_bytes=0),
        )
        for assigned in ([], [segments[0].uuid]):
            result = _assigned_scalar(
                worker,
                "value = 1",
                scope_fragments=scope,
                assigned_segments=assigned,
            )
            assert result.requires_residual and not result.bounds_are_exact
            assert not result.evaluated_fragments and result.scope_fragments == scope
            # Unknown upper includes Full markers for all R, including R minus E.
            assert (
                _assigned_addresses(result, 1, method="iter_candidate_row_addresses")
                == live
            )
            assert not result.evaluated_fragments and result.requires_residual
            with pytest.raises(ValueError, match="exact"):
                result.iter_row_addresses()


@pytest.mark.parametrize("stable", [False, True])
def test_assigned_scalar_upper_lifetime_and_tail(tmp_path, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": [0, 1] * 4}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable,
    )
    ds.create_scalar_index("value", "ZONEMAP", name="value_idx")
    ds = lance.write_dataset(
        pa.table({"id": [8, 9], "value": [0, 1]}),
        tmp_path,
        mode="append",
    )
    ds.delete("id = 1")
    pinned = lance.dataset(ds.uri, version=ds.version)
    result = _assigned_scalar(ds, "value = 1")
    assert not result.evaluated_fragments and result.requires_residual
    live = _assigned_oracle(pinned, "TRUE")
    expected = _assigned_oracle(pinned, "value = 1")
    first = result.iter_candidate_row_addresses(batch_size=1)
    saved = next(first)
    assert saved.to_pylist() == live[:1]
    second = result.iter_candidate_row_addresses(batch_size=2)
    ds.create_scalar_index("value", "ZONEMAP", name="value_idx", replace=True)
    with pytest.raises(ValueError, match="mismatch"):
        _assigned_scalar(ds, expected_snapshot_identity=result.snapshot_identity)
    old_segments = json.loads(
        result.to_arrow().schema.metadata[b"lance.scalar.assigned_segments"]
    )
    with pytest.raises(ValueError, match="not committed"):
        _assigned_scalar(ds, assigned_segments=old_segments)
    for obj in (result, first):
        with pytest.raises(TypeError, match="process-local"):
            pickle.dumps(obj)
    del ds, result, obj
    gc.collect()
    assert [a for batch in first for a in batch.to_pylist()] == live[1:]
    assert [a for batch in second for a in batch.to_pylist()] == live
    assert saved.to_pylist() == live[:1]
    rows = pinned.take_row_addrs(live, columns={"id": "id", "matches": "value = 1"})
    assert rows.filter(pa.compute.field("matches"))["id"].to_pylist() == (
        pinned.take_row_addrs(expected, columns=["id"])["id"].to_pylist()
    )


def test_assigned_scalar_upper_lazy_deletion_error(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": range(8)}),
        tmp_path,
        max_rows_per_file=4,
    )
    ds.create_scalar_index("value", "BLOOMFILTER", name="value_idx")
    ds.delete("id = 5")
    relative = ds.get_fragments()[1].deletion_file()
    assert relative is not None
    deletion = tmp_path / relative
    hidden = deletion.with_suffix(".hidden")
    worker = lance.dataset(
        ds.uri,
        version=ds.version,
        session=lance.Session(index_cache_size_bytes=0),
    )
    result = _assigned_scalar(worker, assigned_segments=[])
    iterator = result.iter_candidate_row_addresses(batch_size=4)
    assert next(iterator).to_pylist() == [0, 1, 2, 3]
    deletion.rename(hidden)
    try:
        with pytest.raises(ValueError, match=f"Not found:.*{re.escape(relative)}"):
            next(iterator)
        with pytest.raises(RuntimeError, match="failed"):
            next(iterator)
    finally:
        hidden.rename(deletion)
    assert _assigned_addresses(
        result, method="iter_candidate_row_addresses"
    ) == _assigned_oracle(ds, "TRUE")


@pytest.mark.parametrize("stable", [False, True])
def test_assigned_scalar_upper_unknown_external_bitmap(tmp_path, stable):
    # Exceed BITMAP_THRESDHOLD (5_000) in fragment 0 so deletion storage uses an
    # external bitmap file while fragment 1 uses an external array file.
    ds = lance.write_dataset(
        pa.table({"id": range(5204), "value": range(5204)}),
        tmp_path,
        max_rows_per_file=5200,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BLOOMFILTER")
    ds.delete("id < 5100 OR id = 5201")
    fragments = ds.get_fragments()
    assert len(fragments) == 2
    bitmap_df = fragments[0].metadata.deletion_file
    assert bitmap_df is not None and bitmap_df.inline is None
    assert bitmap_df.file_type == "bitmap"
    bitmap_path = bitmap_df.path(fragments[0].fragment_id)
    assert bitmap_path is not None and (Path(ds.uri) / bitmap_path).is_file()
    array_df = fragments[1].metadata.deletion_file
    assert array_df is not None and array_df.inline is None
    assert array_df.file_type == "array"
    array_path = array_df.path(fragments[1].fragment_id)
    assert array_path is not None and (Path(ds.uri) / array_path).is_file()
    live = _assigned_oracle(ds, "TRUE")
    assert len(live) == 103
    segments = ds.describe_indices()[0].segments
    with _assigned_hidden_payloads(Path(ds.uri) / "_indices", tmp_path) as hide:
        for segment in segments:
            hide(segment.uuid)
        worker = lance.dataset(
            ds.uri,
            version=ds.version,
            session=lance.Session(index_cache_size_bytes=0),
        )
        result = _assigned_scalar(worker, "value = 5150", assigned_segments=[])
        assert result.requires_residual and not result.bounds_are_exact
        assert not result.evaluated_fragments
        assert (
            _assigned_addresses(result, 16, method="iter_candidate_row_addresses")
            == live
        )


@pytest.mark.parametrize("family", ["ZONEMAP", "BLOOMFILTER"])
@pytest.mark.parametrize("stable", [False, True])
def test_assigned_scalar_upper_residual_nulls(tmp_path, family, stable):
    # Fragment 0 holds NULL, TRUE (105), and FALSE (100) together so residual
    # projection exercises SQL three-valued logic directly.
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [None, 105, 100, None, 200, 205]}),
        tmp_path,
        max_rows_per_file=3,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", family)
    for sql in ("value = 105", "NOT (value = 105)"):
        result = _assigned_scalar(ds, sql)
        assert result.requires_residual and not result.bounds_are_exact
        if sql == "value = 105":
            assert (
                result.evaluated_fragments
                == result.scope_fragments
                == ds.fragment_ids()
            )
        candidates = _assigned_addresses(
            result, 2, method="iter_candidate_row_addresses"
        )
        oracle = _assigned_oracle(ds, sql)
        assert set(oracle).issubset(candidates)
        candidate_ids = set(
            ds.take_row_addrs(candidates, columns=["id"])["id"].to_pylist()
        )
        assert {0, 1, 2}.issubset(candidate_ids)
        rows = ds.take_row_addrs(
            candidates,
            columns={"id": "id", "matches": sql},
            missing_row_policy="error",
        )
        verdicts = rows["matches"].to_pylist()
        assert True in verdicts and False in verdicts and None in verdicts
        assert rows["matches"].null_count >= 1
        actual = rows.filter(pa.compute.field("matches"))["id"].to_pylist()
        assert actual == ds.take_row_addrs(oracle, columns=["id"])["id"].to_pylist()


@pytest.mark.parametrize("stable", [False, True])
def test_assigned_scalar_upper_orphaned_ownership(tmp_path, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": [0, 1] * 4}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable,
    )
    ds.create_scalar_index("value", "ZONEMAP", name="value_idx")
    ds.delete("id = 1")
    expected_live = _assigned_oracle(ds, "TRUE")
    pinned = lance.dataset(ds.uri, version=ds.version)
    result = _assigned_scalar(pinned, "value = 1", assigned_segments=[])
    iterator = result.iter_candidate_row_addresses(batch_size=2)
    # Replace the index on a separate handle, then drop every Python wrapper
    # before consuming the iterator to verify iterator-only snapshot ownership.
    ds.create_scalar_index("value", "ZONEMAP", name="value_idx", replace=True)
    del ds, pinned, result
    gc.collect()
    first = next(iterator)
    rest = list(iterator)
    # Delete the iterator and ensure returned Arrow arrays remain independently valid.
    del iterator
    gc.collect()
    assert [a for batch in [first, *rest] for a in batch.to_pylist()] == expected_live
    assert first.null_count == 0 and first.type == pa.uint64()


def test_assigned_scalar_upper_cancel_token(tmp_path):
    from lance.lance import _bound_cancel_tokens

    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": range(8)}),
        tmp_path,
        max_rows_per_file=4,
    )
    ds.create_scalar_index("value", "BLOOMFILTER", name="value_idx")
    ds.delete("id = 5")
    result = _assigned_scalar(ds, assigned_segments=[])
    iterator = result.iter_candidate_row_addresses(batch_size=4)
    token = lance.CancelToken()
    token.cancel("stop-candidates")
    with pytest.raises(lance.QueryCancelledError, match="stop-candidates"):
        with token:
            next(iterator)
    assert _bound_cancel_tokens() == 0
    # Cancellation leaves the iterator terminally failed even after leaving the scope.
    with pytest.raises(RuntimeError, match="failed"):
        next(iterator)
    # A fresh iterator restarts cleanly against the same evaluation result.
    assert _assigned_addresses(
        result, 4, method="iter_candidate_row_addresses"
    ) == _assigned_oracle(ds, "TRUE")


def test_assigned_scalar_upper_deleted_prefix_boundary_error(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(10), "value": range(10)}),
        tmp_path,
        max_rows_per_file=5,
    )
    ds.create_scalar_index("value", "BLOOMFILTER", name="value_idx")
    # Keep fragment 0 live (offset 4 remains) while batch [0..4] is fully deleted.
    ds.delete("id < 4 OR id = 6")
    fragments = ds.get_fragments()
    assert len(fragments) == 2
    relative = fragments[1].deletion_file()
    assert relative is not None
    deletion = tmp_path / relative
    hidden = deletion.with_suffix(".hidden")
    worker = lance.dataset(
        ds.uri,
        version=ds.version,
        session=lance.Session(index_cache_size_bytes=0),
    )
    result = _assigned_scalar(worker, assigned_segments=[])
    iterator = result.iter_candidate_row_addresses(batch_size=4)
    deletion.rename(hidden)
    try:
        # Must skip the fully deleted raw batch [0, 1, 2, 3] without returning empty
        # or StopIteration, then surface the missing deletion file when crossing into
        # fragment 1 inside the next raw batch.
        with pytest.raises(ValueError, match=f"Not found:.*{re.escape(relative)}"):
            next(iterator)
        with pytest.raises(RuntimeError, match="failed"):
            next(iterator)
    finally:
        hidden.rename(deletion)
    expected = _assigned_oracle(ds, "TRUE")
    assert (
        _assigned_addresses(result, 4, method="iter_candidate_row_addresses")
        == expected
    )
    assert ds.take_row_addrs(expected, columns=["id"])["id"].to_pylist() == [
        4,
        5,
        7,
        8,
        9,
    ]


def test_assigned_scalar_upper_streaming(tmp_path):
    count = 4097
    ds = lance.write_dataset(
        pa.table({"id": range(count), "value": range(count)}),
        tmp_path,
        max_rows_per_file=2048,
    )
    ds.create_scalar_index("value", "ZONEMAP", name="value_idx")
    result = _assigned_scalar(ds, assigned_segments=[])
    early = result.iter_candidate_row_addresses(batch_size=127)
    assert len(next(early)) == 127
    del early
    chunks = list(result.iter_candidate_row_addresses(batch_size=128))
    assert [len(batch) for batch in chunks] == [128] * 32 + [1]
    assert [a for batch in chunks for a in batch.to_pylist()] == _assigned_oracle(
        ds, "TRUE"
    )


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize(
    "sql,expected",
    [
        ("value", [2, 5]),
        ("NOT value", [1, 4]),
        ("value IS TRUE", [2, 5]),
        ("value IS FALSE", [1, 4]),
        ("value IS NOT TRUE", [0, 1, 3, 4]),
        ("value IS NOT FALSE", [0, 2, 3, 5]),
        ("NOT (value IS TRUE)", [0, 1, 3, 4]),
    ],
)
def test_assigned_bitmap_boolean(tmp_path, stable, sql, expected):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [None, False, True] * 2}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BITMAP")
    result = _assigned_scalar(ds, sql)
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == ds.fragment_ids()
    addresses = _assigned_addresses(result, 2)
    assert (
        addresses
        == _assigned_oracle(ds, sql)
        == _assigned_oracle(ds, sql, indexed=True)
    )
    rows = ds.take_row_addrs(addresses, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == expected


@pytest.mark.parametrize(
    "kind,values,sql,expected",
    [
        (pa.int32(), [None, -(2**31), 0, 2**31 - 1], "value >= 0", [2, 3]),
        (pa.int64(), [None, -(2**63), 0, 2**63 - 1], "value <= 0", [1, 2]),
        (pa.uint32(), [None, 0, 2**31, 2**32 - 1], "value > 0", [2, 3]),
        (
            pa.uint64(),
            [None, 0, 2**63, 2**64 - 1],
            "value >= 9223372036854775808",
            [2, 3],
        ),
        (pa.string(), [None, "", "a", "z"], "value >= 'a'", [2, 3]),
        (pa.string(), [None, "", "a", "z"], "value < ''", []),
    ],
)
def test_assigned_bitmap_boundaries(tmp_path, kind, values, sql, expected):
    ds = lance.write_dataset(
        pa.table({"id": range(4), "value": pa.array(values, type=kind)}),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BITMAP")
    result = _assigned_scalar(ds, sql)
    assert not result.requires_residual and result.bounds_are_exact
    addresses = _assigned_addresses(result, 1)
    assert (
        addresses
        == _assigned_oracle(ds, sql)
        == _assigned_oracle(ds, sql, indexed=True)
    )
    rows = ds.take_row_addrs(addresses, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == expected


@pytest.mark.parametrize(
    "sql",
    [
        "TRUE",
        "FALSE",
        "value IN (1, NULL)",
        "value NOT IN (1, NULL)",
        "value = NULL",
        "value + 1 > 1",
        "value >= 0 AND payload > 5",
    ],
)
def test_assigned_bitmap_unknown(tmp_path, sql):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [1, 2, None, 1, 3, 2], "payload": range(6)}),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BITMAP")
    result = _assigned_scalar(ds, sql)
    assert result.requires_residual and not result.bounds_are_exact
    assert not result.evaluated_fragments
    assert result.scope_fragments == ds.fragment_ids()
    assert result.to_arrow()["upper"].null_count < 2
    with pytest.raises(ValueError, match="exact"):
        result.iter_row_addresses()
    assert _assigned_oracle(ds, sql) == _assigned_oracle(ds, sql, indexed=True)
    if sql == "TRUE":
        assert len(_assigned_oracle(ds, sql)) == 6
    elif sql == "FALSE":
        assert _assigned_oracle(ds, sql) == []


def test_assigned_bitmap_like_and_parse_error(tmp_path):
    ds = lance.write_dataset(pa.table({"value": ["ab", "cd", None]}), tmp_path)
    ds.create_scalar_index("value", "BITMAP", name="value_idx")
    result = _assigned_scalar(ds, "value LIKE 'a%'")
    assert result.requires_residual and not result.evaluated_fragments
    assert _assigned_oracle(ds, "value LIKE 'a%'") == _assigned_oracle(
        ds, "value LIKE 'a%'", indexed=True
    )
    with pytest.raises((ValueError, OSError)):
        _assigned_scalar(ds, "value IN ()")


@pytest.mark.parametrize("stable", [False, True])
def test_assigned_bitmap_shared_segment_and_lifetime(tmp_path, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [1, 2, None, 1, 3, 2]}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable,
    )
    ds.create_scalar_index("value", "BITMAP", name="value_idx")
    segments = ds.describe_indices()[0].segments
    assert len(segments) == 1 and segments[0].fragment_ids == ds.fragment_ids()
    assert segments[0].index_version == int(stable)
    expected = _assigned_oracle(ds, "value >= 1")
    combined = []
    for fragment in ds.fragment_ids():
        result = _assigned_scalar(ds, scope_fragments=[fragment])
        assert result.evaluated_fragments == Bitmap([fragment])
        combined.extend(_assigned_addresses(result))
    assert sorted(combined) == expected
    fragments = list(ds.fragment_ids())
    overlapping = []
    for scope in (fragments[:2], fragments[1:]):
        worker = _assigned_scalar(ds, scope_fragments=scope)
        overlapping.extend(_assigned_addresses(worker))
    assert len(overlapping) > len(set(overlapping))
    assert sorted(set(overlapping)) == expected
    result = _assigned_scalar(ds)
    repeated = _assigned_addresses(result)
    assert len(expected + repeated) == 2 * len(expected)
    assert sorted(set(expected + repeated)) == expected
    iterator = result.iter_row_addresses(batch_size=2)
    batch = result.to_arrow()
    old_identity = result.snapshot_identity
    old_uuids = [s.uuid for s in segments]
    pinned = lance.dataset(ds.uri, version=ds.version)
    ds.create_scalar_index("value", "BITMAP", name="value_idx", replace=True)
    assert ds.snapshot_identity != old_identity
    with pytest.raises(ValueError, match="not committed"):
        _assigned_scalar(ds, assigned_segments=old_uuids)
    new_uuids = [s.uuid for s in ds.describe_indices()[0].segments]
    with pytest.raises(ValueError, match="not committed"):
        _assigned_scalar(pinned, assigned_segments=new_uuids)
    del ds, result
    gc.collect()
    assert [a for chunk in iterator for a in chunk.to_pylist()] == expected
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    restored = pa.ipc.open_stream(sink.getvalue()).read_next_batch()
    assert restored.equals(batch, check_metadata=True)
    assert restored["mask_domain"].to_pylist() == [1, 1]
    assert restored["upper"].null_count == 2
    rows = pinned.take_row_addrs(expected, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == [0, 1, 3, 4, 5]
    with pytest.raises(ValueError):
        pinned.take_row_addrs([2**64 - 1], columns=["id"], missing_row_policy="error")


@pytest.mark.parametrize("stable", [False, True])
def test_assigned_bitmap_updated_rows(tmp_path, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "value": [1, 2, None, 1, 3, 2]}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "value", "value_idx", "BITMAP")
    pinned = lance.dataset(ds.uri, version=ds.version)
    before = _assigned_addresses(_assigned_scalar(pinned, "value = 1"))
    ds.delete("id IN (2, 5)")  # Delete a NULL nonmatch and a matching value.
    live = _assigned_scalar(ds, "value >= 0")
    assert not live.requires_residual
    assert _assigned_addresses(live) == _assigned_oracle(ds, "value >= 0")
    ds.update({"value": "0"}, where="id = 0")
    description = ds.describe_indices()[0]
    indexed = Bitmap(f for s in description.segments for f in s.fragment_ids)
    assert indexed < ds.fragment_ids()  # RewriteRows appends an unindexed moved row.
    result = _assigned_scalar(ds, "value >= 0")
    assert result.requires_residual and not result.evaluated_fragments
    assert _assigned_addresses(_assigned_scalar(pinned, "value = 1")) == before
    oracle = _assigned_oracle(ds, "value >= 0")
    assert oracle == _assigned_oracle(ds, "value >= 0", indexed=True)
    rows = ds.take_row_addrs(
        oracle, columns=["id", "value", "_rowid"], missing_row_policy="error"
    )
    assert dict(zip(rows["id"].to_pylist(), rows["value"].to_pylist())) == {
        0: 0,
        1: 2,
        3: 1,
        4: 3,
    }
    if stable:
        assert rows["_rowid"].to_pylist() != oracle


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize(
    "sql,expected",
    [
        ("array_has(labels, 'a')", [0, 4, 6]),
        ("array_contains(labels, 'a')", [0, 4, 6]),
        ("array_has(labels, 'missing')", []),
        ("array_has_any(labels, ['a', 'c'])", [0, 4, 6]),
        ("array_has_all(labels, ['a', 'b'])", [0]),
        ("NOT array_has(labels, 'a')", [1, 2, 5]),
        ("NOT array_has_any(labels, ['a', 'b'])", [2, 5]),
        ("NOT (array_has(labels, 'a') OR array_has(labels, 'b'))", [2, 5]),
    ],
)
def test_assigned_label_list_predicates(tmp_path, stable, sql, expected):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": range(7),
                "labels": [
                    ["a", "b"],
                    ["b"],
                    [],
                    None,
                    ["a", None],
                    [None],
                    ["a", "a"],
                ],
            }
        ),
        tmp_path,
        max_rows_per_file=3,
        enable_stable_row_ids=stable,
    )
    ds = _commit_segmented_scalar_index(ds, "labels", "labels_idx", "LABEL_LIST")
    segments = next(d for d in ds.describe_indices() if d.name == "labels_idx").segments
    assert all(s.index_version == (2 if stable else 1) for s in segments)
    result = _assigned_scalar(
        ds, sql, index_name="labels_idx", assigned_segments=[s.uuid for s in segments]
    )
    assert result.bounds_are_exact and not result.requires_residual
    assert result.evaluated_fragments == ds.fragment_ids()
    addresses = _assigned_addresses(result, 2)
    assert (
        addresses
        == _assigned_oracle(ds, sql)
        == _assigned_oracle(ds, sql, indexed=True)
    )
    rows = ds.take_row_addrs(addresses, columns=["id"], missing_row_policy="error")
    assert rows["id"].to_pylist() == expected
    batch = result.to_arrow()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    restored = pa.ipc.open_stream(sink.getvalue()).read_next_batch()
    assert restored.equals(batch, check_metadata=True)


@pytest.mark.parametrize(
    "sql",
    [
        "array_has(labels, NULL)",
        "array_has_any(labels, [])",
        "array_has_all(labels, [])",
        "array_has_any(labels, ['a', NULL])",
        "array_has_all(labels, NULL)",
        "labels IS NULL",
        "labels IS NOT NULL",
        "array_has(labels, 'a') AND id > 1",
    ],
)
def test_assigned_label_list_unknown(tmp_path, sql):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": range(4),
                "labels": [["a"], ["b", None], [], None],
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "labels", "labels_idx", "LABEL_LIST")
    segments = next(d for d in ds.describe_indices() if d.name == "labels_idx").segments
    result = _assigned_scalar(
        ds, sql, index_name="labels_idx", assigned_segments=[s.uuid for s in segments]
    )
    assert result.requires_residual and not result.bounds_are_exact
    assert not result.evaluated_fragments
    assert result.scope_fragments == ds.fragment_ids()
    with pytest.raises(ValueError, match="exact"):
        result.iter_row_addresses()


def test_assigned_label_list_partial_snapshot_and_isolation(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": range(4),
                "labels": [["a"], ["b"], ["a", None], None],
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = _commit_segmented_scalar_index(ds, "labels", "labels_idx", "LABEL_LIST")
    segments = next(d for d in ds.describe_indices() if d.name == "labels_idx").segments
    seg0 = next(s for s in segments if 0 in s.fragment_ids)
    seg1 = next(s for s in segments if 1 in s.fragment_ids)

    # Partial assignment over full scope remains conservative unknown.
    partial = _assigned_scalar(
        ds,
        "NOT array_has(labels, 'a')",
        index_name="labels_idx",
        assigned_segments=[seg0.uuid],
    )
    assert partial.requires_residual and not partial.evaluated_fragments

    # Duplicate and foreign UUIDs rejected.
    with pytest.raises(ValueError, match="duplicate"):
        _assigned_scalar(
            ds,
            "array_has(labels, 'a')",
            index_name="labels_idx",
            assigned_segments=[seg0.uuid, seg0.uuid],
        )
    with pytest.raises(ValueError, match="not committed"):
        _assigned_scalar(
            ds,
            "array_has(labels, 'a')",
            index_name="labels_idx",
            assigned_segments=["00000000-0000-0000-0000-000000000000"],
        )

    # Disjoint payload isolation: hide seg1 directory and reopen.
    with _assigned_hidden_payloads(tmp_path / "_indices", tmp_path) as hide:
        hide(seg1.uuid)
        reopened = lance.dataset(tmp_path, version=ds.version)
        res = _assigned_scalar(
            reopened,
            "array_has(labels, 'a')",
            index_name="labels_idx",
            scope_fragments=[0],
            assigned_segments=[seg0.uuid],
        )
        assert res.bounds_are_exact and not res.requires_residual
        assert _assigned_addresses(res) == _assigned_oracle(
            reopened, "array_has(labels, 'a')", scope=[0]
        )

    # Snapshot replacement invalidates old segment UUIDs.
    old_identity = ds.snapshot_identity
    ds.create_scalar_index("labels", "LABEL_LIST", name="labels_idx", replace=True)
    assert ds.snapshot_identity != old_identity
    with pytest.raises(ValueError, match="not committed"):
        _assigned_scalar(
            ds,
            "array_has(labels, 'a')",
            index_name="labels_idx",
            assigned_segments=[seg0.uuid],
        )


@pytest.mark.parametrize("family", ["BTREE", "BITMAP"])
def test_assigned_scalar_all_null(tmp_path, family):
    ds = lance.write_dataset(
        pa.table({"id": range(4), "value": pa.array([None] * 4, type=pa.int64())}),
        tmp_path,
    )
    ds.create_scalar_index("value", family, name="value_idx")
    all_addresses = _assigned_oracle(ds, "TRUE")
    assert len(all_addresses) == 4
    for sql in ("value IS NULL", "value IS NOT NULL", "NOT (value = 1)"):
        result = _assigned_scalar(ds, sql)
        assert result.bounds_are_exact and not result.requires_residual
        assert result.evaluated_fragments == result.scope_fragments == ds.fragment_ids()
        expected = all_addresses if sql == "value IS NULL" else []
        for size in (1, 2, 64):
            addresses = _assigned_addresses(result, size)
            assert addresses == expected == _assigned_oracle(ds, sql)
            rows = ds.take_row_addrs(
                addresses, columns=["id"], missing_row_policy="error"
            )
            assert rows["id"].to_pylist() == (
                list(range(4)) if sql == "value IS NULL" else []
            )


def test_assigned_scalar_missing_identity():
    fixture = Path(__file__).resolve().parents[3] / "test_data/v0.5.9/no_fragments"
    ds = lance.dataset(fixture)
    assert ds.snapshot_identity is None
    with pytest.raises(ValueError, match="no immutable snapshot identity"):
        ds.evaluate_assigned_scalar_filter(
            "TRUE",
            index_name="value_idx",
            expected_snapshot_identity="v1:" + "0" * 64,
            scope_fragments=[],
            assigned_segments=[],
        )


def test_assigned_scalar_snapshot_lifetime(assigned_scalar_dataset):
    ds = lance.dataset(
        assigned_scalar_dataset.uri, version=assigned_scalar_dataset.version
    )
    reference = weakref.ref(ds)
    old_version = ds.version
    pinned = lance.dataset(ds.uri, version=old_version)
    result = _assigned_scalar(ds)
    expected = _assigned_oracle(ds, "value >= 1")
    first = result.iter_row_addresses(batch_size=1)
    second = result.iter_row_addresses(batch_size=1)
    assert next(first).equals(next(second))
    ds.create_scalar_index("value", "BTREE", name="value_idx", replace=True)
    ds.checkout_latest()
    reopened = ds.checkout_version(old_version)
    assert reopened.snapshot_identity == result.snapshot_identity
    assert ds.snapshot_identity != result.snapshot_identity
    with pytest.raises(ValueError, match="mismatch"):
        _assigned_scalar(ds, expected_snapshot_identity=result.snapshot_identity)
    old_ids = json.loads(
        result.to_arrow().schema.metadata[b"lance.scalar.assigned_segments"]
    )
    with pytest.raises(ValueError):
        _assigned_scalar(ds, assigned_segments=old_ids)
    assert _assigned_addresses(_assigned_scalar(pinned)) == expected
    batch = result.to_arrow()
    for obj in (result, first):
        with pytest.raises(TypeError, match="process-local"):
            pickle.dumps(obj)
    with pytest.raises(TypeError):
        ScalarIndexEvaluation()
    with pytest.raises(AttributeError):
        result.snapshot_identity = "bad"
    del ds, result, obj, reopened
    gc.collect()
    assert reference() is None
    assert [a for chunk in first for a in chunk.to_pylist()] == expected[1:]
    assert [a for chunk in second for a in chunk.to_pylist()] == expected[1:]
    del pinned, first, second
    gc.collect()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    assert (
        pa.ipc.open_stream(sink.getvalue())
        .read_next_batch()
        .equals(batch, check_metadata=True)
    )


def test_assigned_scalar_updated_rows(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    ds.update({"value": "0"}, where="id = 2")
    expected = _assigned_oracle(ds, "value >= 1")
    result = _assigned_scalar(ds)
    if result.requires_residual:
        assert not result.evaluated_fragments
        with pytest.raises(ValueError):
            result.iter_row_addresses()
        actual = expected  # Existing scoped residual reader, not index completion.
    else:
        actual = _assigned_addresses(result)
    assert actual == _assigned_oracle(ds, "value >= 1", indexed=True)
    rows = ds.take_row_addrs(actual, columns=["id"], missing_row_policy="error")
    assert sorted(rows["id"].to_pylist()) == [3, 6, 7, 10, 11]


@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_delete_and_tail(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    ds.delete("id = 2")
    exact = _assigned_scalar(ds)
    assert _assigned_addresses(exact) == _assigned_oracle(ds, "value >= 1")
    ds = lance.write_dataset(
        pa.table({"id": [12], "value": [2], "payload": [12]}), ds.uri, mode="append"
    )
    description = next(d for d in ds.describe_indices() if d.name == "value_idx")
    indexed = Bitmap(f for s in description.segments for f in s.fragment_ids)
    scope = ds.fragment_ids()
    assert indexed < scope
    mixed = _assigned_scalar(ds)
    assert mixed.requires_residual and not mixed.evaluated_fragments
    with pytest.raises(ValueError):
        mixed.iter_row_addresses()
    completed = _assigned_addresses(_assigned_scalar(ds, scope_fragments=indexed))
    completed += _assigned_oracle(ds, "value >= 1", scope - indexed)
    assert sorted(completed) == _assigned_oracle(ds, "value >= 1", indexed=True)


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("fully_covered", [False, True])
@pytest.mark.parametrize("family", ["BTREE", "BITMAP"])
def test_assigned_scalar_compaction(
    tmp_path, stable, fully_covered, family, record_property
):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "value": [0, 1] * 4}),
        tmp_path,
        max_rows_per_file=4,
        enable_stable_row_ids=stable,
    )
    if fully_covered:
        ds.create_scalar_index("value", family, name="value_idx")
    else:
        ds = _commit_segmented_scalar_index(ds, "value", "value_idx", family)
    original = {
        "fragments": list(ds.fragment_ids()),
        "segments": [
            {"uuid": s.uuid, "coverage": list(s.fragment_ids)}
            for s in ds.describe_indices()[0].segments
        ],
    }
    old_rows = ds.to_table(columns=[], with_row_address=True)["_rowaddr"]
    ds.delete("id = 1")
    options = dict(
        target_rows_per_fragment=8,
        defer_index_remap=True,
        materialize_deletions=True,
        num_threads=1,
    )
    # Match P3's explicit rewrite task. Automatic planning keeps differing
    # index-coverage groups apart, which cannot create this contributor fixture.
    plan = Compaction.plan(ds, options)
    assert plan.tasks
    task_json = json.loads(plan.tasks[0].json())
    task_json["task"]["fragments"] = [f.metadata.to_json() for f in ds.get_fragments()]
    task = CompactionTask.from_json(json.dumps(task_json))
    assert task.kind == "rewrite_fragments"
    assert [f.id for f in task.fragments] == original["fragments"]
    Compaction.commit(ds, [task.execute(ds)], options)
    scope = ds.fragment_ids()
    assert len(scope) == 1
    mapped = ds.remap_row_addrs(old_rows)
    assert mapped is not None
    assert {a >> 32 for a in mapped.to_pylist() if a is not None} == set(scope)
    description = next(d for d in ds.describe_indices() if d.name == "value_idx")
    record_property(
        "compaction_topology",
        json.dumps(
            {
                "stable": stable,
                "fully_covered": fully_covered,
                "original": original,
                "destination": list(scope),
                "remapped": mapped.to_pylist(),
                "segments": [
                    {"uuid": s.uuid, "coverage": list(s.fragment_ids)}
                    for s in description.segments
                ],
            }
        ),
    )
    if fully_covered:
        assert any(scope <= s.fragment_ids for s in description.segments)
        result = _assigned_scalar(ds, "value = 1")
        assert not result.requires_residual
        addresses = _assigned_addresses(result)
        assert (
            _assigned_addresses(result, method="iter_candidate_row_addresses")
            == addresses
        )
        assert addresses == _assigned_oracle(ds, "value = 1")
        rows = ds.take_row_addrs(
            addresses, columns=["id", "_rowid"], missing_row_policy="error"
        )
        assert sorted(rows["id"].to_pylist()) == [3, 5, 7]
        if stable:
            assert rows["_rowid"].to_pylist() != addresses
    else:
        assert len(description.segments) >= 2
        assert all(scope.isdisjoint(s.fragment_ids) for s in description.segments)
        assignments = [
            [description.segments[0].uuid],
            [s.uuid for s in description.segments],
        ]
        for assigned in assignments:
            result = _assigned_scalar(ds, "value = 1", assigned_segments=assigned)
            assert result.requires_residual and not result.evaluated_fragments
            with pytest.raises(ValueError):
                result.iter_row_addresses()
            assert _assigned_addresses(
                result, method="iter_candidate_row_addresses"
            ) == _assigned_oracle(ds, "TRUE")
        assert len(_assigned_oracle(ds, "value = 1")) == 3
        root = Path(ds.uri) / "_indices"
        with _assigned_hidden_payloads(root, tmp_path) as hide:
            for segment in description.segments:
                hide(segment.uuid)
            fresh = lance.dataset(
                ds.uri,
                version=ds.version,
                session=lance.Session(index_cache_size_bytes=0),
            )
            refused = _assigned_scalar(
                fresh,
                "value = 1",
                scope_fragments=scope,
                assigned_segments=[s.uuid for s in description.segments],
            )
            assert refused.requires_residual and not refused.evaluated_fragments
        assert all((root / s.uuid).is_dir() for s in description.segments)


def test_assigned_scalar_concurrent(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    result = _assigned_scalar(ds)
    expected = _assigned_addresses(result)

    def consume(i):
        local = _assigned_scalar(ds) if i % 2 else result
        return _assigned_addresses(local, 1)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(consume, range(4))) == [expected] * 4


@pytest.mark.parametrize(
    "assigned_scalar_dataset",
    [(False, "BTREE"), (True, "BTREE"), (False, "BITMAP"), (True, "BITMAP")],
    indirect=True,
)
def test_assigned_scalar_payload_isolation(
    assigned_scalar_dataset, tmp_path, record_property
):
    source = assigned_scalar_dataset
    description = next(d for d in source.describe_indices() if d.name == "value_idx")
    selected, *unassigned = description.segments
    assert description.details is not None and selected.fragment_ids
    assert all(s.fragment_ids.isdisjoint(selected.fragment_ids) for s in unassigned)
    root = Path(source.uri) / "_indices"
    assert all((root / s.uuid).is_dir() for s in description.segments)
    expected = _assigned_oracle(source, "value >= 1", selected.fragment_ids)
    with _assigned_hidden_payloads(root, tmp_path) as hide:
        for segment in unassigned:
            hide(segment.uuid)
        worker = lance.dataset(
            source.uri,
            version=source.version,
            session=lance.Session(index_cache_size_bytes=0),
        )
        args = dict(
            scope_fragments=selected.fragment_ids, assigned_segments=[selected.uuid]
        )
        result = _assigned_scalar(worker, **args)
        assert not result.requires_residual and _assigned_addresses(result) == expected
        assert (
            _assigned_addresses(result, method="iter_candidate_row_addresses")
            == expected
        )
        hide(selected.uuid)
        for scope in ([], selected.fragment_ids):
            with pytest.raises(ValueError, match="not committed"):
                _assigned_scalar(
                    worker,
                    scope_fragments=scope,
                    assigned_segments=[selected.uuid, str(uuid.uuid4())],
                )
        missing = lance.dataset(
            source.uri,
            version=source.version,
            session=lance.Session(index_cache_size_bytes=0),
        )
        with pytest.raises(OSError, match=selected.uuid) as missing_error:
            _assigned_scalar(missing, **args)
    assert all((root / s.uuid).is_dir() for s in description.segments)
    record_property(
        "payload_isolation",
        json.dumps(
            {
                "selected": selected.uuid,
                "unassigned": [s.uuid for s in unassigned],
                "index_cache_size_bytes": 0,
                "negative_error": str(missing_error.value),
                "restored": True,
            }
        ),
    )


def test_assigned_scalar_independent_workers(assigned_scalar_dataset):
    ds = assigned_scalar_dataset
    description = ds.describe_indices()[0]
    fragments = list(ds.fragment_ids())
    script = textwrap.dedent("""
        import json, sys
        import lance
        uri, version, identity, scope, assigned = sys.argv[1:]
        ds = lance.dataset(uri, version=int(version))
        assert ds.snapshot_identity == identity
        result = ds.evaluate_assigned_scalar_filter(
            "value >= 1", index_name="value_idx", expected_snapshot_identity=identity,
            scope_fragments=json.loads(scope), assigned_segments=json.loads(assigned),
        )
        assert not result.requires_residual
        assert set(result.evaluated_fragments) == set(json.loads(scope))
        addresses = [a for chunk in result.iter_row_addresses(batch_size=2)
                     for a in chunk.to_pylist()]
        sys.stdout.write(json.dumps(addresses))
    """)
    actual = []
    for owned in (fragments[::2], fragments[1::2]):
        assigned = [
            s.uuid for s in description.segments if not s.fragment_ids.isdisjoint(owned)
        ]
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(ds.uri),
                str(ds.version),
                ds.snapshot_identity,
                json.dumps(owned),
                json.dumps(assigned),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert child.returncode == 0, child.stdout + child.stderr
        actual += json.loads(child.stdout)
    assert sorted(actual) == _assigned_oracle(ds, "value >= 1")


@pytest.mark.parametrize(
    "family,deny", [("BTREE", False), ("BTREE", True), ("BITMAP", False)]
)
def test_assigned_scalar_releases_gil(tmp_path, family, deny, record_property):
    script = textwrap.dedent("""
        import json, re, sys, threading
        from pathlib import Path, PureWindowsPath
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import lance
        import pyarrow as pa

        root = Path(sys.argv[1])
        deny = sys.argv[2] == "True"
        local = lance.write_dataset(pa.table({"value": [0, 1, None]}), root)
        local.create_scalar_index("value", sys.argv[3], name="value_idx")
        segments = [s.uuid for s in local.describe_indices()[0].segments]
        scope = list(local.fragment_ids())
        def object_key(path, base):
            return "/bucket/ds/" + path.relative_to(base).as_posix()
        winroot = PureWindowsPath("C:/fixture")
        nested = winroot / "_indices" / "id" / "data.lance"
        assert object_key(nested, winroot) == "/bucket/ds/_indices/id/data.lance"
        files = {object_key(path, root): path.read_bytes()
                 for path in root.rglob("*") if path.is_file()}
        active = threading.Event()
        served = []
        class Storage(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.partition("?")[0]
                if active.is_set():
                    served.append(path)
                if active.is_set() and deny and "/_indices/" in path:
                    self.send_error(403, "GIL_PROGRESS")
                    return
                data = files.get(path)
                if data is None:
                    self.send_error(404)
                    return
                size = len(data)
                start, end = 0, size - 1
                header = self.headers.get("Range")
                if header:
                    match = re.fullmatch("bytes=([0-9]*)-([0-9]*)", header)
                    if not match or not any(match.groups()):
                        self.send_error(416)
                        return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size - 1) if last else size - 1
                    else:
                        start = max(size - int(last), 0)
                    if start > end:
                        self.send_error(416)
                        return
                part = data[start:end+1]
                self.send_response(206 if header else 200)
                self.send_header("Content-Length", str(len(part)))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("ETag", '"fixture"')
                self.send_header("Last-Modified", self.date_time_string(0))
                if header:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(part)
            do_HEAD = do_GET
            def log_message(self, *args):
                pass
        server = HTTPServer(("127.0.0.1", 0), Storage)
        responder = threading.Thread(target=server.serve_forever, daemon=True)
        responder.start()
        error = None
        try:
            remote = lance.LanceDataset(
                "s3://bucket/ds", version=local.version,
                serialized_manifest=local._ds.serialized_manifest(),
                session=lance.Session(index_cache_size_bytes=0),
                storage_options={"aws_access_key_id": "test",
                    "aws_secret_access_key": "test", "aws_region": "us-east-1",
                    "allow_http": "true", "client_max_retries": "0",
                    "aws_endpoint": f"http://127.0.0.1:{server.server_port}"},
            )
            identity = remote.snapshot_identity
            active.set()
            try:
                result = remote.evaluate_assigned_scalar_filter(
                    "value >= 1", index_name="value_idx",
                    expected_snapshot_identity=identity,
                    scope_fragments=scope, assigned_segments=segments,
                )
            except OSError as exc:
                error = str(exc)
                assert deny and "403" in error
                assert any(segment in error for segment in segments)
            finally:
                active.clear()
            assert bool(error) == deny
            if not deny:
                assert not result.requires_residual
                assert sum(len(c) for c in result.iter_row_addresses()) == 1
            assert served and any("/_indices/" in path for path in served)
        finally:
            active.clear()
            server.shutdown()
            server.server_close()
            responder.join()
        assert not responder.is_alive() and server.socket.fileno() == -1
        sys.stdout.write(json.dumps({"requests": served, "error": error,
                                    "responder_alive": responder.is_alive(),
                                    "server_fd": server.socket.fileno()}))
    """)
    child = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), str(deny), family],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert child.returncode == 0, child.stdout + child.stderr
    evidence = json.loads(child.stdout)
    assert evidence["requests"] and not evidence["responder_alive"]
    assert evidence["server_fd"] == -1 and bool(evidence["error"]) == deny
    record_property("native_http_progress", evidence)


def test_create_scalar_index_rejects_invalid_uuid(tmp_path):
    data = pa.table({"id": pa.array(range(100), type=pa.int64())})
    dataset = lance.write_dataset(data, tmp_path / "ds")

    with pytest.raises(ValueError, match="Invalid UUID"):
        dataset.create_scalar_index(
            column="id",
            index_type="BTREE",
            index_uuid="not-a-uuid",
        )


def test_create_scalar_index_type_errors(tmp_path):
    schema = pa.schema(
        [
            pa.field("vec", pa.list_(pa.float32(), 1)),
            pa.field("plain_binary", pa.large_binary()),
            pa.field("tagged_binary", pa.large_binary(), metadata={"k": "v"}),
        ]
    )
    data = pa.table(
        [
            pa.array([[1.0], [2.0]], pa.list_(pa.float32(), 1)),
            pa.array([b"a", b"b"], pa.large_binary()),
            pa.array([b"a", b"b"], pa.large_binary()),
        ],
        schema=schema,
    )
    dataset = lance.write_dataset(data, tmp_path / "ds")

    with pytest.raises(NotImplementedError) as exc_info:
        dataset.create_scalar_index("vec", "BOGUS")
    assert exc_info.value.args == (
        'Only "BTREE", "BITMAP", "NGRAM", "ZONEMAP", "LABEL_LIST", "INVERTED", '
        '"BLOOMFILTER", "RTREE", "MINHASHLSH" or "FM" are supported for scalar '
        "columns.  Received BOGUS",
    )

    with pytest.raises(TypeError) as exc_info:
        dataset.create_scalar_index("vec", "BTREE")
    assert exc_info.value.args == (
        "BTREE/BITMAP index column vec must be int, float, bool, str, large_str, "
        "binary, large_binary, decimal, fixed-size-binary, or temporal",
    )

    # large_binary is only accepted for INVERTED when it is lance.json
    for column in ["plain_binary", "tagged_binary"]:
        with pytest.raises(TypeError, match="INVERTED index column .* must be string"):
            dataset.create_scalar_index(column, "INVERTED")


@pytest.fixture
def btree_comparison_datasets(tmp_path):
    """Setup datasets for B-tree comparison tests"""
    num_fragments = 3
    rows_per_fragment = 100
    total_rows = num_fragments * rows_per_fragment

    fragment_path = tmp_path / "fragment"
    fragment_ds = generate_multi_fragment_dataset(
        fragment_path,
        num_fragments=num_fragments,
        rows_per_fragment=rows_per_fragment,
    )

    complete_path = tmp_path / "complete"
    shutil.copytree(fragment_path, complete_path)
    complete_ds = lance.dataset(complete_path)
    fragment_count = len(fragment_ds.get_fragments())
    complete_count = len(complete_ds.get_fragments())
    assert fragment_count == num_fragments, (
        f"Expected {num_fragments} segmented fragments, got {fragment_count}"
    )
    assert complete_count == num_fragments, (
        f"Expected {num_fragments} complete-index fragments, got {complete_count}"
    )

    fragment_ds_committed = _commit_segmented_scalar_index(
        fragment_ds, "id", "fragment_btree_precise_test"
    )

    complete_index_name = f"complete_btree_{uuid.uuid4().hex[:8]}"
    complete_ds.create_scalar_index(
        column="id",
        index_type="BTREE",
        name=complete_index_name,
    )
    complete_ds = lance.dataset(complete_ds.uri)

    return {
        "fragment_ds": fragment_ds_committed,
        "complete_ds": complete_ds,
        "rows_per_fragment": rows_per_fragment,
        "total_rows": total_rows,
    }


def test_describe_indices_vector_and_scalar(indexed_dataset: lance.LanceDataset):
    indices = indexed_dataset.describe_indices()
    vec_idx = next(idx for idx in indices if "VectorIndex" in idx.type_url)
    scalar_idx = next(idx for idx in indices if idx.index_type == "BTree")
    assert vec_idx is not None
    assert scalar_idx is not None


def test_list_indices_characterization(indexed_dataset: lance.LanceDataset):
    """Lock down the backwards-compatible shape of the deprecated list_indices().

    list_indices() returns a list of plain dicts (one per index segment), not
    Index dataclasses. This characterization test guards the dict keys and
    values so the deprecated method stays backwards compatible.
    """
    from lance.bitmap import Bitmap

    with pytest.warns(DeprecationWarning):
        indices = indexed_dataset.list_indices()

    assert len(indices) == 2
    by_name = {idx["name"]: idx for idx in indices}
    assert set(by_name) == {"vector_idx", "meta_idx"}

    expected_keys = {
        "name",
        "type",
        "uuid",
        "fields",
        "version",
        "fragment_ids",
        "base_id",
    }
    for idx in indices:
        assert set(idx) == expected_keys
        assert isinstance(idx["uuid"], str) and len(idx["uuid"]) > 0
        assert isinstance(idx["fields"], list)
        # `fragment_ids` is a Bitmap rather than a builtin `set`, so the
        # compatibility that matters is that it still answers the abstract
        # check and still supports set algebra.
        assert isinstance(idx["fragment_ids"], Bitmap)
        assert isinstance(idx["fragment_ids"], collections.abc.Set)
        assert idx["fragment_ids"] & {0} == {0}
        assert idx["fragment_ids"] - {0} == set()
        assert isinstance(idx["version"], int)
        assert idx["type"] != "Unknown"
        assert idx["base_id"] is None

    vector_idx = by_name["vector_idx"]
    assert vector_idx["type"] == "IVF_PQ"
    assert vector_idx["fields"] == ["vector"]
    assert vector_idx["fragment_ids"] == {0}

    meta_idx = by_name["meta_idx"]
    assert meta_idx["type"] == "BTree"
    assert meta_idx["fields"] == ["meta"]
    assert meta_idx["fragment_ids"] == {0}


def test_list_indices_nested_field_path(tmp_path):
    """list_indices() reports nested fields as full dotted paths."""
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field("meta", pa.struct([pa.field("lang", pa.string())])),
        ]
    )
    data = pa.table(
        {
            "id": [1, 2, 3],
            "meta": [{"lang": "en"}, {"lang": "fr"}, {"lang": "en"}],
        },
        schema=schema,
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index(column="meta.lang", index_type="BTREE")

    with pytest.warns(DeprecationWarning):
        indices = ds.list_indices()

    assert len(indices) == 1
    assert indices[0]["fields"] == ["meta.lang"]


def _commit_index(ds, index):
    """Commit a single raw Index entry via the CreateIndex operation."""
    return lance.LanceDataset.commit(
        ds.uri,
        lance.LanceOperation.CreateIndex(new_indices=[index], removed_indices=[]),
        read_version=ds.version,
    )


def test_list_indices_index_without_details(tmp_path):
    """An index whose manifest entry has no index details (e.g. committed by an
    older writer) is still reported on a best-effort basis: describe_indices()
    does not error, and the type is reported as "Unknown"."""
    from lance._dataset.index import Index

    data = pa.table({"id": range(100), "val": range(100)})
    ds = lance.write_dataset(data, tmp_path)

    field_id = ds.schema.get_field_index("id")
    fragment_ids = {f.fragment_id for f in ds.get_fragments()}
    ds = _commit_index(
        ds,
        Index(
            uuid=str(uuid.uuid4()),
            name="legacy_idx",
            fields=[field_id],
            dataset_version=ds.version,
            fragment_ids=fragment_ids,
            index_version=0,
        ),
    )

    described = ds.describe_indices()
    assert len(described) == 1
    assert described[0].name == "legacy_idx"
    assert described[0].index_type == "Unknown"
    assert described[0].type_url == ""

    with pytest.warns(DeprecationWarning):
        listed = ds.list_indices()
    assert len(listed) == 1
    assert listed[0]["name"] == "legacy_idx"
    assert listed[0]["type"] == "Unknown"


def test_list_indices_legacy_vector_index_without_details(tmp_path):
    """A legacy vector index predates VectorIndexDetails: it has no index
    details but stores a monolithic index file. Its type is recognized as
    "Vector" from the index file rather than reported as "Unknown"."""
    from lance._dataset.index import Index, IndexFile

    data = pa.table({"id": range(100), "val": range(100)})
    ds = lance.write_dataset(data, tmp_path)

    field_id = ds.schema.get_field_index("id")
    fragment_ids = {f.fragment_id for f in ds.get_fragments()}
    ds = _commit_index(
        ds,
        Index(
            uuid=str(uuid.uuid4()),
            name="legacy_vector_idx",
            fields=[field_id],
            dataset_version=ds.version,
            fragment_ids=fragment_ids,
            index_version=0,
            # "index.idx" is the legacy monolithic index file name; its presence
            # is how a pre-details vector index is recognized.
            files=[IndexFile(path="index.idx", size_bytes=0)],
        ),
    )

    described = ds.describe_indices()
    assert len(described) == 1
    assert described[0].index_type == "Vector"

    with pytest.warns(DeprecationWarning):
        listed = ds.list_indices()
    assert listed[0]["type"] == "Vector"


def test_indexed_scalar_scan(indexed_dataset: lance.LanceDataset, data_table: pa.Table):
    sample_meta = data_table["meta"][50]
    expected_price = data_table["price"][50]

    for filter in [f"meta='{sample_meta}'", f"price >= 0 AND meta='{sample_meta}'"]:
        scanner = indexed_dataset.scanner(
            columns=["price"], filter=filter, prefilter=True
        )

        assert (
            f"ScalarIndexQuery: query=[meta = {sample_meta}]@meta_idx"
            in scanner.explain_plan()
        )

        actual_data = scanner.to_table()
        assert actual_data.num_rows == 1
        assert actual_data.num_columns == 1

        actual_price = actual_data["price"][0]
        assert actual_price == expected_price


def test_indexed_between(tmp_path):
    dataset = lance.write_dataset(pa.table({"val": range(0, 10000)}), tmp_path)
    dataset.create_scalar_index("val", index_type="BTREE")

    scanner = dataset.scanner(filter="val BETWEEN 10 AND 20", prefilter=True)

    assert (
        "ScalarIndexQuery: query=[val >= 10 && val <= 20]@val_idx"
        in scanner.explain_plan()
    )

    actual_data = scanner.to_table()
    assert actual_data.num_rows == 11

    scanner = dataset.scanner(filter="val >= 10 AND val <= 20", prefilter=True)

    assert (
        "ScalarIndexQuery: query=[val >= 10 && val <= 20]@val_idx"
        in scanner.explain_plan()
    )

    actual_data = scanner.to_table()
    assert actual_data.num_rows == 11

    # The following cases are slightly ill-formed since end is before start
    # but we should handle them gracefully and simply return an empty result
    # (previously we panicked here)
    scanner = dataset.scanner(filter="val >= 5000 AND val <= 0", prefilter=True)

    assert (
        "ScalarIndexQuery: query=[val >= 5000 && val <= 0]@val_idx"
        in scanner.explain_plan()
    )

    actual_data = scanner.to_table()
    assert actual_data.num_rows == 0

    scanner = dataset.scanner(filter="val BETWEEN 5000 AND 0", prefilter=True)

    assert (
        "ScalarIndexQuery: query=[val >= 5000 && val <= 0]@val_idx"
        in scanner.explain_plan()
    )

    actual_data = scanner.to_table()
    assert actual_data.num_rows == 0


def test_create_inverted_index_progress_callback(tmp_path):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=75
    )
    progress_recorder = ProgressRecorder()

    ds.create_scalar_index(
        column="text",
        index_type="INVERTED",
        remove_stop_words=False,
        progress_callback=progress_recorder,
    )

    tags = progress_event_tags(progress_recorder.events)
    expected_order = [
        "start:load_data",
        "complete:load_data",
        "start:tokenize_docs",
        "complete:tokenize_docs",
        "start:copy_partitions",
        "complete:copy_partitions",
        "start:write_metadata",
        "complete:write_metadata",
    ]
    positions = [tags.index(tag) for tag in expected_order]
    assert positions == sorted(positions)

    tokenize_progress = stage_progress_values(progress_recorder.events, "tokenize_docs")
    assert tokenize_progress
    assert max(tokenize_progress) == ds.count_rows()

    assert "progress:copy_partitions" in tags
    assert "progress:write_metadata" in tags
    assert "start:merge_partitions" not in tags
    assert_progress_memory(progress_recorder.events)


def test_fts_fragment_build_requires_uncommitted_api(tmp_path):
    ds = lance.write_dataset(pa.table({"text": ["match"]}), tmp_path)
    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index("text", "INVERTED", fragment_ids=[0])


def _fts_statistics_fields(payload):
    """Read only the varint/bytes fields used in native FTS test payloads.

    This test-only reader avoids a protobuf runtime dependency. It is not a
    Python API or a general decoder for application use.
    """
    fields = collections.defaultdict(list)
    offset = 0

    def varint():
        nonlocal offset
        value = 0
        for shift in range(0, 70, 7):
            byte = payload[offset]
            offset += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value
        raise AssertionError("invalid test payload varint")

    while offset < len(payload):
        key = varint()
        field, wire = key >> 3, key & 7
        if wire == 0:
            value = varint()
        else:
            assert wire == 2, f"unexpected test payload wire type {wire}"
            size = varint()
            value = payload[offset : offset + size]
            offset += size
            assert len(value) == size
        fields[field].append(value)
    return fields


@pytest.fixture
def fts_statistics_dataset(tmp_path):
    chunks = [
        ["common apple apple", "common banana", "common apple banana", "common plain"],
        ["common banana banana banana", "common plain"],
        [
            "common kiwi apple",
            "common apple banana",
            "common plain plain plain plain",
            "common banana",
            "common apple banana",
        ],
    ]
    ds = lance.write_dataset(pa.table({"text": chunks[0]}), tmp_path)
    ds.create_scalar_index(
        "text",
        "INVERTED",
        name="text_idx",
        base_tokenizer="simple",
        lower_case=True,
        stem=True,
        remove_stop_words=False,
    )
    for texts in chunks[1:]:
        ds = lance.write_dataset(pa.table({"text": texts}), tmp_path, mode="append")
        ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=0)
    assert len(ds.describe_indices()[0].segments) == 3
    return ds


@pytest.mark.parametrize("operator", [FullTextOperator.AND, FullTextOperator.OR])
def test_fts_global_statistics(fts_statistics_dataset, operator):
    ds = fts_statistics_dataset
    query = MatchQuery(
        "COMMON Apple apple BANANA kiwi absentword", "text", operator=operator
    )
    payload = ds.fts_global_statistics(query, index_name="text_idx")
    assert isinstance(payload, bytes)
    assert payload == ds.fts_global_statistics(query)
    assert payload == ds.fts_global_statistics(query, index_name="text_idx")
    message = _fts_statistics_fields(payload)
    assert message[1] == [1]  # Native V1.
    assert message[2] == [ds.version]
    terms = [term.decode() for term in message[3]]
    assert terms == ["absentword", "appl", "banana", "common", "kiwi"]
    (corpus_bytes,) = message[4]
    corpus = _fts_statistics_fields(corpus_bytes)
    assert corpus[1] == [b"text_idx"]
    assert corpus[2] == [b"text"]
    assert corpus[3] == [1]  # Row granularity.
    assert corpus[4] == [1]  # Document counts, not vocabulary size.
    assert len(corpus[5]) == 3
    assert set(corpus[5]) == {
        uuid.UUID(segment.uuid).bytes for segment in ds.describe_indices()[0].segments
    }
    assert corpus[6] == [11]
    assert corpus[7] == [32]
    frequencies = {}
    for item in corpus[8]:
        item = _fts_statistics_fields(item)
        term = terms[item[1][0]]
        assert term not in frequencies
        frequencies[term] = item[2][0]
    assert frequencies == {
        "absentword": 0,
        "appl": 5,
        "banana": 6,
        "common": 11,
        "kiwi": 1,
    }
    (leaf_bytes,) = message[5]
    leaf = _fts_statistics_fields(leaf_bytes)
    assert leaf[5] == [1]  # Exact query groups were not lost to expansion.
    tokens = [_fts_statistics_fields(token) for token in leaf[4]]
    assert [(terms[token[1][0]], token[2][0]) for token in tokens] == [
        ("common", 0),
        ("appl", 1),
        ("appl", 2),
        ("banana", 3),
        ("kiwi", 4),
        ("absentword", 5),
    ]

    # Appending matching rows changes the snapshot, not the indexed corpus.
    latest = lance.write_dataset(
        pa.table({"text": ["apple kiwi absentword"] * 3}), ds.uri, mode="append"
    )
    after = _fts_statistics_fields(
        latest.fts_global_statistics(query, index_name="text_idx")
    )
    assert after[2] == [latest.version]
    assert after[4] == message[4]
    assert after[5] == message[5]


def test_fts_global_statistics_bytes_ownership(tmp_path):
    ds = lance.write_dataset(pa.table({"text": ["apple apple", "banana"]}), tmp_path)
    ds.create_scalar_index("text", "INVERTED", name="text_idx")
    query = MatchQuery("apple", "text")
    payload = ds.fts_global_statistics(query, index_name="text_idx")
    repeated = ds.fts_global_statistics(query, index_name="text_idx")
    reference = weakref.ref(ds)
    del ds
    gc.collect()
    assert reference() is None
    assert payload == repeated
    assert _fts_statistics_fields(payload)[1] == [1]


def test_fts_global_statistics_named_index(tmp_path):
    ds = create_named_fts_dataset(tmp_path)
    query = MatchQuery("hello", "text")
    raw = _fts_statistics_fields(ds.fts_global_statistics(query, index_name="raw_idx"))
    simple = _fts_statistics_fields(
        ds.fts_global_statistics(query, index_name="simple_idx")
    )
    raw_corpus = _fts_statistics_fields(raw[4][0])
    simple_corpus = _fts_statistics_fields(simple[4][0])
    assert raw_corpus[1] == [b"raw_idx"]
    assert simple_corpus[1] == [b"simple_idx"]
    assert _fts_statistics_fields(raw_corpus[8][0])[2] == [2]
    assert _fts_statistics_fields(simple_corpus[8][0])[2] == [4]


@pytest.mark.parametrize("index_name", ["", "missing_idx", "ngram_idx"])
def test_fts_global_statistics_invalid_index(tmp_path, index_name):
    ds = create_named_fts_dataset(tmp_path)
    ds.create_scalar_index("text", "NGRAM", name="ngram_idx", replace=False)
    with pytest.raises(ValueError, match=index_name or "empty"):
        ds.fts_global_statistics(MatchQuery("hello", "text"), index_name=index_name)


def test_fts_global_statistics_requires_query_object(fts_statistics_dataset):
    with pytest.raises(TypeError, match="FullTextQuery"):
        fts_statistics_dataset.fts_global_statistics("common")


def test_fts_global_statistics_releases_gil(tmp_path):
    # As in the fragment-statistics regression, a Python HTTP responder must
    # acquire the GIL during native I/O. The subprocess timeout detects a
    # deadlock; there is no assertion about how fast the export finishes.
    script = textwrap.dedent(
        """
        import re
        import sys
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from pathlib import Path

        import lance
        import pyarrow as pa
        from lance.query import MatchQuery

        local = lance.write_dataset(pa.table({"text": ["common apple"]}), sys.argv[1])
        local.create_scalar_index("text", "INVERTED", name="text_idx")
        # Index metadata is read from the manifest even with serialized_manifest.
        manifests = {
            f"/bucket/ds/_versions/{path.name}": path.read_bytes()
            for path in (Path(sys.argv[1]) / "_versions").glob("*.manifest")
        }
        assert manifests, "fixture must contain committed manifests"
        exporting = threading.Event()
        served = threading.Event()

        class IndexRead(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.partition("?")[0]
                if "/_indices/" in path:
                    if exporting.is_set():
                        served.set()
                    self.send_error(403, "GIL_PROGRESS")
                    return
                content = manifests.get(path)
                if content is None:
                    self.send_error(404)
                    return
                size = len(content)
                start, end = 0, size - 1
                byte_range = self.headers.get("Range")
                if byte_range:
                    match = re.fullmatch("bytes=([0-9]*)-([0-9]*)", byte_range)
                    if not match or not any(match.groups()):
                        self.send_error(416)
                        return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size - 1) if last else size - 1
                    else:
                        start = max(size - int(last), 0)
                    if start > end:
                        self.send_error(416)
                        return
                payload = content[start : end + 1]
                self.send_response(206 if byte_range else 200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Last-Modified", self.date_time_string(0))
                self.send_header("ETag", '"fixture-manifest"')
                self.send_header("Accept-Ranges", "bytes")
                if byte_range:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(payload)

            do_HEAD = do_GET

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), IndexRead)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            remote = lance.LanceDataset(
                "s3://bucket/ds", version=local.version,
                serialized_manifest=local._ds.serialized_manifest(),
                session=lance.Session(index_cache_size_bytes=0),
                storage_options={
                    "aws_access_key_id": "test", "aws_secret_access_key": "test",
                    "aws_region": "us-east-1", "allow_http": "true",
                    "aws_endpoint": f"http://127.0.0.1:{server.server_port}",
                    "client_max_retries": "0",
                },
            )
            exporting.set()
            try:
                remote.fts_global_statistics(
                    MatchQuery("common", "text"), index_name="text_idx"
                )
            except OSError:
                pass
            else:
                raise AssertionError("remote index read must fail")
            finally:
                exporting.clear()
            assert served.is_set(), "Python responder did not execute during native I/O"
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _checked_bm25(ds, query=None, **overrides):
    query = MatchQuery("common", "text") if query is None else query
    arguments = dict(
        index_name="text_idx",
        expected_snapshot_identity=ds.snapshot_identity,
    )
    if "statistics" not in overrides:
        arguments["statistics"] = ds.fts_global_statistics(query, index_name="text_idx")
    arguments.update(overrides)
    return ds.checked_indexed_bm25(query, **arguments)


def _merge_checked_bm25(ds, batches):
    rows = [row for batch in batches for row in batch.to_pylist()]
    if ds.has_stable_row_ids:
        addresses = ds.get_row_addresses([row["row_id"] for row in rows])
        assert addresses.null_count == 0
        for row, address in zip(rows, addresses.to_pylist()):
            row["address"] = address
        rows.sort(
            key=lambda row: (
                -row["score"],
                row["address"],
                row["segment_ordinal"],
                row["segment_rank"],
            )
        )
    else:
        rows.sort(
            key=lambda row: (-row["score"], row["segment_ordinal"], row["segment_rank"])
        )
    return rows


@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("merged_segment", [False, True])
def test_checked_bm25_ranking(tmp_path, stable, merged_segment):
    # > K+128 equal-score hits exercises native cutoff replay. Several
    # segments; native segment merge is also exercised without assuming its
    # partition count (the writer may consolidate small source partitions).
    data = pa.table({"id": range(560), "text": ["common apple"] * 560})
    ds = lance.write_dataset(
        data, tmp_path, max_rows_per_file=140, enable_stable_row_ids=stable
    )
    staged = [
        ds.create_index_uncommitted(
            "text",
            "INVERTED",
            name="text_idx",
            fragment_ids=[fragment.fragment_id],
            num_workers=1,
            remove_stop_words=False,
        )
        for fragment in ds.get_fragments()
    ]
    if merged_segment:
        staged = [*staged[:2], ds.merge_existing_index_segments(staged[2:])]
    ds = ds.commit_existing_index_segments("text_idx", "text", staged)
    # Exclude an indexed match and append an unindexed match. fast_search is
    # essential: the ordinary full-snapshot oracle would include the tail.
    ds.delete("id = 0")
    ds = lance.write_dataset(
        pa.table({"id": [560], "text": ["common apple"]}), tmp_path, mode="append"
    )
    query = MatchQuery("common", "text")
    checked = _checked_bm25(ds, query)
    order = checked.segment_order
    assert len(order) == len(staged)
    # Public descriptions preserve native committed metadata order.
    assert order == tuple(s.uuid for s in ds.describe_indices()[0].segments)
    uncapped = _merge_checked_bm25(ds, [checked.search_indexed_segments(order)])
    assert len(uncapped) == 559
    assert len({row["score"] for row in uncapped}) == 1
    if stable:
        ids = [row["row_id"] for row in uncapped]
        assert ids != ds.get_row_addresses(ids).to_pylist()
    layouts = [[order], [order[::2], order[1::2]], [(u,) for u in reversed(order)]]
    for k in (1, 3, 10):
        native = ds.to_table(
            columns=["_score"],
            with_row_id=True,
            fast_search=True,
            limit=k,
            full_text_query={"query": query, "index_name": "text_idx"},
        )
        assert [row["row_id"] for row in uncapped[:k]] == native["_rowid"].to_pylist()
        assert [row["score"] for row in uncapped[:k]] == native["_score"].to_pylist()
        for assignments in layouts:
            batches = [
                checked.search_indexed_segments(group, segment_limit=k)
                for group in assignments
            ]
            merged = _merge_checked_bm25(ds, batches)
            assert [row["row_id"] for row in merged[:k]] == native["_rowid"].to_pylist()
            assert [row["score"] for row in merged[:k]] == native["_score"].to_pylist()
    bounded = checked.search_indexed_segments(order, segment_limit=3)
    assert bounded.num_rows == 3 * len(order)  # No worker-wide top-k.
    insufficient = _merge_checked_bm25(
        ds, [checked.search_indexed_segments(order, segment_limit=1)]
    )
    assert [r["row_id"] for r in insufficient[:3]] != [
        r["row_id"] for r in uncapped[:3]
    ]


@pytest.mark.parametrize("operator", [FullTextOperator.AND, FullTextOperator.OR])
@pytest.mark.parametrize("terms", ["apple apple banana", "apple absentword", "common"])
def test_checked_bm25_global_scores(fts_statistics_dataset, operator, terms):
    ds = fts_statistics_dataset
    query = MatchQuery(terms, "text", operator=operator)
    checked = _checked_bm25(ds, query)
    order = checked.segment_order
    for limit in (None, 0, 1, 5):
        batches = [
            checked.search_indexed_segments(group, segment_limit=limit)
            for group in (order[::2], order[1::2])
        ]
        merged = _merge_checked_bm25(ds, batches)
        native = ds.to_table(
            columns=["_score"],
            with_row_id=True,
            fast_search=True,
            limit=limit,
            full_text_query={"query": query, "index_name": "text_idx"},
        )
        expected_count = native.num_rows
        assert [r["row_id"] for r in merged[:expected_count]] == native[
            "_rowid"
        ].to_pylist()
        assert [r["score"] for r in merged[:expected_count]] == native[
            "_score"
        ].to_pylist()
        if limit is None:
            assert len(merged) == expected_count


def test_checked_bm25_assignments_and_schema(fts_statistics_dataset):
    ds = fts_statistics_dataset
    checked = _checked_bm25(ds)
    order = checked.segment_order
    all_rows = checked.search_indexed_segments(order)
    reversed_rows = checked.search_indexed_segments(list(reversed(order)))
    assert all_rows.equals(reversed_rows, check_metadata=True)
    assert checked.search_indexed_segments([order[0].upper()]).equals(
        checked.search_indexed_segments([order[0]]), check_metadata=True
    )
    assert all_rows.schema.remove_metadata() == pa.schema(
        [
            pa.field("row_id", pa.uint64(), nullable=False),
            pa.field("score", pa.float32(), nullable=False),
            pa.field("segment_uuid", pa.string(), nullable=False),
            pa.field("segment_ordinal", pa.uint64(), nullable=False),
            pa.field("segment_rank", pa.uint64(), nullable=False),
        ]
    )
    expected_metadata = {
        b"lance.fts.contract": b"checked-indexed-match-v1",
        b"lance.fts.snapshot_identity": ds.snapshot_identity.encode(),
        b"lance.fts.dataset_version": str(ds.version).encode(),
        b"lance.fts.index_name": b"text_idx",
        b"lance.fts.column": b"text",
        b"lance.fts.row_id_mode": b"physical",
        b"lance.fts.coordinate_domain": b"row_id",
        b"lance.fts.score_domain": b"bm25",
        b"lance.fts.granularity": b"row",
        b"lance.fts.rank_policy": b"segment_ordinal_rank",
        b"lance.fts.segment_limit": b"null",
    }
    assert all_rows.schema.metadata == expected_metadata
    for ordinal, segment in enumerate(order):
        single = checked.search_indexed_segments([uuid.UUID(segment)])
        assert set(single["segment_ordinal"].to_pylist()) == {ordinal}
        assert set(single["segment_uuid"].to_pylist()) == {segment}
        assert single["segment_rank"].to_pylist() == list(range(single.num_rows))
    empty = checked.search_indexed_segments([])
    assert empty.num_rows == 0
    assert empty.schema.equals(all_rows.schema, check_metadata=True)
    zero = checked.search_indexed_segments(order, segment_limit=0)
    assert zero.num_rows == 0
    assert zero.schema.remove_metadata() == all_rows.schema.remove_metadata()
    assert zero.schema.metadata == {
        **expected_metadata,
        b"lance.fts.segment_limit": b"0",
    }
    for limit in (None, 0):
        for assignment in (
            [order[0], uuid.UUID(order[0])],
            [order[0], str(uuid.uuid4())],
        ):
            with pytest.raises(ValueError, match="assigned FTS segment"):
                checked.search_indexed_segments(assignment, segment_limit=limit)
    with pytest.raises(ValueError, match="UUID"):
        checked.search_indexed_segments(["broken"])
    for assignment in (order[0], [1], None, iter(order)):
        with pytest.raises(TypeError):
            checked.search_indexed_segments(assignment)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, all_rows.schema) as writer:
        writer.write_batch(all_rows)
    restored = pa.ipc.open_stream(sink.getvalue()).read_next_batch()
    assert restored.equals(all_rows, check_metadata=True)


@pytest.mark.parametrize(
    "value,error",
    [
        (True, TypeError),
        (1.5, TypeError),
        ("1", TypeError),
        (-1, OverflowError),
        (1 << 100, OverflowError),
    ],
)
def test_checked_bm25_numeric_arguments(fts_statistics_dataset, value, error):
    ds = fts_statistics_dataset
    with pytest.raises(error):
        _checked_bm25(ds, max_import_bytes=value)
    checked = _checked_bm25(ds)
    with pytest.raises(error):
        checked.search_indexed_segments([], segment_limit=value)
    with pytest.raises(error):
        checked._inner.search_indexed_segments([], segment_limit=value)
    with pytest.raises(error):
        ds._ds.checked_indexed_bm25(
            MatchQuery("common", "text").inner,
            index_name="text_idx",
            statistics=ds.fts_global_statistics(MatchQuery("common", "text")),
            expected_snapshot_identity=ds.snapshot_identity,
            max_import_bytes=value,
        )


@pytest.mark.parametrize(
    "override,error,match",
    [
        ({"statistics": b"\x80"}, ValueError, "decode"),
        ({"max_import_bytes": 1}, ValueError, "max_import_bytes"),
        ({"max_import_bytes": 0}, ValueError, "positive"),
        ({"max_import_bytes": None}, TypeError, "integer"),
        ({"statistics": bytearray()}, TypeError, "bytes"),
        ({"statistics": "bad"}, TypeError, "bytes"),
        ({"index_name": ""}, ValueError, "empty"),
        ({"index_name": 1}, TypeError, "str"),
        ({"index_name": "missing"}, ValueError, "index"),
        ({"expected_snapshot_identity": "broken"}, ValueError, "invalid"),
        ({"expected_snapshot_identity": "v1:" + "0" * 64}, ValueError, "mismatch"),
        ({"expected_snapshot_identity": None}, TypeError, "str"),
    ],
)
def test_checked_bm25_import_errors(fts_statistics_dataset, override, error, match):
    with pytest.raises(error, match=match):
        _checked_bm25(fts_statistics_dataset, **override)


@pytest.mark.parametrize(
    "query",
    [
        PhraseQuery("common apple", "text"),
        MatchQuery("common", "text", fuzziness=None),
        MatchQuery("common", "text", fuzziness=1),
        MatchQuery("common", "text", prefix_length=1),
        MatchQuery("common", "text", last_as_prefix=True),
        MatchQuery("common", "text", boost=2.0),
        MatchQuery(
            "common", "text", document_granularity=DocumentGranularity.LIST_ELEMENT
        ),
        MatchQuery("common", "text") | MatchQuery("apple", "text"),
    ],
)
def test_checked_bm25_unsupported_profile(fts_statistics_dataset, query):
    ds = fts_statistics_dataset
    payload = ds.fts_global_statistics(
        MatchQuery("common", "text"), index_name="text_idx"
    )
    with pytest.raises(NotImplementedError):
        _checked_bm25(ds, query, statistics=payload)


def test_checked_bm25_trusted_query_association(fts_statistics_dataset):
    ds = fts_statistics_dataset
    producer = MatchQuery("apple", "text")
    payload = ds.fts_global_statistics(producer, index_name="text_idx")
    trusted = _checked_bm25(ds, producer, statistics=payload)
    # V1 cannot authenticate the original query text. Importing another exact
    # Match query may succeed and reconstruct the producer's payload tokens.
    mispaired = _checked_bm25(ds, MatchQuery("banana", "text"), statistics=payload)
    assert trusted.search_indexed_segments(trusted.segment_order).equals(
        mispaired.search_indexed_segments(mispaired.segment_order), check_metadata=True
    )
    with pytest.raises(TypeError, match="FullTextQuery"):
        ds.checked_indexed_bm25(
            "apple",
            index_name="text_idx",
            statistics=payload,
            expected_snapshot_identity=ds.snapshot_identity,
        )


def test_checked_bm25_no_snapshot_identity():
    fixture = Path(__file__).resolve().parents[3] / "test_data/v0.5.9/no_fragments"
    ds = lance.dataset(fixture)
    assert ds.snapshot_identity is None
    with pytest.raises(ValueError, match="no immutable snapshot identity"):
        ds.checked_indexed_bm25(
            MatchQuery("apple", "text"),
            index_name="text_idx",
            statistics=b"",
            expected_snapshot_identity="v1:" + "0" * 64,
        )


def test_checked_bm25_wrong_and_replaced_index(tmp_path):
    ds = create_named_fts_dataset(tmp_path)
    query = MatchQuery("hello", "text")
    payload = ds.fts_global_statistics(query, index_name="raw_idx")
    checked = ds.checked_indexed_bm25(
        query,
        index_name="raw_idx",
        statistics=payload,
        expected_snapshot_identity=ds.snapshot_identity,
    )
    with pytest.raises(ValueError):
        ds.checked_indexed_bm25(
            query,
            index_name="simple_idx",
            statistics=payload,
            expected_snapshot_identity=ds.snapshot_identity,
        )
    foreign = (
        next(d for d in ds.describe_indices() if d.name == "simple_idx")
        .segments[0]
        .uuid
    )
    with pytest.raises(ValueError, match="validated corpus"):
        checked.search_indexed_segments([foreign], segment_limit=0)
    old_order = checked.segment_order
    before = checked.search_indexed_segments(old_order)
    ds.create_scalar_index("text", "INVERTED", name="raw_idx", replace=True)
    replaced = ds.fts_global_statistics(query, index_name="raw_idx")
    new = ds.checked_indexed_bm25(
        query,
        index_name="raw_idx",
        statistics=replaced,
        expected_snapshot_identity=ds.snapshot_identity,
    )
    assert not set(old_order) & set(new.segment_order)
    with pytest.raises(ValueError, match="validated corpus"):
        new.search_indexed_segments(old_order, segment_limit=0)
    with pytest.raises(ValueError):
        ds.checked_indexed_bm25(
            query,
            index_name="raw_idx",
            statistics=payload,
            expected_snapshot_identity=ds.snapshot_identity,
        )
    # Bypass ONLY the earlier numeric-version check in this test-private wire
    # mutation to exercise the independently checked committed UUID set.
    assert payload[:3] == b"\x08\x01\x10" and payload[3] < 128 and ds.version < 128
    changed_version = payload[:3] + bytes([ds.version]) + payload[4:]
    with pytest.raises(ValueError, match="segment"):
        ds.checked_indexed_bm25(
            query,
            index_name="raw_idx",
            statistics=changed_version,
            expected_snapshot_identity=ds.snapshot_identity,
        )
    assert checked.search_indexed_segments(old_order).equals(
        before, check_metadata=True
    )


@pytest.mark.parametrize("stable", [False, True])
def test_checked_bm25_ownership_and_materialization(tmp_path, stable):
    ds = lance.write_dataset(
        pa.table({"id": range(6), "text": ["common"] * 6}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable,
    )
    deleted_id = ds.to_table(filter="id = 2", with_row_id=True)["_rowid"].to_pylist()[0]
    ds.delete("id = 2")
    ds.create_scalar_index("text", "INVERTED", name="text_idx")
    pinned = lance.dataset(tmp_path, version=ds.version)
    query = MatchQuery("common", "text")
    payload = ds.fts_global_statistics(query, index_name="text_idx")
    checked = ds.checked_indexed_bm25(
        query,
        index_name="text_idx",
        statistics=payload,
        expected_snapshot_identity=ds.snapshot_identity,
    )
    reference = weakref.ref(ds)
    # checkout_latest mutates the original wrapper; the native context must not
    # follow it. checkout_version returns a separate wrapper on this revision.
    latest = lance.write_dataset(
        pa.table({"id": [6], "text": ["tail"]}), tmp_path, mode="append"
    )
    ds.checkout_latest()
    assert ds.version == latest.version != pinned.version
    assert (
        ds.checkout_version(pinned.version).snapshot_identity
        == checked.snapshot_identity
    )
    del ds, query, payload, latest
    gc.collect()
    assert reference() is None
    batch = checked.search_indexed_segments(checked.segment_order)
    assert batch.equals(
        checked.search_indexed_segments(checked.segment_order), check_metadata=True
    )
    assert batch.schema.metadata[b"lance.fts.row_id_mode"] == (
        b"stable" if stable else b"physical"
    )
    assert batch.schema.metadata[b"lance.fts.rank_policy"] == (
        b"score_rowaddr" if stable else b"segment_ordinal_rank"
    )
    with pytest.raises(TypeError):
        CheckedIndexedBm25()
    with pytest.raises(TypeError, match="process-local"):
        pickle.dumps(checked)
    with pytest.raises(TypeError, match="process-local"):
        pickle.dumps(checked._inner)
    for attr, value in (
        ("snapshot_identity", "bad"),
        ("segment_order", ()),
        ("_inner", None),
    ):
        with pytest.raises(AttributeError):
            setattr(checked, attr, value)
    with pytest.raises(AttributeError):
        del checked._inner
    del checked
    gc.collect()
    # Arrow buffers own their data, even after the context has been destroyed.
    ids = batch["row_id"].to_pylist()
    requested = [ids[-1], ids[0], ids[-1]]
    rows = pinned.take_row_ids(
        requested, columns=["_rowid", "id"], missing_row_policy="error"
    )
    assert rows["_rowid"].to_pylist() == requested
    assert rows["id"].to_pylist()[0] == rows["id"].to_pylist()[2]
    all_rows = pinned.take_row_ids(
        batch["row_id"], columns=["_rowid", "id"], missing_row_policy="error"
    )
    assert all_rows["_rowid"].to_pylist() == ids
    assert len(batch["score"]) == all_rows.num_rows == 5
    address = pinned.get_row_addresses(requested)
    assert address.null_count == 0
    physical = pinned.take_row_addrs(address, columns=["id"])
    assert physical["id"].to_pylist() == rows["id"].to_pylist()
    with pytest.raises(ValueError):
        pinned.take_row_ids([2**64 - 2], missing_row_policy="error")
    with pytest.raises(ValueError):
        pinned.take_row_ids([deleted_id], missing_row_policy="error")
    expected = batch.to_pydict()
    del pinned
    gc.collect()
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    restored = pa.ipc.open_stream(sink.getvalue()).read_next_batch()
    assert restored.to_pydict() == expected
    assert restored.schema.equals(batch.schema, check_metadata=True)


def test_checked_bm25_concurrent_context(fts_statistics_dataset):
    checked = _checked_bm25(fts_statistics_dataset)
    groups = [checked.segment_order[::2], checked.segment_order[1::2]]
    expected = [checked.search_indexed_segments(group) for group in groups]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(checked.search_indexed_segments, group)
            for group in groups * 2
        ]
        actual = [future.result(timeout=30) for future in futures]
    for i, batch in enumerate(actual):
        assert batch.equals(expected[i % 2], check_metadata=True)
    assert actual[0] is not actual[2]


def test_checked_bm25_assigned_payload_isolation(fts_statistics_dataset, tmp_path):
    source = fts_statistics_dataset
    query = MatchQuery("common", "text")
    payload = source.fts_global_statistics(query, index_name="text_idx")
    worker = lance.dataset(
        source.uri,
        version=source.version,
        session=lance.Session(index_cache_size_bytes=0),
    )
    checked = _checked_bm25(worker, query, statistics=payload)
    assigned, *unassigned = checked.segment_order
    root = Path(source.uri) / "_indices"
    for segment in unassigned:
        shutil.move(root / segment, tmp_path / (segment + "-hidden"))
    # Metadata discovery may access the corpus; postings for unassigned UUIDs
    # must not be required. Missing selected postings must still surface.
    assert checked.search_indexed_segments([assigned]).num_rows > 0
    shutil.move(root / assigned, tmp_path / (assigned + "-hidden"))
    with pytest.raises(ValueError, match="position 1"):
        checked.search_indexed_segments([assigned, str(uuid.uuid4())])
    assert checked.search_indexed_segments([assigned], segment_limit=0).num_rows == 0
    with pytest.raises((OSError, ValueError), match=assigned):
        checked.search_indexed_segments([assigned])


def test_checked_bm25_payload_version(fts_statistics_dataset):
    ds = fts_statistics_dataset
    payload = ds.fts_global_statistics(
        MatchQuery("common", "text"), index_name="text_idx"
    )
    assert payload[:2] == b"\x08\x01"  # Test-private V1 field; not a public codec.
    with pytest.raises(NotImplementedError, match="version"):
        _checked_bm25(ds, statistics=b"\x08\x02" + payload[2:])
    with pytest.raises(ValueError):
        _checked_bm25(
            ds, MatchQuery("common", "text", json_path=""), statistics=payload
        )


@pytest.mark.parametrize("stable", [False, True])
def test_checked_bm25_native_partition_prefixes(tmp_path, stable):
    # A small index-specific build budget forces multiple native partitions;
    # it does not change the protected launcher's resource configuration.
    texts = [
        "common " + " ".join(f"term{doc}x{i}" for i in range(1024)) for doc in range(32)
    ]
    ds = lance.write_dataset(
        pa.table({"text": texts}), tmp_path, enable_stable_row_ids=stable
    )
    ds.create_scalar_index(
        "text",
        "INVERTED",
        name="text_idx",
        memory_limit=1,
        num_workers=1,
        stem=False,
        remove_stop_words=False,
    )
    checked = _checked_bm25(ds)
    (segment,) = checked.segment_order
    files = list((tmp_path / "_indices" / segment).glob("part_*_docs.lance"))
    assert len(files) > 1, "fixture must contain multiple native partitions"
    uncapped = _merge_checked_bm25(ds, [checked.search_indexed_segments([segment])])
    assert len(uncapped) == 32
    for k in (1, 3, 5):
        batch = checked.search_indexed_segments([segment], segment_limit=k)
        rows = _merge_checked_bm25(ds, [batch])
        native = ds.to_table(
            columns=["_score"],
            with_row_id=True,
            fast_search=True,
            limit=k,
            full_text_query={
                "query": MatchQuery("common", "text"),
                "index_name": "text_idx",
            },
        )
        assert [r["row_id"] for r in rows] == native["_rowid"].to_pylist()
        assert [r["score"] for r in rows] == native["_score"].to_pylist()
        assert [r["row_id"] for r in rows] == [r["row_id"] for r in uncapped[:k]]


def test_checked_bm25_replay_sensitive_ties(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(640), "text": ["common apple"] * 640}),
        tmp_path,
        max_rows_per_file=160,
        enable_stable_row_ids=True,
    )
    staged = [
        ds.create_index_uncommitted(
            "text",
            "INVERTED",
            name="text_idx",
            fragment_ids=[fragment.fragment_id],
            num_workers=1,
            remove_stop_words=False,
        )
        for fragment in ds.get_fragments()
    ]
    assert len(staged) == 4
    # Native merge appends source docs in order. Verify the resulting physical
    # layout below rather than assuming input order alone creates the fixture.
    merged = ds.merge_existing_index_segments([staged[1], staged[0]])
    ds = ds.commit_existing_index_segments(
        "text_idx", "text", [staged[2], merged, staged[3]]
    )
    checked = _checked_bm25(ds)
    order = checked.segment_order
    assert len(order) == 3
    segment = str(merged.uuid)
    assert segment in order
    docs_files = list((tmp_path / "_indices" / segment).glob("part_*_docs.lance"))
    assert len(docs_files) == 1, "fixture requires one known posting-doc order"
    stored = (
        LanceFileReader(str(docs_files[0]), columns=["_rowaddr", "_num_tokens"])
        .read_all()
        .to_table()
    )
    posting_addresses = stored["_rowaddr"].to_pylist()
    assert len(posting_addresses) == len(set(posting_addresses)) == 320
    assert set(stored["_num_tokens"].to_pylist()) == {2}
    address_order = sorted(posting_addresses)
    assert posting_addresses != address_order
    assert posting_addresses.index(address_order[0]) >= 160
    uncapped_segment = checked.search_indexed_segments([segment])
    assert uncapped_segment.num_rows == 320
    assert len(set(uncapped_segment["score"].to_pylist())) == 1
    assert ds.get_row_addresses(uncapped_segment["row_id"]).to_pylist() == address_order
    uncapped_global = _merge_checked_bm25(ds, [checked.search_indexed_segments(order)])
    assert len(uncapped_global) == 640
    assert len({row["score"] for row in uncapped_global}) == 1
    for k in (1, 3, 10):
        assert len(posting_addresses) > k + 128
        # Negative control: even reranking the widened posting-doc prefix loses
        # required low-address winners. Native completion must retrieve beyond it.
        initial = posting_addresses[: k + 128]
        assert not set(address_order[:k]) & set(initial)
        assert sorted(initial)[:k] != address_order[:k]
        finite = checked.search_indexed_segments([segment], segment_limit=k)
        assert finite.to_pydict() == uncapped_segment.slice(0, k).to_pydict()
        assert ds.get_row_addresses(finite["row_id"]).to_pylist() == address_order[:k]
        native = ds.to_table(
            columns=["_score"],
            with_row_id=True,
            fast_search=True,
            limit=k,
            full_text_query={
                "query": MatchQuery("common", "text"),
                "index_name": "text_idx",
            },
        )
        for assignments in (
            [order],
            [order[::2], order[1::2]],
            [(u,) for u in reversed(order)],
        ):
            rows = _merge_checked_bm25(
                ds,
                [
                    checked.search_indexed_segments(group, segment_limit=k)
                    for group in assignments
                ],
            )[:k]
            assert [r["row_id"] for r in rows] == native["_rowid"].to_pylist()
            assert [r["score"] for r in rows] == native["_score"].to_pylist()
            assert [r["row_id"] for r in rows] == [
                r["row_id"] for r in uncapped_global[:k]
            ]
            materialized = ds.take_row_ids(
                [r["row_id"] for r in rows],
                columns=["_rowid", "id"],
                missing_row_policy="error",
            )
            assert materialized["_rowid"].to_pylist() == native["_rowid"].to_pylist()
            assert materialized["id"].to_pylist() == list(range(k))


def test_checked_bm25_stable_address_ties(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(420), "text": ["common"] * 420}),
        tmp_path,
        max_rows_per_file=140,
        enable_stable_row_ids=True,
    )
    original = ds.get_fragments()
    ds.delete("id = 0")
    metrics = ds.optimize.compact_files(
        target_rows_per_fragment=140,
        materialize_deletions=True,
        materialize_deletions_threshold=0.0,
        excluded_fragment_ids=[fragment.fragment_id for fragment in original[1:]],
        num_threads=1,
    )
    assert metrics.fragments_removed == metrics.fragments_added == 1
    # Build current-format indices AFTER the rewrite; no legacy remap profile.
    staged = [
        ds.create_index_uncommitted(
            "text",
            "INVERTED",
            name="text_idx",
            fragment_ids=[fragment.fragment_id],
            num_workers=1,
            remove_stop_words=False,
        )
        for fragment in ds.get_fragments()
    ]
    ds = ds.commit_existing_index_segments("text_idx", "text", staged)
    checked = _checked_bm25(ds)
    rows = _merge_checked_bm25(
        ds, [checked.search_indexed_segments(checked.segment_order)]
    )
    ids = [row["row_id"] for row in rows]
    assert ids != sorted(ids), "fixture must invert logical-ID and address tie order"
    native = ds.to_table(
        columns=["_score"],
        with_row_id=True,
        fast_search=True,
        limit=3,
        full_text_query={
            "query": MatchQuery("common", "text"),
            "index_name": "text_idx",
        },
    )
    merged = _merge_checked_bm25(
        ds,
        [
            checked.search_indexed_segments(group, segment_limit=3)
            for group in (checked.segment_order[::2], checked.segment_order[1::2])
        ],
    )
    assert (
        [row["row_id"] for row in merged[:3]] == native["_rowid"].to_pylist() == ids[:3]
    )
    assert [row["score"] for row in merged[:3]] == native["_score"].to_pylist()
    assert ids[:3] != sorted(ids)[:3]


def test_checked_bm25_null_and_absent_terms(tmp_path):
    ds = lance.write_dataset(
        pa.table({"text": pa.array([None, "", "common", None], type=pa.string())}),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = build_distributed_fts_index(ds, "text", index_name="text_idx")
    checked = _checked_bm25(ds)
    assert checked.search_indexed_segments(checked.segment_order).num_rows == 1
    absent = _checked_bm25(ds, MatchQuery("absentword", "text"))
    empty = absent.search_indexed_segments(absent.segment_order)
    assert empty.num_rows == 0
    assert empty.schema.equals(
        absent.search_indexed_segments([]).schema, check_metadata=True
    )


@pytest.mark.parametrize("phase", ["import", "search"])
def test_checked_bm25_releases_gil(tmp_path, phase):
    # Python HTTP progress is necessary for native I/O to finish. A timeout is
    # only a deadlock guard, never a throughput assertion. Use P1's Range pattern.
    script = textwrap.dedent(
        """
        import re
        import sys
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from pathlib import Path, PureWindowsPath
        import lance
        import pyarrow as pa
        from lance.query import MatchQuery

        root = Path(sys.argv[1])
        phase = sys.argv[2]
        local = lance.write_dataset(pa.table({"text": ["common apple"]}), root)
        local.create_scalar_index("text", "INVERTED", name="text_idx")
        query = MatchQuery("common", "text")
        payload = local.fts_global_statistics(query, index_name="text_idx")
        def object_key(path, base):
            return "/bucket/ds/" + path.relative_to(base).as_posix()

        # Exercise the actual key helper with Windows paths on every platform.
        windows_root = PureWindowsPath("C:/fixture")
        nested = windows_root / "_indices" / "id" / "docs.lance"
        assert object_key(nested, windows_root) == "/bucket/ds/_indices/id/docs.lance"
        files = {object_key(path, root): path.read_bytes()
                 for path in root.rglob("*") if path.is_file()}
        active = threading.Event()
        served = []

        class Storage(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.partition("?")[0]
                if active.is_set():
                    served.append(path)
                if active.is_set() and phase == "search" and "/_indices/" in path:
                    self.send_error(403, "GIL_PROGRESS")
                    return
                content = files.get(path)
                if content is None:
                    self.send_error(404)
                    return
                size = len(content)
                start, end = 0, size - 1
                byte_range = self.headers.get("Range")
                if byte_range:
                    match = re.fullmatch("bytes=([0-9]*)-([0-9]*)", byte_range)
                    if not match or not any(match.groups()):
                        self.send_error(416)
                        return
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        end = min(int(last), size - 1) if last else size - 1
                    else:
                        start = max(size - int(last), 0)
                    if start > end:
                        self.send_error(416)
                        return
                part = content[start:end + 1]
                self.send_response(206 if byte_range else 200)
                self.send_header("Content-Length", str(len(part)))
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Last-Modified", self.date_time_string(0))
                self.send_header("ETag", '"fixture"')
                self.send_header("Accept-Ranges", "bytes")
                if byte_range:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(part)

            do_HEAD = do_GET

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Storage)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            remote = lance.LanceDataset(
                "s3://bucket/ds", version=local.version,
                serialized_manifest=local._ds.serialized_manifest(),
                session=lance.Session(index_cache_size_bytes=0),
                storage_options={"aws_access_key_id": "test",
                                 "aws_secret_access_key": "test",
                                 "aws_region": "us-east-1", "allow_http": "true",
                                 "aws_endpoint": f"http://127.0.0.1:{server.server_port}",
                                 "client_max_retries": "0"},
            )
            if phase == "import":
                active.set()
            checked = remote.checked_indexed_bm25(
                query, index_name="text_idx", statistics=payload,
                expected_snapshot_identity=remote.snapshot_identity,
            )
            if phase == "search":
                active.set()
                try:
                    checked.search_indexed_segments(checked.segment_order)
                except OSError:
                    pass
                else:
                    raise AssertionError("assigned payload failure must propagate")
            active.clear()
            assert served, "no Python HTTP progress during native call"
            if phase == "search":
                assert any("/_indices/" in path for path in served)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), phase],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_create_inverted_index_progress_callback_error_on_last_start_aborts_build(
    tmp_path,
):
    # The last stage starts right before the commit, so the build must wait
    # for the callback instead of racing it to the commit.
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=75
    )
    progress_recorder = ProgressRecorder(fail_on_tag="start:write_metadata")

    with pytest.raises(RuntimeError, match="progress callback failure"):
        ds.create_scalar_index(
            column="text",
            index_type="INVERTED",
            remove_stop_words=False,
            progress_callback=progress_recorder,
        )

    tags = progress_event_tags(progress_recorder.events)
    assert tags[-1] == "start:write_metadata"
    assert lance.dataset(ds.uri).describe_indices() == []


def test_create_inverted_index_progress_callback_error_after_completion_is_ignored(
    tmp_path,
):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=75
    )
    progress_recorder = ProgressRecorder(fail_on_tag="complete:write_metadata")

    ds.create_scalar_index(
        column="text",
        index_type="INVERTED",
        remove_stop_words=False,
        progress_callback=progress_recorder,
    )

    tags = progress_event_tags(progress_recorder.events)
    assert tags[-1] == "complete:write_metadata"
    assert_progress_memory(progress_recorder.events)
    assert any(idx.index_type == "Inverted" for idx in ds.describe_indices())


def test_index_combination(tmp_path):
    # This test regresses a bug in the index combination logic.

    colors = ["red", "green", "blue"]
    digits = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    data = [{"color": colors[i % 3], "digit": digits[i % 10]} for i in range(30000)]

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("color", index_type="BTREE")
    ds.create_scalar_index("digit", index_type="BTREE")

    assert ds.count_rows("color = 'green' or digit <> 9") == 28000


def test_temporal_index(tmp_path):
    # Timestamps
    now = datetime.now()
    today = date.today()
    table = pa.Table.from_pydict(
        {
            "ts": [now - timedelta(days=i) for i in range(100)],
            "date": [today - timedelta(days=i) for i in range(100)],
            "time": pa.array([i for i in range(100)], type=pa.time32("s")),
            "id": [i for i in range(100)],
        }
    )
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("ts", index_type="BTREE")
    dataset.create_scalar_index("date", index_type="BTREE")
    dataset.create_scalar_index("time", index_type="BTREE")

    # Timestamp
    half_now = now - timedelta(days=50)
    scanner = dataset.scanner(filter=f"ts > timestamp '{half_now}'", scan_in_order=True)
    assert re.search(
        r"^.*ScalarIndexQuery: query=\[ts > .*\]@ts_idx.*$",
        scanner.explain_plan(True),
        re.MULTILINE,
    )
    assert scanner.to_table() == table.slice(0, 50)

    # Date
    half_toady = today - timedelta(days=50)
    scanner = dataset.scanner(filter=f"date > date '{half_toady}'", scan_in_order=True)
    assert re.search(
        r"^.*ScalarIndexQuery: query=\[date > .*\]@date_idx.*$",
        scanner.explain_plan(True),
        re.MULTILINE,
    )
    assert scanner.to_table() == table.slice(0, 50)


def test_indexed_vector_scan(indexed_dataset: lance.LanceDataset, data_table: pa.Table):
    # We query for row 25 but our prefilter only
    # considers row 50 so we should get row 50
    query_vec = data_table["vector"][25].as_py()
    sample_meta = data_table["meta"][50]
    expected_price = data_table["price"][50]

    def check_result(table: pa.Table):
        assert table.num_rows == 1
        assert table.num_columns == 2

        actual_price = table["price"][0]
        assert actual_price == expected_price

    scanner = indexed_dataset.scanner(
        nearest={"column": "vector", "q": query_vec, "k": 5, "nprobes": 4},
        columns=["price"],
        prefilter=True,
        filter=f"meta='{sample_meta}'",
    )

    assert "ScalarIndexQuery" in scanner.analyze_plan()

    check_result(scanner.to_table())

    scanner = indexed_dataset.scanner(
        nearest={"column": "vector", "q": query_vec, "k": 5, "nprobes": 4},
        columns=["price"],
        prefilter=True,
        filter=f"price >= 0 AND meta='{sample_meta}'",
    )

    assert (
        f"ScalarIndexQuery: query=[meta = {sample_meta}]@meta_idx"
        in scanner.explain_plan()
    )

    check_result(scanner.to_table())


def test_partly_indexed_prefiltered_search(tmp_path):
    # Regresses a case where the vector index is ahead of a scalar index.  The scalar
    # index wants to be used as a prefilter but we have to make sure to scan the
    # unindexed fragments and feed those into the prefilter

    # Create initial dataset
    table = pa.table(
        {
            "vec": pa.array([[i, i] for i in range(1000)], pa.list_(pa.float32(), 2)),
            "text": ["book" for _ in range(1000)],
            "id": range(1000),
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    ds = ds.create_index(
        "vec",
        index_type="IVF_PQ",
        num_partitions=4,
        num_sub_vectors=2,
    )
    ds.create_scalar_index("id", "BTREE")
    ds.create_scalar_index("text", index_type="INVERTED", with_position=False)

    def make_vec_search(ds):
        return ds.scanner(
            nearest={"column": "vec", "q": [5, 5], "k": 1000},
            prefilter=True,
            filter="id in (5, 10, 15, 20, 25, 30)",
        )

    def make_fts_search(ds):
        return ds.scanner(
            full_text_query="book",
            prefilter=True,
            filter="id in (5, 10, 15, 20, 25, 30)",
        )

    # Sanity test, no new data, should get 6 results
    plan = make_vec_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "KNNVectorDistance" not in plan
    assert "num_fragments" not in plan  # no scan; the take prints as LanceRead
    assert make_vec_search(ds).to_table().num_rows == 6

    plan = make_fts_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "KNNVectorDistance" not in plan
    assert "num_fragments" not in plan  # no scan; the take prints as LanceRead
    assert make_fts_search(ds).to_table().num_rows == 6

    # Add new data (including 6 more results)
    ds.insert(table)

    # Basic ann combined search, should get 12 results
    plan = make_vec_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "MaterializeIndex" not in plan
    assert "KNNVectorDistance" in plan
    assert "LanceScan" in plan
    assert make_vec_search(ds).to_table().num_rows == 12

    plan = make_fts_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "MaterializeIndex" not in plan
    assert "FlatMatchQuery" in plan
    # Flat FTS now reads via FilteredReadExec (prints as `LanceRead`) so the
    # BTree on `id` pushes into the unindexed-fragment scan too.
    assert "LanceRead" in plan
    assert "LanceScan" not in plan
    assert make_fts_search(ds).to_table().num_rows == 12

    # Update vector index but NOT scalar index
    ds.optimize.optimize_indices(index_names=["vec_idx", "text_idx"])

    # Ann search but with combined prefilter, should get 12 results
    plan = make_vec_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "LanceRead" in plan
    assert "KNNVectorDistance" not in plan
    assert "LanceScan" not in plan
    assert make_vec_search(ds).to_table().num_rows == 12

    plan = make_fts_search(ds).explain_plan()
    assert "ScalarIndexQuery" in plan
    assert "LanceRead" in plan
    assert "FlatMatchQuery" not in plan
    assert "LanceScan" not in plan
    assert make_fts_search(ds).to_table().num_rows == 12


# Post filtering does not use scalar indices.  This test merely confirms
# that post filtering is still being applied even if the query could be
# satisfied with scalar indices
def test_indexed_vector_scan_postfilter(
    indexed_dataset: lance.LanceDataset, data_table: pa.Table
):
    query_vec = data_table["vector"][25].as_py()
    sample_meta = data_table["meta"][50]

    scanner = indexed_dataset.scanner(
        nearest={"column": "vector", "q": query_vec, "k": 1, "nprobes": 4},
        columns=["price"],
        prefilter=False,
        filter=f"meta='{sample_meta}'",
    )

    assert scanner.to_table().num_rows == 0


@pytest.mark.parametrize(
    "index_type, data_type, values, filter_expr",
    [
        pytest.param(
            "BTREE",
            pa.uuid(),
            [b"0123012301230123", b"2345234523452345"],
            (
                "value = arrow_cast(0x32333435323334353233343532333435, "
                "'FixedSizeBinary(16)')"
            ),
            id="btree-fixed-size-binary",
        ),
        *[
            pytest.param(
                index_type,
                data_type,
                values,
                filter_expr,
                id=f"{index_type.lower()}-{type_name}",
            )
            for type_name, data_type, values, filter_expr in [
                (
                    "large-string",
                    pa.large_string(),
                    ["alpha", "beta", "gamma"],
                    "value = 'beta'",
                ),
                (
                    "binary",
                    pa.binary(),
                    [b"alpha", b"beta", b"gamma"],
                    "value = arrow_cast(0x62657461, 'Binary')",
                ),
                (
                    "large-binary",
                    pa.large_binary(),
                    [b"alpha", b"beta", b"gamma"],
                    "value = arrow_cast(0x62657461, 'LargeBinary')",
                ),
                (
                    "decimal128",
                    pa.decimal128(10, 2),
                    [Decimal("1.00"), Decimal("2.00"), Decimal("3.00")],
                    "value = arrow_cast(2.00, 'Decimal128(10, 2)')",
                ),
                (
                    "decimal256",
                    pa.decimal256(76, 2),
                    [Decimal("1.00"), Decimal("2.00"), Decimal("3.00")],
                    "value = arrow_cast(2.00, 'Decimal256(76, 2)')",
                ),
                (
                    "duration",
                    pa.duration("ms"),
                    [1, 2, 3],
                    "value = arrow_cast(2, 'Duration(Millisecond)')",
                ),
            ]
            for index_type in ["BTREE", "BITMAP", "ZONEMAP"]
        ],
    ],
)
def test_scalar_index_types(tmp_path, index_type, data_type, values, filter_expr):
    values = pa.array(values, type=data_type)
    ds = lance.write_dataset(pa.table({"value": values}), tmp_path)

    ds.create_scalar_index("value", index_type)

    scanner = ds.scanner(filter=filter_expr)
    assert "ScalarIndexQuery" in scanner.explain_plan()
    assert scanner.to_table()["value"].to_pylist() == values.slice(1, 1).to_pylist()

    fragment_id = ds.get_fragments()[0].fragment_id
    segment = ds.create_index_uncommitted(
        column="value",
        index_type=index_type,
        name=f"{index_type.lower()}_segment_idx",
        fragment_ids=[fragment_id],
    )
    assert segment.fragment_ids == {fragment_id}


def test_index_take_batch_size(tmp_path):
    dataset = lance.write_dataset(
        pa.table({"ints": range(1024)}), tmp_path, max_rows_per_file=100
    )
    dataset.create_scalar_index("ints", index_type="BTREE")
    batches = dataset.scanner(
        with_row_id=True, filter="ints > 0", batch_size=50
    ).to_batches()
    batches = list(batches)
    assert len(batches) == 21

    dataset = lance.write_dataset(
        pa.table({"strings": [f"string-{i}" for i in range(1024)]}),
        tmp_path,
        max_rows_per_file=100,
        mode="overwrite",
    )
    dataset.create_scalar_index("strings", index_type="NGRAM")
    filter = "contains(strings, 'ing')"
    batches = dataset.scanner(
        with_row_id=True, filter=filter, batch_size=50, limit=1024
    ).to_batches()
    batches = list(batches)
    assert len(batches) == 21


def test_btree_rejects_zero_zone_size(tmp_path):
    """A zero-sized BTree zone must be rejected."""
    dataset = lance.write_dataset(pa.table({"value": [1, 2, 3]}), tmp_path)

    with pytest.raises(ValueError, match="zone_size"):
        dataset.create_scalar_index(
            "value",
            index_type=IndexConfig("btree", {"zone_size": 0}),
        )


def test_all_null_chunk(tmp_path):
    def gen_string(idx: int):
        if idx % 2 == 0:
            return None
        return f"string-{idx}"

    strings = pa.array([gen_string(i) for i in range(100 * 1024)], pa.string())
    table = pa.Table.from_arrays([strings], ["str"])
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("str", index_type="BTREE")
    scanner = dataset.scanner(prefilter=True, filter="str='string-501'")

    assert scanner.to_table().num_rows == 1


# We currently allow the memory pool default size to be configured with an
# environment variable.  This test ensures that the environment variable
# is respected.
def test_lance_mem_pool_env_var(tmp_path):
    ints = pa.array([i * 10 for i in range(100 * 1024)])
    table = pa.Table.from_arrays([ints], ["int"])
    dataset = lance.write_dataset(table, tmp_path)

    # Should succeed
    dataset.create_scalar_index("int", index_type="BTREE")

    try:
        # Should fail if we intentionally use a very small memory pool
        os.environ["LANCE_MEM_POOL_SIZE"] = "1024"
        with pytest.raises(Exception):
            dataset.create_scalar_index("int", index_type="BTREE", replace=True)

        # Should succeed again since bypassing spilling takes precedence
        os.environ["LANCE_BYPASS_SPILLING"] = "1"
        dataset.create_scalar_index("int", index_type="BTREE", replace=True)
    finally:
        del os.environ["LANCE_MEM_POOL_SIZE"]
        if "LANCE_BYPASS_SPILLING" in os.environ:
            del os.environ["LANCE_BYPASS_SPILLING"]


@pytest.mark.parametrize("with_position", [True, False])
@pytest.mark.parametrize("base_tokenizer", ["simple", "icu"])
def test_full_text_search(dataset, with_position, base_tokenizer):
    dataset.create_scalar_index(
        "doc",
        index_type="INVERTED",
        with_position=with_position,
        base_tokenizer=base_tokenizer,
    )
    row = dataset.take(indices=[0], columns=["doc"])
    query = row.column(0)[0].as_py()
    query = query.split(" ")[0]
    results = dataset.scanner(
        columns=["doc"],
        full_text_query=query,
    ).to_table()
    assert results.num_rows > 0
    results = results.column(0)
    for row in results:
        assert query in row.as_py()

    with pytest.raises(ValueError, match="Cannot include deleted rows"):
        dataset.to_table(
            with_row_id=True, full_text_query=query, include_deleted_rows=True
        )


@pytest.mark.parametrize(
    "profile, expected_ids",
    [
        pytest.param({}, [0, 1], id="text"),
        pytest.param({"analyzer": "code"}, [1], id="code"),
        pytest.param({"base_tokenizer": "ngram"}, [0, 1], id="ngram"),
    ],
)
def test_fts_none_options_use_profile_defaults(tmp_path, profile, expected_ids):
    values = ["running", "run", "getUserName", None, "", "walk"]
    ds = lance.write_dataset(
        pa.table({"id": range(len(values)), "omitted": values, "provided": values}),
        tmp_path,
        max_rows_per_file=3,
    )
    assert len(ds.get_fragments()) == 2
    options = (
        dict.fromkeys(
            [
                "analyzer",
                "base_tokenizer",
                "language",
                "lower_case",
                "stem",
                "remove_stop_words",
                "ascii_folding",
                "min_ngram_length",
                "max_ngram_length",
                "prefix_only",
                "split_identifiers",
                "split_on_numerics",
                "preserve_original",
                "index_operators",
            ]
        )
        | profile
    )
    expected_tokens = [
        (token.text, token.position) for token in lance.tokenize("RUN", **profile)
    ]
    assert [
        (token.text, token.position) for token in lance.tokenize("RUN", **options)
    ] == expected_tokens

    ds.create_scalar_index("omitted", "INVERTED", **profile)
    ds.create_scalar_index("provided", "INVERTED", **options)
    expected_params = ds.stats.index_stats("omitted_idx")["indices"][0]["params"]
    actual_params = ds.stats.index_stats("provided_idx")["indices"][0]["params"]
    assert actual_params == expected_params
    for column in ["omitted", "provided"]:
        result = ds.to_table(
            columns=["id"],
            full_text_query=MatchQuery("RUN", column, fuzziness=0),
        )
        assert sorted(result["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize("stem, expected_stem", [(None, True), (False, False)])
@pytest.mark.parametrize(
    "options, query, expected_ids",
    [
        pytest.param({"max_token_length": None}, "x" * 41, [0], id="unlimited"),
        pytest.param({"custom_stop_words": None}, "the", [], id="default-stop-words"),
        pytest.param({"custom_stop_words": []}, "the", [1], id="empty-stop-words"),
    ],
)
def test_fts_none_options_preserve_nullable_settings(
    tmp_path, stem, expected_stem, options, query, expected_ids
):
    ds = lance.write_dataset(
        pa.table({"id": range(4), "text": ["x" * 41, "the", None, ""]}),
        tmp_path,
        max_rows_per_file=2,
    )
    assert len(ds.get_fragments()) == 2
    ds.create_scalar_index("text", "INVERTED", stem=stem, **options)
    params = ds.stats.index_stats("text_idx")["indices"][0]["params"]
    assert params["stem"] is expected_stem
    result = ds.to_table(
        columns=["id"],
        full_text_query=MatchQuery(query, "text", fuzziness=0),
    )
    assert sorted(result["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize("preserve_original", [True, False])
def test_code_analyzer_acronym_plurals(tmp_path, preserve_original):
    camel = "userIDs parseURLs fetchAPIs IPv6Address"
    snake = "user_ids parse_urls fetch_apis ipv_6_address"
    ds = lance.write_dataset(
        pa.table({"id": range(5), "code": [camel, "ids user", None, "", snake]}),
        tmp_path,
        max_rows_per_file=2,
    )
    ds.create_scalar_index(
        "code",
        "INVERTED",
        analyzer="code",
        split_identifiers=True,
        preserve_original=preserve_original,
        with_position=True,
    )
    ds.insert(pa.table({"id": [5], "code": [camel]}))
    for optimized in (False, True):
        if optimized:
            ds.optimize.optimize_indices()
        ds = lance.dataset(tmp_path)
        for text in [
            "userIDs",
            "userIds",
            "user_ids",
            "parseUrls",
            "fetchApis",
            "ipv_6_address",
        ]:
            phrase = PhraseQuery(text, "code")
            rows = ds.to_table(columns=["id"], full_text_query=phrase)
            assert sorted(rows["id"].to_pylist()) == [0, 4, 5], text
            query = MatchQuery(text, "code", operator=FullTextOperator.AND, fuzziness=0)
            rows = ds.to_table(columns=["id"], full_text_query=query)
            expected = (
                [0, 1, 4, 5]
                if text in ("userIDs", "userIds", "user_ids")
                else [0, 4, 5]
            )
            assert sorted(rows["id"].to_pylist()) == expected, text
        for term, expected in [("url", [0, 5]), ("api", [0, 5]), ("ds", [])]:
            rows = ds.to_table(columns=["id"], full_text_query=MatchQuery(term, "code"))
            assert sorted(rows["id"].to_pylist()) == expected, term


@pytest.mark.parametrize(
    "query, expected_ids",
    [
        pytest.param(MatchQuery("variable", "code", fuzziness=0), [0], id="cjk-latin"),
        pytest.param(
            MatchQuery("x2", "code", operator=FullTextOperator.AND, fuzziness=0),
            [1],
            id="superscript",
        ),
        pytest.param(
            MatchQuery("utf8", "code", operator=FullTextOperator.AND, fuzziness=0),
            [2, 3, 6],
            id="fullwidth-and",
        ),
        pytest.param(PhraseQuery("utf8", "code"), [2, 6], id="fullwidth-phrase"),
    ],
)
def test_code_analyzer_unicode_identifier_boundaries(tmp_path, query, expected_ids):
    code = ["日本語Variable", "x²", "ｕｔｆ８", "8 utf", None, ""]
    ds = lance.write_dataset(
        pa.table({"id": range(len(code)), "code": code}), tmp_path, max_rows_per_file=2
    )
    ds.create_scalar_index(
        "code", "INVERTED", analyzer="code", split_identifiers=True, with_position=True
    )
    ds.insert(pa.table({"id": [6], "code": ["ｕｔｆ８"]}))
    rows = ds.to_table(columns=["id", "_score"], full_text_query=query)
    assert sorted(rows["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize(
    "options",
    [{"analyzer": "text"}, {"analyzer": "code", "split_identifiers": True}],
    ids=["text", "code"],
)
def test_fts_combining_marks(tmp_path, options):
    rows = ["naïve_parser", "nai\u0308ve_parser", "नमस्ते", "ते", "தமிழ்", "தமிழ", None, ""]
    ds = lance.write_dataset(
        pa.table({"id": range(len(rows)), "text": rows}), tmp_path, max_rows_per_file=2
    )
    unindexed = ds.to_table(
        columns=["id", "_score"], full_text_query=MatchQuery("ते", "text", fuzziness=0)
    )
    assert unindexed["id"].to_pylist() == [3]
    ds.create_scalar_index("text", "INVERTED", with_position=True, **options)
    ds.insert(pa.table({"id": [8], "text": ["nai\u0308ve_parser"]}))

    for query, expected in [
        ("naive", [0, 1, 8]),
        ("नमस्ते", [2]),
        ("ते", [3]),
        ("தமிழ்", [4]),
        ("தமிழ", [5]),
    ]:
        result = ds.to_table(
            columns=["id", "_score"],
            full_text_query=MatchQuery(query, "text", fuzziness=0),
        )
        assert sorted(result["id"].to_pylist()) == expected, query
    phrase = ds.to_table(
        columns=["id", "_score"], full_text_query=PhraseQuery("naive parser", "text")
    )
    assert sorted(phrase["id"].to_pylist()) == [0, 1, 8]


@pytest.mark.parametrize("block_size", [128, 256])
def test_code_analyzer_does_not_split_identifiers_by_default(tmp_path, block_size):
    table = pa.table({"code": ["GetUserName", "GetUserEmail", "user"]})
    ds = lance.write_dataset(table, tmp_path)
    ds.create_scalar_index(
        "code",
        index_type="INVERTED",
        analyzer="code",
        block_size=block_size,
    )
    assert ds.describe_indices()[0].segments[0].index_version == 3

    results = ds.to_table(
        columns=["code"],
        full_text_query=MatchQuery("user", "code"),
    )
    assert results["code"].to_pylist() == ["user"]

    stats = ds.stats.index_stats("code_idx")["indices"][0]
    params = stats["params"]
    assert "analyzer" not in params
    assert params["base_tokenizer"] == "code"
    assert params["split_identifiers"] is False


def test_code_analyzer_full_text_search_with_identifier_splitting(tmp_path):
    table = pa.table(
        {
            "code": [
                "getUserName",
                "set_user_name",
                "user-name",
                "username",
                "other",
            ]
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    ds.create_scalar_index(
        "code",
        index_type="INVERTED",
        analyzer="code",
        split_identifiers=True,
    )

    results = ds.to_table(
        columns=["code"],
        full_text_query=MatchQuery("user", "code"),
    )
    assert set(results["code"].to_pylist()) == {
        "getUserName",
        "set_user_name",
        "user-name",
    }

    stats = ds.stats.index_stats("code_idx")["indices"][0]
    params = stats["params"]
    assert "analyzer" not in params
    assert params["base_tokenizer"] == "code"
    assert params["split_identifiers"] is True
    assert params["split_on_numerics"] is True
    assert params["preserve_original"] is True
    assert params["stem"] is False
    assert params["remove_stop_words"] is False


@pytest.mark.parametrize("fully_indexed", [True, False], ids=["full", "partial"])
def test_minimum_should_match(tmp_path, fully_indexed):
    table = pa.table(
        {
            "id": range(8),
            "body": [
                "headphones wireless bluetooth",
                "headphones wireless noise cancelling",
                "headphones bluetooth travel",
                "headphones noise cancelling travel",
                "headphones wireless noise cancelling used",
                "speaker wireless travel",
                "headphones bluetooth noise cancelling travel",
                "headphones",
            ],
            "category": [1, 1, 1, 1, 1, 1, 2, 1],
        }
    )
    ds = lance.write_dataset(table.slice(0, 5), tmp_path)
    if fully_indexed:
        ds.insert(table.slice(5))
    ds.create_scalar_index(
        "body", "INVERTED", with_position=True, stem=False, remove_stop_words=False
    )
    if not fully_indexed:
        ds.insert(table.slice(5))

    query = BooleanQuery(
        [
            (Occur.MUST, MatchQuery("headphones", "body")),
            (
                Occur.SHOULD,
                MatchQuery("wireless", "body") | MatchQuery("bluetooth", "body"),
            ),
            (Occur.SHOULD, PhraseQuery("noise cancelling", "body")),
            (Occur.SHOULD, MatchQuery("travel", "body", boost=0.0)),
            (Occur.MUST_NOT, MatchQuery("used", "body")),
        ]
    )
    options = {"columns": ["id", "_score"], "filter": "category = 1", "prefilter": True}
    baseline = ds.to_table(full_text_query=query, **options)
    expected = [row for row in baseline.to_pylist() if row["id"] in {1, 2, 3}]

    search = {"query": query, "minimum_should_match": 2}
    actual = ds.to_table(full_text_query=search, **options)
    assert set(actual["id"].to_pylist()) == {1, 2, 3}
    assert actual["id"].to_pylist() == [row["id"] for row in expected]
    np.testing.assert_allclose(
        actual["_score"].to_pylist(), [row["_score"] for row in expected], rtol=1e-6
    )
    assert ds.to_table(full_text_query=search, limit=2, **options).equals(
        actual.slice(0, 2)
    )
    assert ds.to_table(
        full_text_query={"query": query, "minimum_should_match": 0}, **options
    ).equals(baseline)


@pytest.mark.parametrize("fully_indexed", [True, False], ids=["full", "partial"])
def test_code_analyzer_explicit_fuzziness(tmp_path, fully_indexed):
    table = pa.table(
        {
            "id": range(6),
            "code": [
                "getUserName",
                "unrelated",
                None,
                "get_user_name",
                "get_user_age",
                None,
            ],
        }
    )
    ds = lance.write_dataset(table.slice(0, 3), tmp_path)
    if fully_indexed:
        ds.insert(table.slice(3))
    ds.create_scalar_index("code", "INVERTED", analyzer="code", split_identifiers=True)
    if not fully_indexed:
        ds.insert(table.slice(3))
        assert ds.stats.index_stats("code_idx")["num_unindexed_rows"] == 3

    def match(text, distance):
        return MatchQuery(
            text, "code", operator=FullTextOperator.AND, fuzziness=distance
        )

    def matching_ids(query):
        rows = ds.to_table(columns=["id", "_score"], full_text_query=query)
        return sorted(rows["id"].to_pylist())

    assert matching_ids(match("getUserName", 0)) == [0, 3]
    assert matching_ids(match("getUserName", 1)) == [0, 3]
    assert matching_ids(match("getUsrName", 1)) == [0, 3]
    assert matching_ids(match("GET", 1)) == [0, 3, 4]
    any_subword = MatchQuery(
        "getUsrName", "code", operator=FullTextOperator.OR, fuzziness=1
    )
    assert matching_ids(any_subword) == [0, 3, 4]
    compound = BooleanQuery(
        [(Occur.MUST, match("GET", 1)), (Occur.MUST_NOT, match("getUsrName", 1))]
    )
    assert matching_ids(compound) == [4]


@pytest.mark.parametrize(
    "query, code, expected",
    [
        pytest.param(
            MatchQuery("::", "code"),
            ["value.parse::<usize>()", "value.parse<usize>()"],
            [0],
            id="turbofish",
        ),
        pytest.param(
            PhraseQuery("Vec<i32>", "code"),
            ["Vec<i32>", "HashMap<String, Vec<i32>>", "Vec<Vec<i32>>=v", "Vec<i64>"],
            [0, 1, 2],
            id="nested-type",
        ),
        pytest.param(
            MatchQuery(">", "code"),
            ["Vec<u8>", "Vec<Vec<u8>>", "a -> b"],
            [0, 1],
            id="closing-bracket",
        ),
        pytest.param(
            PhraseQuery(">>", "code"),
            ["x >> y", "x > > y", "x > y", "x > y > z"],
            [0, 1],
            id="consecutive-brackets",
        ),
        pytest.param(
            PhraseQuery("a < -1", "code"),
            ["a<-1", "a < -1", "a - 1 < b"],
            [0, 1],
            id="negative-comparison",
        ),
        pytest.param(
            MatchQuery("?.", "code"),
            ["opt?.value", "opt ? value", "opt.value"],
            [0],
            id="optional-chaining",
        ),
        pytest.param(
            MatchQuery("..", "code"),
            ["a..b", "a..=b", "a...b", "a.b"],
            [0],
            id="range",
        ),
    ],
)
def test_code_analyzer_operator_search(tmp_path, query, code, expected):
    code = [*code, None, ""]
    table = pa.table({"id": range(len(code)), "code": code})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index(
        "code",
        index_type="INVERTED",
        analyzer="code",
        index_operators=True,
        with_position=isinstance(query, PhraseQuery),
    )

    results = ds.to_table(columns=["id", "_score"], full_text_query=query)
    assert sorted(results["id"].to_pylist()) == expected


def test_code_analyzer_exact_identifier_survives_grouped_top_k(tmp_path):
    table = pa.table(
        {
            "path": ["split_0.rs", "split_1.rs", "split_2.rs", "exact.rs"],
            "code": ["get user name", "get user name", "get user name", "getUserName"],
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    ds.create_scalar_index(
        "code",
        index_type="INVERTED",
        analyzer="code",
        split_identifiers=True,
    )

    results = ds.scanner(
        columns=["path", "_score"],
        full_text_query=MatchQuery(
            "getUserName", "code", operator=FullTextOperator.AND
        ),
        limit=1,
    ).to_table()
    assert results["path"].to_pylist() == ["exact.rs"]


@pytest.mark.parametrize("is_phrase", [False, True], ids=["and", "phrase"])
def test_code_analyzer_grouped_top_k_matches_unlimited(tmp_path, is_phrase):
    # `new` starts an identifier on most rows and `new_dataset` is on few, so
    # the top 10 are found while the group's frequent member is stepped over.
    rng = random.Random(0)
    names = ["new_value", "new_table", "new_index", "load_dataset", "make_data"]
    texts = [" ".join(rng.choices(names, k=3)) for _ in range(2000)]
    for row in range(0, 2000, 40):
        texts[row] += " new_dataset"
    for row in range(1, 2000, 97):
        texts[row] = None if row % 2 else ""
    table = pa.table({"id": range(2000), "code": texts})
    ds = lance.write_dataset(table, tmp_path, max_rows_per_file=1000)
    assert len(ds.get_fragments()) == 2
    ds.create_scalar_index(
        "code",
        "INVERTED",
        analyzer="code",
        split_identifiers=True,
        preserve_original=True,
        with_position=True,
    )
    if is_phrase:
        query = PhraseQuery("new_dataset", "code")
    else:
        query = MatchQuery("new_dataset", "code", operator=FullTextOperator.AND)

    def top(limit):
        rows = ds.to_table(columns=["id", "_score"], full_text_query=query, limit=limit)
        hits = zip(rows["_score"].to_pylist(), rows["id"].to_pylist())
        return sorted(hits, key=lambda hit: (-hit[0], hit[1]))

    unlimited, top_10 = top(None), top(10)
    assert len(top_10) == 10 < len(unlimited)
    # Rows tied with the tenth score may be cut either way.
    cut = top_10[-1][0]
    assert [hit for hit in top_10 if hit[0] > cut] == [
        hit for hit in unlimited[:10] if hit[0] > cut
    ]
    assert [hit[0] for hit in top_10] == [hit[0] for hit in unlimited[:10]]


def test_code_analyzer_flags_require_code_analyzer(tmp_path):
    table = pa.table({"text": ["getUserName"]})
    ds = lance.write_dataset(table, tmp_path)

    with pytest.raises(ValueError, match="code analyzer flags require analyzer='code'"):
        ds.create_scalar_index(
            "text",
            index_type="INVERTED",
            split_identifiers=True,
        )


def test_code_analyzer_requires_fts_v3(tmp_path):
    table = pa.table({"code": ["getUserName"]})
    ds = lance.write_dataset(table, tmp_path)

    with pytest.raises(ValueError, match="requires FTS format_version=3"):
        ds.create_scalar_index(
            "code",
            index_type="INVERTED",
            analyzer="code",
            format_version=2,
        )


def test_code_analyzer_complex_code_constructs(tmp_path):
    table = pa.table(
        {
            "path": [
                "edge/trait.rs",
                "edge/impl.rs",
                "edge/fn_pointer.rs",
                "edge/unit_result.rs",
                "edge/hrtb.rs",
                "edge/associated.rs",
                "edge/operators.rs",
            ],
            "code": [
                """
pub trait EdgeAsyncRepository<'a, T: Send + Sync>
where
    T: TryFrom<&'a str, Error = EdgeParseError>,
{
    type Output<'b>: Iterator<Item = Result<T, EdgeRepoError>>
    where
        Self: 'b;

    async fn fetch_by_key<const N: usize>(
        &'a self,
        key: [u8; N],
    ) -> Result<Self::Output<'a>, EdgeRepoError>;
}
""",
                """
impl<'a, T, S> EdgeAsyncRepository<'a, T> for EdgeStore<S>
where
    T: TryFrom<&'a str, Error = EdgeParseError> + Clone + Send + Sync,
    S: EdgeBackend<T> + ?Sized,
{
    type Output<'b> = std::vec::IntoIter<Result<T, EdgeRepoError>> where Self: 'b;

    async fn fetch_by_key<const N: usize>(
        &'a self,
        key: [u8; N],
    ) -> Result<Self::Output<'a>, EdgeRepoError> {
        self.backend.fetch::<T, N>(key).await
    }
}
""",
                """
pub fn build_edge_handler<T, F>(
    factory: F,
) -> impl Fn() -> Result<EdgeHandler<T>, EdgeError>
where
    F: FnOnce() -> Result<T, EdgeError> + Send + 'static,
    T: Default + Send + Sync + 'static,
{
    move || factory().map(EdgeHandler::new)
}
""",
                """
pub fn edge_unit_result_callback() -> Result<()> {
    Ok(())
}
""",
                """
pub fn edge_higher_ranked<'a, T>(
    visitor: impl for<'b> Fn(&'b T) -> Result<&'b str, EdgeVisitError>,
    value: &'a T,
) -> Result<&'a str, EdgeVisitError> {
    visitor(value)
}
""",
                """
pub fn edge_collect_stream<I, E>(items: I) -> Result<Vec<E::Item>, E::Error>
where
    I: IntoIterator<Item = E>,
    E: EdgeExtract,
{
    items.into_iter().map(E::extract).collect()
}
""",
                """
pub fn edge_operator_arrow() -> Result<EdgeArrow, EdgeError> {
    let variant = EdgeModule::EdgeVariant;
    if variant != EdgeModule::Default && EdgeMask::enabled() {
        return Ok(EdgeArrow::new(variant));
    }
    Err(EdgeError::empty())
}
""",
            ],
        }
    )
    table = table.append_column("code_ops", table["code"])
    ds = lance.write_dataset(table, tmp_path)
    ds.create_scalar_index("code", index_type="INVERTED", analyzer="code")
    ds.create_scalar_index(
        "code_ops",
        index_type="INVERTED",
        analyzer="code",
        index_operators=True,
    )

    ds.insert(
        pa.table(
            {
                "path": ["edge/flat_unindexed.rs"],
                "code": [
                    """
pub async fn edge_flat_generic_return<T, E>() -> Result<T, EdgeFlatError>
where
    T: TryFrom<String, Error = E> + Send,
    E: Into<EdgeFlatError>,
{
    T::try_from(String::new()).map_err(Into::into)
}
"""
                ],
                "code_ops": [
                    """
pub async fn edge_flat_operator() -> Result<EdgeFlat, EdgeFlatError> {
    EdgeFlat::try_new() -> Result<EdgeFlat, EdgeFlatError>
}
"""
                ],
            }
        )
    )
    ds = lance.dataset(tmp_path)

    def assert_search(column, query, expected_path, operator=FullTextOperator.AND):
        result = ds.scanner(
            columns=["path", "_score"],
            full_text_query=MatchQuery(query, column, operator=operator),
            limit=50,
        ).to_table()
        assert expected_path in result["path"].to_pylist()

    assert_search(
        "code",
        "EdgeAsyncRepository fetch_by_key TryFrom EdgeRepoError",
        "edge/trait.rs",
    )
    assert_search(
        "code",
        "EdgeStore fetch_by_key const usize where Result",
        "edge/impl.rs",
    )
    assert_search(
        "code",
        "build_edge_handler FnOnce Result EdgeHandler",
        "edge/fn_pointer.rs",
    )
    assert_search(
        "code",
        "edge_unit_result_callback fn () -> Result",
        "edge/unit_result.rs",
    )
    assert_search(
        "code",
        "edge_higher_ranked for Fn EdgeVisitError Result",
        "edge/hrtb.rs",
    )
    assert_search(
        "code",
        "edge_collect_stream IntoIterator Item Error Result",
        "edge/associated.rs",
    )
    assert_search(
        "code",
        "edge_flat_generic_return TryFrom EdgeFlatError Result",
        "edge/flat_unindexed.rs",
    )
    assert_search(
        "code_ops",
        "edge_operator_arrow -> Result",
        "edge/operators.rs",
    )
    assert_search(
        "code_ops",
        "EdgeModule :: EdgeVariant !=",
        "edge/operators.rs",
    )
    assert_search(
        "code_ops",
        "edge_flat_operator -> Result EdgeFlatError",
        "edge/flat_unindexed.rs",
    )

    default_operator_results = ds.scanner(
        columns=["path", "_score"],
        full_text_query=MatchQuery("->", "code", operator=FullTextOperator.OR),
    ).to_table()
    operator_results = ds.scanner(
        columns=["path", "_score"],
        full_text_query=MatchQuery("->", "code_ops", operator=FullTextOperator.OR),
    ).to_table()
    assert default_operator_results.num_rows == 0
    assert operator_results.num_rows > 0


# Code-analyzer lifecycle coverage: incremental index updates (append +
# optimize, compaction, distributed builds) and every query path must agree
# with a lance.tokenize() oracle for each flag combination.

CODE_CONFIGS = [
    pytest.param({}, id="default"),
    pytest.param({"split_identifiers": True}, id="split"),
    pytest.param(
        {"split_identifiers": True, "preserve_original": False},
        id="split-no-original",
    ),
    pytest.param({"index_operators": True}, id="operators"),
]

CORPUS = [
    # path, code, text, grp
    (
        "src/parse.rs",
        "pub fn parse_token(input: &str) -> Result<Token, ParseError>",
        "parse token helper",
        0,
    ),
    (
        "src/token.rs",
        "pub struct TokenStream { position: usize }",
        "token stream state",
        0,
    ),
    (
        "src/user.rs",
        "pub fn get_user_name(user_id: u64) -> Result<String, UserError>",
        "user name lookup",
        1,
    ),
    (
        "src/user_set.rs",
        "fn set_user_name(user_id: u64, name: String) -> Result<(), UserError>",
        "user rename helper",
        1,
    ),
    (
        "src/index.rs",
        "fn build_index(rows: &[Row]) -> Result<Index, BuildError>",
        "index builder",
        2,
    ),
    (
        "src/search.rs",
        "fn search_index(index: &Index, query: &str) -> Vec<Hit>",
        "index search",
        2,
    ),
    (
        "web/client.ts",
        "function getUserName(userId) { return users[userId] }",
        "client user fetch",
        0,
    ),
    (
        "web/fetch.ts",
        "async function fetchUserName(id) { return await api.getUserName(id) }",
        "async user fetch",
        0,
    ),
    ("src/ops.rs", "value.parse::<usize>()", "numeric parse", 1),
    (
        "src/ops2.rs",
        "if count -> usize != 0 { return Err(Eof) }",
        "count guard",
        1,
    ),
]
LATE_CORPUS = [
    (
        "src/parse_late.rs",
        "pub fn late_parse_token() -> Result<Token, ParseError>",
        "late token parse",
        1,
    ),
    (
        "src/user_late.rs",
        "fn late_get_user_name() -> Result<String, UserError>",
        "late user lookup",
        2,
    ),
]
ALL_ROWS = CORPUS + LATE_CORPUS

MATCH_PROBES = [
    ("parse_token", FullTextOperator.OR),
    ("user_id", FullTextOperator.OR),
    ("TokenStream", FullTextOperator.OR),
    ("parse_token Result", FullTextOperator.AND),
]
MULTI_PROBES = [
    ("token", FullTextOperator.OR),
    ("user name", FullTextOperator.AND),
]
BOOLEAN_MUST = "parse_token"
BOOLEAN_MUST_NOT = "index"
BOOST_POSITIVE = "parse_token"
BOOST_NEGATIVE = "index"
LATE_ONLY_PROBES = {
    "late_parse_token": "src/parse_late.rs",
    "late_get_user_name": "src/user_late.rs",
}


def _rows_table(rows):
    return pa.table(
        {
            "path": [row[0] for row in rows],
            "code": [row[1] for row in rows],
            "text": [row[2] for row in rows],
            "grp": [row[3] for row in rows],
        }
    )


def _create_code_index(ds, config):
    ds.create_scalar_index("code", index_type="INVERTED", analyzer="code", **config)


def _create_text_index(ds):
    ds.create_scalar_index("text", index_type="INVERTED")


def _paths(ds, query, **kwargs):
    table = ds.to_table(columns=["path"], full_text_query=query, **kwargs)
    return set(table["path"].to_pylist())


def _code_tokens(text, config):
    return {token.text for token in lance.tokenize(text, analyzer="code", **config)}


def _text_tokens(text):
    return {token.text for token in lance.tokenize(text)}


def _position_groups(tokens):
    # Same-position tokens (an identifier and its delimiter parts) act as
    # alternatives, so AND applies across positions rather than across tokens.
    groups = {}
    for token in tokens:
        groups.setdefault(token.position, set()).add(token.text)
    return list(groups.values())


def _groups_match(query_groups, doc_tokens, operator):
    hits = [bool(group & doc_tokens) for group in query_groups]
    if operator == FullTextOperator.AND:
        return all(hits)
    return any(hits)


def _match_oracle(query, operator, config, rows=None):
    rows = ALL_ROWS if rows is None else rows
    query_groups = _position_groups(lance.tokenize(query, analyzer="code", **config))
    matched = set()
    for path, code, _text, _grp in rows:
        doc_tokens = _code_tokens(code, config)
        if _groups_match(query_groups, doc_tokens, operator):
            matched.add(path)
    return matched


def _multi_oracle(query, operator, config):
    query_code_groups = _position_groups(
        lance.tokenize(query, analyzer="code", **config)
    )
    query_text_groups = _position_groups(lance.tokenize(query))
    matched = set()
    for path, code, text, _grp in ALL_ROWS:
        for query_groups, doc_tokens in (
            (query_code_groups, _code_tokens(code, config)),
            (query_text_groups, _text_tokens(text)),
        ):
            if _groups_match(query_groups, doc_tokens, operator):
                matched.add(path)
                break
    return matched


@pytest.mark.parametrize("config", CODE_CONFIGS)
def test_code_analyzer_optimize_indices_matches_full_rebuild(tmp_path, config):
    ds = lance.write_dataset(_rows_table(CORPUS), tmp_path / "ds")
    _create_code_index(ds, config)

    ds.insert(_rows_table(LATE_CORPUS))
    ds.optimize.optimize_indices()
    ds = lance.dataset(tmp_path / "ds")

    rebuilt = lance.write_dataset(_rows_table(ALL_ROWS), tmp_path / "rebuilt")
    _create_code_index(rebuilt, config)

    for query, operator in MATCH_PROBES:
        expected = _match_oracle(query, operator, config)
        probe = MatchQuery(query, "code", operator=operator)
        assert _paths(ds, probe) == expected
        assert _paths(rebuilt, probe) == expected

    for query, path in LATE_ONLY_PROBES.items():
        probe = MatchQuery(query, "code", operator=FullTextOperator.AND)
        assert _paths(ds, probe) == {path}

    params = ds.stats.index_stats("code_idx")["indices"][0]["params"]
    assert params["base_tokenizer"] == "code"
    if "split_identifiers" in config:
        assert params["split_identifiers"] is config["split_identifiers"]
    if "preserve_original" in config:
        assert params["preserve_original"] is config["preserve_original"]


@pytest.mark.parametrize("defer_index_remap", [True, False])
@pytest.mark.parametrize("config", CODE_CONFIGS)
def test_code_analyzer_compact_files_remap_preserves_results(
    tmp_path, config, defer_index_remap
):
    ds = lance.write_dataset(
        _rows_table(ALL_ROWS), tmp_path / "ds", max_rows_per_file=4
    )
    _create_code_index(ds, config)
    fragments_before = len(list(ds.get_fragments()))
    assert fragments_before > 1

    baseline = {
        (query, operator): _paths(ds, MatchQuery(query, "code", operator=operator))
        for query, operator in MATCH_PROBES
    }

    ds.optimize.compact_files(
        target_rows_per_fragment=4096,
        defer_index_remap=defer_index_remap,
    )

    ds = lance.dataset(tmp_path / "ds")
    assert len(list(ds.get_fragments())) < fragments_before
    for query, operator in MATCH_PROBES:
        probe = MatchQuery(query, "code", operator=operator)
        assert _paths(ds, probe) == baseline[(query, operator)]
        assert _paths(ds, probe) == _match_oracle(query, operator, config)


@pytest.mark.parametrize("config", CODE_CONFIGS)
def test_code_analyzer_compact_materializes_deleted_rows(tmp_path, config):
    ds = lance.write_dataset(
        _rows_table(ALL_ROWS), tmp_path / "ds", max_rows_per_file=4
    )
    _create_code_index(ds, config)

    ds.delete("grp = 2")
    ds.optimize.compact_files(target_rows_per_fragment=4096, materialize_deletions=True)
    ds = lance.dataset(tmp_path / "ds")

    survivors = [row for row in ALL_ROWS if row[3] != 2]
    assert ds.count_rows() == len(survivors)
    for query, operator in MATCH_PROBES:
        probe = MatchQuery(query, "code", operator=operator)
        assert _paths(ds, probe) == _match_oracle(
            query, operator, config, rows=survivors
        )


@pytest.mark.parametrize("config", CODE_CONFIGS)
def test_code_analyzer_distributed_segments_merge_and_commit(tmp_path, config):
    ds = lance.write_dataset(
        _rows_table(ALL_ROWS), tmp_path / "ds", max_rows_per_file=4
    )
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) > 1

    staged = [
        ds.create_index_uncommitted(
            column="code",
            index_type="INVERTED",
            name="code_dist",
            fragment_ids=[fragment_id],
            analyzer="code",
            **config,
        )
        for fragment_id in fragment_ids
    ]
    merged = ds.merge_existing_index_segments(staged)
    assert merged.fragment_ids == set(fragment_ids)
    ds = ds.commit_existing_index_segments("code_dist", "code", [merged])

    ds = lance.dataset(tmp_path / "ds")
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert "code_dist" in descriptions
    assert len(descriptions["code_dist"].segments) == 1
    assert descriptions["code_dist"].segments[0].index_version == 3

    for query, operator in MATCH_PROBES:
        probe = MatchQuery(query, "code", operator=operator)
        assert _paths(ds, probe) == _match_oracle(query, operator, config)


@pytest.mark.parametrize("config", CODE_CONFIGS)
def test_code_analyzer_query_paths_match_tokenize_oracle(tmp_path, config):
    # Three copies of the same rows: fully indexed, appended rows left
    # unindexed, and optimized after the append.
    full = lance.write_dataset(_rows_table(ALL_ROWS), tmp_path / "full")
    _create_code_index(full, config)
    _create_text_index(full)

    delta = lance.write_dataset(_rows_table(CORPUS), tmp_path / "delta")
    _create_code_index(delta, config)
    _create_text_index(delta)
    delta.insert(_rows_table(LATE_CORPUS))

    optimized = lance.write_dataset(_rows_table(CORPUS), tmp_path / "optimized")
    _create_code_index(optimized, config)
    _create_text_index(optimized)
    optimized.insert(_rows_table(LATE_CORPUS))
    optimized.optimize.optimize_indices()

    copies = {
        "full": lance.dataset(tmp_path / "full"),
        "delta": lance.dataset(tmp_path / "delta"),
        "optimized": lance.dataset(tmp_path / "optimized"),
    }
    for copy_name, ds in copies.items():
        for query, operator in MATCH_PROBES:
            probe = MatchQuery(query, "code", operator=operator)
            assert _paths(ds, probe) == _match_oracle(query, operator, config), (
                copy_name,
                query,
            )
        for query, operator in MULTI_PROBES:
            probe = MultiMatchQuery(query, ["code", "text"], operator=operator)
            assert _paths(ds, probe) == _multi_oracle(query, operator, config), (
                copy_name,
                query,
            )

        boolean = BooleanQuery(
            [
                (Occur.MUST, MatchQuery(BOOLEAN_MUST, "code")),
                (Occur.MUST_NOT, MatchQuery(BOOLEAN_MUST_NOT, "code")),
            ]
        )
        expected_boolean = _match_oracle(
            BOOLEAN_MUST, FullTextOperator.OR, config
        ) - _match_oracle(BOOLEAN_MUST_NOT, FullTextOperator.OR, config)
        assert _paths(ds, boolean) == expected_boolean, copy_name

        boost = BoostQuery(
            MatchQuery(BOOST_POSITIVE, "code"),
            MatchQuery(BOOST_NEGATIVE, "code"),
            negative_boost=0.5,
        )
        expected_boost = _match_oracle(BOOST_POSITIVE, FullTextOperator.OR, config)
        assert _paths(ds, boost) == expected_boost, copy_name

        for query, path in LATE_ONLY_PROBES.items():
            probe = MatchQuery(query, "code", operator=FullTextOperator.AND)
            assert _paths(ds, probe) == {path}, (copy_name, query)

        if config.get("index_operators"):
            probe = MatchQuery("->", "code", operator=FullTextOperator.OR)
            assert _paths(ds, probe) == _match_oracle(
                "->", FullTextOperator.OR, config
            ), copy_name

    # limit truncates without dropping valid rows
    expected = _match_oracle("parse_token", FullTextOperator.OR, config)
    probe = MatchQuery("parse_token", "code", operator=FullTextOperator.OR)
    limited = _paths(full, probe, limit=1)
    assert len(limited) == 1
    assert limited <= expected
    assert _paths(full, probe, limit=100) == expected

    # prefilter and postfilter agree with the oracle on indexed rows
    low_group = {path for path, _code, _text, grp in ALL_ROWS if grp < 2}
    for prefilter in (True, False):
        filtered = _paths(full, probe, filter="grp < 2", prefilter=prefilter)
        assert filtered == expected & low_group, (config, prefilter)


def _run_code_format_probe(
    tmp_path, env_value, creation_options=None, expected_format_version=None
):
    script = """
import json
import sys

import lance
import pyarrow as pa

dataset = lance.write_dataset(
    pa.table({"code": ["getUserName", None]}),
    sys.argv[1],
    max_rows_per_file=1,
)
assert len(dataset.get_fragments()) == 2
dataset.create_scalar_index("code", index_type="INVERTED", **json.loads(sys.argv[2]))
expected = json.loads(sys.argv[3])
if expected is not None:
    actual = dataset.describe_indices()[0].segments[0].index_version
    assert actual == expected, (actual, expected)
"""
    env = os.environ.copy()
    if env_value is None:
        env.pop("LANCE_FTS_FORMAT_VERSION", None)
    else:
        env["LANCE_FTS_FORMAT_VERSION"] = env_value
    return subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path / uuid.uuid4().hex[:8]),
            json.dumps(creation_options or {}),
            json.dumps(expected_format_version),
        ],
        capture_output=True,
        env=env,
        text=True,
    )


@pytest.mark.parametrize("code_parameter", ["analyzer", "base_tokenizer"])
@pytest.mark.parametrize("env_value", [None, "3"])
def test_code_analyzer_format_version_from_env(tmp_path, code_parameter, env_value):
    result = _run_code_format_probe(
        tmp_path, env_value, {code_parameter: "code"}, expected_format_version=3
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("code_parameter", ["analyzer", "base_tokenizer"])
@pytest.mark.parametrize("env_value", ["1", "2"])
def test_code_analyzer_rejects_non_v3_env_format_version(
    tmp_path, code_parameter, env_value
):
    result = _run_code_format_probe(tmp_path, env_value, {code_parameter: "code"})
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert "requires FTS format_version=3" in result.stderr
    assert f"LANCE_FTS_FORMAT_VERSION={env_value}" in result.stderr
    assert "pass format_version=3" in result.stderr
    assert "unset" in result.stderr


@pytest.mark.parametrize("env_value", ["1", "2"])
def test_code_analyzer_block_size_error_names_env_format_version(tmp_path, env_value):
    result = _run_code_format_probe(
        tmp_path, env_value, {"analyzer": "code", "block_size": 256}
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert (
        f"FTS format_version={env_value} is incompatible with block_size=256"
        in result.stderr
    )
    assert f"LANCE_FTS_FORMAT_VERSION={env_value}" in result.stderr
    assert "pass format_version=3" in result.stderr
    assert "unset" in result.stderr


@pytest.mark.parametrize("code_parameter", ["analyzer", "base_tokenizer"])
@pytest.mark.parametrize("env_value", ["1", "2", "bogus"])
def test_code_analyzer_explicit_v3_overrides_env(tmp_path, code_parameter, env_value):
    result = _run_code_format_probe(
        tmp_path,
        env_value,
        {code_parameter: "code", "format_version": 3},
        expected_format_version=3,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("code_parameter", ["analyzer", "base_tokenizer"])
@pytest.mark.parametrize("format_version", [1, 2])
def test_code_analyzer_explicit_invalid_version_is_not_attributed_to_env(
    tmp_path, code_parameter, format_version
):
    result = _run_code_format_probe(
        tmp_path, "3", {code_parameter: "code", "format_version": format_version}
    )
    assert result.returncode != 0
    assert "ValueError" in result.stderr
    assert "requires FTS format_version=3" in result.stderr
    assert "LANCE_FTS_FORMAT_VERSION" not in result.stderr


def test_unindexed_full_text_search_on_empty_index(tmp_path):
    # Create fts index on empty table.
    schema = pa.schema({"text": pa.string()})
    ds = lance.write_dataset(pa.Table.from_pylist([], schema=schema), tmp_path)
    ds.create_scalar_index("text", "INVERTED")

    # Append unindexed data.
    ds.insert(pa.Table.from_pylist([{"text": "hello!"}], schema=schema))

    # Fts search.
    results = ds.scanner(
        columns=["text"],
        full_text_query="hello",
    ).to_table()
    assert results.num_rows == 1


def test_full_text_search_without_index(dataset):
    row = dataset.take(indices=[0], columns=["doc"])
    query_text = row.column(0)[0].as_py()
    query_text = query_text.split(" ")[0]
    query = MatchQuery(query_text, column="doc")
    results = dataset.scanner(
        columns=["doc"],
        full_text_query=query,
    ).to_table()
    assert results.num_rows > 0
    results = results.column(0)
    for row in results:
        assert query_text in row.as_py()


def test_fts_custom_stop_words(tmp_path):
    # Prepare dataset
    set_language_model_path()
    data = pa.table(
        {
            "text": ["他们拿着苹果手机", "他们穿着耐克阿迪"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="jieba/default",
        remove_stop_words=True,
        custom_stop_words=["他们"],
    )

    # Search
    results = ds.to_table(
        full_text_query="他们",
        prefilter=True,
        with_row_id=True,
    )
    assert len(results["_rowid"].to_pylist()) == 0

    results = ds.to_table(
        full_text_query="手机",
        prefilter=True,
        with_row_id=True,
    )
    assert len(results["_rowid"].to_pylist()) == 1


def test_fts_stop_words_respect_language_for_simple_tokenizer(tmp_path):
    data = pa.table({"text": ["the lance data", "的 lance data"]})
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="simple",
        stem=False,
    )

    results = ds.to_table(full_text_query="the", with_row_id=True)
    assert results.num_rows == 0

    results = ds.to_table(full_text_query="的", with_row_id=True)
    assert results["text"].to_pylist() == ["的 lance data"]


def test_fts_icu_stop_words_are_all_or_none(tmp_path):
    data = pa.table({"text": ["the 的 lance data", "useful data"]})
    ds = lance.write_dataset(data, tmp_path / "enabled", mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="icu",
        stem=False,
        remove_stop_words=True,
    )

    assert ds.to_table(full_text_query="the", with_row_id=True).num_rows == 0
    assert ds.to_table(full_text_query="的", with_row_id=True).num_rows == 0
    assert ds.to_table(full_text_query="lance", with_row_id=True).num_rows == 1

    ds = lance.write_dataset(data, tmp_path / "disabled", mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="icu",
        stem=False,
        remove_stop_words=False,
    )

    assert ds.to_table(full_text_query="the", with_row_id=True).num_rows == 1
    assert ds.to_table(full_text_query="的", with_row_id=True).num_rows == 1


def test_rowid_order(dataset):
    dataset.create_scalar_index("doc", index_type="INVERTED", with_position=False)
    results = dataset.scanner(
        columns=["doc"],
        full_text_query="hello",
        with_row_id=True,
    ).to_table()

    assert results.schema[0].name == "doc"
    assert results.schema[1].name == "_score"
    assert results.schema[2].name == "_rowid"


def test_filter_with_fts_index(dataset):
    dataset.create_scalar_index("doc", index_type="INVERTED", with_position=False)
    row = dataset.take(indices=[0], columns=["doc"])
    query = row.column(0)[0].as_py()
    query = query.split(" ")[0]
    results = dataset.scanner(
        filter=f"doc = '{query}'",
        prefilter=True,
    ).to_table()
    assert results.num_rows > 0
    results = results["doc"]
    for row in results:
        assert query == row.as_py()


def test_create_scalar_index_fts_alias(dataset):
    dataset.create_scalar_index("doc", index_type="FTS", with_position=False)
    assert any(idx.index_type == "Inverted" for idx in dataset.describe_indices())


def test_create_scalar_index_fts_block_size(dataset):
    dataset.create_scalar_index(
        "doc", index_type="INVERTED", with_position=False, block_size=256
    )
    indices = dataset.describe_indices()
    doc_index = next(index for index in indices if index.name == "doc_idx")
    assert doc_index.segments[0].index_version == 3

    row = dataset.take(indices=[0], columns=["doc"])
    query = row.column(0)[0].as_py().split(" ")[0]
    results = dataset.scanner(columns=["doc"], full_text_query=query).to_table()
    assert results.num_rows > 0

    with pytest.raises(ValueError, match="block_size"):
        dataset.create_scalar_index(
            "doc", index_type="INVERTED", name="doc_invalid_129", block_size=129
        )

    with pytest.raises(ValueError, match="block_size"):
        dataset.create_scalar_index(
            "doc", index_type="INVERTED", name="doc_invalid_512", block_size=512
        )

    with pytest.raises(ValueError, match="block_size=256"):
        dataset.create_scalar_index(
            "doc",
            index_type="INVERTED",
            name="doc_invalid_v2_256",
            block_size=256,
            format_version=2,
        )


def test_multi_index_create(tmp_path):
    dataset = lance.write_dataset(
        pa.table({"ints": range(1024)}), tmp_path, max_rows_per_file=100
    )
    dataset.create_scalar_index("ints", index_type="BTREE")
    dataset.create_scalar_index(
        "ints", index_type="BITMAP", name="ints_bitmap_idx", replace=True
    )

    indices = dataset.describe_indices()
    assert len(indices) == 2

    idx_by_name = {idx.name: idx for idx in indices}
    assert idx_by_name["ints_idx"].index_type == "BTree"
    assert idx_by_name["ints_bitmap_idx"].index_type == "Bitmap"

    # Test that we can drop one of the indices
    dataset.drop_index("ints_idx")
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].name == "ints_bitmap_idx"
    assert indices[0].index_type == "Bitmap"

    # Test that we can drop the last index
    dataset.drop_index("ints_bitmap_idx")
    indices = dataset.describe_indices()
    assert len(indices) == 0


def test_use_multi_index(tmp_path):
    dataset = lance.write_dataset(
        pa.table({"ints": range(1024)}), tmp_path, max_rows_per_file=100
    )
    dataset.create_scalar_index("ints", index_type="BTREE")
    dataset.create_scalar_index("ints", index_type="BITMAP", name="ints_bitmap_idx")

    # Test that we can use the index.  Multiple indices can be applied here.
    # One of them will be chosen (it is not deterministic which one is chosen)
    results = dataset.to_table(filter="ints = 0", prefilter=True)
    assert results.num_rows == 1

    assert (
        "ScalarIndexQuery: query=[ints = 0]@ints_idx"
        in dataset.scanner(filter="ints = 0", prefilter=True).explain_plan()
    )


def test_ngram_fts(tmp_path):
    dataset = lance.write_dataset(
        pa.table({"text": ["hello", "world", "hello world"]}),
        tmp_path,
    )
    dataset.create_scalar_index("text", index_type="INVERTED")
    dataset.create_scalar_index("text", name="text_ngram_idx", index_type="NGRAM")

    results = dataset.to_table(full_text_query="hello")
    assert results.num_rows == 2

    results = dataset.to_table(filter="contains(text, 'hello')")
    assert results.num_rows == 2

    assert (
        'ScalarIndexQuery: query=[contains(text, Utf8("hello"))]@text_ngram_idx'
        in dataset.scanner(
            filter="contains(text, 'hello')", prefilter=True
        ).explain_plan()
    )


@pytest.mark.parametrize("base_tokenizer", ["simple", "icu"])
def test_fts_fts(tmp_path, base_tokenizer):
    # Tests creating two FTS indices with different names and parameters.
    dataset = lance.write_dataset(
        pa.table(
            {
                "text": [
                    "Frodo was a puppy",
                    "Frodo was a happy puppy",
                    "Frodo was a very happy puppy",
                ]
            }
        ),
        tmp_path,
    )
    dataset.create_scalar_index(
        "text",
        "INVERTED",
        with_position=True,
        remove_stop_words=False,
        base_tokenizer=base_tokenizer,
    )

    results = dataset.to_table(full_text_query='"was a puppy"', prefilter=True)
    assert results.num_rows == 1

    results = dataset.to_table(full_text_query="was a puppy", prefilter=True)
    assert results.num_rows == 3

    dataset.create_scalar_index(
        "text",
        "INVERTED",
        name="no_pos_idx",
        with_position=False,
        base_tokenizer=base_tokenizer,
    )

    # Unnamed queries retain the first compatible index in manifest order.

    results = dataset.to_table(full_text_query='"was a puppy"', prefilter=True)
    assert results.num_rows == 1

    results = dataset.to_table(full_text_query="was a puppy", prefilter=True)
    assert results.num_rows == 3


def create_named_fts_dataset(tmp_path, indexed_rows=6, covering_index=None):
    data = pa.table(
        {
            "id": [0, 1, 2, 3, 4, 5],
            "text": ["hello world", "hello", None, "hello world", "hello", "other"],
            "other": ["hello"] * 6,
            "vector": pa.array(
                [[float(i), 0.0] for i in range(6)], type=pa.list_(pa.float32(), 2)
            ),
        }
    )
    dataset = lance.write_dataset(
        data.slice(0, indexed_rows), tmp_path, max_rows_per_file=2
    )
    for name, tokenizer in [("simple_idx", "simple"), ("raw_idx", "raw")]:
        dataset.create_scalar_index(
            "text",
            "INVERTED",
            name=name,
            replace=False,
            covering_columns=["id"] if name == covering_index else [],
            base_tokenizer=tokenizer,
            lower_case=False,
            stem=False,
            remove_stop_words=False,
            with_position=True,
            document_granularity=DocumentGranularity.ROW,
        )
    if indexed_rows < len(data):
        dataset = lance.write_dataset(
            data.slice(indexed_rows), tmp_path, mode="append", max_rows_per_file=2
        )
    return dataset


def test_fts_covering_uses_the_named_index(tmp_path):
    dataset = create_named_fts_dataset(
        tmp_path, indexed_rows=3, covering_index="simple_idx"
    )
    for name, ids in [("raw_idx", [1, 4]), ("simple_idx", [0, 1, 3, 4])]:
        query = {"query": MatchQuery("hello", "text"), "index_name": name}
        scan = dataset.scanner(columns=["id", "_score"], full_text_query=query)
        assert ("FtsCoveringExec" in scan.explain_plan()) == (name == "simple_idx")
        result = scan.to_table().sort_by("id")
        expected = dataset.to_table(
            columns=["id", "_score", "text"], full_text_query=query
        )
        assert result["id"].to_pylist() == ids
        assert result.equals(expected.select(result.column_names).sort_by("id"))


@pytest.mark.parametrize("query_kind", ["string", "match", "phrase", "boolean"])
def test_fts_index_name_query_forms(tmp_path, query_kind):
    dataset = create_named_fts_dataset(tmp_path)
    query = {
        "string": "hello",
        "match": MatchQuery("hello", "text"),
        "phrase": PhraseQuery("hello", "text"),
        "boolean": BooleanQuery([(Occur.MUST, MatchQuery("hello", "text"))]),
    }[query_kind]
    # The string request also verifies field inference from the named index.
    named = {"query": query, "index_name": "raw_idx"}
    actual = dataset.to_table(full_text_query=named).sort_by("id")
    assert actual["id"].to_pylist() == [1, 4]
    expected = dataset.to_table(
        full_text_query={"query": query, "index_name": "simple_idx"}
    )
    assert sorted(expected["id"].to_pylist()) == [0, 1, 3, 4]

    builder = ScannerBuilder(dataset).full_text_search(query, index_name="raw_idx")
    assert builder.to_scanner().to_table().sort_by("id") == actual
    snapshot = _snapshot_scanner_builder(builder)
    assert _scanner_from_snapshot(dataset, snapshot).to_table().sort_by("id") == actual
    # Replacing the request without a name clears its previous selection.
    builder.full_text_search(query)
    assert sorted(builder.to_scanner().to_table()["id"].to_pylist()) == [0, 1, 3, 4]


@pytest.mark.parametrize("indexed_rows", [0, 2, 6], ids=["empty", "partial", "full"])
def test_fts_index_name_coverage(tmp_path, indexed_rows):
    dataset = create_named_fts_dataset(tmp_path, indexed_rows)
    request = {"query": MatchQuery("hello", "text"), "index_name": "raw_idx"}
    assert sorted(dataset.to_table(full_text_query=request)["id"].to_pylist()) == [1, 4]
    indexed = dataset.to_table(full_text_query=request, fast_search=True)
    assert sorted(indexed["id"].to_pylist()) == [i for i in [1, 4] if i < indexed_rows]


@pytest.mark.parametrize("prefilter", [False, True])
@pytest.mark.parametrize("use_builder", [False, True])
def test_fts_index_name_vector_filter(tmp_path, prefilter, use_builder):
    dataset = create_named_fts_dataset(tmp_path)
    nearest = {"column": "vector", "q": [0.0, 0.0], "k": 6, "use_index": False}
    query = MatchQuery("hello", "text")
    if use_builder:
        builder = (
            ScannerBuilder(dataset)
            .nearest(**nearest)
            .prefilter(prefilter)
            .filter(query, index_name="raw_idx")
            .filter("id < 5")
        )
        assert sorted(builder.to_scanner().to_table()["id"].to_pylist()) == [1, 4]
        snapshot = _snapshot_scanner_builder(builder)
        assert sorted(
            _scanner_from_snapshot(dataset, snapshot).to_table()["id"].to_pylist()
        ) == [1, 4]
        builder.filter(query)
        assert sorted(builder.to_scanner().to_table()["id"].to_pylist()) == [0, 1, 3, 4]
    else:
        results = dataset.to_table(
            nearest=nearest,
            prefilter=prefilter,
            filter={
                "expr_filter": "id < 5",
                "search_filter": query,
                "index_name": "raw_idx",
            },
        )
        assert sorted(results["id"].to_pylist()) == [1, 4]


@pytest.mark.parametrize("indexed_rows", [0, 2, 6], ids=["empty", "partial", "full"])
@pytest.mark.parametrize("fast_search", [False, True])
@pytest.mark.parametrize(
    "index_name, expected_ids", [("raw_idx", [1, 4]), ("simple_idx", [0, 1, 3, 4])]
)
def test_fts_index_name_vector_candidate_reranking(
    tmp_path, indexed_rows, fast_search, index_name, expected_ids
):
    dataset = create_named_fts_dataset(tmp_path, indexed_rows)
    dataset.create_index(
        "vector",
        "IVF_FLAT",
        num_partitions=1,
        ivf_centroids=np.zeros((1, 2), dtype=np.float32),
    )
    results = dataset.to_table(
        full_text_query={
            "query": MatchQuery("hello", "text"),
            "index_name": index_name,
        },
        filter=VectorSearchQuery("vector", [0.0, 0.0], k=6, nprobes=1),
        prefilter=True,
        fast_search=fast_search,
    )
    ids = sorted(results["id"].to_pylist())
    assert len(set(ids) & set(expected_ids)) / len(expected_ids) == 1.0
    assert ids == expected_ids


@pytest.mark.parametrize("option", ["full_text_query", "full_text_search", "filter"])
def test_fts_index_name_default_options(tmp_path, option):
    create_named_fts_dataset(tmp_path)
    query = MatchQuery("hello", "text")
    if option == "filter":
        options = {
            "nearest": {
                "column": "vector",
                "q": [0.0, 0.0],
                "k": 6,
                "use_index": False,
            },
            "filter": {"search_filter": query, "index_name": "raw_idx"},
        }
    else:
        options = {option: {"query": query, "index_name": "raw_idx"}}
    dataset = lance.dataset(tmp_path, default_scan_options=options)
    assert sorted(dataset.to_table()["id"].to_pylist()) == [1, 4]
    if option == "filter":
        reset = dataset.to_table(filter=query)
    else:
        reset = dataset.to_table(full_text_query=query)
    assert sorted(reset["id"].to_pylist()) == [0, 1, 3, 4]


@pytest.mark.parametrize("index_name", ["", "missing_idx", "ngram_idx"])
def test_fts_index_name_invalid_names(tmp_path, index_name):
    dataset = create_named_fts_dataset(tmp_path)
    dataset.create_scalar_index("text", "NGRAM", name="ngram_idx", replace=False)
    with pytest.raises(ValueError) as error:
        dataset.to_table(
            full_text_query={"query": "hello", "index_name": index_name}, limit=0
        )
    if index_name:
        assert index_name in str(error.value)
    else:
        assert "empty" in str(error.value)


@pytest.mark.parametrize(
    "query",
    [
        pytest.param(MatchQuery("hello", "other"), id="wrong-field"),
        pytest.param(MultiMatchQuery("hello", ["text", "other"]), id="multiple-fields"),
        pytest.param(
            MatchQuery(
                "hello", "text", document_granularity=DocumentGranularity.LIST_ELEMENT
            ),
            id="wrong-granularity",
        ),
    ],
)
def test_fts_index_name_incompatible_query(tmp_path, query):
    dataset = create_named_fts_dataset(tmp_path)
    with pytest.raises(ValueError, match="raw_idx"):
        dataset.to_table(full_text_query={"query": query, "index_name": "raw_idx"})


@pytest.mark.parametrize(
    "filter",
    ["id = 1", {"expr_filter": "id = 1"}],
)
def test_fts_index_name_requires_text_filter(tmp_path, filter):
    dataset = create_named_fts_dataset(tmp_path)
    with pytest.raises(ValueError, match="index_name.*full-text filter"):
        ScannerBuilder(dataset).filter(filter, index_name="raw_idx")


def test_fts_index_name_list_granularity(tmp_path):
    data = pa.table(
        {
            "id": [0, 1, 2, 3, 4],
            "tags": pa.array(
                [["hello world", "hello"], None, [], [None], [None, "hello"]],
                type=pa.list_(pa.string()),
            ),
        }
    )
    dataset = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    for name, granularity in [
        ("row_idx", DocumentGranularity.ROW),
        ("element_idx", DocumentGranularity.LIST_ELEMENT),
    ]:
        dataset.create_scalar_index(
            "tags",
            "INVERTED",
            name=name,
            replace=False,
            base_tokenizer="raw",
            stem=False,
            remove_stop_words=False,
            document_granularity=granularity,
        )
    results = dataset.to_table(
        full_text_query={
            "query": MatchQuery("hello", "tags"),
            "index_name": "element_idx",
        }
    ).sort_by("id")
    assert results["id"].to_pylist() == [0, 4]
    assert results["_doc_index"].to_pylist() == [[1], [1]]


def test_indexed_filter_with_fts_index(tmp_path):
    data = pa.table(
        {
            "text": [
                "Frodo was a puppy",
                "There were several kittens playing",
                "Frodo was a happy puppy",
                "Frodo was a very happy puppy",
            ],
            "sentiment": ["neutral", "neutral", "positive", "positive"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED")
    ds.create_scalar_index("sentiment", "BITMAP")

    # append more data to test flat FTS
    data = pa.table(
        {
            "text": ["flat", "search"],
            "sentiment": ["positive", "positive"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="append")

    results = ds.to_table(
        full_text_query="puppy",
        filter="sentiment='positive'",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [2, 3]


def test_fts_ngram_tokenizer(tmp_path):
    data = pa.table(
        {"text": ["hello world", "lance database", "lance is cool", "theatre", "other"]}
    )
    ds = lance.write_dataset(data, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index("text", index_type="INVERTED", base_tokenizer="ngram")

    results = ds.to_table(full_text_query="lan")
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {"lance database", "lance is cool"}

    fuzzy = MatchQuery("LANXE", "text", fuzziness=1, operator=FullTextOperator.AND)
    results = ds.to_table(full_text_query=fuzzy)
    assert set(results["text"].to_pylist()) == {"lance database", "lance is cool"}

    results = ds.to_table(full_text_query="the")
    assert set(results["text"].to_pylist()) == {"theatre", "other"}

    params = ds.stats.index_stats("text_idx")["indices"][0]["params"]
    assert params["stem"] is False
    assert params["remove_stop_words"] is False

    results = ds.to_table(full_text_query="nce")  # spellchecker:disable-line
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {"lance database", "lance is cool"}

    # the default min_ngram_length is 3, so "la" should not match
    results = ds.to_table(full_text_query="la")
    assert results.num_rows == 0

    # test setting min_ngram_length and prefix_only
    ds.create_scalar_index(
        "text",
        index_type="INVERTED",
        base_tokenizer="ngram",
        min_ngram_length=2,
        prefix_only=True,
    )

    results = ds.to_table(full_text_query="lan")
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {"lance database", "lance is cool"}

    results = ds.to_table(full_text_query="nce")  # spellchecker:disable-line
    assert results.num_rows == 0

    results = ds.to_table(full_text_query="la")
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {"lance database", "lance is cool"}


def test_fts_stats(dataset):
    dataset.create_scalar_index(
        "doc",
        index_type="INVERTED",
        with_position=False,
        remove_stop_words=True,
        memory_limit=4096,
        num_workers=2,
    )
    stats = dataset.stats.index_stats("doc_idx")
    assert stats["index_type"] == "Inverted"
    stats = stats["indices"][0]
    params = stats["params"]

    assert params["with_position"] is False
    assert params["base_tokenizer"] == "simple"
    assert params["language"] == "English"
    assert params["max_token_length"] == 40
    assert params["lower_case"] is True
    assert params["stem"] is True
    assert params["remove_stop_words"] is True
    assert params["ascii_folding"] is True
    assert "memory_limit" not in params
    assert "num_workers" not in params


def test_fts_optimize_num_indices_to_merge(tmp_path):
    def append_rows(rows):
        return lance.write_dataset(pa.table(rows), tmp_path, mode="append")

    def num_indices(ds):
        return ds.stats.index_stats("text_idx")["num_indices"]

    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1],
                "text": ["alpha base phrase", "beta base phrase"],
            }
        ),
        tmp_path,
    )
    ds.create_scalar_index("text", index_type="INVERTED", with_position=True)
    assert num_indices(ds) == 1

    ds = append_rows({"id": [2], "text": ["gamma delta phrase"]})
    ds.optimize.optimize_indices(num_indices_to_merge=0)
    assert num_indices(ds) == 2

    ds = append_rows({"id": [3], "text": ["epsilon zeta phrase"]})
    ds.optimize.optimize_indices(num_indices_to_merge=1)
    assert num_indices(ds) == 2
    assert ds.to_table(full_text_query="epsilon")["id"].to_pylist() == [3]

    ds = append_rows({"id": [4], "text": ["eta theta phrase"]})
    ds.optimize.optimize_indices(num_indices_to_merge=0)
    assert num_indices(ds) == 3

    ds.optimize.optimize_indices(num_indices_to_merge=2)
    assert num_indices(ds) == 2
    assert ds.to_table(full_text_query=PhraseQuery("eta theta", "text"))[
        "id"
    ].to_pylist() == [4]

    ds = append_rows({"id": [5], "text": ["iota kappa phrase"]})
    ds.optimize.optimize_indices(num_indices_to_merge=0)
    assert num_indices(ds) == 3

    ds.optimize.optimize_indices(num_indices_to_merge=10)
    assert num_indices(ds) == 1
    assert ds.to_table(full_text_query="alpha")["id"].to_pylist() == [0]
    assert ds.to_table(full_text_query="iota")["id"].to_pylist() == [5]


def test_fts_optimize_segment_size_ratio(tmp_path):
    def rows(start, count):
        text = [f"word{i} phrase" for i in range(start, start + count)]
        return pa.table({"id": range(start, start + count), "text": text})

    ds = lance.write_dataset(rows(0, 100), tmp_path)
    ds.create_scalar_index("text", index_type="INVERTED")
    segments = []
    for i in range(4):
        ds = lance.write_dataset(rows(100 + 10 * i, 10), tmp_path, mode="append")
        ds.optimize.optimize_indices(segment_size_ratio=1.5)
        segments.append(ds.stats.index_stats("text_idx")["num_indices"])
    assert segments == [2, 2, 3, 2]
    for i in [0, 105, 139]:
        assert ds.to_table(full_text_query=f"word{i}")["id"].to_pylist() == [i]


@pytest.mark.parametrize("base_tokenizer", ["simple", "icu"])
def test_fts_score(tmp_path, base_tokenizer):
    # the number of tokens matters for scoring,
    # make a table that all docs have the same number of tokens
    data = pa.table(
        {
            "id": [1, 2, 3],
            "text": ["lance database test", "full text search", "lance search text"],
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED", base_tokenizer=base_tokenizer)

    results = ds.to_table(full_text_query="lance search text")
    assert results.num_rows == 3
    assert results["id"].to_pylist() == [3, 2, 1]

    # Assert distributed FTS produces the same BM25 scores as single-machine
    assert_distributed_fts_consistency(
        data,
        "text",
        "lance search text",
        tmp_path,
        index_params={"with_position": False, "base_tokenizer": base_tokenizer},
    )


def test_fts_with_filter(tmp_path):
    data = pa.table(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "text": [
                "lance database test",
                "full text search",
                "lance search text",
                "some other content",
                "some other content",
                "some other content",
                "some other content",
                "some other content",
                "some other content",
                "some other content",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("id", "BTREE")
    ds.create_scalar_index("text", "INVERTED")

    results = ds.to_table(full_text_query="lance search text")
    assert results.num_rows == 3
    assert results["id"].to_pylist() == [3, 2, 1]

    score_id1 = results.column("_score")[2].as_py()

    results = ds.to_table(
        full_text_query="lance search text",
        filter="id <= 1",
        prefilter=True,
    )
    assert results.num_rows == 1
    assert results["id"].to_pylist() == [1]
    assert results.column("_score")[0].as_py() == score_id1

    plan = ds.scanner(
        full_text_query="lance search text", filter="id <= 1", prefilter=True
    ).analyze_plan()
    assert "index_comparisons=1" in plan

    # Assert distributed FTS with prefilter produces consistent results
    assert_distributed_fts_consistency(
        data,
        "text",
        "lance search text",
        tmp_path,
        index_params={"with_position": False},
        query_params={"filter": "id <= 1", "prefilter": True},
    )


def test_fts_on_list(tmp_path):
    data = pa.table(
        {
            "text": [
                ["lance database", "the", "search"],
                ["lance database"],
                ["lance", "search"],
                ["database", "search"],
                ["unrelated", "doc"],
            ]
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED", with_position=True)

    results = ds.to_table(full_text_query="lance")
    assert results.num_rows == 3

    results = ds.to_table(full_text_query=PhraseQuery("lance database", "text"))
    assert results.num_rows == 2

    # Append new data without fts index, then query.
    ds.insert(data)
    results = ds.to_table(full_text_query="lance")
    assert results.num_rows == 6


@pytest.mark.parametrize("index_type", ["inverted", "fts"])
def test_fts_index_config_document_granularity(tmp_path, index_type):
    tags = [["alpha beta", "gamma alpha"], ["beta"], ["alpha"]]
    ds = lance.write_dataset(pa.table({"id": [0, 1, 2], "tags": tags}), tmp_path)
    config = IndexConfig(
        index_type=index_type, parameters={"document_granularity": "list_element"}
    )
    expected = sorted(
        (row, [pos])
        for row, elements in enumerate(tags)
        for pos, text in enumerate(elements)
        if "alpha" in text.split()
    )

    def search():
        return ds.to_table(full_text_query=MatchQuery("alpha", "tags"))

    ds.create_scalar_index("tags", config, name="tags_idx")
    hits = search()
    assert "_doc_index" in hits.schema.names
    assert (
        sorted(zip(hits["id"].to_pylist(), hits["_doc_index"].to_pylist())) == expected
    )

    # An explicit argument still takes precedence over the config.
    ds.create_scalar_index(
        "tags", config, name="tags_idx", document_granularity=DocumentGranularity.ROW
    )
    hits = search()
    assert "_doc_index" not in hits.schema.names
    assert sorted(hits["id"].to_pylist()) == [0, 2]


@pytest.mark.parametrize("index_type", ["inverted", "fts"])
def test_fts_index_config_explicit_options(tmp_path, index_type):
    text = ["Hello world", "world hello", "hello there", "HELLO-world again"]
    ds = lance.write_dataset(pa.table({"id": range(4), "text": text}), tmp_path)
    options = dict(with_position=True, lower_case=False, base_tokenizer="whitespace")

    def build(config):
        ds.create_scalar_index("text", config, name="text_idx", **options)
        (params,) = [s["params"] for s in ds.stats.index_stats("text_idx")["segments"]]
        phrase = ds.to_table(full_text_query=PhraseQuery("Hello world", "text"))
        match = ds.to_table(full_text_query=MatchQuery("hello", "text"))
        return params, sorted(phrase["id"].to_pylist()), sorted(match["id"].to_pylist())

    # The same options with a string index type are the reference.
    expected = build("INVERTED")
    assert expected[1:] == ([0], [1, 2])

    # Explicit options override the config, and its other parameters still apply.
    config = IndexConfig(index_type, {"with_position": False, "stem": False})
    params, phrase, match = build(config)
    assert params == {**expected[0], "stem": False}
    assert (phrase, match) == expected[1:]


@pytest.mark.parametrize("index_type", ["inverted", "fts"])
@pytest.mark.parametrize(("config_version", "explicit_version"), [(1, 2), (2, 1)])
def test_fts_index_config_explicit_format_version(
    tmp_path, index_type, config_version, explicit_version
):
    ds = lance.write_dataset(pa.table({"text": ["hello world"]}), tmp_path)

    def build(config):
        ds.create_scalar_index(
            "text", config, name="text_idx", format_version=explicit_version
        )
        (index,) = ds.describe_indices()
        return index.segments[0].index_version

    # The same call with a string index type is the reference.
    assert build("INVERTED") == explicit_version
    # An explicit format_version overrides the one in the config.
    config = IndexConfig(index_type, {"format_version": config_version})
    assert build(config) == explicit_version


@pytest.mark.parametrize(
    "list_type",
    [
        pa.list_(pa.string()),
        pa.list_(pa.large_string()),
        pa.large_list(pa.string()),
        pa.large_list(pa.large_string()),
    ],
)
def test_fts_on_list_elements(tmp_path, list_type):
    data = pa.table(
        {
            "id": pa.array([0, 1, 2]),
            "tags": pa.array(
                [
                    ["alpha beta", "gamma alpha", None, "", "delta"],
                    ["beta", "gamma"],
                    None,
                ],
                type=list_type,
            ),
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    def hits(table):
        return sorted(zip(table["id"].to_pylist(), table["_doc_index"].to_pylist()))

    list_element = DocumentGranularity.LIST_ELEMENT
    query = MatchQuery("alpha", "tags", document_granularity=list_element)
    flat = ds.to_table(full_text_query=query)
    assert hits(flat) == [(0, [0]), (0, [1])]
    assert pa.types.is_list(flat.schema.field("_doc_index").type)
    assert flat.schema.field("_doc_index").type.value_type == pa.uint32()
    assert hits(
        ds.to_table(
            full_text_query=MatchQuery(
                "delta", "tags", document_granularity=list_element
            )
        )
    ) == [(0, [4])]

    ds.create_scalar_index(
        "tags",
        "INVERTED",
        with_position=True,
        document_granularity=list_element,
    )
    ds.create_scalar_index(
        "tags",
        IndexConfig(index_type="inverted", parameters={"with_position": True}),
        document_granularity=list_element,
    )
    inferred = ds.to_table(full_text_query=MatchQuery("alpha", "tags"))
    assert hits(inferred) == [(0, [0]), (0, [1])]
    with pytest.raises(ValueError, match=r"requested Row.*ListElement"):
        ds.to_table(
            full_text_query=MatchQuery(
                "alpha", "tags", document_granularity=DocumentGranularity.ROW
            )
        )

    ds.create_scalar_index("tags", "INVERTED", with_position=True)
    index_names = {index.name for index in ds.describe_indices()}
    assert {"tags_idx", "tags_list_element_idx"}.issubset(index_names)
    row_auto = ds.to_table(full_text_query="alpha")
    assert row_auto["id"].to_pylist() == [0]
    assert "_doc_index" not in row_auto.column_names
    with pytest.raises(ValueError, match=r"ambiguous.*document_granularity"):
        ds.to_table(full_text_query=MatchQuery("alpha", "tags"))
    indexed = ds.to_table(full_text_query=query)
    assert hits(indexed) == [(0, [0]), (0, [1])]
    assert pa.types.is_list(indexed.schema.field("_doc_index").type)
    assert indexed.schema.field("_doc_index").type.value_type == pa.uint32()
    filtered = ds.to_table(full_text_query=query, filter="id = 0", prefilter=True)
    assert hits(filtered) == [(0, [0]), (0, [1])]
    assert hits(
        ds.to_table(
            full_text_query=MatchQuery(
                "delta", "tags", document_granularity=list_element
            )
        )
    ) == [(0, [4])]

    phrase = ds.to_table(
        full_text_query=PhraseQuery(
            "beta gamma", "tags", document_granularity=list_element
        )
    )
    assert phrase.num_rows == 0
    assert hits(
        ds.to_table(
            full_text_query=PhraseQuery(
                "alpha beta", "tags", document_granularity=list_element
            )
        )
    ) == [(0, [0])]
    row_phrase = ds.to_table(
        full_text_query=PhraseQuery(
            "beta gamma",
            "tags",
            document_granularity=DocumentGranularity.ROW,
        )
    )
    assert sorted(row_phrase["id"].to_pylist()) == [0, 1]
    assert "_doc_index" not in row_phrase.column_names

    ds.insert(
        pa.table(
            {
                "id": pa.array([3]),
                "tags": pa.array([["alpha", "alpha again"]], type=list_type),
            }
        )
    )
    assert hits(ds.to_table(full_text_query=query)) == [
        (0, [0]),
        (0, [1]),
        (3, [0]),
        (3, [1]),
    ]

    with pytest.raises(RuntimeError, match=r"tags\[\*\]"):
        ds.create_scalar_index(
            "tags[*]",
            "INVERTED",
            document_granularity=list_element,
        )


def test_fts_on_nested_text_lists(tmp_path):
    captions = pa.array(
        [
            [["red apple", None], None, ["green"]],
            [],
            None,
            [[None]],
            [["green"], ["red berry"]],
        ],
        type=pa.list_(pa.large_list(pa.string())),
    )
    ds = lance.write_dataset(
        pa.table({"id": range(len(captions)), "captions": captions}),
        tmp_path,
        max_rows_per_file=2,
    )
    unit = DocumentGranularity.LIST_ELEMENT
    query = MatchQuery("red", "captions", document_granularity=unit)
    ds.create_scalar_index("captions", "INVERTED", document_granularity=unit)

    hits = ds.to_table(columns=["id"], full_text_query=query, fast_search=True)
    assert sorted(zip(hits["id"].to_pylist(), hits["_doc_index"].to_pylist())) == [
        (0, [0, 0]),
        (4, [1, 0]),
    ]


def test_fts_fuzzy_query(tmp_path):
    data = pa.table(
        {
            "text": [
                "fa",
                "fo",  # spellchecker:disable-line
                "fob",
                "focus",
                "foo",
                "food",
                "foul",
            ]
        }
    )

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED")

    results = ds.to_table(
        full_text_query=MatchQuery("foo", "text", fuzziness=1),
    )
    assert results.num_rows == 4
    assert set(results["text"].to_pylist()) == {
        "foo",
        "fo",  # 1 deletion # spellchecker:disable-line
        "fob",  # 1 substitution
        "food",  # 1 insertion
    }

    results = ds.to_table(
        full_text_query=MatchQuery("foo", "text", fuzziness=1, max_expansions=3),
    )
    assert results.num_rows == 3

    # prefix matching
    results = ds.to_table(
        full_text_query=MatchQuery("foo", "text", fuzziness=1, prefix_length=3)
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "foo",
        "food",
    }

    # Assert distributed FTS produces consistent fuzzy query results
    assert_distributed_fts_consistency(
        data,
        "text",
        MatchQuery("foo", "text", fuzziness=1),
        tmp_path,
        index_params={"with_position": False},
    )


@pytest.mark.parametrize("coverage", ["flat", "partial", "full"])
def test_fts_auto_fuzziness(tmp_path, coverage):
    data = pa.table(
        {
            "id": range(8),
            "text": [
                "borrow checker rules",
                "ax",
                "rocket",
                None,
                "brow",
                "ox",
                "ticket",
                None,
            ],
        }
    )
    ds = lance.write_dataset(data.slice(0, 4), tmp_path)
    if coverage == "partial":
        ds.create_scalar_index("text", "INVERTED")
    ds.insert(data.slice(4))
    if coverage == "full":
        ds.create_scalar_index("text", "INVERTED")
    elif coverage == "partial":
        assert ds.stats.index_stats("text_idx")["num_unindexed_rows"] == 4

    typo = "borow"  # spellchecker:disable-line
    for term, options, expected in [
        (typo, {}, []),
        (typo, {"fuzziness": 0}, []),
        (typo, {"fuzziness": 1}, [0, 4]),
        (typo, {"fuzziness": None}, [0, 4]),
        (typo, {"fuzziness": None, "max_expansions": 1}, [0]),
        ("ax", {"fuzziness": None}, [1]),
        ("oxx", {"fuzziness": None}, [5]),
        ("rocket", {"fuzziness": 1}, [2]),
        ("rocket", {"fuzziness": None}, [2, 6]),
    ]:
        query = MatchQuery(term, "text", **options)
        rows = ds.to_table(columns=["id", "_score"], full_text_query=query)
        assert sorted(rows["id"].to_pylist()) == expected, (term, options)


@pytest.mark.parametrize("coverage", ["flat", "partial", "full"])
def test_fts_last_as_prefix(tmp_path, coverage):
    data = pa.table(
        {
            "id": range(8),
            "text": [
                "lazy walrus",
                "quick fox",
                "walnut tree",
                None,
                "wall street",
                "lazy wallaby",
                "lazy cat",
                "walk",
            ],
        }
    )
    ds = lance.write_dataset(data.slice(0, 4), tmp_path)
    if coverage == "partial":
        ds.create_scalar_index("text", "INVERTED")
    ds.insert(data.slice(4))
    if coverage == "full":
        ds.create_scalar_index("text", "INVERTED")

    and_ = {"operator": FullTextOperator.AND}
    for terms, options, expected in [
        ("wal", {"last_as_prefix": False}, []),
        ("wal", {}, [0, 2, 4, 5, 7]),
        ("lazy wal", {}, [0, 2, 4, 5, 6, 7]),
        ("lazy wal", and_, [0, 5]),
        # Only the last term is a prefix, so `wal` must match exactly.
        ("wal lazy", and_, []),
        # The two smallest expansions are `walk` and `wall`.
        ("wal", {"max_expansions": 2}, [4, 7]),
        ("lazx wal", {**and_, "fuzziness": 1}, [0, 5]),
    ]:
        options = {"last_as_prefix": True, **options}
        query = MatchQuery(terms, "text", **options)
        rows = ds.to_table(columns=["id", "_score"], full_text_query=query)
        assert sorted(rows["id"].to_pylist()) == expected, (terms, options)


def test_fts_phrase_query(tmp_path):
    data = pa.table(
        {
            "text": [
                "frodo was a puppy",
                "frodo was a happy puppy",
                "frodo was a very happy puppy",
                "frodo was a puppy with a tail",
            ]
        }
    )

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index(
        "text", "INVERTED", with_position=True, remove_stop_words=False
    )

    results = ds.to_table(
        full_text_query='"frodo was a puppy"',
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
    }

    results = ds.to_table(
        full_text_query=PhraseQuery("frodo was a puppy", "text"),
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
    }

    results = ds.to_table(full_text_query=PhraseQuery("frodo was happy", "text"))
    assert results.num_rows == 0

    results = ds.to_table(
        full_text_query=PhraseQuery("frodo was happy", "text", slop=1)
    )
    assert results.num_rows == 1

    results = ds.to_table(
        full_text_query=PhraseQuery("frodo was happy", "text", slop=2)
    )
    assert results.num_rows == 2

    # Assert distributed FTS produces consistent phrase query results
    assert_distributed_fts_consistency(
        data,
        "text",
        PhraseQuery("frodo was a puppy", "text"),
        tmp_path,
        index_params={"with_position": True, "remove_stop_words": False},
    )


# With allow_text_fallback, an index without positions answers a phrase query by
# confirming the candidates of its conjunction on their text. These tests check
# it against an index with positions on the same rows: same rows, same scores.
PHRASE_FALLBACK_WORDS = (
    "the a of quick brown fox foxes jumps jumping jumped over lazy dog dogs "
    "river bank new york city Quick Brown"
).split()
PHRASE_FALLBACK_PHRASES = [
    "quick brown fox",
    "the quick brown foxes",
    "jumped over the lazy dog",
    "new york city",
    "fox jumps",
    "Brown Fox",
]
PHRASE_FALLBACK_QUERIES = {
    "exact": ("quick brown fox", 0),
    "two_terms": ("brown fox", 0),
    "stemmed_with_stop_words": ("jumping over the lazy dogs", 0),
    "three_terms": ("new york city", 0),
    "single_term": ("dog", 0),
    "only_stop_words": ("of the", 0),
    "sloppy": ("fox brown", 2),
    "sloppy_gap": ("quick fox", 1),
    "sloppy_four_terms": ("quick brown fox jumps", 3),
}
PHRASE_FALLBACK_SEARCHES = {
    "unlimited": {},
    "limit_10": {"limit": 10},
    "limit_100": {"limit": 100},
    "offset": {"limit": 10, "offset": 5},
    "prefilter": {"limit": 10, "filter": "id % 3 = 0", "prefilter": True},
    "postfilter": {"limit": 10, "filter": "id % 3 = 0", "prefilter": False},
}
PHRASE_FALLBACK_LAYOUTS = {
    "one_segment": ("one_segment", {}),
    "unstemmed": (
        "one_segment",
        {"stem": False, "remove_stop_words": False, "lower_case": False},
    ),
    "two_segments": ("two_segments", {}),
    "unindexed_fragment": ("unindexed_fragment", {}),
    "deletions": ("deletions", {}),
}


def phrase_fallback_table(start, num_rows, seed):
    rng = random.Random(seed)
    texts = []
    for _ in range(num_rows):
        words = rng.choices(PHRASE_FALLBACK_WORDS, k=rng.randint(3, 14))
        if rng.random() < 0.3:
            at = rng.randint(0, len(words))
            phrase = rng.choice(PHRASE_FALLBACK_PHRASES).split()
            words = [*words[:at], *phrase, *words[at:]]
        texts.append(" ".join(words))
    texts[::97] = [None if row % 2 else "" for row in range(len(texts[::97]))]
    return pa.table({"id": range(start, start + num_rows), "text": texts})


def build_phrase_fallback_dataset(path, layout, params, with_position):
    ds = lance.write_dataset(
        phrase_fallback_table(0, 1200, 0), path, max_rows_per_file=400
    )
    ds.create_scalar_index("text", "INVERTED", with_position=with_position, **params)
    if layout == "one_segment":
        return ds
    ds = lance.write_dataset(phrase_fallback_table(1200, 400, 1), path, mode="append")
    if layout == "two_segments":
        ds.optimize.optimize_indices(num_indices_to_merge=0)
        assert ds.stats.index_stats("text_idx")["num_indices"] == 2
    if layout == "deletions":
        ds.delete("id % 5 = 0")
    return ds


@pytest.fixture(scope="module")
def phrase_fallback_datasets(tmp_path_factory):
    root = tmp_path_factory.mktemp("phrase_fallback")
    datasets = {}
    for name, (layout, params) in PHRASE_FALLBACK_LAYOUTS.items():
        datasets[name] = tuple(
            build_phrase_fallback_dataset(
                root / f"{name}_{with_position}", layout, params, with_position
            )
            for with_position in (True, False)
        )
    return datasets


def scored_rows(ds, query, **search):
    rows = ds.to_table(columns=["id", "_score"], full_text_query=query, **search)
    return sorted(zip(rows["id"].to_pylist(), rows["_score"].to_pylist()))


def assert_same_phrase_hits(positioned, unpositioned, query, **search):
    expected = scored_rows(positioned, query, **search)
    actual = scored_rows(unpositioned, query, **search)
    if "limit" not in search:
        assert actual == expected
        return
    # Without stable row ids, a bounded search may cut the rows tied at its
    # boundary scores either way, so those rows only have to be matches.
    window_search = dict(search)
    if not search.get("prefilter", True):
        del window_search["filter"], window_search["prefilter"]
    window = [score for _, score in scored_rows(positioned, query, **window_search)]
    edges = {min(window), max(window)} if window else set()
    assert [hit for hit in actual if hit[1] not in edges] == [
        hit for hit in expected if hit[1] not in edges
    ]
    unbounded = {k: v for k, v in search.items() if k not in ("limit", "offset")}
    assert set(actual) <= set(scored_rows(positioned, query, **unbounded))
    if search.get("prefilter", True):
        assert len(actual) == len(expected)


def phrase_text_rechecks(ds, query, **search):
    plan = ds.scanner(
        columns=["id", "_score"], full_text_query=query, **search
    ).analyze_plan()
    # Counts print as "512" or, from a thousand, as "2.01 K".
    counts = re.findall(r"phrase_text_rechecks=([\d.]+) ?([KM]?)", plan)
    scales = {"": 1, "K": 1e3, "M": 1e6}
    return sum(float(value) * scales[scale] for value, scale in counts)


@pytest.mark.parametrize("query_name", PHRASE_FALLBACK_QUERIES)
@pytest.mark.parametrize("layout", PHRASE_FALLBACK_LAYOUTS)
def test_phrase_without_positions_matches_positions(
    phrase_fallback_datasets, layout, query_name
):
    positioned, unpositioned = phrase_fallback_datasets[layout]
    text, slop = PHRASE_FALLBACK_QUERIES[query_name]
    query = PhraseQuery(text, "text", slop=slop, allow_text_fallback=True)
    for search in PHRASE_FALLBACK_SEARCHES.values():
        assert_same_phrase_hits(positioned, unpositioned, query, **search)
    if query_name == "exact":
        # The flag has no effect on an index with positions.
        default = PhraseQuery(text, "text", slop=slop)
        assert scored_rows(positioned, query) == scored_rows(positioned, default)
        assert phrase_text_rechecks(positioned, query) == 0
        assert phrase_text_rechecks(unpositioned, query) > 0


def test_phrase_without_positions_top_k_reads_past_first_batch(tmp_path):
    # Two thousand short rows hold both terms out of order and outscore every
    # row with the phrase, so the top 10 are confirmed only after the walk has
    # widened its search several times. Later phrase rows are shorter and score
    # higher, so confirming in row order would return the wrong ten.
    texts = ["fox and brown" if row % 2 else "fox brown" for row in range(2000)]
    filler = "river bank money city".split()
    for phrase_row in range(40):
        texts += [" ".join(filler[: 1 + row % 4]) for row in range(24)]
        texts.append(" ".join(["brown fox", *filler * (1 + (39 - phrase_row) // 4)]))
    table = pa.table({"id": range(len(texts)), "text": texts})
    query = PhraseQuery("brown fox", "text", allow_text_fallback=True)
    datasets = []
    for with_position in (True, False):
        ds = lance.write_dataset(table, tmp_path / str(with_position))
        ds.create_scalar_index("text", "INVERTED", with_position=with_position)
        datasets.append(ds)
    positioned, unpositioned = datasets
    for limit in (1, 10, 39, 40, 41):
        assert_same_phrase_hits(positioned, unpositioned, query, limit=limit)
    assert_same_phrase_hits(positioned, unpositioned, query)
    assert len(scored_rows(positioned, query, limit=10)) == 10
    assert phrase_text_rechecks(unpositioned, query, limit=10) > 2000


@pytest.mark.parametrize("stable_row_ids", [False, True])
@pytest.mark.parametrize("num_tied", [30, 300])
def test_phrase_without_positions_ties_at_cutoff(tmp_path, stable_row_ids, num_tied):
    # Every phrase row has the same score, so the cutoff falls inside a tie.
    texts = []
    for _ in range(num_tied):
        texts += ["quick brown fox", "fox quick brown", "brown quick fox"]
    table = pa.table({"id": range(len(texts)), "text": texts})
    query = PhraseQuery("quick brown fox", "text", allow_text_fallback=True)
    datasets = []
    for with_position in (True, False):
        ds = lance.write_dataset(
            table,
            tmp_path / str(with_position),
            max_rows_per_file=100,
            enable_stable_row_ids=stable_row_ids,
        )
        ds.create_scalar_index("text", "INVERTED", with_position=with_position)
        datasets.append(ds)
    positioned, unpositioned = datasets
    for limit in (10, num_tied - 1, None):
        if stable_row_ids or limit is None:
            # Stable row ids order a tie at the cutoff by row id.
            expected = scored_rows(positioned, query, limit=limit)
            assert scored_rows(unpositioned, query, limit=limit) == expected
        else:
            assert_same_phrase_hits(positioned, unpositioned, query, limit=limit)


def test_phrase_without_positions_code_analyzer(tmp_path):
    rng = random.Random(0)
    names = ["new_value", "new_table", "load_dataset", "make_data", "getUserName"]
    texts = [" ".join(rng.choices(names, k=4)) for _ in range(1000)]
    for row in range(0, 1000, 37):
        texts[row] += " new_dataset get_user_name"
    table = pa.table({"id": range(1000), "code": texts})
    datasets = []
    for with_position in (True, False):
        ds = lance.write_dataset(table, tmp_path / str(with_position))
        ds.create_scalar_index(
            "code",
            "INVERTED",
            analyzer="code",
            split_identifiers=True,
            preserve_original=True,
            with_position=with_position,
        )
        datasets.append(ds)
    positioned, unpositioned = datasets
    for text in ["new_dataset", "user name", "load_dataset make_data", "getUserName"]:
        query = PhraseQuery(text, "code", allow_text_fallback=True)
        assert_same_phrase_hits(positioned, unpositioned, query, limit=10)
        assert_same_phrase_hits(positioned, unpositioned, query)


def test_phrase_without_positions_errors(tmp_path):
    data = pa.table({"text": ["quick brown fox", "brown fox", "quick fox"]})
    ds = lance.write_dataset(data, tmp_path / "simple")
    ds.create_scalar_index("text", "INVERTED", with_position=False)
    with pytest.raises(
        ValueError, match="with_position=True.* set allow_text_fallback=True"
    ):
        ds.to_table(full_text_query=PhraseQuery("brown fox", "text"))

    ds = lance.write_dataset(data, tmp_path / "ngram")
    ds.create_scalar_index(
        "text", "INVERTED", base_tokenizer="ngram", with_position=False
    )
    with pytest.raises(ValueError, match="allow_text_fallback does not support"):
        query = PhraseQuery("brown fox", "text", allow_text_fallback=True)
        ds.to_table(full_text_query=query)


def test_fts_boost_query(tmp_path):
    data = pa.table(
        {
            "text": [
                "frodo was a puppy",
                "frodo was a happy puppy",
                "frodo was a puppy with a tail",
            ]
        }
    )

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED", with_position=True)
    results = ds.to_table(
        full_text_query=BoostQuery(
            MatchQuery("puppy", "text"),
            MatchQuery("happy", "text"),
            negative_boost=0.5,
        ),
    )
    assert results.num_rows == 3
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
        "frodo was a happy puppy",
    }

    # boost using phrase
    results = ds.to_table(
        full_text_query=BoostQuery(
            MatchQuery("puppy", "text"),
            PhraseQuery("a happy puppy", "text"),
            negative_boost=0.5,
        ),
    )

    assert results.num_rows == 3
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
        "frodo was a happy puppy",
    }


def test_fts_multi_match_query(tmp_path):
    data = pa.table(
        {
            "title": ["title common", "title hello", "title vector"],
            "content": ["content world", "content database", "content common"],
        }
    )

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("title", "INVERTED")
    ds.create_scalar_index("content", "INVERTED")

    results = ds.to_table(
        full_text_query=MultiMatchQuery("common", ["title", "content"]),
    )
    assert set(results["title"].to_pylist()) == {"title common", "title vector"}
    assert set(results["content"].to_pylist()) == {"content world", "content common"}

    # Assert distributed FTS produces consistent multi-match query results
    assert_distributed_fts_consistency(
        data,
        ["title", "content"],
        MultiMatchQuery("common", ["title", "content"]),
        tmp_path,
        index_params={"with_position": False},
    )


@pytest.mark.parametrize(
    "operator,combined_ids,multi_ids",
    [
        # combined_fields treats the columns as one virtual field, so AND matches
        # when each term appears in any field (rows 0 and 1); best_fields AND only
        # matches row 1, where a single field holds both terms.
        (FullTextOperator.AND, {0, 1}, {1}),
        (FullTextOperator.OR, {0, 1, 2}, {0, 1, 2}),
    ],
)
def test_fts_combined_fields_query(tmp_path, operator, combined_ids, multi_ids):
    data = pa.table(
        {
            "id": [0, 1, 2],
            # row 0 splits the terms across fields, row 1 has both in one field,
            # row 2 has only "john".
            "title": ["john", "john smith", "john"],
            "body": ["smith", "foo", "alice"],
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("title", "INVERTED")
    ds.create_scalar_index("body", "INVERTED")

    def ids(query):
        return set(ds.to_table(full_text_query=query, columns=["id"])["id"].to_pylist())

    assert (
        ids(CombinedFieldsQuery("john smith", ["title", "body"], operator=operator))
        == combined_ids
    )
    assert (
        ids(MultiMatchQuery("john smith", ["title", "body"], operator=operator))
        == multi_ids
    )


def test_fts_combined_fields_boost_validation(tmp_path):
    # Per-column boosts must be >= 1 (Lucene CombinedFieldQuery constraint), and
    # the boost count must match the column count.
    data = pa.table({"title": ["hello"], "body": ["world"]})
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("title", "INVERTED")
    ds.create_scalar_index("body", "INVERTED")

    with pytest.raises(ValueError, match="boost"):
        CombinedFieldsQuery("hello", ["title", "body"], boosts=[0.5, 1.0])
    with pytest.raises(ValueError):
        CombinedFieldsQuery("hello", ["title", "body"], boosts=[1.0])

    # Fractional weights >= 1 are accepted.
    result = ds.to_table(
        full_text_query=CombinedFieldsQuery(
            "hello", ["title", "body"], boosts=[1.5, 1.0]
        )
    )
    assert result.num_rows == 1


def test_fts_boolean_query(tmp_path):
    data = pa.table(
        {
            "text": [
                "frodo was a puppy",
                "frodo was a happy puppy",
                "frodo was a puppy with a tail",
            ]
        }
    )

    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED", with_position=True)

    query = MatchQuery("puppy", "text") & MatchQuery("happy", "text")
    results = ds.to_table(
        full_text_query=query,
    )
    assert results.num_rows == 1
    assert results["text"][0].as_py() == "frodo was a happy puppy"

    query = MatchQuery("tail", "text") | MatchQuery("happy", "text")
    results = ds.to_table(
        full_text_query=query,
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "frodo was a happy puppy",
        "frodo was a puppy with a tail",
    }

    results = ds.to_table(
        full_text_query=BooleanQuery(
            [
                (Occur.MUST, MatchQuery("puppy", "text")),
                (Occur.MUST_NOT, MatchQuery("happy", "text")),
            ]
        ),
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
    }

    results = ds.to_table(
        full_text_query=BooleanQuery(
            [
                (Occur.MUST, MatchQuery("puppy", "text")),
                (Occur.MUST_NOT, PhraseQuery("a happy puppy", "text")),
            ]
        ),
    )
    assert results.num_rows == 2
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
    }

    # Assert distributed FTS produces consistent boolean query results
    query_and = MatchQuery("puppy", "text") & MatchQuery("happy", "text")
    assert_distributed_fts_consistency(
        data, "text", query_and, tmp_path, index_params={"with_position": False}
    )


def test_fts_with_postfilter(tmp_path):
    tab = pa.table({"text": ["Frodo the puppy"] * 100, "id": range(100)})
    dataset = lance.write_dataset(tab, tmp_path)
    dataset.create_scalar_index("text", index_type="INVERTED", with_position=False)

    results = dataset.to_table(
        full_text_query="Frodo", filter="id = 7", prefilter=False
    )
    assert results.num_rows == 1

    dataset.create_scalar_index("id", index_type="BTREE")

    results = dataset.to_table(
        full_text_query="Frodo", filter="id = 7", prefilter=False
    )

    assert results.num_rows == 1


def test_fts_with_other_str_scalar_index(dataset):
    dataset.create_scalar_index("doc", index_type="INVERTED", with_position=False)
    dataset.create_scalar_index("doc2", index_type="BTREE")

    row = dataset.take(indices=[0], columns=["doc"])
    query = row.column(0)[0].as_py()
    query = query.split(" ")[0]

    assert dataset.to_table(full_text_query=query).num_rows > 0


def test_fts_all_deleted(dataset):
    dataset.create_scalar_index("doc", index_type="INVERTED", with_position=False)
    first_row_doc = dataset.take(indices=[0], columns=["doc"]).column(0)[0].as_py()
    dataset.delete(f"doc = '{first_row_doc}'")
    dataset.to_table(full_text_query=first_row_doc)


def test_fts_deleted_rows(tmp_path):
    data = pa.table({"text": ["lance is cool", "databases are cool", "search is neat"]})
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", "INVERTED")
    ds.insert(
        pa.table({"text": ["lance is cool", "databases are cool", "search is neat"]})
    )

    ds.delete("text = 'lance is cool'")
    results = ds.to_table(full_text_query="cool")
    assert results.num_rows == 2


def test_fts_deleted_rows_with_stable_row_ids(tmp_path):
    # Regression test: stable-row-id prefiltering must not leak deleted rows.
    data = pa.table(
        {
            "text": [f"dup_{i}" for i in range(200)],
            "category": [["A", "B", "C", "D", "E"][i % 5] for i in range(200)],
        }
    )
    ds = lance.write_dataset(data, tmp_path, enable_stable_row_ids=True)
    ds.create_scalar_index("text", "INVERTED")

    assert ds.to_table(full_text_query="dup", prefilter=True).num_rows == 200

    ds.delete("category = 'A'")
    assert ds.to_table(full_text_query="dup", prefilter=True).num_rows == 160


def test_index_after_merge_insert(tmp_path):
    # This regresses a defect where a horizontal merge insert was not taking modified
    # fragments out of the index if the column is modified.
    dataset = lance.write_dataset(
        pa.table({"id": range(100), "payload": range(100), "other": range(100)}),
        tmp_path,
    )
    dataset.create_scalar_index("id", index_type="BTREE")
    dataset.create_scalar_index("payload", index_type="BTREE")

    assert dataset.to_table(filter="payload >= 30").num_rows == 70

    # Partial merge insert triggers horizontal merge insert
    dataset.merge_insert(
        "id"
    ).when_matched_update_all().when_not_matched_insert_all().execute(
        pa.table({"id": range(50, 150), "payload": [0] * 100})
    )

    assert dataset.to_table(filter="payload >= 30").num_rows == 20


def test_lindera_load_config_fallback(tmp_path, lindera_ipadic, monkeypatch):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
                "東京国際空港",
                "羽田空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(OSError):
        ds.create_scalar_index(
            "text", "INVERTED", base_tokenizer="lindera/load_config_fallback"
        )

    config_path = os.path.join(
        os.path.dirname(__file__),
        "models/lindera/load_config_fallback/config_not_exists.yml",
    )
    monkeypatch.setenv("LINDERA_CONFIG_PATH", config_path)
    with pytest.raises(OSError):
        ds.create_scalar_index(
            "text", "INVERTED", base_tokenizer="lindera/load_config_fallback"
        )

    config_path = os.path.join(
        os.path.dirname(__file__), "models/lindera/load_config_fallback/config_env.yml"
    )
    monkeypatch.setenv("LINDERA_CONFIG_PATH", config_path)
    ds.create_scalar_index(
        "text", "INVERTED", base_tokenizer="lindera/load_config_fallback"
    )
    results = ds.to_table(
        full_text_query="成田",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_lindera_load_config_priority(tmp_path, lindera_ipadic, monkeypatch):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
                "東京国際空港",
                "羽田空港",
            ],
        }
    )
    config_path = os.path.join(
        os.path.dirname(__file__), "models/lindera/load_config_priority/config_env.yml"
    )
    monkeypatch.setenv("LINDERA_CONFIG_PATH", config_path)
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index(
        "text", "INVERTED", base_tokenizer="lindera/load_config_priority"
    )
    results = ds.to_table(
        full_text_query="成田",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]

    results = ds.to_table(
        full_text_query="ほげほげ",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_indexed_filter_with_fts_index_with_lindera_ipadic_jp_tokenizer(
    tmp_path, lindera_ipadic
):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
                "東京国際空港",
                "羽田空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="lindera/ipadic")

    results = ds.to_table(
        full_text_query="成田",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_lindera_ipadic_jp_tokenizer_invalid_user_dict_path(tmp_path, lindera_ipadic):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(OSError):
        ds.create_scalar_index(
            "text", "INVERTED", base_tokenizer="lindera/invalid_dict"
        )


def test_lindera_ipadic_jp_tokenizer_csv_user_dict_without_type(
    tmp_path, lindera_ipadic
):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(OSError):
        ds.create_scalar_index(
            "text", "INVERTED", base_tokenizer="lindera/invalid_dict2"
        )


def test_lindera_ipadic_jp_tokenizer_csv_user_dict(tmp_path, lindera_ipadic):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
                "東京国際空港",
                "羽田空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="lindera/user_dict")
    results = ds.to_table(
        full_text_query="成田",
        prefilter=True,
        with_row_id=True,
    )
    assert len(results) == 0
    results = ds.to_table(
        full_text_query="成田国際空港",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_lindera_ipadic_jp_tokenizer_bin_user_dict(tmp_path, lindera_ipadic):
    data = pa.table(
        {
            "text": [
                "成田国際空港",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="lindera/user_dict2")
    results = ds.to_table(
        full_text_query="成田",
        prefilter=True,
        with_row_id=True,
    )
    assert len(results) == 0
    results = ds.to_table(
        full_text_query="成田国際空港",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_jieba_tokenizer(tmp_path):
    set_language_model_path()
    data = pa.table(
        {
            "text": ["我们都有光明的前途", "光明的前途"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="jieba/default")
    results = ds.to_table(
        full_text_query="我们",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_icu_tokenizer(tmp_path):
    data = pa.table(
        {
            "text": ["Hello, こんにちは世界!", "Hello, こんにちは!"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="icu")
    results = ds.to_table(
        full_text_query="世界",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [0]


def test_icu_tokenizer_split_on_non_alphanumeric_default(tmp_path):
    data = pa.table({"text": ["hello_world"]})
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="icu",
        stem=False,
        remove_stop_words=False,
    )

    results = ds.to_table(full_text_query="hello", prefilter=True, with_row_id=True)
    assert results.num_rows == 0

    results = ds.to_table(
        full_text_query="hello_world", prefilter=True, with_row_id=True
    )
    assert results["_rowid"].to_pylist() == [0]


def test_icu_tokenizer_split_on_non_alphanumeric(tmp_path):
    data = pa.table(
        {
            "text": [
                "hello_world こんにちは世界",
                "alpha.beta",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index(
        "text",
        "INVERTED",
        base_tokenizer="icu/split",
        stem=False,
        remove_stop_words=False,
    )

    for query, expected_row_ids in [
        ("hello", [0]),
        ("world", [0]),
        ("世界", [0]),
        ("alpha", [1]),
        ("beta", [1]),
    ]:
        results = ds.to_table(full_text_query=query, prefilter=True, with_row_id=True)
        assert results["_rowid"].to_pylist() == expected_row_ids


def test_jieba_invalid_user_dict_tokenizer(tmp_path):
    set_language_model_path()
    data = pa.table(
        {
            "text": [
                "我们都有光明的前途",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(OSError):
        ds.create_scalar_index("text", "INVERTED", base_tokenizer="jieba/invalid_dict")


def test_jieba_invalid_main_dict_tokenizer(tmp_path):
    set_language_model_path()
    data = pa.table(
        {
            "text": [
                "我们都有光明的前途",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    with pytest.raises(OSError):
        ds.create_scalar_index("text", "INVERTED", base_tokenizer="jieba/invalid_dict2")


def test_jieba_user_dict_tokenizer(tmp_path):
    set_language_model_path()
    data = pa.table(
        {
            "text": ["我们都有光明的前途", "光明的前途"],
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="overwrite")
    ds.create_scalar_index("text", "INVERTED", base_tokenizer="jieba/user_dict")
    results = ds.to_table(
        full_text_query="的前",
        prefilter=True,
        with_row_id=True,
    )
    assert len(results) == 0
    results = ds.to_table(
        full_text_query="光明的前途",
        prefilter=True,
        with_row_id=True,
    )
    assert results["_rowid"].to_pylist() == [1, 0]


def test_bitmap_index(tmp_path: Path):
    """Test create bitmap index"""
    tbl = pa.Table.from_arrays(
        [pa.array([["a", "b", "c"][i % 3] for i in range(100)])], names=["a"]
    )
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("a", index_type="BITMAP")
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].index_type == "Bitmap"


@pytest.mark.parametrize("index_type", ["BTREE", "BITMAP"])
def test_scalar_index_on_dictionary_column(tmp_path: Path, index_type: str):
    values = pa.array([["a", "b", "c", None][i % 4] for i in range(100)])
    tbl = pa.table({"cat": values.dictionary_encode(), "x": range(100)})
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("cat", index_type=index_type)

    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["cat"]

    for predicate, expected in [
        ("cat = 'a'", 25),
        ("cat IN ('b', 'c')", 50),
        ("cat IS NULL", 25),
    ]:
        assert "ScalarIndexQuery" in dataset.scanner(filter=predicate).explain_plan()
        assert dataset.count_rows(predicate) == expected


def test_bitmap_empty_range(tmp_path: Path):
    data = pa.table({"c0": pa.array([1, 2, 3], type=pa.int64())})
    dataset = lance.write_dataset(data, tmp_path / "dataset")
    dataset.create_scalar_index("c0", index_type="BITMAP")
    filters = [
        "c0 BETWEEN 2 AND 1",
        "c0 > 2 AND c0 < 2",
        "c0 >= 2 AND c0 < 2",
        "c0 > 2 AND c0 <= 2",
    ]
    for filter_expr in filters:
        result = dataset.to_table(filter=filter_expr, use_scalar_index=True)
        assert result.num_rows == 0


def test_btree_remap_big_deletions(tmp_path: Path):
    # Write 15K rows in 3 fragments
    ds = lance.write_dataset(pa.table({"a": range(5000)}), tmp_path)
    ds = lance.write_dataset(
        pa.table({"a": range(5000, 10000)}), tmp_path, mode="append"
    )
    ds = lance.write_dataset(
        pa.table({"a": range(10000, 15000)}), tmp_path, mode="append"
    )

    # Create index (will have 4 pages)
    ds.create_scalar_index("a", index_type="BTREE")

    # Delete a lot of data (now there will only be two pages worth)
    ds.delete("a > 1000 AND a < 10000")

    # Run compaction (deletions will be materialized)
    ds.optimize.compact_files()

    # Reload dataset and ensure index still works
    ds = lance.dataset(tmp_path)

    for idx in [0, 500, 1000, 10000, 13000, 14000, 14999]:
        assert ds.to_table(filter=f"a = {idx}").num_rows == 1

    for idx in [1001, 5000, 8000, 9999]:
        assert ds.to_table(filter=f"a = {idx}").num_rows == 0


def test_bitmap_remap(tmp_path: Path):
    # Make one full fragment
    tbl = pa.Table.from_arrays(
        [pa.array([["a", "b"][i % 2] for i in range(10)])], names=["a"]
    )
    ds = lance.write_dataset(tbl, tmp_path, max_rows_per_file=10)

    # Make two half fragments
    tbl = pa.Table.from_arrays(
        [pa.array([["a", "b"][i % 2] for i in range(10)])], names=["a"]
    )
    ds = lance.write_dataset(tbl, tmp_path, max_rows_per_file=5, mode="append")

    # Create scalar index
    ds.create_scalar_index("a", index_type="BITMAP")

    # Run compaction (two partials will be remapped, full will not)
    compaction = ds.optimize.compact_files(target_rows_per_fragment=10)
    assert compaction.fragments_removed == 2

    for category in ["a", "b"]:
        # All rows should still be in index
        assert ds.count_rows(f"a = '{category}'") == 10


def test_ngram_index(tmp_path: Path):
    """Test create ngram index"""

    def test_with(tbl: pa.Table):
        dataset = lance.write_dataset(tbl, tmp_path / "dataset", mode="overwrite")
        dataset.create_scalar_index("words", index_type="NGRAM")
        indices = dataset.describe_indices()
        assert len(indices) == 1
        assert indices[0].index_type == "NGram"

        scan_plan = dataset.scanner(filter="contains(words, 'apple')").explain_plan(
            True
        )
        assert "ScalarIndexQuery: query=[contains(words" in scan_plan

        assert dataset.to_table(filter="contains(words, 'apple')").num_rows == 50
        assert dataset.to_table(filter="contains(words, 'banana')").num_rows == 25
        assert dataset.to_table(filter="contains(words, 'coconut')").num_rows == 25
        assert dataset.to_table(filter="contains(words, 'apples')").num_rows == 25
        assert (
            dataset.to_table(
                filter="contains(words, 'apple') AND contains(words, 'banana')"
            ).num_rows
            == 0
        )
        assert (
            dataset.to_table(
                filter="contains(words, 'apple') OR contains(words, 'banana')"
            ).num_rows
            == 75
        )

    tbl = pa.Table.from_arrays(
        [
            pa.array(
                [["apple", "apples", "banana", "coconut"][i % 4] for i in range(100)]
            )
        ],
        names=["words"],
    )
    test_with(tbl)

    # Test with large string
    tbl = pa.Table.from_arrays(
        [
            pa.array(
                [["apple", "apples", "banana", "coconut"][i % 4] for i in range(100)],
                type=pa.large_string(),
            )
        ],
        names=["words"],
    )
    test_with(tbl)


def test_zonemap_index(tmp_path: Path):
    """Test create zonemap index"""
    tbl = pa.Table.from_arrays([pa.array([i for i in range(8193)])], names=["values"])
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("values", index_type="ZONEMAP")
    indices = dataset.describe_indices()
    assert len(indices) == 1

    # Get detailed index statistics
    index_stats = dataset.stats.index_stats("values_idx")
    assert index_stats["index_type"] == "ZoneMap"
    assert "indices" in index_stats
    assert len(index_stats["indices"]) == 1

    # Verify zonemap statistics
    zonemap_stats = index_stats["indices"][0]
    assert zonemap_stats["rows_per_zone"] == 8192
    assert zonemap_stats["num_zones"] == 2  # Should have 2 zones (8192 rows + 1 row)

    # Test that the zonemap index is being used in the query plan
    scanner = dataset.scanner(filter="values > 50", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan

    # Verify the query returns correct results
    result = scanner.to_table()
    assert result.num_rows == 8142  # 51..8192


def test_zonemap_zone_size(tmp_path: Path):
    ds = lance.write_dataset(pa.table({"x": range(64 * 1024)}), tmp_path)

    def get_bytes_read():
        scan_stats = None

        def scan_stats_callback(stats: lance.ScanStatistics):
            nonlocal scan_stats
            scan_stats = stats

        ds.scanner(filter="x = 7", scan_stats_callback=scan_stats_callback).to_table()

        return scan_stats.bytes_read

    ds.create_scalar_index(
        "x",
        IndexConfig(index_type="zonemap", parameters={"rows_per_zone": 64}),
    )

    small_bytes_read = get_bytes_read()

    ds.create_scalar_index(
        "x",
        IndexConfig(index_type="zonemap", parameters={"rows_per_zone": 16 * 1024}),
    )

    large_bytes_read = get_bytes_read()

    assert small_bytes_read < large_bytes_read


@pytest.mark.parametrize("index_type", ["ZONEMAP", "BLOOMFILTER"])
def test_address_domain_index_with_stable_row_ids(tmp_path: Path, index_type):
    """Regression test for issue #7434.

    Address-domain scalar indices (zonemap, bloom filter) report matches as
    physical row addresses. On a stable-row-id dataset a row's stable id differs
    from its physical address in every fragment except fragment 0, so the index
    result must be translated back to the row-id domain before it prefilters the
    scan. Without that translation the index silently drops matching rows in
    fragments other than fragment 0 (often returning an empty result).
    """

    # A single value "a" is placed in non-adjacent fragments (0, 2, 4) so its
    # matching rows span multiple fragments and diverge from fragment 0.
    def block(v, n):
        return [v] * n

    vals = (
        block("a", 5_000)
        + block("b", 5_000)
        + block("a", 5_000)
        + block("c", 5_000)
        + block("a", 5_000)
    )
    tbl = pa.table({"category": pa.array(vals, pa.string()), "id": range(len(vals))})
    ds = lance.write_dataset(
        tbl, tmp_path, max_rows_per_file=5_000, enable_stable_row_ids=True
    )
    assert ds.has_stable_row_ids
    assert len(ds.get_fragments()) == 5

    true_count = ds.scanner(
        filter="category = 'a'", use_scalar_index=False
    ).count_rows()
    assert true_count == 15_000

    ds.create_scalar_index("category", index_type=index_type, replace=True)

    # The index must be consulted and must return the same rows as a full scan.
    assert "ScalarIndexQuery" in ds.scanner(filter="category = 'a'").explain_plan()
    indexed = ds.to_table(filter="category = 'a'", columns=["id"])
    assert indexed.num_rows == true_count
    assert sorted(indexed["id"].to_pylist()) == sorted(
        ds.to_table(filter="category = 'a'", columns=["id"], use_scalar_index=False)[
            "id"
        ].to_pylist()
    )


def test_zonemap_with_stable_row_ids_after_compaction(tmp_path: Path):
    """Zonemap results stay correct after a compaction relocates rows under
    stable row ids (physical address != stable id for the surviving rows)."""
    ds = lance.write_dataset(
        pa.table({"x": range(0, 5_000)}),
        tmp_path,
        max_rows_per_file=5_000,
        enable_stable_row_ids=True,
    )
    ds = lance.write_dataset(
        pa.table({"x": range(5_000, 10_000)}),
        tmp_path,
        mode="append",
        max_rows_per_file=5_000,
        enable_stable_row_ids=True,
    )
    # Delete part of the first fragment, then compact so surviving rows keep
    # their small stable ids but move to a freshly numbered fragment.
    ds.delete("x >= 1000 AND x < 2000")
    ds.optimize.compact_files(target_rows_per_fragment=100_000)
    ds = lance.dataset(tmp_path)
    assert len(ds.get_fragments()) == 1

    ds.create_scalar_index("x", index_type="ZONEMAP")

    filter_expr = "x >= 6000 AND x <= 6500"
    assert "ScalarIndexQuery" in ds.scanner(filter=filter_expr).explain_plan()
    expected = ds.to_table(filter=filter_expr, use_scalar_index=False)["x"].to_pylist()
    actual = ds.to_table(filter=filter_expr)["x"].to_pylist()
    assert sorted(actual) == sorted(expected) == list(range(6000, 6501))


def test_zonemap_deletion_handling(tmp_path: Path):
    """Test zonemap deletion handling"""
    data = pa.table(
        {
            "id": range(10),
            "value": [True, False] * 5,
        }
    )
    ds = lance.write_dataset(data, "memory://", max_rows_per_group=5)
    ds.delete("NOT value")
    assert ds.to_table(filter="value = True").num_rows == 5
    assert ds.to_table(filter="value = False").num_rows == 0
    ids = ds.to_table(filter="value = True")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]

    ds.create_scalar_index("value", index_type="zonemap")
    ids = ds.to_table(filter="value = True")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]

    # now create the index before deletion
    ds = lance.write_dataset(data, "memory://", max_rows_per_group=5)
    ds.create_scalar_index("value", index_type="zonemap")
    ds.delete("NOT value")
    assert ds.to_table(filter="value = True").num_rows == 5
    assert ds.to_table(filter="value = False").num_rows == 0
    ids = ds.to_table(filter="value = True")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]


@pytest.mark.parametrize("index_type", ["ZONEMAP", "BLOOMFILTER"])
def test_address_domain_index_not_query_with_stable_row_ids(tmp_path: Path, index_type):
    """Regression test: != queries return correct results on stable-row-id datasets.

    Address-domain indices (zonemap, bloom filter) search returns physical row
    addresses. Translation to row IDs happens at the Query leaf before the NOT
    node is evaluated, so the NOT operates on a correctly translated AllowList.
    Without the address-to-row-id translation the AllowList contains wrong IDs,
    and the subsequent NOT excludes the wrong rows.
    """
    vals = list(range(5_000)) + list(range(5_000, 10_000))
    tbl = pa.table({"x": vals})
    ds = lance.write_dataset(
        tbl, tmp_path, max_rows_per_file=5_000, enable_stable_row_ids=True
    )
    assert ds.has_stable_row_ids

    ds.create_scalar_index("x", index_type=index_type, replace=True)

    # Without address translation the NOT excludes the wrong rows, producing an
    # incorrect result set rather than crashing.
    expected = ds.to_table(filter="x != 42", use_scalar_index=False)["x"].to_pylist()
    actual = ds.to_table(filter="x != 42")["x"].to_pylist()
    assert sorted(actual) == sorted(expected)
    assert len(actual) == 9_999


def test_zonemap_index_remapping(tmp_path: Path):
    """Test zonemap index remapping after compaction and optimization"""
    # Create a dataset with 5 fragments by writing data in chunks
    # Each fragment will have 1000 rows, so we need 5000 total rows
    tbl = pa.Table.from_arrays([pa.array(range(0, 5000))], names=["values"])
    dataset = lance.write_dataset(tbl, tmp_path / "dataset", max_rows_per_file=1000)

    fragments = dataset.get_fragments()
    assert len(fragments) == 5

    # Train a zone map index
    dataset.create_scalar_index("values", index_type="ZONEMAP")
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].index_type == "ZoneMap"

    # Confirm the zone map index is used if you search the dataset
    scanner = dataset.scanner(filter="values > 2500", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan

    # Verify the query returns correct results
    result = scanner.to_table()
    assert result.num_rows == 2499  # 2501..4999

    # Run compaction to merge fragments
    compaction = dataset.optimize.compact_files(target_rows_per_fragment=2000)
    assert compaction.fragments_removed == 5
    assert len(dataset.get_fragments()) == 2

    # Check if the zone map index is no longer being used
    scanner = dataset.scanner(filter="values > 2500", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" not in plan

    # Run optimize indices to rebuild the index
    dataset.optimize.optimize_indices()

    # Confirm the zone map index is used again after optimization
    scanner = dataset.scanner(filter="values > 2500", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan

    # Verify the query returns correct results
    result = scanner.to_table()
    assert result.num_rows == 2499  # 2501..4999

    # Test with a different query to ensure index works properly
    scanner = dataset.scanner(filter="values BETWEEN 1000 AND 1500", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan

    result = scanner.to_table()
    assert result.num_rows == 501  # 1000..1500 inclusive


def test_exact_index_preferred_over_earlier_inexact_index(tmp_path: Path):
    """A btree answers a filter even when a zone map was created first."""
    values = pa.array([i % 50 for i in range(400)], pa.int64())
    table = pa.table({"same": values, "stale": values})
    dataset = lance.write_dataset(table, tmp_path / "dataset", max_rows_per_file=100)
    fragment_ids = [fragment.fragment_id for fragment in dataset.get_fragments()]
    assert len(fragment_ids) == 4

    # On `same` both indices cover every fragment.
    dataset.create_scalar_index("same", index_type="ZONEMAP", name="same_zonemap")
    dataset.create_scalar_index("same", index_type="BTREE", name="same_btree")
    # On `stale` the btree covers one fragment and the zone map covers them all.
    dataset.create_scalar_index("stale", index_type="ZONEMAP", name="stale_zonemap")
    segment = dataset.create_index_uncommitted(
        column="stale",
        index_type="BTREE",
        name="stale_btree",
        fragment_ids=fragment_ids[:1],
    )
    dataset = dataset.commit_existing_index_segments("stale_btree", "stale", [segment])

    def indices_used(filter: str) -> list[str]:
        return re.findall(r"@(\w+)\(", dataset.scanner(filter=filter).explain_plan())

    def row_ids(filter: str, use_scalar_index: bool) -> list[int]:
        rows = dataset.to_table(
            filter=filter, with_row_id=True, use_scalar_index=use_scalar_index
        )
        return sorted(rows["_rowid"].to_pylist())

    assert indices_used("same = 7") == ["same_btree"]
    # Only an exact index can answer a negated filter.
    assert indices_used("same != 7") == ["same_btree"]
    # An exact index that covers fewer fragments would scan the rest.
    assert indices_used("stale = 7") == ["stale_zonemap"]
    for filter in ["same = 7", "same != 7", "stale = 7"]:
        assert row_ids(filter, True) == row_ids(filter, False)
        assert len(row_ids(filter, True)) == (392 if "!=" in filter else 8)


def test_zonemap_fsl_column(tmp_path: Path):
    """Zone map can be created on a FixedSizeList column and accelerates IS NULL."""
    dim = 8
    n = 1000
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    vec_type = pa.list_(pa.float32(), dim)
    # Every 10th row is null
    vec_list = [None if i % 10 == 0 else v.tolist() for i, v in enumerate(vectors)]
    tbl = pa.table({"vec": pa.array(vec_list, type=vec_type), "id": pa.array(range(n))})
    ds = lance.write_dataset(tbl, tmp_path)
    ds.create_scalar_index("vec", index_type="ZONEMAP")

    scanner = ds.scanner(filter="vec IS NULL", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan
    result = scanner.to_table()
    assert result.num_rows == 100  # every 10th row is null


def test_vector_and_zonemap_on_fsl_column(tmp_path: Path):
    """Vector index and zone map can coexist on the same FSL column."""
    dim = 16
    n = 2000
    rng = np.random.default_rng(0)
    vectors = rng.standard_normal((n, dim)).astype(np.float32)
    vec_type = pa.list_(pa.float32(), dim)
    # Every 20th row is null
    vec_list = [None if i % 20 == 0 else v.tolist() for i, v in enumerate(vectors)]
    tbl = pa.table({"vec": pa.array(vec_list, type=vec_type), "id": pa.array(range(n))})
    ds = lance.write_dataset(tbl, tmp_path)

    ds.create_index("vec", index_type="IVF_PQ", num_partitions=4, num_sub_vectors=2)
    ds.create_scalar_index("vec", index_type="ZONEMAP")

    # Vector search still works
    query = vectors[5]
    result = ds.scanner(nearest={"column": "vec", "q": query, "k": 10}).to_table()
    assert result.num_rows == 10

    # IS NULL is zone-map-accelerated
    scanner = ds.scanner(filter="vec IS NULL", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan
    null_result = scanner.to_table()
    assert null_result.num_rows == 100  # every 20th row is null


def test_bloomfilter_index(tmp_path: Path):
    """Test create bloomfilter index"""
    tbl = pa.Table.from_arrays([pa.array([i for i in range(10000)])], names=["values"])
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("values", index_type="BLOOMFILTER")
    indices = dataset.describe_indices()
    assert len(indices) == 1

    # Get detailed index statistics
    index_stats = dataset.stats.index_stats("values_idx")
    assert index_stats["index_type"] == "BloomFilter"
    assert "indices" in index_stats
    assert len(index_stats["indices"]) == 1

    # Verify bloomfilter statistics
    bloom_stats = index_stats["indices"][0]
    assert "num_blocks" in bloom_stats
    assert bloom_stats["num_blocks"] == 2
    assert bloom_stats["number_of_items"] == 8192
    assert "probability" in bloom_stats
    assert bloom_stats["probability"] == 0.00057  # Default probability

    # Test that the bloomfilter index is being used in the query plan
    scanner = dataset.scanner(filter="values == 1234", prefilter=True)
    plan = scanner.explain_plan()
    assert "ScalarIndexQuery" in plan

    # Verify the query returns correct results
    result = scanner.to_table()
    assert result.num_rows == 1
    assert result["values"][0].as_py() == 1234


def test_bloomfilter_deletion_handling(tmp_path: Path):
    """Test bloomfilter deletion handling"""
    data = pa.table(
        {
            "id": range(10),
            "value": [1, 0] * 5,
        }
    )
    ds = lance.write_dataset(data, "memory://", max_rows_per_group=5)
    ds.delete("value = 0")
    assert ds.to_table(filter="value = 1").num_rows == 5
    assert ds.to_table(filter="value = 0").num_rows == 0
    ids = ds.to_table(filter="value = 1")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]

    ds.create_scalar_index("value", index_type="bloomfilter")
    ids = ds.to_table(filter="value = 1")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]

    # now create the index before deletion
    ds = lance.write_dataset(data, "memory://", max_rows_per_group=5)
    ds.create_scalar_index("value", index_type="bloomfilter")
    ds.delete("value = 0")
    assert ds.to_table(filter="value = 1").num_rows == 5
    assert ds.to_table(filter="value = 0").num_rows == 0
    ids = ds.to_table(filter="value = 1")["id"].to_pylist()
    assert ids == [0, 2, 4, 6, 8]


def test_minhash_lsh_index():
    base = "the quick brown fox jumps over the lazy dog and runs away very fast"
    near = "the quick brown fox jumps over the lazy dog and runs away very quickly"
    texts = [
        base,
        near,
        "completely unrelated sentence about columnar storage in lance files",
        base,
        None,
        "another unrelated row that talks about vector indices and recall",
    ]
    tbl = pa.table({"id": list(range(len(texts))), "text": texts})
    ds = lance.write_dataset(tbl, "memory://minhash", max_rows_per_file=2)
    assert len(ds.get_fragments()) == 3
    ds.create_scalar_index(
        "text",
        IndexConfig(
            index_type="minhashlsh",
            parameters={"num_hashes": 64, "num_bands": 16, "shingle_size": 2},
        ),
    )
    stats = ds.stats.index_stats("text_idx")
    assert stats["index_type"] == "MinHashLsh"
    assert stats["indices"][0]["num_docs"] == 5
    assert stats["indices"][0]["num_hashes"] == 64

    query = MinHashQuery(base, "text")
    plan = ds.scanner(nearest=query, limit=3).explain_plan()
    assert "MinHashSearch: column=text, limit=3" in plan

    result = ds.to_table(nearest=query, limit=3, columns=["id"])
    assert result.column_names == ["id", "_distance"]
    assert result["id"].to_pylist() == [0, 3, 1]
    distances = result["_distance"].to_pylist()
    assert distances[0] == 0.0 and distances[1] == 0.0
    assert 0.0 < distances[2] < 0.5

    # limit defaults to 10, filters prefilter the candidates
    assert ds.to_table(nearest=query).num_rows == 3
    filtered = ds.to_table(nearest=query, limit=3, filter="id > 0", prefilter=True)
    assert filtered["id"].to_pylist() == [3, 1]

    postfiltered = ds.scanner(nearest=query, limit=3, filter="id > 0", prefilter=False)
    assert postfiltered.head(1)["id"].to_pylist() == [3]

    with pytest.raises(Exception, match="No MinHash LSH index found for column id"):
        ds.to_table(nearest=MinHashQuery(base, "id"), limit=3)

    # Rows appended after the index was built are scored on the fly
    ds = lance.write_dataset(
        pa.table({"id": [6, 7], "text": [base, "nothing alike"]}),
        ds,
        mode="append",
    )
    plan = ds.scanner(nearest=query, limit=3).explain_plan()
    assert "MinHashFlatSearch" in plan
    assert ds.to_table(nearest=query, limit=3, columns=["id"])["id"].to_pylist() == [
        0,
        3,
        6,
    ]
    assert ds.to_table(nearest=query, limit=3, columns=["id"], fast_search=True)[
        "id"
    ].to_pylist() == [0, 3, 1]
    with pytest.raises(TypeError):
        ScannerBuilder(ds).minhash_search("not a query")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("default_key", "default_kind", "explicit_kind"),
    [
        pytest.param("nearest", "vector", None, id="vector-default"),
        pytest.param("nearest", "minhash", None, id="minhash-default"),
        pytest.param("nearest", "vector", "minhash", id="minhash-overrides-vector"),
        pytest.param("nearest", "minhash", "vector", id="vector-overrides-minhash"),
        pytest.param(
            "minhash_search", "minhash", "vector", id="vector-overrides-minhash-search"
        ),
    ],
)
def test_default_scan_options_nearest_modes(
    tmp_path, default_key, default_kind, explicit_kind
):
    text = "the quick brown fox jumps over the lazy dog and runs away very fast"
    table = pa.table(
        {
            "id": [0, 1, 2, 3],
            "text": [text, "unrelated terms about ledger storage", None, text],
            "vector": pa.array(
                [[float(i), 0.0] for i in range(4)], type=pa.list_(pa.float32(), 2)
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    dataset.create_scalar_index(
        "text",
        IndexConfig(
            index_type="minhashlsh",
            parameters={"num_hashes": 64, "num_bands": 16, "shingle_size": 2},
        ),
    )
    queries = {
        "vector": {"column": "vector", "q": [1.2, 0.0], "k": 2, "use_index": False},
        "minhash": MinHashQuery(text, "text"),
    }
    columns = ["id", "_distance"]

    def control(kind):
        table = (
            dataset.scanner(nearest=queries[kind], limit=2, columns=columns)
            .to_table()
            .sort_by("id")
        )
        assert table["id"].to_pylist() == ([0, 3] if kind == "minhash" else [1, 2])
        return table

    reopened = lance.dataset(
        tmp_path,
        default_scan_options={
            default_key: queries[default_kind],
            "limit": 2,
            "columns": columns,
        },
    )
    if explicit_kind is not None:
        actual = reopened.scanner(nearest=queries[explicit_kind]).to_table()
        assert actual.sort_by("id") == control(explicit_kind)
    # The saved default still applies once nearest is omitted again.
    assert reopened.scanner().to_table().sort_by("id") == control(default_kind)


def test_json_index():
    vals = ['{"x": 7, "y": 10}', '{"x": 11, "y": 22}', '{"y": 0}', '{"x": 10}']
    tbl = pa.table({"jsons": pa.array(vals, pa.json_())})
    ds = lance.write_dataset(tbl, "memory://test")
    ds.create_scalar_index(
        "jsons",
        IndexConfig(
            index_type="json", parameters={"target_index_type": "btree", "path": "x"}
        ),
    )

    # TODO: I changed this into `json_get_int` for strong typed filter, should be
    # refactored into JSON Path compare.
    filter = "json_get_int(jsons, 'x') = 10"
    assert "ScalarIndexQuery" in ds.scanner(filter=filter).explain_plan()
    assert ds.to_table(filter=filter) == ds.to_table(
        filter=filter, use_scalar_index=False
    )


@pytest.mark.parametrize(
    "target,defer_index_remap",
    [
        ("bitmap", False),
        ("ngram", False),
        ("ngram", True),
    ],
)
def test_optimize_json_index_after_append(target, defer_index_remap):
    if target == "bitmap":
        old, new = 7, 7
        predicate = "json_get_int(doc, 'x') = 7"
    else:
        old, new = "old needle", "new needle"
        predicate = "contains(json_get_string(doc, 'x'), 'needle')"

    def rows(ids, value):
        return pa.table(
            {
                "id": ids,
                "doc": pa.array([json.dumps({"x": value})] * len(ids), type=pa.json_()),
            }
        )

    old_ids = [0, 1] if defer_index_remap else [0]
    ds = lance.write_dataset(rows(old_ids, old), "memory://", max_rows_per_file=1)
    ds.create_scalar_index(
        "doc",
        IndexConfig("json", {"target_index_type": target, "path": "x"}),
        name="json_idx",
    )
    if defer_index_remap:
        metrics = ds.optimize.compact_files(
            target_rows_per_fragment=2, defer_index_remap=True
        )
        assert metrics.fragments_removed == 2

    new_id = len(old_ids)
    ds.insert(rows([new_id], new))
    assert ds.stats.index_stats("json_idx")["num_unindexed_rows"] == 1

    ds.optimize.optimize_indices()

    assert ds.stats.index_stats("json_idx")["num_unindexed_rows"] == 0
    scan = ds.scanner(columns=["id"], filter=predicate)
    assert "ScalarIndexQuery" in scan.explain_plan()
    assert sorted(scan.to_table()["id"].to_pylist()) == [*old_ids, new_id]


def test_json_index_non_exact_floats():
    # A JSON-path btree index is trained on the value extracted from the JSON
    # column, not on the raw column itself, so the index build must sort by
    # the extracted value rather than assuming the raw column's order matches
    # it. Without that, range/equality queries silently miss rows whenever
    # the extracted floats are not exactly representable in float64 (#7485).
    vals = ['{"latitude": 10.5}', '{"latitude": 40.1}', '{"latitude": -3.2}']
    tbl = pa.table({"data": pa.array(vals, pa.json_())})
    ds = lance.write_dataset(tbl, "memory://test")
    ds.create_scalar_index(
        "data",
        IndexConfig(
            index_type="json",
            parameters={"target_index_type": "btree", "path": "latitude"},
        ),
    )

    for filter in [
        "json_get_float(data, 'latitude') > 0",
        "json_get_float(data, 'latitude') >= 10.5",
        "json_get_float(data, 'latitude') = 40.1",
        "json_get_float(data, 'latitude') = 10.5",
        "json_get_float(data, 'latitude') < 100",
    ]:
        assert "ScalarIndexQuery" in ds.scanner(filter=filter).explain_plan()
        assert ds.to_table(filter=filter) == ds.to_table(
            filter=filter, use_scalar_index=False
        ), filter


def test_null_handling():
    tbl = pa.table(
        {
            "x": [1, 2, None, 3],
            "y": ["a", "b", "c", None],
        }
    )
    dataset = lance.write_dataset(tbl, "memory://test")

    def check():
        assert dataset.to_table(filter="x IS NULL").num_rows == 1
        assert dataset.to_table(filter="x IS NOT NULL").num_rows == 3
        assert dataset.to_table(filter="x > 0").num_rows == 3
        assert dataset.to_table(filter="x < 5").num_rows == 3
        assert dataset.to_table(filter="x IN (1, 2)").num_rows == 2
        assert dataset.to_table(filter="x IN (1, 2, NULL)").num_rows == 2
        assert dataset.to_table(filter="x > 0 OR (y != 'a')").num_rows == 4
        assert dataset.to_table(filter="x > 0 AND (y != 'a')").num_rows == 1
        assert dataset.to_table(filter="y != 'a'").num_rows == 2
        # NOT should exclude nulls (issue #4756)
        assert dataset.to_table(filter="NOT (x < 2)").num_rows == 2
        assert dataset.to_table(filter="NOT (x IN (1, 2))").num_rows == 1
        # Double NOT
        assert dataset.to_table(filter="NOT (NOT (x < 2))").num_rows == 1

    check()
    dataset.create_scalar_index("x", index_type="BITMAP")
    check()
    dataset.create_scalar_index("y", index_type="BTREE")
    check()


def test_bitmap_in_coalesces_adjacent_postings():
    session = lance.Session(index_cache_size_bytes=0)
    keys = np.arange(32768, dtype=np.int32) % 512
    ds = lance.write_dataset(
        pa.table({"key": keys, "id": np.arange(len(keys))}),
        f"memory://bitmap-in-{uuid.uuid4()}",
        session=session,
    )
    ds.create_scalar_index("key", "BITMAP")

    def read(predicate):
        scanner = ds.scanner(filter=predicate, columns=["id"], scan_in_order=True)
        assert "ScalarIndexQuery" in scanner.explain_plan()
        ds.io_stats_incremental()
        data = scanner.to_table()
        return data, ds.io_stats_incremental()

    keys_in_reverse = ", ".join(str(key) for key in reversed(range(64, 320)))
    expected, range_io = read("key >= 64 AND key < 320")
    assert range_io.read_iops < 20
    actual, in_io = read(f"key IN ({keys_in_reverse})")
    assert actual.equals(expected)
    assert in_io.read_iops <= range_io.read_iops + 2


@pytest.mark.parametrize("read_memory_limit", [None, 8 * 1024 * 1024])
@pytest.mark.parametrize("cache_size", [0, 16 * 1024])
def test_bitmap_in_posting_runs_with_partial_coverage(
    tmp_path, read_memory_limit, cache_size
):
    indexed = [value % 64 for value in range(512)] + [None]
    appended = [60, None, 5, 23, 50]
    session = lance.Session(
        index_cache_size_bytes=cache_size, read_memory_limit=read_memory_limit
    )
    ds = lance.write_dataset(
        pa.table({"key": indexed, "id": range(len(indexed))}),
        tmp_path,
        session=session,
    )
    ds.create_scalar_index("key", "BITMAP")
    ds = lance.write_dataset(
        pa.table(
            {
                "key": appended,
                "id": range(len(indexed), len(indexed) + len(appended)),
            }
        ),
        ds,
        mode="append",
    )

    assert ds.session().read_memory_limit() == read_memory_limit
    assert ds.describe_indices()[0].num_rows_indexed == len(indexed)

    cases = [
        (list(range(5, 17)) + list(range(22, 40)), False, False),
        (list(range(5, 40, 2)), False, False),
        (list(range(5, 17)) + list(range(22, 40)), True, False),
        (list(range(5, 17)) + list(range(22, 40)), False, True),
    ]
    for keys, with_null, negate in cases:
        literals = ", ".join(map(str, [*reversed(keys), keys[0], 999]))
        if with_null:
            literals += ", NULL"
        predicate = f"key IN ({literals})"
        if negate:
            predicate = f"NOT ({predicate})"
        scanner = ds.scanner(columns=["id"], filter=predicate, scan_in_order=True)
        if not (with_null or negate):
            assert "ScalarIndexQuery" in scanner.explain_plan()
        wanted = set(keys)
        expected = [
            row
            for row, key in enumerate(indexed + appended)
            if key is not None and (key not in wanted if negate else key in wanted)
        ]
        assert scanner.to_table()["id"].to_pylist() == expected
        limited = ds.scanner(
            columns=["id"], filter=predicate, order_by=["id"], limit=11, offset=7
        )
        assert limited.to_table()["id"].to_pylist() == expected[7:18]


def test_nan_handling(tmp_path: Path):
    tbl = pa.table(
        {
            "x": [
                1.0,
                float("-nan"),
                float("infinity"),
                float("-infinity"),
                2.0,
                float("nan"),
                3.0,
            ],
        }
    )
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")

    # NaNs sort above finite values regardless of their sign bit, both with and
    # without an index. Infinities retain their usual ordering.
    def check(has_index: bool):
        assert dataset.to_table(filter="x IS NULL").num_rows == 0
        assert dataset.to_table(filter="x IS NOT NULL").num_rows == 7
        assert dataset.to_table(filter="x > 0").num_rows == 6
        assert dataset.to_table(filter="x < 5").num_rows == 4
        assert dataset.to_table(filter="x IN (1, 2)").num_rows == 2

    check(False)
    dataset.create_scalar_index("x", index_type="BITMAP")
    check(True)
    dataset.create_scalar_index("x", index_type="BTREE")
    check(True)


def test_scalar_index_with_nulls(tmp_path):
    # Create a test dataframe with 50% null values.
    test_table_size = 10_000
    test_table = pa.table(
        {
            "item_id": list(range(test_table_size)),
            "inner_id": list(range(test_table_size)),
            "category": ["a", None] * (test_table_size // 2),
            "numeric_int": [1, None] * (test_table_size // 2),
            "numeric_float": [0.1, None] * (test_table_size // 2),
            "boolean_col": [True, None] * (test_table_size // 2),
            "timestamp_col": [datetime(2023, 1, 1), None] * (test_table_size // 2),
            "ngram_col": ["apple", None] * (test_table_size // 2),
        }
    )
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("inner_id", index_type="BTREE")
    ds.create_scalar_index("category", index_type="BTREE")
    ds.create_scalar_index("boolean_col", index_type="BTREE")
    ds.create_scalar_index("timestamp_col", index_type="BTREE")
    ds.create_scalar_index("ngram_col", index_type="NGRAM")
    # Test querying with filters on columns with nulls.
    k = test_table_size // 2
    result = ds.to_table(filter="category = 'a'", limit=k)
    assert len(result) == k
    # Booleans should be stored as strings in the table for backwards compatibility.
    result = ds.to_table(filter="boolean_col IS TRUE", limit=k)
    assert len(result) == k
    result = ds.to_table(filter="timestamp_col IS NOT NULL", limit=k)
    assert len(result) == k

    # Ensure ngram index works with nulls
    result = ds.to_table(filter="ngram_col = 'apple'")
    assert len(result) == k
    result = ds.to_table(filter="ngram_col IS NULL")
    assert len(result) == k
    result = ds.to_table(filter="contains(ngram_col, 'appl')")
    assert len(result) == k


def test_label_list_index(tmp_path: Path):
    tags = pa.array(["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7"])
    tag_list = pa.ListArray.from_arrays([0, 2, 4], tags)
    tbl = pa.Table.from_arrays([tag_list], names=["tags"])
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("tags", index_type="LABEL_LIST")
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].index_type == "LabelList"


@pytest.mark.parametrize("stable_row_ids", [False, True])
def test_label_list_update_removes_old_labels(tmp_path: Path, stable_row_ids):
    dataset = lance.write_dataset(
        pa.table({"labels": [["old"], ["keep"]]}),
        tmp_path,
        enable_stable_row_ids=stable_row_ids,
        max_rows_per_file=1,
        max_rows_per_group=1,
    )
    dataset.create_scalar_index("labels", "LABEL_LIST")
    predicate = "array_has_any(labels, ['old'])"
    dataset.update({"labels": "['new']"}, where=predicate)
    assert dataset.to_table(filter=predicate).num_rows == 0

    dataset.optimize.optimize_indices()

    assert dataset.to_table(filter=predicate, use_scalar_index=False).num_rows == 0
    assert dataset.to_table(filter=predicate).num_rows == 0
    assert dataset.to_table(filter="array_has_any(labels, ['new'])").num_rows == 1
    assert dataset.to_table(filter="array_has_any(labels, ['keep'])").num_rows == 1


def test_label_list_index_array_contains(tmp_path: Path):
    # Include lists with NULL items to ensure NULL needle behavior matches
    # non-index execution.
    tbl = pa.table(
        {"labels": [["foo", "bar"], ["bar"], ["baz"], ["qux", None], [None], [], None]}
    )
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    expected_null_rows = dataset.to_table(
        filter="array_contains(labels, NULL)"
    ).num_rows

    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    result = dataset.to_table(filter="array_contains(labels, 'foo')")
    assert result.num_rows == 1

    result = dataset.to_table(filter="array_contains(labels, 'bar')")
    assert result.num_rows == 2

    result = dataset.to_table(filter="array_contains(labels, 'oof')")
    assert result.num_rows == 0

    explain = dataset.scanner(filter="array_contains(labels, 'foo')").explain_plan()
    assert "ScalarIndexQuery" in explain

    # NULL needle: preserve semantics (must match pre-index execution) and avoid
    # using the LABEL_LIST index.
    actual_null_rows = dataset.to_table(filter="array_contains(labels, NULL)").num_rows
    assert actual_null_rows == expected_null_rows
    explain = dataset.scanner(filter="array_contains(labels, NULL)").explain_plan()
    assert "ScalarIndexQuery" not in explain


def test_label_list_index_empty_list_filters(tmp_path: Path):
    """Empty list filters should not panic and should match pre-index results."""
    tbl = pa.table({"labels": [["foo"], ["bar"], ["foo", None], [None], [], None]})
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")

    filters = [
        "array_has_any(labels, [])",
        "array_has_all(labels, [])",
        "NOT array_has_all(labels, [])",
        "NOT array_has_any(labels, [])",
    ]
    expected = {f: dataset.to_table(filter=f).num_rows for f in filters}

    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    for f in filters:
        assert dataset.to_table(filter=f).num_rows == expected[f]


def test_label_list_index_null_element_match(tmp_path: Path):
    """Covers NULL elements inside non-NULL lists (list itself is never NULL)."""
    tbl = pa.table(
        {"labels": [["foo", None], ["foo"], ["bar", None], [None], ["bar"], []]}
    )
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")

    filters = [
        "array_has_any(labels, ['foo'])",
        "array_has_all(labels, ['foo'])",
        "array_contains(labels, 'foo')",
        "NOT array_has_any(labels, ['foo'])",
        "NOT array_has_all(labels, ['foo'])",
        "NOT array_contains(labels, 'foo')",
    ]
    expected = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }

    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    actual = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }
    assert actual == expected


def test_label_list_index_null_list_match(tmp_path: Path):
    """Covers NULL lists (list itself is NULL, elements are not NULL)."""
    tbl = pa.table({"labels": [["foo"], ["bar"], None, []]})
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")

    filters = [
        "array_has_any(labels, ['foo'])",
        "array_has_all(labels, ['foo'])",
        "array_contains(labels, 'foo')",
        "NOT array_has_any(labels, ['foo'])",
        "NOT array_has_all(labels, ['foo'])",
        "NOT array_contains(labels, 'foo')",
    ]
    expected = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }

    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    actual = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }
    assert actual == expected


def test_label_list_index_null_literal_filters(tmp_path: Path):
    """Ensure filters with NULL literal needles produce consistent results with scan."""
    tbl = pa.table(
        {"labels": [["foo", None], ["bar", None], [None], ["foo"], ["bar"], []]}
    )
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")

    filters = [
        "array_has_any(labels, [NULL])",
        "array_has_all(labels, [NULL])",
        "array_contains(labels, NULL)",
        "NOT array_has_any(labels, [NULL])",
        "NOT array_has_all(labels, [NULL])",
        "NOT array_contains(labels, NULL)",
    ]
    expected = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }

    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    actual = {
        f: dataset.to_table(filter=f).column("labels").to_pylist() for f in filters
    }
    assert actual == expected


def test_label_list_index_explain_null_literals(tmp_path: Path):
    tbl = pa.table({"labels": [["foo", None], ["foo"]]})
    dataset = lance.write_dataset(tbl, tmp_path / "dataset")
    dataset.create_scalar_index("labels", index_type="LABEL_LIST")

    # explain_plan should not panic when list literals include NULLs.
    for expr in [
        "array_has_any(labels, [NULL])",
        "array_has_all(labels, [NULL])",
        "array_has_any(labels, ['foo', NULL])",
        "array_has_all(labels, ['foo', NULL])",
    ]:
        explain = dataset.scanner(filter=expr).explain_plan()
        assert isinstance(explain, str)


def test_create_index_empty_dataset(tmp_path: Path):
    # Creating an index on an empty dataset is (currently) not terribly useful but
    # we shouldn't return strange errors.
    schema = pa.schema(
        [
            pa.field("btree", pa.int32()),
            pa.field("bitmap", pa.int32()),
            pa.field("label_list", pa.list_(pa.string())),
            pa.field("inverted", pa.string()),
            pa.field("ngram", pa.string()),
        ]
    )
    ds = lance.write_dataset([], tmp_path, schema=schema)

    for index_type in ["BTREE", "BITMAP", "LABEL_LIST", "INVERTED", "NGRAM"]:
        ds.create_scalar_index(index_type.lower(), index_type=index_type)

    # Make sure the empty index doesn't cause searches to fail
    ds.insert(
        pa.table(
            {
                "btree": pa.array([1], pa.int32()),
                "bitmap": pa.array([1], pa.int32()),
                "label_list": [["foo", "bar"]],
                "inverted": ["blah"],
                "ngram": ["apple"],
            }
        )
    )

    def test_searches():
        assert ds.to_table(filter="btree = 1").num_rows == 1
        assert ds.to_table(filter="btree = 0").num_rows == 0
        assert ds.to_table(filter="bitmap = 1").num_rows == 1
        assert ds.to_table(filter="bitmap = 0").num_rows == 0
        assert ds.to_table(filter="array_has_any(label_list, ['foo'])").num_rows == 1
        assert ds.to_table(filter="array_has_any(label_list, ['oof'])").num_rows == 0
        assert ds.to_table(filter="inverted = 'blah'").num_rows == 1
        assert ds.to_table(filter="inverted = 'halb'").num_rows == 0
        assert ds.to_table(filter="contains(ngram, 'apple')").num_rows == 1
        assert ds.to_table(filter="contains(ngram, 'banana')").num_rows == 0
        assert ds.to_table(filter="ngram = 'apple'").num_rows == 1

    test_searches()

    # Make sure fetching index stats on empty index is ok
    for idx in ds.describe_indices():
        ds.stats.index_stats(idx.name)

    # Make sure updating empty indices is ok
    ds.optimize.optimize_indices()

    # Finally, make sure we can still search after updating
    test_searches()


def test_optimize_no_new_data(tmp_path: Path):
    tbl = pa.table(
        {
            "btree": pa.array([None], pa.int64()),
            "bitmap": pa.array([None], pa.int64()),
            "ngram": pa.array([None], pa.string()),
        }
    )
    dataset = lance.write_dataset(tbl, tmp_path)
    dataset.create_scalar_index("btree", index_type="BTREE")
    dataset.create_scalar_index("bitmap", index_type="BITMAP")
    dataset.create_scalar_index("ngram", index_type="NGRAM")

    assert dataset.to_table(filter="btree IS NULL").num_rows == 1
    assert dataset.to_table(filter="bitmap IS NULL").num_rows == 1
    assert dataset.to_table(filter="ngram IS NULL").num_rows == 1

    dataset.insert([], schema=tbl.schema)
    dataset.optimize.optimize_indices()

    assert dataset.to_table(filter="btree IS NULL").num_rows == 1
    assert dataset.to_table(filter="bitmap IS NULL").num_rows == 1
    assert dataset.to_table(filter="ngram IS NULL").num_rows == 1

    dataset.insert(pa.table({"btree": [2]}))
    dataset.optimize.optimize_indices()

    assert dataset.to_table(filter="btree IS NULL").num_rows == 1
    assert dataset.to_table(filter="bitmap IS NULL").num_rows == 2
    assert dataset.to_table(filter="ngram IS NULL").num_rows == 2

    dataset.insert(pa.table({"bitmap": [2]}))
    dataset.optimize.optimize_indices()

    assert dataset.to_table(filter="btree IS NULL").num_rows == 2
    assert dataset.to_table(filter="bitmap IS NULL").num_rows == 2
    assert dataset.to_table(filter="ngram IS NULL").num_rows == 3

    dataset.insert(pa.table({"ngram": ["apple"]}))

    assert dataset.to_table(filter="btree IS NULL").num_rows == 3
    assert dataset.to_table(filter="bitmap IS NULL").num_rows == 3
    assert dataset.to_table(filter="ngram IS NULL").num_rows == 3


def test_drop_index(tmp_path):
    test_table_size = 100
    test_table = pa.table(
        {
            "btree": list(range(test_table_size)),
            "bitmap": list(range(test_table_size)),
            "fts": ["a" for _ in range(test_table_size)],
            "ngram": ["a" for _ in range(test_table_size)],
        }
    )
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("btree", index_type="BTREE")
    ds.create_scalar_index("bitmap", index_type="BITMAP")
    ds.create_scalar_index("fts", index_type="INVERTED")
    ds.create_scalar_index("ngram", index_type="NGRAM")

    assert len(ds.describe_indices()) == 4

    # Attempt to drop index (name does not exist)
    with pytest.raises(RuntimeError, match="index not found"):
        ds.drop_index("nonexistent_name")

    for idx in ds.describe_indices():
        idx_name = idx.name
        ds.drop_index(idx_name)

    assert len(ds.describe_indices()) == 0

    # Ensure we can still search columns
    assert ds.to_table(filter="btree = 1").num_rows == 1
    assert ds.to_table(filter="bitmap = 1").num_rows == 1
    assert ds.to_table(filter="fts = 'a'").num_rows == test_table_size
    assert ds.to_table(filter="contains(ngram, 'a')").num_rows == test_table_size


def test_index_prewarm(tmp_path: Path):
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table_size = 100
    test_table = pa.table(
        {
            "fts": ["word" for _ in range(test_table_size)],
        }
    )

    # Write index, cache should not be populated
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("fts", index_type="INVERTED")
    ds.scanner(
        scan_stats_callback=scan_stats_callback, full_text_query="word"
    ).to_table()
    assert scan_stats.parts_loaded > 0

    # Fresh load, no prewarm, cache should not be populated
    ds = lance.dataset(tmp_path)
    ds.scanner(
        scan_stats_callback=scan_stats_callback, full_text_query="word"
    ).to_table()
    assert scan_stats.parts_loaded > 0

    # Prewarm index, cache should be populated
    ds = lance.dataset(tmp_path)
    ds.prewarm_index("fts_idx")
    ds.scanner(
        scan_stats_callback=scan_stats_callback, full_text_query="word"
    ).to_table()
    assert scan_stats.parts_loaded == 0

    phrase_path = tmp_path / "phrase"
    phrase_table = pa.table(
        {
            "fts": ["word word" for _ in range(test_table_size)],
        }
    )
    ds = lance.write_dataset(phrase_table, phrase_path)
    ds.create_scalar_index("fts", index_type="INVERTED", with_position=True)

    ds = lance.dataset(phrase_path)
    ds.prewarm_index("fts_idx")
    cache_entries_after_prewarm = ds._ds.index_cache_entry_count()
    results = ds.to_table(full_text_query=PhraseQuery("word word", "fts"))
    assert results.num_rows == test_table_size
    cache_entries_after_query = ds._ds.index_cache_entry_count()
    assert cache_entries_after_query > cache_entries_after_prewarm

    ds = lance.dataset(phrase_path)
    ds.prewarm_index("fts_idx", with_position=True)
    cache_entries_after_prewarm = ds._ds.index_cache_entry_count()
    results = ds.to_table(full_text_query=PhraseQuery("word word", "fts"))
    assert results.num_rows == test_table_size
    cache_entries_after_query = ds._ds.index_cache_entry_count()
    assert cache_entries_after_query == cache_entries_after_prewarm

    segment_uuid = ds.describe_indices()[0].segments[0].uuid
    ds = lance.dataset(phrase_path)
    ds.prewarm_index("fts_idx", with_position=True, index_segments=[segment_uuid])
    cache_entries_after_prewarm = ds._ds.index_cache_entry_count()
    results = ds.to_table(full_text_query=PhraseQuery("word word", "fts"))
    assert results.num_rows == test_table_size
    cache_entries_after_query = ds._ds.index_cache_entry_count()
    assert cache_entries_after_query == cache_entries_after_prewarm

    with pytest.raises(
        TypeError,
        match="takes 2 positional arguments",
    ):
        ds.prewarm_index("fts_idx", True)


def test_btree_prewarm(tmp_path: Path):
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table_size = 100
    test_table = pa.table(
        {
            "id": list(range(test_table_size)),
        }
    )
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("id", index_type="BTREE")
    ds.scanner(scan_stats_callback=scan_stats_callback, filter="id>0").to_table()
    assert scan_stats.parts_loaded > 0

    ds = lance.dataset(tmp_path)
    ds.scanner(scan_stats_callback=scan_stats_callback, filter="id>0").to_table()
    assert scan_stats.parts_loaded > 0

    ds = lance.dataset(tmp_path)
    ds.prewarm_index("id_idx")
    ds.scanner(scan_stats_callback=scan_stats_callback, filter="id>0").to_table()
    assert scan_stats.parts_loaded == 0


def test_btree_index_cache_hit_miss_stats(tmp_path: Path):
    """Cold scan reports index cache misses; warm scan reports hits.

    ScanStatistics.index_cache_{hits,misses} are populated at page-level cache
    boundaries. On a freshly-loaded dataset the BTree page fetch must be a
    miss; a second scan against the same in-memory Dataset re-uses the cached
    page and therefore reports a hit with zero misses.
    """
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table = pa.table({"val": list(range(1000))})
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("val", index_type="BTREE")

    # Reopen so the session cache starts cold. A single-key point lookup on
    # a small dataset resolves to exactly one BTree page, so cold/warm counts
    # are deterministic 1/0 and 0/1.
    ds = lance.dataset(tmp_path)
    ds.scanner(filter="val = 42", scan_stats_callback=scan_stats_callback).to_table()
    assert scan_stats is not None
    assert scan_stats.index_cache_misses == 1
    assert scan_stats.index_cache_hits == 0

    # Same Dataset, warm cache — no new page loads, only hits.
    ds.scanner(filter="val = 42", scan_stats_callback=scan_stats_callback).to_table()
    assert scan_stats.index_cache_hits == 1
    assert scan_stats.index_cache_misses == 0


def test_bitmap_index_cache_hit_miss_stats(tmp_path: Path):
    """Bitmap Range/IN queries report cold misses and warm hits; a value
    that is not in the index never reaches the loader and must not count.

    Guards against the ``BitmapIndex::search`` regressions where the
    ``Range`` / ``IsIn`` branches used to drop the ``MetricsCollector`` (so
    every lookup was silently ``0/0``), and where an equality on a value
    absent from ``index_map`` recorded a spurious miss before short-circuiting
    to the empty result.
    """
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table = pa.table({"color": ["red", "green", "blue", "yellow"] * 25})
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("color", index_type="BITMAP")

    # Reopen so the session cache starts cold.
    ds = lance.dataset(tmp_path)
    ds.scanner(
        filter="color IN ('red', 'blue')", scan_stats_callback=scan_stats_callback
    ).to_table()
    assert scan_stats is not None
    assert scan_stats.index_cache_misses == 2
    assert scan_stats.index_cache_hits == 0

    ds.scanner(
        filter="color IN ('red', 'blue')", scan_stats_callback=scan_stats_callback
    ).to_table()
    assert scan_stats.index_cache_hits == 2
    assert scan_stats.index_cache_misses == 0

    # A value that is not in the index short-circuits before the loader and
    # must not touch either counter.
    ds.scanner(
        filter="color = 'purple'", scan_stats_callback=scan_stats_callback
    ).to_table()
    assert scan_stats.index_cache_hits == 0
    assert scan_stats.index_cache_misses == 0


def test_phrase_query_cache_hit_miss_stats(tmp_path: Path):
    """Phrase-query fallback populates ``PositionKey``; that boundary must
    show up in per-query cache statistics.

    Guards against ``read_positions`` silently using the non-metric
    ``get_or_insert_with_key`` API — before this fix, a warm phrase query
    would report zero hits for the phrase-position cache slot even though
    the loader was skipped.

    The cold path can already record a few hits (``bm25_stats_for_terms``
    populates ``PostingMetadataKey``, which is then re-read on the
    posting-list path as a cross-boundary hit), so the cold assertion is
    ``misses > hits`` rather than a strict zero.
    """
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table = pa.table(
        {"text": ["quick brown fox jumps over lazy dog" for _ in range(50)]}
    )
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("text", index_type="INVERTED", with_position=True)

    ds = lance.dataset(tmp_path)
    ds.scanner(
        scan_stats_callback=scan_stats_callback,
        full_text_query='"quick brown"',
    ).to_table()
    assert scan_stats is not None
    assert scan_stats.index_cache_misses > 0
    assert scan_stats.index_cache_misses > scan_stats.index_cache_hits

    ds.scanner(
        scan_stats_callback=scan_stats_callback,
        full_text_query='"quick brown"',
    ).to_table()
    assert scan_stats.index_cache_hits > 0
    assert scan_stats.index_cache_misses == 0


def test_fts_index_cache_hit_miss_stats(tmp_path: Path):
    """Cold FTS scan reports misses; warm FTS scan reports hits.

    Guards the wrapper-forwarding fix in ``FtsIndexMetrics``: previously the
    two new cache-hit/miss trait methods had default no-op implementations
    that swallowed FTS-side events, so cache activity was reported as ``0/0``
    even for hot inverted-index scans.

    The cold path can still record a few hits when the same cache key is
    read across boundaries in one query (e.g. ``bm25_stats_for_terms``
    populates ``PostingMetadataKey`` before ``posting_list`` re-reads it),
    so the cold assertion is ``misses > hits`` rather than a strict zero.
    """
    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    test_table = pa.table({"fts": ["word" for _ in range(100)]})
    ds = lance.write_dataset(test_table, tmp_path)
    ds.create_scalar_index("fts", index_type="INVERTED")

    # Reopen so the session cache starts cold.
    ds = lance.dataset(tmp_path)
    ds.scanner(
        scan_stats_callback=scan_stats_callback, full_text_query="word"
    ).to_table()
    assert scan_stats is not None
    assert scan_stats.index_cache_misses > 0
    assert scan_stats.index_cache_misses > scan_stats.index_cache_hits

    # Same Dataset, warm cache — posting-list / metadata reads must now hit.
    ds.scanner(
        scan_stats_callback=scan_stats_callback, full_text_query="word"
    ).to_table()
    assert scan_stats.index_cache_hits > 0
    assert scan_stats.index_cache_misses == 0


def test_fts_legacy_ngram_fuzzy_query_combining_mark(tmp_path):
    source = (
        Path(__file__).resolve().parents[3]
        / "test_data/v13.0.0/ngram_with_position/ngram_bigram_with_position.lance"
    )
    shutil.copytree(source, tmp_path, dirs_exist_ok=True)
    ds = lance.dataset(tmp_path)
    # This historical index splits an explicit fuzzy query into "ab" and "bc".
    query = MatchQuery("ab\u0308bc", "text", fuzziness=1, operator=FullTextOperator.AND)
    rows = ds.to_table(columns=["text", "_score"], full_text_query=query)
    assert sorted(rows["text"].to_pylist()) == ["abcd", "abxd", "axcd", "xbcd"]


def test_fts_backward_v0_27_0(tmp_path: Path):
    path = (
        Path(__file__).parent.parent.parent.parent
        / "test_data"
        / "0.27.0"
        / "legacy_fts_index"
    )
    shutil.copytree(path, tmp_path, dirs_exist_ok=True)
    ds = lance.dataset(tmp_path)

    # we can read the old index
    results = ds.to_table(
        full_text_query=BoostQuery(
            MatchQuery("puppy", "text"),
            MatchQuery("happy", "text"),
            negative_boost=0.5,
        ),
    )
    assert results.num_rows == 3
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
        "frodo was a happy puppy",
    }

    # The unpartitioned index treats the combining mark as a delimiter after "frodo".
    legacy = ds.to_table(
        columns=["text", "_score"],
        full_text_query=MatchQuery("frodo\u0308x", "text", fuzziness=0),
    )
    assert sorted(legacy["text"].to_pylist()) == sorted(results["text"].to_pylist())

    # Requiring both disjoint terms advances "happy" past its final document while
    # "tail" remains live. Legacy WAND must terminate without reading the exhausted
    # posting.
    results = ds.to_table(
        full_text_query=MatchQuery("happy tail", "text", operator=FullTextOperator.AND)
    )
    assert results.num_rows == 0

    data = pa.table(
        {
            "text": [
                "new data",
            ]
        }
    )
    ds = lance.write_dataset(data, tmp_path, mode="append")
    ds.optimize.optimize_indices()
    results = ds.to_table(
        full_text_query=BoostQuery(
            MatchQuery("puppy", "text"),
            MatchQuery("happy", "text"),
            negative_boost=0.5,
        ),
    )
    assert results.num_rows == 3
    assert set(results["text"].to_pylist()) == {
        "frodo was a puppy",
        "frodo was a puppy with a tail",
        "frodo was a happy puppy",
    }
    res = ds.to_table(
        full_text_query="new",
    )
    assert res.num_rows == 1


# ============================================================================
# Distributed FTS Index Helper Functions
# ============================================================================


def build_distributed_fts_index(
    dataset: lance.LanceDataset, column: str, index_name: str = None, **index_params
) -> lance.LanceDataset:
    """
    Build FTS index in distributed way and return the committed dataset.

    This helper function builds the FTS index on individual fragments
    and then commits them as a single index, ensuring the distributed
    approach produces the same results as single-machine indexing.

    Parameters
    ----------
    dataset : lance.LanceDataset
        The dataset to build index on
    column : str
        The column name to build FTS index on
    index_name : str, optional
        Name for the index. If not provided, will use f"{column}_distributed_idx"
    **index_params
        Additional parameters to pass to create_index_uncommitted()
        (e.g., with_position, remove_stop_words, base_tokenizer, etc.)

    Returns
    -------
    lance.LanceDataset
        Dataset with committed distributed FTS index

    Examples
    --------
    >>> ds_distributed = build_distributed_fts_index(
    ...     dataset,
    ...     "text",
    ...     with_position=True,
    ...     remove_stop_words=False
    ... )
    >>> # Now compare with single-machine index results
    >>> results_distributed = ds_distributed.scanner(full_text_query="test").to_table()
    """
    index_name = index_name or f"{column}_distributed_idx"
    segments = [
        dataset.create_index_uncommitted(
            column=column,
            index_type="INVERTED",
            name=index_name,
            fragment_ids=[fragment.fragment_id],
            **index_params,
        )
        for fragment in dataset.get_fragments()
    ]
    return dataset.commit_existing_index_segments(index_name, column, segments)


def compare_fts_results(
    single_machine_results: pa.Table,
    distributed_results: pa.Table,
    tolerance: float = 1e-6,
) -> bool:
    """
    Compare FTS search results from single-machine and distributed indexing.

    Parameters
    ----------
    single_machine_results : pa.Table
        Results from single-machine FTS index
    distributed_results : pa.Table
        Results from distributed FTS index
    tolerance : float, default 1e-6
        Tolerance for floating point score comparison

    Returns
    -------
    bool
        True if results are equivalent, False otherwise

    Raises
    ------
    AssertionError
        If results don't match with detailed error message
    """
    # Check row count
    assert single_machine_results.num_rows == distributed_results.num_rows, (
        f"Row count mismatch: single={single_machine_results.num_rows}, "
        f"distributed={distributed_results.num_rows}"
    )

    # If no results, both should be empty
    if single_machine_results.num_rows == 0:
        return True

    # Convert to pandas for easier comparison
    single_df = single_machine_results.to_pandas()
    distributed_df = distributed_results.to_pandas()

    # Normalize row ordering for comparisons.
    #
    # FTS search results do not guarantee a stable order for tied scores and
    # different execution modes (single-machine vs distributed) may return rows
    # in different (but equivalent) orders.
    sort_cols = (
        ["_rowid"]
        if "_rowid" in single_df.columns
        else [c for c in single_df.columns if c != "_score"]
    )
    if sort_cols:
        single_df = single_df.sort_values(sort_cols, kind="mergesort").reset_index(
            drop=True
        )
        distributed_df = distributed_df.sort_values(
            sort_cols, kind="mergesort"
        ).reset_index(drop=True)

    # Compare row IDs (most important)
    if "_rowid" in single_df.columns:
        single_rowids = set(single_df["_rowid"])
        distributed_rowids = set(distributed_df["_rowid"])
        assert single_rowids == distributed_rowids, (
            f"Row ID mismatch: single={single_rowids}, distributed={distributed_rowids}"
        )

    # Compare scores with tolerance
    if "_score" in single_df.columns:
        single_scores = single_df["_score"].to_numpy(dtype=float)
        distributed_scores = distributed_df["_score"].to_numpy(dtype=float)
        score_diff = np.abs(single_scores - distributed_scores)
        max_diff = np.max(score_diff)
        assert max_diff <= tolerance, (
            f"Score difference exceeds tolerance: max_diff={max_diff}, "
            f"tolerance={tolerance}"
        )

    # Compare other columns (exact match for non-score columns)
    for col in single_df.columns:
        if col not in ["_score"]:  # Skip score column (already compared with tolerance)
            np.testing.assert_array_equal(
                single_df[col].to_numpy(dtype=object),
                distributed_df[col].to_numpy(dtype=object),
                err_msg=f"Column {col} values don't match",
            )

    return True


def validate_distributed_fts(
    dataset: lance.LanceDataset,
    columns_to_index,
    query,
    index_params: dict = None,
    query_params: dict = None,
    tolerance: float = 1e-6,
) -> dict:
    """
    Validate that distributed FTS indexing produces the same results as
    single-machine indexing.

    Parameters
    ----------
    dataset : lance.LanceDataset
        The dataset to test on
    columns_to_index : str or list of str
        The column name(s) to build FTS index on. Can be a single column name
        or a list of column names for multi-column indexing.
    query : str or query object
        The full text query to test with
    index_params : dict, optional
        Parameters for index creation
    query_params : dict, optional
        Parameters for query execution
    tolerance : float, default 1e-6
        Tolerance for score comparison

    Returns
    -------
    dict
        Dictionary with 'single_machine' and 'distributed' results

    Raises
    ------
    AssertionError
        If results don't match
    """
    index_params = index_params or {}
    query_params = query_params or {}

    # Normalize columns_to_index to a list
    if isinstance(columns_to_index, str):
        columns_list = [columns_to_index]
    else:
        columns_list = list(columns_to_index)

    # Build single-machine indices for all required columns
    for column in columns_list:
        dataset.create_scalar_index(
            column=column,
            index_type="INVERTED",
            name=f"{column}_single_idx",
            **index_params,
        )

    single_results = dataset.scanner(full_text_query=query, **query_params).to_table()

    # Unnamed queries can otherwise select the single-machine index again.
    for column in columns_list:
        dataset.drop_index(f"{column}_single_idx")
        build_distributed_fts_index(dataset, column, **index_params)

    distributed_results = dataset.scanner(
        full_text_query=query, **query_params
    ).to_table()

    # Compare results
    compare_fts_results(single_results, distributed_results, tolerance)

    return {"single_machine": single_results, "distributed": distributed_results}


def assert_distributed_fts_consistency(
    data: pa.Table,
    columns_to_index,
    query,
    tmp_path,
    index_params: dict = None,
    query_params: dict = None,
    tolerance: float = 1e-6,
):
    """
    Assert that distributed FTS indexing produces the same results as
    single-machine indexing.

    This is a streamlined version that eliminates repetitive dataset creation and
    try-catch-print patterns. Uses direct assertions instead of exception handling.

    Parameters
    ----------
    data : pa.Table
        The data to test with
    columns_to_index : str or list of str
        The column name(s) to build FTS index on. Can be a single column name
        or a list of column names for multi-column indexing.
    query : str or query object
        The full text query to test with
    tmp_path : Path
        Temporary path for datasets
    index_params : dict, optional
        Parameters for index creation
    query_params : dict, optional
        Parameters for query execution
    tolerance : float, default 1e-6
        Tolerance for score comparison

    Raises
    ------
    AssertionError
        If distributed and single-machine results don't match
    """
    index_params = index_params or {}
    query_params = query_params or {}

    # Normalize columns_to_index to a list
    if isinstance(columns_to_index, str):
        columns_list = [columns_to_index]
    else:
        columns_list = list(columns_to_index)

    # Create datasets for single-machine and distributed testing
    single_ds = lance.write_dataset(data, tmp_path / "single")
    distributed_ds = lance.write_dataset(data, tmp_path / "distributed")

    # Build single-machine indices for all required columns
    for column in columns_list:
        single_ds.create_scalar_index(
            column=column,
            index_type="INVERTED",
            name=f"{column}_single_idx",
            **index_params,
        )

    # Build distributed indices for all required columns
    distributed_ds_indexed = distributed_ds  # Start with the original dataset
    for column in columns_list:
        distributed_ds_indexed = build_distributed_fts_index(
            distributed_ds_indexed,
            column,
            index_name=f"{column}_distributed_idx",
            **index_params,
        )

    # Execute queries
    single_results = single_ds.scanner(full_text_query=query, **query_params).to_table()

    distributed_results = distributed_ds_indexed.scanner(
        full_text_query=query, **query_params
    ).to_table()

    # Assert results are identical
    compare_fts_results(single_results, distributed_results, tolerance)


def run_fts_distributed_validation_suite(
    test_functions: list, tmp_path_factory, verbose: bool = True
) -> dict:
    """
    Run distributed validation for a suite of FTS test functions.

    Parameters
    ----------
    test_functions : list
        List of FTS test functions to validate
    tmp_path_factory : pytest.TempPathFactory
        Pytest temp path factory for creating test directories
    verbose : bool, default True
        Whether to print detailed progress information

    Returns
    -------
    dict
        Dictionary mapping test function names to validation results
    """
    results = {}

    for test_func in test_functions:
        test_name = test_func.__name__
        if verbose:
            print(f"Running distributed validation for {test_name}...")

        try:
            tmp_path = tmp_path_factory.mktemp(f"distributed_{test_name}")

            # Run the test with distributed validation
            # Note: This is a simplified version - actual implementation would
            # need to extract the test logic and run both single-machine and
            # distributed versions
            test_func(tmp_path)

            results[test_name] = True
            if verbose:
                print(f"✓ {test_name} passed distributed validation")

        except Exception as e:
            results[test_name] = False
            if verbose:
                print(f"✗ {test_name} failed distributed validation: {e}")

    return results


# ============================================================================
# Test Data Generation Functions
# ============================================================================


def generate_multi_fragment_dataset(tmp_path, num_fragments=4, rows_per_fragment=250):
    """
    Generate a test dataset with multiple fragments for testing fragment-level indexing.
    Uses coherent English text similar to "frodo was a puppy" instead of random strings.

    Parameters
    ----------
    tmp_path : Path
        Temporary path for the dataset
    num_fragments : int, default 4
        Number of fragments to create
    rows_per_fragment : int, default 250
        Number of rows per fragment

    Returns
    -------
    lance.LanceDataset
        Dataset with multiple fragments
    """

    # Collection of coherent English sentences for text indexing tests
    # Based on the pattern used in other tests like "frodo was a puppy"
    coherent_sentences = [
        "frodo was a puppy",
        "frodo was a happy puppy",
        "frodo was a very happy puppy",
        "frodo was a puppy with a tail",
        "gandalf carried a staff",
        "gandalf was a wise wizard",
        "gandalf carried his wooden staff",
        "gandalf wore a grey robe",
        "aragorn became the king",
        "aragorn was a brave ranger",
        "aragorn carried his sword",
        "aragorn wore a crown",
        "legolas shot many arrows",
        "legolas was an elf archer",
        "legolas had keen eyes",
        "legolas climbed tall trees",
        "gimli swung his axe",
        "gimli was a dwarf warrior",
        "gimli had a long beard",
        "gimli loved precious gems",
        "sam cooked delicious meals",
        "sam was a loyal friend",
        "sam carried heavy bags",
        "sam tended the garden",
        "pippin played his flute",
        "pippin was very curious",
        "pippin loved second breakfast",
        "pippin climbed apple trees",
        "merry sang cheerful songs",
        "merry was quite clever",
        "merry rode a pony",
        "merry studied old maps",
        "boromir blew his horn",
        "boromir was a proud warrior",
        "boromir defended his city",
        "boromir carried a shield",
        "the ring was very powerful",
        "the ring glowed with fire",
        "the ring whispered secrets",
        "the ring corrupted minds",
        "the shire was peaceful",
        "the shire had green hills",
        "the shire grew fine crops",
        "the shire welcomed visitors",
        "eagles soared through clouds",
        "eagles had sharp talons",
        "eagles nested on peaks",
        "eagles watched the valleys",
        "dragons hoarded gold treasures",
        "dragons breathed hot flames",
        "dragons slept for centuries",
        "dragons guarded ancient caves",
    ]

    def generate_coherent_text():
        """Generate coherent English text by selecting from predefined sentences."""
        return random.choice(coherent_sentences)

    # Create first fragment
    first_data = pa.table(
        {
            "id": pa.array(range(rows_per_fragment)),
            "text": pa.array(
                [generate_coherent_text() for _ in range(rows_per_fragment)]
            ),
            "value": pa.array(np.random.rand(rows_per_fragment) * 100),
        }
    )

    ds = lance.write_dataset(first_data, tmp_path, max_rows_per_file=rows_per_fragment)

    # Add additional fragments
    for i in range(1, num_fragments):
        start_id = i * rows_per_fragment
        fragment_data = pa.table(
            {
                "id": pa.array(range(start_id, start_id + rows_per_fragment)),
                "text": pa.array(
                    [generate_coherent_text() for _ in range(rows_per_fragment)]
                ),
                "value": pa.array(np.random.rand(rows_per_fragment) * 100),
            }
        )
        ds = lance.write_dataset(
            fragment_data, tmp_path, mode="append", max_rows_per_file=rows_per_fragment
        )

    # Verify we have the expected number of fragments
    fragments = ds.get_fragments()
    assert len(fragments) == num_fragments, (
        f"Expected {num_fragments} fragments, got {len(fragments)}"
    )

    return ds


# ============================================================================
# Distributed FTS Index Unit Tests
# ============================================================================


def test_build_distributed_fts_index_basic(tmp_path):
    """
    Test basic functionality of build_distributed_fts_index helper function.
    """
    # Generate test dataset with multiple fragments
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=3, rows_per_fragment=100
    )

    # Build distributed FTS index
    distributed_ds = build_distributed_fts_index(
        ds, "text", with_position=False, remove_stop_words=False
    )

    # Verify the index was created
    index_name = "text_distributed_idx"
    stats = distributed_ds.stats.index_stats(index_name)
    assert stats["name"] == index_name
    assert stats["index_type"] == "Inverted"

    # Test that the index works for searching
    results = distributed_ds.scanner(
        full_text_query="frodo",
        columns=["id", "text"],
    ).to_table()

    assert results.num_rows > 0, "No results found for search term 'frodo'"


@pytest.mark.parametrize("index_type", ["INVERTED", "FTS"])
def test_segment_fts(tmp_path, index_type):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=3, rows_per_fragment=100
    )

    index_name = f"text_{index_type.lower()}_segment_idx"
    segments = [
        ds.create_index_uncommitted(
            column="text",
            index_type=index_type,
            name=index_name,
            fragment_ids=[fragment.fragment_id],
            with_position=False,
            remove_stop_words=False,
        )
        for fragment in ds.get_fragments()
    ]
    committed_ds = ds.commit_existing_index_segments(index_name, "text", segments)

    query = MatchQuery("frodo", "text")
    results_without_index = committed_ds.scanner(
        full_text_query=query,
        columns=["id", "text"],
        use_scalar_index=False,
    ).to_table()
    results_with_index = committed_ds.scanner(
        full_text_query=query,
        columns=["id", "text"],
        use_scalar_index=True,
    ).to_table()

    compare_fts_results(results_without_index, results_with_index)
    assert any(
        idx.name == index_name and idx.index_type == "Inverted"
        for idx in committed_ds.describe_indices()
    )
    assert (
        "FlatMatchQuery"
        not in committed_ds.scanner(
            full_text_query=query,
            use_scalar_index=True,
        ).explain_plan()
    )


def test_compare_fts_results_identical(tmp_path):
    """
    Test compare_fts_results function with identical results.
    """
    # Create identical test results
    data = {
        "id": [1, 2, 3],
        "text": ["frodo was a puppy", "gandalf was wise", "aragorn became king"],
        "_score": [0.95, 0.85, 0.75],
        "_rowid": [0, 1, 2],
    }

    table1 = pa.table(data)
    table2 = pa.table(data)

    # Should return True for identical results
    result = compare_fts_results(table1, table2)
    assert result is True, "Identical results should be considered equal"


def test_compare_fts_results_different_scores(tmp_path):
    """
    Test compare_fts_results function with different scores (should fail).
    """
    data1 = {
        "id": [1, 2, 3],
        "text": ["frodo was a puppy", "gandalf was wise", "aragorn became king"],
        "_score": [0.95, 0.85, 0.75],
        "_rowid": [0, 1, 2],
    }

    data2 = {
        "id": [1, 2, 3],
        "text": ["frodo was a puppy", "gandalf was wise", "aragorn became king"],
        "_score": [0.90, 0.80, 0.70],  # Different scores
        "_rowid": [0, 1, 2],
    }

    table1 = pa.table(data1)
    table2 = pa.table(data2)

    # Should raise AssertionError for different scores
    with pytest.raises(AssertionError, match="Score difference exceeds tolerance"):
        compare_fts_results(table1, table2)


def test_compare_fts_results_different_rowids(tmp_path):
    """
    Test compare_fts_results function with different row IDs (should fail).
    """
    data1 = {
        "id": [1, 2, 3],
        "text": ["frodo was a puppy", "gandalf was wise", "aragorn became king"],
        "_score": [0.95, 0.85, 0.75],
        "_rowid": [0, 1, 2],
    }

    data2 = {
        "id": [1, 2, 3],
        "text": ["frodo was a puppy", "gandalf was wise", "aragorn became king"],
        "_score": [0.95, 0.85, 0.75],
        "_rowid": [0, 1, 3],  # Different row ID
    }

    table1 = pa.table(data1)
    table2 = pa.table(data2)

    # Should raise AssertionError for different row IDs
    with pytest.raises(AssertionError, match="Row ID mismatch"):
        compare_fts_results(table1, table2)


def test_validate_distributed_fts_basic_search(tmp_path):
    """
    Test validate_distributed_fts function with basic search.
    """
    # Generate test dataset with multiple fragments
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=3, rows_per_fragment=100
    )

    # Validate distributed FTS with basic search
    results = validate_distributed_fts(
        ds,
        "text",
        "frodo",
        index_params={"with_position": False, "remove_stop_words": False},
    )

    # Check that we got both results
    assert "single_machine" in results, "Missing single_machine results"
    assert "distributed" in results, "Missing distributed results"

    # Both should have the same number of rows
    single_rows = results["single_machine"].num_rows
    distributed_rows = results["distributed"].num_rows
    assert single_rows == distributed_rows, (
        f"Row count mismatch: {single_rows} vs {distributed_rows}"
    )

    # Should have found some results for 'frodo'
    assert single_rows > 0, "No results found for search term 'frodo'"


def test_validate_distributed_fts_score_consistency(tmp_path):
    """
    Test that distributed FTS produces consistent BM25 scores.
    """
    # Create a dataset with known content for scoring tests
    data = pa.table(
        {
            "id": [1, 2, 3],
            "text": ["lance database test", "full text search", "lance search text"],
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    # Validate distributed FTS with scoring query
    results = validate_distributed_fts(
        ds, "text", "lance search text", index_params={"with_position": False}
    )

    # Check that scores are present and consistent
    single_results = results["single_machine"]
    distributed_results = results["distributed"]

    assert "_score" in single_results.column_names, (
        "Missing _score in single machine results"
    )
    assert "_score" in distributed_results.column_names, (
        "Missing _score in distributed results"
    )

    # Scores should be very close (within 1e-6 tolerance)
    single_scores = single_results.column("_score").to_pylist()
    distributed_scores = distributed_results.column("_score").to_pylist()

    for i, (s_score, d_score) in enumerate(zip(single_scores, distributed_scores)):
        score_diff = abs(s_score - d_score)
        assert score_diff <= 1e-6, f"Score difference at index {i}: {score_diff} > 1e-6"


def test_validate_distributed_fts_empty_results(tmp_path):
    """
    Test validate_distributed_fts function with query that returns no results.
    """
    # Generate test dataset
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=50
    )

    # Search for something that doesn't exist
    results = validate_distributed_fts(
        ds, "text", "nonexistent_term_xyz", index_params={"with_position": False}
    )

    # Both should return empty results
    assert results["single_machine"].num_rows == 0, (
        "Single machine should return 0 results"
    )
    assert results["distributed"].num_rows == 0, "Distributed should return 0 results"


def test_validate_distributed_fts_large_dataset(tmp_path):
    """
    Test validate_distributed_fts function with larger dataset.
    """
    # Generate larger test dataset
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=5, rows_per_fragment=200
    )

    # Validate distributed FTS
    results = validate_distributed_fts(
        ds,
        "text",
        "gandalf",
        index_params={"with_position": False, "remove_stop_words": False},
    )

    # Should find results and they should match
    single_rows = results["single_machine"].num_rows
    distributed_rows = results["distributed"].num_rows

    assert single_rows > 0, "Should find results for 'gandalf'"
    assert single_rows == distributed_rows, (
        f"Row count mismatch: {single_rows} vs {distributed_rows}"
    )


# ============================================================================
# Advanced Query Tests for Distributed FTS
# ============================================================================


def test_distributed_fts_phrase_query_validation(tmp_path):
    """
    Test distributed FTS validation with phrase queries.
    """
    data = pa.table(
        {
            "text": [
                "frodo was a puppy",
                "frodo was a happy puppy",
                "frodo was a very happy puppy",
                "frodo was a puppy with a tail",
            ]
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    # Test phrase query validation
    results = validate_distributed_fts(
        ds,
        "text",
        PhraseQuery("frodo was a puppy", "text"),
        index_params={"with_position": True, "remove_stop_words": False},
    )

    # Should find matching phrase results
    assert results["single_machine"].num_rows == results["distributed"].num_rows
    assert results["single_machine"].num_rows == 2  # Two exact matches


def test_distributed_fts_boolean_query_validation(tmp_path):
    """
    Test distributed FTS validation with boolean queries.
    """
    data = pa.table(
        {
            "text": [
                "frodo was a puppy",
                "frodo was a happy puppy",
                "frodo was a puppy with a tail",
            ]
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    # Test boolean query validation
    query = MatchQuery("puppy", "text") & MatchQuery("happy", "text")
    results = validate_distributed_fts(
        ds, "text", query, index_params={"with_position": False}
    )

    # Should find only the happy puppy
    assert results["single_machine"].num_rows == results["distributed"].num_rows
    assert results["single_machine"].num_rows == 1


def test_distributed_fts_fuzzy_query_validation(tmp_path):
    """
    Test distributed FTS validation with fuzzy queries.
    """
    data = pa.table({"text": ["foo", "food", "fob", "focus", "foul"]})
    ds = lance.write_dataset(data, tmp_path)

    # Test fuzzy query validation
    results = validate_distributed_fts(
        ds,
        "text",
        MatchQuery("foo", "text", fuzziness=1),
        index_params={"with_position": False},
    )

    # Should find fuzzy matches
    assert results["single_machine"].num_rows == results["distributed"].num_rows
    assert results["single_machine"].num_rows > 1  # Multiple fuzzy matches


def test_distributed_fts_with_filter_validation(tmp_path):
    """
    Test distributed FTS validation with filters.
    """
    data = pa.table(
        {
            "id": [1, 2, 3, 4, 5],
            "text": [
                "lance database test",
                "full text search",
                "lance search text",
                "some other content",
                "more lance content",
            ],
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    # Create BTREE index for filtering
    ds.create_scalar_index("id", "BTREE")

    # Test FTS with filter validation
    results = validate_distributed_fts(
        ds,
        "text",
        "lance",
        index_params={"with_position": False},
        query_params={"filter": "id <= 3", "prefilter": True},
    )

    # Should find filtered results
    assert results["single_machine"].num_rows == results["distributed"].num_rows
    assert results["single_machine"].num_rows == 2  # Only id 1 and 3 have "lance"


def test_distributed_fts_multi_match_validation(tmp_path):
    """
    Test distributed FTS validation with multi-field matching.
    """
    data = pa.table(
        {
            "title": ["title common", "title hello", "title vector"],
            "content": ["content world", "content database", "content common"],
        }
    )
    ds = lance.write_dataset(data, tmp_path)

    # Test multi-match query validation
    results = validate_distributed_fts(
        ds,
        ["title", "content"],  # Index both fields for multi-match query
        MultiMatchQuery("common", ["title", "content"]),
        index_params={"with_position": False},
    )

    # Note: For multi-match, we need to create indices on both fields
    # This is a simplified test - in practice, we'd need more complex setup
    assert results["single_machine"].num_rows == results["distributed"].num_rows


# ============================================================================
# Integration with Existing High-Priority FTS Tests
# ============================================================================


def test_distribute_fts_index_build(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": range(4), "text": ["one match", "other", "two match", "skip"]}),
        tmp_path,
        max_rows_per_file=2,
    )
    ds = build_distributed_fts_index(ds, "text", remove_stop_words=False)

    scan = ds.scanner(full_text_query="match", columns=["id"])
    plan = scan.explain_plan()
    assert "MatchQuery" in plan and "FlatMatchQuery" not in plan
    assert sorted(scan.to_table()["id"].to_pylist()) == [0, 2]


def test_backward_compatibility_no_fragment_ids(tmp_path):
    """
    Test that the API remains backward compatible when fragment_ids is not provided.
    """
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=100
    )

    # This should work exactly as before (full dataset indexing)
    ds.create_scalar_index(
        column="text",
        index_type="INVERTED",
        name="full_dataset_idx",
        remove_stop_words=False,
    )

    # Verify the index was created
    indices = ds.describe_indices()
    assert len(indices) == 1
    assert indices[0].name == "full_dataset_idx"
    assert indices[0].index_type == "Inverted"

    # Test that the index works
    sample_data = ds.take([0], columns=["text"])
    sample_text = sample_data.column(0)[0].as_py()
    search_word = sample_text.split()[0] if sample_text.split() else "test"

    results = ds.scanner(full_text_query=search_word).to_table()
    assert results.num_rows > 0


def test_backward_compatibility_changed_index_protos(tmp_path):
    path = (
        Path(__file__).parent.parent.parent.parent
        / "test_data"
        / "0.36.0"
        / "btree_in_index_pkg.lance"
    )
    shutil.copytree(path, tmp_path, dirs_exist_ok=True)
    ds = lance.dataset(tmp_path)

    indices = ds.describe_indices()
    assert len(indices) == 1
    assert indices[0].name == "x_idx"
    assert indices[0].index_type == "BTree"

    results = ds.scanner(filter="x = 100").to_table()
    assert results.num_rows == 1
    assert results.column("x").to_pylist() == [100]


def test_distribute_btree_index_build(tmp_path):
    """
    Test distributed B-tree index build with segmented index commit.
    This test creates B-tree segments on individual fragments and then
    commits them as a single logical index.
    """
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=4, rows_per_fragment=10000
    )

    index_name = "btree_multiple_fragment_idx"
    ds_committed = _commit_segmented_scalar_index(ds, "id", index_name)

    stats = ds_committed.stats.index_stats(index_name)
    assert stats["name"] == index_name
    assert stats["index_type"] == "BTree"

    test_id = 100
    results = ds_committed.scanner(
        filter=f"id = {test_id}",
        columns=["id", "text"],
    ).to_table()

    assert results.num_rows == 1, f"No results found for id = {test_id}"

    results_range = ds_committed.scanner(
        filter="id >= 200 AND id < 800",
        columns=["id", "text"],
    ).to_table()

    assert results_range.num_rows > 0, "No results found for range query"

    reference_ds = generate_multi_fragment_dataset(
        tmp_path / "reference", num_fragments=4, rows_per_fragment=10000
    )

    reference_ds.create_scalar_index(
        column="id",
        index_type="BTREE",
        name="reference_btree_idx",
    )

    reference_results = reference_ds.scanner(
        filter=f"id = {test_id}",
        columns=["id", "text"],
    ).to_table()

    assert results.num_rows == reference_results.num_rows, (
        f"Distributed index returned {results.num_rows} results, "
        f"but complete index returned {reference_results.num_rows} results"
    )

    reference_range_results = reference_ds.scanner(
        filter="id >= 200 AND id < 800",
        columns=["id", "text"],
    ).to_table()

    assert results_range.num_rows == reference_range_results.num_rows, (
        f"Distributed index range query returned {results_range.num_rows} results, "
        f"but complete index returned {reference_range_results.num_rows} results"
    )


@pytest.mark.parametrize("index_type", ["BITMAP", IndexConfig("bitmap", {})])
def test_bitmap_uncommitted_segments_can_be_committed_from_python(tmp_path, index_type):
    ds = lance.write_dataset(
        pa.table({"id": range(8), "category": [0, 1] * 4}),
        tmp_path,
        max_rows_per_file=2,
    )

    index_name = "bitmap_segment_idx"
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) == 4
    fragment_groups = [fragment_ids[:2], fragment_ids[2:]]

    staged_segments = [
        ds.create_index_uncommitted(
            column="category",
            index_type=index_type,
            name=index_name,
            fragment_ids=fragment_group,
        )
        for fragment_group in fragment_groups
    ]

    assert len({segment.uuid for segment in staged_segments}) == len(staged_segments)
    for segment, fragment_group in zip(staged_segments, fragment_groups):
        assert segment.fragment_ids == set(fragment_group)
        assert [file.path for file in segment.files] == ["bitmap_page_lookup.lance"]

    merged_segment = ds.merge_existing_index_segments(staged_segments)
    assert merged_segment.uuid not in {segment.uuid for segment in staged_segments}
    assert merged_segment.fragment_ids == set(fragment_ids)
    assert [file.path for file in merged_segment.files] == ["bitmap_page_lookup.lance"]

    ds = ds.commit_existing_index_segments(index_name, "category", [merged_segment])
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert len(descriptions[index_name].segments) == 1

    scan = ds.scanner(filter="category = 1", columns=["id"])
    assert "ScalarIndexQuery" in scan.explain_plan()
    assert sorted(scan.to_table()["id"].to_pylist()) == [1, 3, 5, 7]


@pytest.mark.parametrize("num_fragments", [1, 2])
def test_json_bitmap_fragment_build_writes_canonical_index(tmp_path, num_fragments):
    values = pa.array(['{"x": 1}', '{"x": 2}', '{"x": 3}'], type=pa.json_())
    ds = lance.write_dataset(pa.table({"doc": values}), tmp_path, max_rows_per_file=1)
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) == 3

    ds.create_scalar_index(
        "doc",
        IndexConfig("json", {"target_index_type": "bitmap", "path": "x"}),
        fragment_ids=fragment_ids[:num_fragments],
    )

    files = list((tmp_path / "_indices").rglob("*.lance"))
    assert [file.name for file in files] == ["bitmap_page_lookup.lance"]
    assert not lance.dataset(tmp_path).describe_indices()


def test_bitmap_segment_rejects_shard_parameters(tmp_path):
    ds = lance.write_dataset(pa.table({"value": [1]}), tmp_path)
    with pytest.raises(ValueError, match="shard_id.*no longer supported"):
        ds.create_index_uncommitted(
            "value", IndexConfig("bitmap", {"shard_id": 0}), fragment_ids=[0]
        )
    assert not list((tmp_path / "_indices").rglob("*.lance"))


def test_ngram_segment_merge_and_commit_from_python(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "text": [
                    "alpha needle",
                    None,
                    "beta needle",
                    "gamma stack",
                    "delta needle",
                    "",
                ]
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    index_name = "text_ngram_segments"
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    staged_segments = [
        ds.create_index_uncommitted(
            column="text",
            index_type="NGRAM",
            name=index_name,
            fragment_ids=[fragment_id],
        )
        for fragment_id in fragment_ids
    ]
    source_version = staged_segments[0].dataset_version

    for segment, fragment_id in zip(staged_segments, fragment_ids):
        assert segment.fragment_ids == {fragment_id}
        assert any(file.path == "ngram_postings.lance" for file in segment.files)

    merged_segment = ds.merge_existing_index_segments(staged_segments)
    assert merged_segment.dataset_version == source_version
    assert merged_segment.fragment_ids == set(fragment_ids)
    assert any(file.path == "ngram_postings.lance" for file in merged_segment.files)

    ds.insert(pa.table({"text": ["new stack"]}))
    assert ds.version > source_version
    ds = ds.commit_existing_index_segments(index_name, "text", [merged_segment])
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert descriptions[index_name].index_type == "NGram"
    assert len(descriptions[index_name].segments) == 1
    assert (
        descriptions[index_name].segments[0].dataset_version_at_last_update
        == source_version
    )
    assert ds.count_rows("contains(text, 'needle')") == 3
    assert ds.count_rows("text IS NULL") == 1


@pytest.mark.parametrize(
    "label_type",
    [pa.list_(pa.string()), pa.large_list(pa.string())],
    ids=["list", "large_list"],
)
def test_label_list_segment_index(tmp_path, label_type):
    rows_per_fragment = 8
    ds = lance.write_dataset(
        pa.table(
            {
                "id": pa.array(range(rows_per_fragment * 4), type=pa.int32()),
                "labels": pa.array(
                    [
                        ["distributed"] if row_id % 2 == 0 else ["other"]
                        for row_id in range(rows_per_fragment * 4)
                    ],
                    type=label_type,
                ),
            }
        ),
        tmp_path,
        max_rows_per_file=rows_per_fragment,
    )

    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) == 4

    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index(
            column="labels",
            index_type="LABEL_LIST",
            fragment_ids=[fragment_ids[0]],
        )

    index_name = "labels_segment_idx"
    segments = [
        ds.create_index_uncommitted(
            column="labels",
            index_type="LABEL_LIST",
            name=index_name,
            fragment_ids=[fragment_id],
        )
        for fragment_id in fragment_ids
    ]

    merged_segment = ds.merge_existing_index_segments(segments)
    ds = ds.commit_existing_index_segments(index_name, "labels", [merged_segment])

    filter_expr = "array_has_any(labels, ['distributed'])"
    without_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "labels"],
        use_scalar_index=False,
    ).to_table()
    with_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "labels"],
        use_scalar_index=True,
    ).to_table()

    assert with_index.equals(without_index)
    assert (
        "ScalarIndexQuery"
        in ds.scanner(filter=filter_expr, use_scalar_index=True).explain_plan()
    )


def test_zonemap_fragment_ids_parameter_validation(tmp_path):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=100
    )

    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index(
            column="id",
            index_type="ZONEMAP",
            fragment_ids=[fragment_ids[0]],
        )


def test_zonemap_segment_merge_and_commit_from_python(tmp_path):
    rows_per_fragment = 20_000
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=4, rows_per_fragment=rows_per_fragment
    )

    index_name = "id_zonemap_segments"
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    staged_segments = [
        ds.create_index_uncommitted(
            column="id",
            index_type="ZONEMAP",
            name=index_name,
            fragment_ids=[fragment_id],
        )
        for fragment_id in fragment_ids
    ]

    assert len({segment.uuid for segment in staged_segments}) == len(staged_segments)
    for segment, fragment_id in zip(staged_segments, fragment_ids):
        files = segment.files
        assert files is not None
        assert segment.fragment_ids == {fragment_id}
        assert any(file.path == "zonemap.lance" for file in files)
        assert all(not file.path.startswith("part_") for file in files)

    merged_segment = ds.merge_existing_index_segments(staged_segments)
    merged_files = merged_segment.files
    assert merged_files is not None
    assert merged_segment.uuid not in {segment.uuid for segment in staged_segments}
    assert merged_segment.fragment_ids == set(fragment_ids)
    assert any(file.path == "zonemap.lance" for file in merged_files)
    assert all(not file.path.startswith("part_") for file in merged_files)

    ds = ds.commit_existing_index_segments(index_name, "id", [merged_segment])
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert descriptions[index_name].index_type == "ZoneMap"
    assert len(descriptions[index_name].segments) == 1

    filter_expr = "id >= 8200 AND id < 8300"
    without_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "text"],
        use_scalar_index=False,
    ).to_table()
    with_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "text"],
        use_scalar_index=True,
    ).to_table()

    assert with_index.num_rows == without_index.num_rows
    assert with_index["id"].to_pylist() == without_index["id"].to_pylist()
    assert (
        "ScalarIndexQuery"
        in ds.scanner(filter=filter_expr, use_scalar_index=True).explain_plan()
    )


def test_bloomfilter_segment_merge_and_commit_from_python(tmp_path):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=3, rows_per_fragment=100
    )

    index_name = "id_bloomfilter_segments"
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    staged_segments = [
        ds.create_index_uncommitted(
            column="id",
            index_type="BLOOMFILTER",
            name=index_name,
            fragment_ids=[fragment_id],
        )
        for fragment_id in fragment_ids
    ]

    for segment, fragment_id in zip(staged_segments, fragment_ids):
        assert segment.fragment_ids == {fragment_id}
        assert any(file.path == "bloomfilter.lance" for file in segment.files)

    merged_segment = ds.merge_existing_index_segments(staged_segments)
    assert merged_segment.fragment_ids == set(fragment_ids)
    assert any(file.path == "bloomfilter.lance" for file in merged_segment.files)

    ds = ds.commit_existing_index_segments(index_name, "id", [merged_segment])
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert descriptions[index_name].index_type == "BloomFilter"
    assert len(descriptions[index_name].segments) == 1

    filter_expr = "id = 117"
    without_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "text"],
        use_scalar_index=False,
    ).to_table()
    with_index = ds.scanner(
        filter=filter_expr,
        columns=["id", "text"],
        use_scalar_index=True,
    ).to_table()
    assert with_index.to_pydict() == without_index.to_pydict()
    assert (
        "ScalarIndexQuery"
        in ds.scanner(filter=filter_expr, use_scalar_index=True).explain_plan()
    )


def test_minhashlsh_segment_merge_and_commit_from_python():
    base = "the quick brown fox jumps over the lazy dog and runs away very fast"
    near = base.replace("fast", "quickly")
    texts = [
        base,
        "completely unrelated sentence about columnar storage in lance files",
        near,
        "another unrelated row that talks about vector indices and recall",
        base,
        None,
    ]
    tbl = pa.table({"id": list(range(len(texts))), "text": texts})
    ds = lance.write_dataset(tbl, "memory://minhash_segments", max_rows_per_file=2)
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) == 3

    config = IndexConfig(
        index_type="minhashlsh",
        parameters={"num_hashes": 64, "num_bands": 16, "shingle_size": 2},
    )
    index_name = "text_idx"
    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index("text", config, fragment_ids=fragment_ids[:1])

    segments = [
        ds.create_index_uncommitted(
            "text", config, name=index_name, fragment_ids=[fragment_id]
        )
        for fragment_id in fragment_ids
    ]
    for segment, fragment_id in zip(segments, fragment_ids):
        assert segment.fragment_ids == {fragment_id}
        assert {file.path for file in segment.files} >= {
            "signatures.lance",
            "bands.lance",
        }

    merged = ds.merge_existing_index_segments(segments[1:])
    assert merged.fragment_ids == set(fragment_ids[1:])
    ds = ds.commit_existing_index_segments(index_name, "text", [segments[0], merged])

    descriptions = {index.name: index for index in ds.describe_indices()}
    assert descriptions[index_name].index_type == "MinHashLsh"
    assert len(descriptions[index_name].segments) == 2
    stats = ds.stats.index_stats(index_name)
    assert [segment["num_hashes"] for segment in stats["indices"]] == [64, 64]
    assert [segment["num_docs"] for segment in stats["indices"]] == [2, 3]

    query = MinHashQuery(base, "text")
    plan = ds.scanner(nearest=query, limit=3).explain_plan()
    assert "MinHashSearch: column=text, limit=3" in plan
    assert "MinHashFlatSearch" not in plan
    result = ds.to_table(nearest=query, limit=3, columns=["id"])
    ids = result["id"].to_pylist()
    assert set(ids[:2]) == {0, 4} and ids[2] == 2
    distances = result["_distance"].to_pylist()
    assert distances[:2] == [0.0, 0.0] and 0.0 < distances[2] < 0.5

    ds.create_scalar_index("text", "MINHASHLSH", name=index_name, replace=True)
    stats = ds.stats.index_stats(index_name)
    assert len(stats["indices"]) == 1
    assert stats["indices"][0]["num_hashes"] == 128
    assert stats["indices"][0]["num_bands"] == 16
    assert stats["indices"][0]["shingle_size"] == 3
    assert ds.to_table(nearest=query, limit=3, columns=["id"])["id"].to_pylist()[2] == 2


def test_fm_index(tmp_path):
    texts = ["hello world", "say hello", None, "goodbye", "hello again", "nothing"]
    tbl = pa.table({"id": list(range(len(texts))), "text": texts})
    ds = lance.write_dataset(tbl, "memory://fm_index", max_rows_per_file=2)
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    assert len(fragment_ids) == 3
    index_name = "text_idx"

    def contains(ds, pattern):
        predicate = f"contains(text, '{pattern}')"
        plan = ds.scanner(filter=predicate).explain_plan()
        assert f"@{index_name}" in plan
        return sorted(ds.to_table(filter=predicate, columns=["id"])["id"].to_pylist())

    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index("text", "FM", fragment_ids=fragment_ids[:1])

    segments = [
        ds.create_index_uncommitted(
            "text", "FM", name=index_name, fragment_ids=[fragment_id]
        )
        for fragment_id in fragment_ids
    ]
    merged = ds.merge_existing_index_segments(segments[1:])
    assert merged.fragment_ids == set(fragment_ids[1:])
    ds = ds.commit_existing_index_segments(index_name, "text", [segments[0], merged])
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert descriptions[index_name].index_type == "Fm"
    assert len(descriptions[index_name].segments) == 2
    assert contains(ds, "hello") == [0, 1, 4]

    ds.create_scalar_index("text", "FM", name=index_name, num_segments=3)
    descriptions = {index.name: index for index in ds.describe_indices()}
    assert len(descriptions[index_name].segments) == 3
    assert contains(ds, "hello") == [0, 1, 4]
    # Unlike NGRAM, a single-character pattern is still answered by the index.
    assert contains(ds, "y") == [1, 3]

    texts = ["left\x00right", "left right", "left_right", None, ""]
    ds = lance.write_dataset(
        pa.table({"id": list(range(len(texts))), "text": texts}),
        tmp_path / "fm_nul",
        max_rows_per_file=2,
    )
    assert len(ds.get_fragments()) == 3
    fragment_ids = [fragment.fragment_id for fragment in ds.get_fragments()]
    segment = ds.create_index_uncommitted(
        "text", "FM", name=index_name, fragment_ids=fragment_ids[:1]
    )
    ds = ds.commit_existing_index_segments(index_name, "text", [segment])

    def check_patterns(ds):
        safe_predicate = "contains(text, 'left')"
        assert f"@{index_name}" in ds.scanner(filter=safe_predicate).explain_plan()
        assert sorted(
            ds.to_table(filter=safe_predicate, columns=["id"])["id"].to_pylist()
        ) == [0, 1, 2]

        for pattern in [" ", "left\x00right", "left right", "left\x00 right"]:
            predicate = f"contains(text, '{pattern}')"
            plan = ds.scanner(filter=predicate).explain_plan()
            assert (f"@{index_name}" in plan) == ("\x00" not in pattern)
            for expression in [
                predicate,
                f"NOT ({predicate})",
                f"({predicate}) AND contains(text, 'right')",
                f"({predicate}) OR contains(text, 'left_')",
            ]:
                expected = ds.to_table(
                    filter=expression, columns=["id"], use_scalar_index=False
                )["id"].to_pylist()
                actual = ds.to_table(filter=expression, columns=["id"])[
                    "id"
                ].to_pylist()
                assert sorted(actual) == sorted(expected), expression
                assert ds.count_rows(expression) == len(expected), expression

    check_patterns(ds)
    ds.create_scalar_index("text", "FM", name=index_name)
    check_patterns(lance.dataset(ds.uri))


@pytest.mark.parametrize("index_type", ["BTREE", "INVERTED", "IVF_PQ", "UNKNOWN"])
def test_merge_index_metadata_deprecated(tmp_path, index_type):
    ds = lance.write_dataset(pa.table({"id": [1]}), tmp_path / "ds")
    events = []
    with pytest.warns(DeprecationWarning, match="create_index_uncommitted"):
        with pytest.raises(ValueError, match="commit_existing_index_segments"):
            ds.merge_index_metadata(
                str(uuid.uuid4()), index_type, progress_callback=events.append
            )
    assert not events


def test_btree_fragment_ids_parameter_validation(tmp_path):
    """
    Test validation of fragment_ids parameter for B-tree indices.
    """
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=10000
    )

    fragments = ds.get_fragments()
    valid_fragment_id = fragments[0].fragment_id

    # create_scalar_index no longer accepts fragment_ids for BTREE; distributed
    # builds must go through the segmented create_index_uncommitted path.
    with pytest.raises(ValueError, match="create_index_uncommitted"):
        ds.create_scalar_index(
            column="id",
            index_type="BTREE",
            fragment_ids=[valid_fragment_id],
        )

    with pytest.raises(ValueError, match="index_uuid is no longer accepted"):
        ds.create_index_uncommitted(
            column="id",
            index_type="BTREE",
            fragment_ids=[valid_fragment_id],
            index_uuid=str(uuid.uuid4()),
        )

    # Building one uncommitted segment for a valid fragment should work and
    # return the segment metadata without committing it.
    segment = ds.create_index_uncommitted(
        column="id",
        index_type="BTREE",
        fragment_ids=[valid_fragment_id],
    )
    assert segment.fragment_ids == {valid_fragment_id}


def test_btree_query_comparison(btree_comparison_datasets):
    """
    B-tree index query comparison test covering representative query shapes.

    Compares segmented fragment-built BTree results with a complete BTree index.
    """
    fragment_ds = btree_comparison_datasets["fragment_ds"]
    complete_ds = btree_comparison_datasets["complete_ds"]
    rows_per_fragment = btree_comparison_datasets["rows_per_fragment"]
    total_rows = btree_comparison_datasets["total_rows"]
    fragment_starts = [idx * rows_per_fragment for idx in range(3)]
    fragment_ends = [start + rows_per_fragment - 1 for start in fragment_starts]
    fragment_middles = [start + rows_per_fragment // 2 for start in fragment_starts]
    range_start_offset = rows_per_fragment // 10
    range_end_offset = range_start_offset * 2
    cross_fragment_margin = rows_per_fragment // 20

    cases = [
        # Boundary values at fragment edges
        ("First value", f"id = {fragment_starts[0]}"),
        ("Fragment 0 last value", f"id = {fragment_ends[0]}"),
        ("Fragment 1 first value", f"id = {fragment_starts[1]}"),
        ("Fragment 1 last value", f"id = {fragment_ends[1]}"),
        ("Fragment 2 first value", f"id = {fragment_starts[2]}"),
        ("Last value", f"id = {total_rows - 1}"),
        # Values in the middle of fragments
        ("Fragment 0 middle", f"id = {fragment_middles[0]}"),
        ("Fragment 1 middle", f"id = {fragment_middles[1]}"),
        ("Fragment 2 middle", f"id = {fragment_middles[2]}"),
        # Range queries within single fragments
        (
            "Range within fragment 0",
            f"id >= {fragment_starts[0] + range_start_offset} "
            f"AND id < {fragment_starts[0] + range_end_offset}",
        ),
        (
            "Range within fragment 1",
            f"id >= {fragment_starts[1] + range_start_offset} "
            f"AND id < {fragment_starts[1] + range_end_offset}",
        ),
        (
            "Range within fragment 2",
            f"id >= {fragment_starts[2] + range_start_offset} "
            f"AND id < {fragment_starts[2] + range_end_offset}",
        ),
        # Range queries spanning multiple fragments
        (
            "Cross fragment 0-1",
            f"id >= {fragment_ends[0] - cross_fragment_margin + 1} "
            f"AND id < {fragment_starts[1] + cross_fragment_margin}",
        ),
        (
            "Cross fragment 1-2",
            f"id >= {fragment_ends[1] - cross_fragment_margin + 1} "
            f"AND id < {fragment_starts[2] + cross_fragment_margin}",
        ),
        (
            "Cross all fragments",
            f"id >= {fragment_middles[0]} AND id < {fragment_middles[2]}",
        ),
        # Missing values and the full indexed range
        ("Non-existent small value", f"id = {fragment_starts[0] - 1}"),
        (
            "Non-existent large value",
            f"id = {total_rows + rows_per_fragment}",
        ),
        (
            "Large range",
            f"id >= {fragment_starts[0]} AND id < {total_rows}",
        ),
        # Comparison operators
        ("Less than boundary", f"id < {fragment_starts[1]}"),
        ("Greater than boundary", f"id > {fragment_ends[1]}"),
        ("Less than or equal", f"id <= {fragment_middles[1]}"),
        ("Greater than or equal", f"id >= {fragment_middles[1]}"),
    ]

    for test_name, filter_expr in cases:
        fragment_results = fragment_ds.scanner(
            filter=filter_expr,
            columns=["id", "text"],
        ).to_table()
        complete_results = complete_ds.scanner(
            filter=filter_expr,
            columns=["id", "text"],
        ).to_table()

        fragment_results = fragment_results.sort_by([("id", "ascending")])
        complete_results = complete_results.sort_by([("id", "ascending")])
        assert fragment_results.equals(complete_results), (
            f"Test '{test_name}' failed: segmented and complete BTree indexes returned "
            f"different results for filter: {filter_expr}"
        )


@pytest.mark.parametrize("cache_bytes", [0, 16 * 1024 * 1024], ids=["zero", "warm"])
def test_fts_covering_projection_without_table_reads(tmp_path, cache_bytes):
    rows = pa.table(
        {
            "text": ["alpha paired", "beta paired paired", "unrelated"],
            "id": pa.array(["Å", None, "Å"], pa.large_string()),
            "tenant": pa.array([None, 2**64 - 1, 0], pa.uint64()),
            "extra": ["keep", "skip", "irrelevant"],
        }
    )
    ds = lance.write_dataset(rows, tmp_path)
    index_type = IndexConfig("inverted", {}) if cache_bytes == 0 else "FTS"
    ds.create_scalar_index("text", index_type, covering_columns=["id", "tenant"])
    query = MatchQuery("paired", "text")
    reference = ds.to_table(
        columns=["_score"], with_row_id=True, full_text_query=query, limit=2
    )
    for prefilter in (False, True):
        filtered = ds.scanner(
            columns=["id"],
            full_text_query=query,
            filter="extra = 'keep'",
            prefilter=prefilter,
            limit=2,
        )
        assert ("FtsCoveringExec" in filtered.explain_plan()) == prefilter
        assert filtered.to_table()["id"].to_pylist() == ["Å"]
    wide = ds.scanner(columns=["tenant", "extra"], full_text_query=query, limit=2)
    assert "FtsCoveringExec" not in wide.explain_plan()
    assert (
        wide.to_table()
        .select(["tenant", "extra"])
        .equals(rows.select(["tenant", "extra"]).take(reference["_rowid"]))
    )

    # A fresh session cannot satisfy a fragment Take once these files are offline.
    (tmp_path / "data").rename(tmp_path / "offline")
    ds = lance.dataset(
        tmp_path, session=lance.Session(index_cache_size_bytes=cache_bytes)
    )
    for columns in (["tenant", "id"], ["id"], ["tenant"]):
        result = ds.to_table(
            columns=columns, full_text_query=query, limit=2, with_row_id=True
        )
        assert [c for c in result.column_names if c in columns] == columns
        assert result.select(["_score", "_rowid"]).equals(
            reference.select(["_score", "_rowid"])
        )
        assert result.select(columns).equals(
            rows.select(columns).take(result["_rowid"])
        )


@pytest.mark.parametrize("plain", ["id", 'doc"id'])
def test_fts_covering_mixed_take_uses_literal_field(tmp_path, plain):
    literal = f"`{plain}`"
    rows = pa.table(
        {
            "text": ["needle filler", "needle needle needle", "needle filler filler"],
            plain: ["wrong-0", "wrong-1", "wrong-tail"],
            literal: ["stored-0", "stored-1", "tail"],
        }
    )
    ds = lance.write_dataset(rows.slice(0, 2), tmp_path, enable_stable_row_ids=True)
    ds.create_scalar_index("text", "FTS", covering_columns=[literal])
    ds = lance.write_dataset(rows.slice(2), tmp_path, mode="append")
    snapshot = lance.dataset(
        tmp_path, version=ds.version, session=lance.Session(index_cache_size_bytes=0)
    )
    ds.delete("text = 'needle filler filler'")
    assert ds.count_rows() == 2

    search = dict(full_text_query=MatchQuery("needle", "text"), with_row_id=True)
    control = snapshot.to_table(columns=["_score"], **search)
    # Double the two literal backticks inside the SQL-quoted column name.
    scan = snapshot.scanner(
        columns={"business": f"```{plain}```", "_score": "_score"}, **search
    )
    got = scan.to_table()
    assert sorted(got["_rowid"].to_pylist()) == [0, 1, 2]
    assert got.select(["_rowid", "_score"]).equals(control.select(["_rowid", "_score"]))
    assert got["business"].equals(rows[literal].take(got["_rowid"]))
    metrics = scan.analyze_plan()
    assert re.search(r"\bcovering_demand_rows=2\b", metrics)
    assert re.search(r"\bcovering_take_rows=1\b", metrics)


@pytest.mark.parametrize("cache_bytes", [0, 16 << 20], ids=["point", "cache"])
def test_fts_covering_scalar_value_types(tmp_path, cache_bytes):
    rows = pa.table(
        {
            "text": ["red", "red red", "red red red", "red red red red"],
            "bin": pa.array([b"", None, b"\xff\x00", b"end"], pa.binary()),
            "large_bin": pa.array([None, b"x", b"", b"x" * 5000], pa.large_binary()),
            "fixed": pa.array([b"aa", b"\x00\xff", None, b"bb"], pa.binary(2)),
            "flag": pa.array([True, False, True, None]),
            "ts": pa.array([1, None, -1, 0], pa.timestamp("ns", tz="UTC")),
            "money": pa.array(
                [Decimal("-1.25"), Decimal("0.00"), None, Decimal("999.50")],
                pa.decimal128(12, 2),
            ),
            "signed": pa.array([-(2**63), 0, None, 2**63 - 1], pa.int64()),
            "json": pa.array(['{"a":1}', None, "null", "[2]"], pa.json_()),
        }
    )
    fields = rows.column_names[1:]
    ds = lance.write_dataset(rows, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index("text", "FTS", covering_columns=fields)
    ds = lance.dataset(
        tmp_path, session=lance.Session(index_cache_size_bytes=cache_bytes)
    )
    query = MatchQuery("red", "text")
    # Fetch the uncovered text so the reference follows the normal ranked table read.
    reference = ds.to_table(
        columns=["text", *fields, "_score"], full_text_query=query, with_row_id=True
    )
    assert reference.num_rows == 4
    columns = [*reversed(fields), "_score"]
    scan = ds.scanner(columns=columns, full_text_query=query, with_row_id=True)
    assert "FtsCoveringExec" in scan.explain_plan()
    for _ in range(2):
        got = scan.to_table()
        assert got.equals(reference.select(got.column_names))


@pytest.mark.parametrize("columns", [["absent"], ["id", "id"], ["nested"]])
def test_fts_covering_rejects_invalid_fields(tmp_path, columns):
    ds = lance.write_dataset(
        pa.table({"text": ["alpha"], "id": [7], "nested": [[1, 2]]}), tmp_path
    )
    original = ds.version
    with pytest.raises((ValueError, OSError), match=columns[-1]):
        ds.create_scalar_index("text", "FTS", covering_columns=columns)
    assert lance.dataset(tmp_path).version == original
    assert ds.describe_indices() == []


def test_fts_covering_rejects_non_fts_config(tmp_path):
    ds = lance.write_dataset(pa.table({"id": [7], "tenant": ["alpha"]}), tmp_path)
    config = IndexConfig("btree", {"covering_columns": ["tenant"]})
    with pytest.raises(ValueError, match="covering_columns requires an FTS index"):
        ds.create_scalar_index("id", config)
    assert ds.describe_indices() == []


@pytest.mark.parametrize("columns", [None, []])
def test_fts_covering_empty_declaration(tmp_path, columns):
    ds = lance.write_dataset(pa.table({"text": ["alpha"], "id": [7]}), tmp_path)
    ds.create_scalar_index("text", "FTS", covering_columns=columns)
    assert ds.describe_indices()[0].segments[0].covering_fields == []
    assert ds.to_table(columns=["id"], full_text_query="alpha")["id"].to_pylist() == [7]


@pytest.mark.parametrize(
    "business_values",
    [
        pa.array(["seven", None, "max", "zero"]),
        pa.array([7, None, 2**32 - 1, 0], pa.uint32()),
    ],
    ids=["utf8", "uint32"],
)
def test_fts_covering_element_like_business_field(tmp_path, business_values):
    name = "_doc_index_0"
    source = pa.table(
        {
            "text": ["agate", "agate agate agate", "agate " + "quartz " * 12, "filler"],
            name: business_values,
            "base_only": [0, 1, 2, 3],
        }
    )
    ds = lance.write_dataset(source, tmp_path, max_rows_per_file=2)
    ds.create_scalar_index("text", "FTS", covering_columns=[name])
    query = MatchQuery("agate", "text")

    def check(field):
        cold = lance.dataset(tmp_path, session=lance.Session())
        cold.prewarm_index("text_idx")
        scores = cold.to_table(
            columns=["_score"], with_row_id=True, full_text_query=query
        )
        assert "_doc_index" not in scores.column_names
        control = cold.scanner(
            columns=["base_only", field], with_row_id=True, full_text_query=query
        )
        assert "FtsCoveringExec" not in control.explain_plan()
        taken = control.to_table()
        assert taken["base_only"].to_pylist() == [1, 0, 2]
        expected = business_values.take([1, 0, 2]).to_pylist()
        assert taken[field].to_pylist() == expected
        (tmp_path / "data").rename(tmp_path / "offline")
        try:
            offline = lance.dataset(
                tmp_path, session=lance.Session(index_cache_size_bytes=0)
            )
            result = offline.to_table(
                columns=[field], with_row_id=True, full_text_query=query
            )
            assert result[field].to_pylist() == expected
            assert result.select(["_score", "_rowid"]).equals(
                scores.select(["_score", "_rowid"])
            )
            assert result.select([field, "_score", "_rowid"]).equals(
                taken.select([field, "_score", "_rowid"])
            )
        finally:
            (tmp_path / "offline").rename(tmp_path / "data")

    check(name)
    ds.alter_columns({"path": name, "name": "business"})
    ds.delete("base_only = 3")
    assert ds.optimize.compact_files(target_rows_per_fragment=32).fragments_removed > 0
    check("business")


def test_fts_covering_preserves_real_element_coordinates(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "tags": [["quartz", "agate"], ["agate", "quartz"]],
                "_doc_index_0": pa.array([39, 27], pa.uint32()),
            }
        ),
        tmp_path,
        max_rows_per_file=1,
    )
    granularity = DocumentGranularity.LIST_ELEMENT
    ds.create_scalar_index("tags", "FTS", document_granularity=granularity)
    query = MatchQuery("agate", "tags", document_granularity=granularity)
    for compacted in (False, True):
        if compacted:
            assert (
                ds.optimize.compact_files(target_rows_per_fragment=8).fragments_removed
                > 0
            )
        cold = lance.dataset(tmp_path, session=lance.Session())
        cold.prewarm_index("tags_list_element_idx")
        table = cold.to_table(columns=["_doc_index_0"], full_text_query=query)
        assert sorted(
            zip(table["_doc_index_0"].to_pylist(), table["_doc_index"].to_pylist())
        ) == [
            (27, [0]),
            (39, [1]),
        ]


def test_fts_covering_untrained_index_optimization(tmp_path):
    ds = lance.write_dataset(pa.table({"text": ["alpha"], "id": ["a"]}), tmp_path)
    ds.create_scalar_index("text", "FTS", covering_columns=["id"], train=False)
    assert ds.describe_indices()[0].segments[0].covering_fields
    ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=0)
    (tmp_path / "data").rename(tmp_path / "offline")
    ds = lance.dataset(tmp_path, session=lance.Session())
    assert ds.to_table(columns=["id"], full_text_query="alpha")["id"].to_pylist() == [
        "a"
    ]


def test_fts_covering_declared_field_missing_from_older_partition(tmp_path):
    ds = lance.write_dataset(
        pa.table({"text": ["apple", "pear"], "id": ["a", "p"]}),
        tmp_path,
        max_rows_per_file=1,
    )
    f0, f1 = ds.get_fragments()
    covered = ds.create_index_uncommitted(
        "text", "FTS", fragment_ids=[f0.fragment_id], covering_columns=["id"]
    )
    older = ds.create_index_uncommitted("text", "FTS", fragment_ids=[f1.fragment_id])
    # The covering contract allows a segment to retain the declaration after an
    # older maintenance writer has withdrawn the physical carried values.
    older.covering_fields = list(covered.covering_fields)
    ds.commit_existing_index_segments("text_idx", "text", [covered, older])
    ds = lance.dataset(tmp_path, session=lance.Session(index_cache_size_bytes=0))
    hits = ds.to_table(columns=["id"], full_text_query=MatchQuery("pear", "text"))
    assert hits["id"].to_pylist() == ["p"]


@pytest.mark.parametrize("stable", [False, True], ids=["addresses", "stable"])
def test_fts_covering_docs_are_in_document_order(tmp_path, stable):
    rows = pa.table(
        {
            "text": ["alpha", "discard", "beta", "gamma", "delta", "epsilon"],
            "id": pa.array(["z", "x", None, "a", "z", "k"], pa.large_string()),
            "tenant": pa.array([b"14", None, b"28", b"05", None, b"19"], pa.binary(2)),
        }
    )
    ds = lance.write_dataset(
        rows, tmp_path, max_rows_per_file=3, enable_stable_row_ids=stable
    )
    ds.delete("text = 'discard'")
    original = ds.to_table(
        columns=["text", "id", "tenant"], with_row_id=True, with_row_address=True
    ).to_pylist()
    identity = "_rowaddr" if stable else "_rowid"
    expected = {r[identity]: (r["id"], r["tenant"]) for r in original}
    logical_ids = {r["text"]: r["_rowid"] for r in original}
    if stable:
        assert any(r["_rowid"] != r["_rowaddr"] for r in original)
    config = IndexConfig("inverted", {"covering_columns": ["tenant", "id"]})
    staged = ds.create_index_uncommitted(
        "text",
        index_type=config,
        fragment_ids=[f.fragment_id for f in reversed(ds.get_fragments())],
    )
    ds.commit_existing_index_segments("text_idx", "text", [staged])

    fields = {field.name(): field.id() for field in ds.lance_schema.fields()}
    carried = [fields["tenant"], fields["id"]]
    segment = ds.get_transactions(1)[0].operation.new_indices[0]
    assert segment.covering_fields == carried
    docs_files = [f.path for f in segment.files if f.path.endswith("docs.lance")]
    assert docs_files
    assert not any(f.path.startswith("fts_covering_") for f in segment.files)
    stored = {}
    for filename in docs_files:
        path = tmp_path / "_indices" / str(segment.uuid) / filename
        schema = LanceFileReader(str(path)).metadata().schema
        assert schema.metadata[b"covering_field_ids"].decode() == ",".join(
            map(str, carried)
        )
        # The declaration orders the trailing fields. A rename in the dataset
        # does not change the physical names of an existing docs file.
        columns = schema.names[-len(carried) :]
        assert [schema.field(name).type for name in columns] == [
            rows.schema.field("tenant").type,
            rows.schema.field("id").type,
        ]
        batch = (
            LanceFileReader(str(path), columns=[identity, *columns])
            .read_all()
            .to_table()
        )
        for rid, tenant, doc_id in zip(
            batch[identity].to_pylist(),
            batch[columns[0]].to_pylist(),
            batch[columns[1]].to_pylist(),
            strict=True,
        ):
            assert rid not in stored
            stored[rid] = (doc_id, tenant)
    assert stored == expected

    # Physical offsets include a deletion hole and cross a fragment boundary.
    # Scoring, prewarm and returned values must all work with table data offline.
    (tmp_path / "data").rename(tmp_path / "offline")
    warm = lance.dataset(tmp_path, session=lance.Session())
    warm.prewarm_index("text_idx")
    ds = lance.dataset(tmp_path, session=lance.Session(index_cache_size_bytes=0))
    for term, value in [("alpha", b"14"), ("beta", b"28"), ("delta", None)]:
        result = ds.to_table(
            columns=["tenant"],
            full_text_query=MatchQuery(term, "text"),
            with_row_id=True,
        )
        assert result["tenant"].to_pylist() == [value]
        assert result["_rowid"].to_pylist() == [logical_ids[term]]
    scan = ds.scanner(columns=["_score"], with_row_id=True, full_text_query="alpha")
    assert "FtsCoveringExec" not in scan.explain_plan()
    assert scan.to_table()["_rowid"].to_pylist() == [0]


@pytest.mark.parametrize("stable", [False, True], ids=["addresses", "stable"])
def test_fts_covering_lifecycle(tmp_path, stable):
    data = pa.table(
        {
            "text": ["shared original", "shared deleted", "shared rejected", "filler"],
            "id": ["old", "gone", "skip", "unused"],
            "allowed": [True, True, False, False],
        }
    )
    ds = lance.write_dataset(
        data, tmp_path, enable_stable_row_ids=stable, max_rows_per_file=2
    )
    ds.create_scalar_index("text", "INVERTED", covering_columns=["id", "allowed"])
    original = ds.version
    appended = pa.table({"text": ["shared tail"], "id": ["new"], "allowed": [True]})
    ds = lance.write_dataset(appended, tmp_path, mode="append")

    def visible_ids(dataset):
        result = dataset.to_table(
            full_text_query=MatchQuery("shared", "text"),
            columns=["id"],
            prefilter=True,
            filter="allowed",
            limit=10,
        )
        return sorted(result["id"].to_pylist())

    assert visible_ids(ds) == ["gone", "new", "old"]
    ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=0)
    assert len(ds.describe_indices()[0].segments) == 2
    ds.delete("id = 'gone'")
    assert visible_ids(ds) == ["new", "old"]

    # Rewrite only the carrying column, preserving the fragment and row ID.
    frag = ds.get_fragments()[0]
    row_ids = frag.to_table(columns=["id"], with_row_id=True)["_rowid"]
    changes = pa.table({"_rowid": row_ids, "id": ["changed"] * len(row_ids)})
    replacement, modified = frag.update_columns(changes)
    ds = lance.LanceDataset.commit(
        tmp_path,
        lance.LanceOperation.Update(
            updated_fragments=[replacement], fields_modified=modified
        ),
        read_version=ds.version,
    )
    assert visible_ids(ds) == ["changed", "new"]
    ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=0)
    assert visible_ids(ds) == ["changed", "new"]
    ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=10)
    assert len(ds.describe_indices()[0].segments) == 1
    assert visible_ids(ds) == ["changed", "new"]
    metrics = ds.optimize.compact_files(target_rows_per_fragment=16, num_threads=1)
    assert metrics.fragments_removed > 0
    assert visible_ids(ds) == ["changed", "new"]
    if not stable:
        # Eager remap moved the survivors and removed the deletion hole. Open a
        # fresh reader before incremental optimization can rebuild the payload.
        (tmp_path / "data").rename(tmp_path / "offline")
        try:
            cold = lance.dataset(
                tmp_path, session=lance.Session(index_cache_size_bytes=0)
            )
            hits = cold.to_table(
                columns=["id"], full_text_query=MatchQuery("shared", "text")
            )
            assert sorted(hits["id"].to_pylist()) == ["changed", "new", "skip"]
        finally:
            (tmp_path / "offline").rename(tmp_path / "data")
    ds.optimize.optimize_indices(index_names=["text_idx"], num_indices_to_merge=0)
    assert visible_ids(ds) == ["changed", "new"]
    live = {frag.fragment_id for frag in ds.get_fragments()}
    indexed = set().union(*(s.fragment_ids for s in ds.describe_indices()[0].segments))
    assert live <= indexed
    old = ds.checkout_version(original)
    assert visible_ids(old) == ["gone", "old"]
    old.restore()
    assert visible_ids(lance.dataset(tmp_path)) == ["gone", "old"]


def test_fts_covering_staged_build_racing_with_update(tmp_path):
    data = pa.table({"text": ["kiwifruit", "papaya"], "id": ["old", "other"]})
    builder = lance.write_dataset(data, tmp_path, max_rows_per_file=1)
    segment = builder.create_index_uncommitted(
        column="text",
        index_type="FTS",
        fragment_ids=[f.fragment_id for f in builder.get_fragments()],
        covering_columns=["id"],
    )
    writer = lance.dataset(tmp_path)
    frag = writer.get_fragments()[0]
    row_ids = frag.to_table(columns=["id"], with_row_id=True)["_rowid"]
    replacement, modified = frag.update_columns(
        pa.table({"_rowid": row_ids, "id": ["changed"]})
    )
    writer = lance.LanceDataset.commit(
        tmp_path,
        lance.LanceOperation.Update(
            updated_fragments=[replacement], fields_modified=modified
        ),
        read_version=writer.version,
    )
    # Deterministically interleave two writers at the staged segment boundary.
    # Publishing stale staged files must preserve the current committed value.
    ds = writer.commit_existing_index_segments("text_idx", "text", [segment])
    result = ds.to_table(columns=["id"], full_text_query="kiwifruit")
    assert result["id"].to_pylist() == ["changed"]


def test_fts_flat_fallback_matches_wand(tmp_path):
    # Repro: when filter matches < 10%, FTS fell back to flat search and missed results.
    # Two-term query increases reproduction likelihood.
    # Compare default scan (prefilter=True) vs WAND-path (prefilter=False).

    # Deterministic data
    random.seed(123)
    np.random.seed(123)

    n = 2000
    # 5% category 'A' to trigger fallback (default threshold 10%)
    categories = np.where(np.random.rand(n) < 0.05, "A", "B")

    vocab = [
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
    ]
    needle1 = "needle"
    needle2 = "pin"

    texts = []
    a_indices = [i for i, c in enumerate(categories) if c == "A"]
    # Ensure many matches within the filtered set (both terms present)
    a_with_needle = set(
        random.sample(
            a_indices,
            max(1, len(a_indices) // 2),
        )
    )
    for i in range(n):
        toks = random.choices(vocab, k=random.randint(5, 12))
        if i in a_with_needle:
            # Add both terms for many A rows
            toks.append(needle1)
            toks.append(needle2)
        # Also sprinkle some needles in B rows to make ranking realistic
        elif categories[i] == "B" and random.random() < 0.03:
            # Randomly add one of the terms to some B rows
            toks.append(needle1 if random.random() < 0.5 else needle2)
        texts.append(" ".join(toks))

    tbl = pa.table(
        {
            "id": np.arange(n, dtype=np.int64),
            "category": pa.array(categories.astype(str)),
            "text": pa.array(texts, type=pa.large_string()),
        }
    )

    ds_path = tmp_path / "fts_fallback.lance"
    ds = lance.write_dataset(tbl, ds_path)
    ds.create_scalar_index("category", index_type="BTREE")
    ds.create_scalar_index("text", index_type="INVERTED")

    # Sanity: ensure there are hits in the filtered subset
    a_hit_count = sum((needle1 in texts[i]) or (needle2 in texts[i]) for i in a_indices)
    assert a_hit_count > 0

    # Two words query
    query = f"{needle1} {needle2}"
    filter_expr = "category = 'A'"
    limit = 10

    # flat-fallback path (prefilter=True)
    tbl_flat = ds.scanner(
        columns=["_rowid", "_score"],
        full_text_query=query,
        filter=filter_expr,
        limit=limit,
        prefilter=True,
    ).to_table()
    flat_pairs = list(
        zip(
            tbl_flat.column("_rowid").to_pylist(),
            tbl_flat.column("_score").to_pylist(),
        )
    )

    # WAND path (prefilter=False prevents building a mask, so no flat fallback)
    tbl_wand = (
        ds.scanner(
            columns=["_rowid", "_score"],
            full_text_query=query,
            filter=filter_expr,
            limit=n,
            prefilter=False,
        )
        .to_table()
        .slice(0, limit)
    )
    wand_pairs = list(
        zip(
            tbl_wand.column("_rowid").to_pylist(),
            tbl_wand.column("_score").to_pylist(),
        )
    )

    flat_scores = [s for _, s in flat_pairs]
    wand_scores = [s for _, s in wand_pairs]
    # we compare only scores because it's possible two rows have the same score
    assert flat_scores == wand_scores, (
        f"Flat FTS fallback differs from WAND (scores).\n"
        f"flat scores={flat_scores}\nwand scores={wand_scores}"
    )

    tbl_limited_wand = ds.scanner(
        columns=["_rowid", "_score"],
        full_text_query=query,
        limit=limit,
    ).to_table()

    tbl_full_wand = (
        ds.scanner(
            columns=["_rowid", "_score"],
            full_text_query=query,
        )
        .to_table()
        .slice(0, limit)
    )

    limited_wand_pairs = list(
        zip(
            tbl_limited_wand.column("_rowid").to_pylist(),
            tbl_limited_wand.column("_score").to_pylist(),
        )
    )
    full_wand_pairs = list(
        zip(
            tbl_full_wand.column("_rowid").to_pylist(),
            tbl_full_wand.column("_score").to_pylist(),
        )
    )
    limited_wand_scores = [s for _, s in limited_wand_pairs]
    full_wand_scores = [s for _, s in full_wand_pairs]
    assert limited_wand_scores == full_wand_scores, (
        f"Limited WAND scores differ from full WAND scores.\n"
        f"limited scores={limited_wand_scores}\nfull scores={full_wand_scores}"
    )


def test_scan_statistics_callback(tmp_path):
    """Test that scan_stats_callback receives all expected fields."""
    # Create a simple dataset
    table = pa.table(
        {
            "id": range(100),
            "value": np.random.randn(100),
        }
    )

    dataset = lance.write_dataset(table, tmp_path / "test_stats.lance")

    scan_stats = None

    def scan_stats_callback(stats: lance.ScanStatistics):
        nonlocal scan_stats
        scan_stats = stats

    result = dataset.scanner(scan_stats_callback=scan_stats_callback).to_table()
    assert result.num_rows == 100
    assert scan_stats is not None, "Callback should have been called"
    assert isinstance(scan_stats.iops, int)
    assert isinstance(scan_stats.requests, int)
    assert isinstance(scan_stats.bytes_read, int)
    assert isinstance(scan_stats.indices_loaded, int)
    assert isinstance(scan_stats.parts_loaded, int)
    assert isinstance(scan_stats.index_comparisons, int)
    assert isinstance(scan_stats.all_counts, dict)
    assert isinstance(scan_stats.all_times, dict)
    for key, value in scan_stats.all_times.items():
        assert isinstance(key, str)
        assert isinstance(value, int)
        assert value >= 0
    assert "all_times=" in repr(scan_stats)

    # Verify we got some I/O activity
    assert scan_stats.iops > 0, "Expected some I/O operations"
    assert scan_stats.bytes_read > 0, "Expected some bytes read"

    # Verify all_counts contains the standard metrics
    assert isinstance(scan_stats.all_counts, dict)
    for key, value in scan_stats.all_counts.items():
        assert isinstance(key, str)
        assert isinstance(value, int)


@pytest.mark.parametrize("data_storage_version", ["stable", "legacy"])
def test_scan_counts_scalar_index_evaluations_apart_from_loads(
    tmp_path: Path, data_storage_version: str
):
    def rows(start):
        values = range(start, start + 100)
        return pa.table({"a": values, "b": [value % 10 for value in values]})

    dataset = lance.write_dataset(
        rows(0), tmp_path, data_storage_version=data_storage_version
    )
    dataset.create_scalar_index("a", "BTREE")
    dataset.create_scalar_index("b", "BTREE")
    dataset = lance.write_dataset(rows(100), tmp_path, mode="append")
    indexed, unindexed = dataset.get_fragments()
    # Legacy files take index results through another plan node.
    is_legacy = data_storage_version == "legacy"

    def evaluations_and_loads(filter, fragment, expected):
        summaries = []
        scanner = dataset.scanner(
            filter=filter, fragments=[fragment], scan_stats_callback=summaries.append
        )
        assert ("MaterializeIndex" in scanner.explain_plan()) == is_legacy
        assert scanner.to_table()["a"].to_pylist() == expected
        stats = summaries[0]
        evaluations = stats.all_counts.get("scalar_index_evaluations", 0)
        return evaluations, stats.indices_loaded

    assert evaluations_and_loads("a = 7", indexed, [7]) == (1, 1)
    # Served from the index cache: nothing is loaded, but the search counts.
    assert evaluations_and_loads("a = 7", indexed, [7]) == (1, 0)
    # Each predicate the filter searches counts.
    assert evaluations_and_loads("a = 7 AND b = 7", indexed, [7]) == (2, 1)
    assert evaluations_and_loads("a = 7 AND b = 7", indexed, [7]) == (2, 0)
    # The OR searches one index twice; the AND stops at a predicate matching no row.
    assert evaluations_and_loads("a = 7 OR a = 8", indexed, [7, 8]) == (2, 0)
    assert evaluations_and_loads("a = 1000 AND b = 7", indexed, []) == (1, 0)
    # No index segment covers the appended fragment; only the legacy node searches.
    evaluations = 1 if is_legacy else 0
    assert evaluations_and_loads("a = 107", unindexed, [107]) == (evaluations, 0)


def test_scan_counts_a_shared_scalar_prefilter_once(tmp_path: Path):
    text = ["hello world"] * 16
    table = pa.table({"a": range(16), "title": text, "body": text})
    dataset = lance.write_dataset(table, tmp_path)
    dataset.create_scalar_index("a", "BTREE")
    dataset.create_scalar_index("title", "INVERTED")
    dataset.create_scalar_index("body", "INVERTED")

    def evaluations_and_loads():
        summaries = []
        scanner = dataset.scanner(
            filter="a = 1",
            prefilter=True,
            full_text_query=MultiMatchQuery("hello", ["title", "body"]),
            scan_stats_callback=summaries.append,
        )
        assert scanner.explain_plan().count("SharedPrefilter") == 2
        assert scanner.to_table()["a"].to_pylist() == [1]
        stats = summaries[0]
        return stats.all_counts["scalar_index_evaluations"], stats.indices_loaded

    # One search and one load for the shared prefilter, plus a load per field.
    assert evaluations_and_loads() == (1, 3)
    assert evaluations_and_loads() == (1, 0)


def test_nested_field_btree_index(tmp_path):
    """Test BTREE index creation and querying on nested fields"""
    # Create a dataset with nested structure
    schema = pa.schema(
        [
            pa.field("id", pa.int64()),
            pa.field(
                "meta",
                pa.struct(
                    [pa.field("lang", pa.string()), pa.field("version", pa.int32())]
                ),
            ),
        ]
    )

    data = pa.table(
        {
            "id": [1, 2, 3, 4, 5],
            "meta": [
                {"lang": "en", "version": 1},
                {"lang": "fr", "version": 2},
                {"lang": "en", "version": 1},
                {"lang": "es", "version": 3},
                {"lang": "fr", "version": 2},
            ],
        },
        schema=schema,
    )

    # Create dataset
    uri = tmp_path / "test_nested_btree"
    dataset = lance.write_dataset(data, uri)

    # Create BTREE index on nested string column
    dataset.create_scalar_index(column="meta.lang", index_type="BTREE")

    # Verify index was created
    indices = dataset.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["meta.lang"]
    assert indices[0].index_type == "BTree"

    # Test query using the index - filter for English language
    result = dataset.scanner(filter="meta.lang = 'en'").to_table()
    assert len(result) == 2
    for i in range(len(result)):
        assert result["meta"][i]["lang"].as_py() == "en"

    # Test query for French language
    result = dataset.scanner(filter="meta.lang = 'fr'").to_table()
    assert len(result) == 2
    for i in range(len(result)):
        assert result["meta"][i]["lang"].as_py() == "fr"

    # Verify the index is being used
    plan = dataset.scanner(filter="meta.lang = 'en'").explain_plan()
    assert "ScalarIndexQuery" in plan

    # Write additional data to the dataset
    new_data = pa.table(
        {
            "id": [6, 7, 8],
            "meta": [
                {"lang": "de", "version": 4},
                {"lang": "en", "version": 2},
                {"lang": "de", "version": 4},
            ],
        },
        schema=schema,
    )

    dataset = lance.write_dataset(new_data, uri, mode="append")

    # Verify query still works after appending data
    result = dataset.scanner(filter="meta.lang = 'en'").to_table()
    assert len(result) == 3, f"Expected 3 English records, got {len(result)}"
    for i in range(len(result)):
        assert result["meta"][i]["lang"].as_py() == "en"

    # Test query for new German language entries
    result = dataset.scanner(filter="meta.lang = 'de'").to_table()
    assert len(result) == 2
    for i in range(len(result)):
        assert result["meta"][i]["lang"].as_py() == "de"

    # Test optimize_indices with nested field BTREE index
    dataset.optimize.optimize_indices()

    # Verify query still works after optimization
    result = dataset.scanner(filter="meta.lang = 'en'").to_table()
    assert len(result) == 3
    result = dataset.scanner(filter="meta.lang = 'de'").to_table()
    assert len(result) == 2

    # Create BTREE index on nested integer column
    dataset.create_scalar_index(column="meta.version", index_type="BTREE", replace=True)

    # Test query using the version index
    result = dataset.scanner(filter="meta.version = 1").to_table()
    assert len(result) == 2
    for i in range(len(result)):
        assert result["meta"][i]["version"].as_py() == 1

    # Test query for version 4 (new data)
    result = dataset.scanner(filter="meta.version = 4").to_table()
    assert len(result) == 2
    for i in range(len(result)):
        assert result["meta"][i]["version"].as_py() == 4

    # Verify total row count
    total = dataset.count_rows()
    assert total == 8, f"Expected 8 total rows, got {total}"


def test_nested_field_fts_index(tmp_path):
    """Test FTS index creation and querying on nested fields"""
    # Create dataset with nested text field
    data = pa.table(
        {
            "id": range(100),
            "data": pa.StructArray.from_arrays(
                [
                    pa.array(
                        [f"document {i} about lance database" for i in range(100)]
                    ),
                    pa.array([f"label_{i}" for i in range(100)]),
                ],
                names=["text", "label"],
            ),
        }
    )

    ds = lance.write_dataset(data, tmp_path)

    # Create FTS index on nested field
    ds.create_scalar_index("data.text", index_type="INVERTED", with_position=False)

    # Verify index was created
    indices = ds.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["data.text"]
    assert indices[0].index_type == "Inverted"

    # Test full text search on nested field
    results = ds.to_table(full_text_query="lance")
    assert results.num_rows == 100

    # Verify the results contain the expected text
    for i in range(results.num_rows):
        text = results["data"][i]["text"].as_py()
        assert "lance" in text

    # Test with prefilter using another nested field
    results = ds.to_table(
        full_text_query="database",
        filter="data.label = 'label_5'",
        prefilter=True,
    )
    assert results.num_rows == 1
    assert results["id"][0].as_py() == 5

    # Test optimize_indices with nested field FTS index
    # Append more data
    new_data = pa.table(
        {
            "id": range(100, 150),
            "data": pa.StructArray.from_arrays(
                [
                    pa.array(
                        [f"document {i} about lance search" for i in range(100, 150)]
                    ),
                    pa.array([f"label_{i}" for i in range(100, 150)]),
                ],
                names=["text", "label"],
            ),
        }
    )
    ds = lance.write_dataset(new_data, tmp_path, mode="append")

    # Optimize indices
    ds.optimize.optimize_indices()

    # Verify search still works after optimization
    results = ds.to_table(full_text_query="lance")
    assert results.num_rows == 150

    results = ds.to_table(full_text_query="search")
    assert results.num_rows == 50


def test_multiple_nested_field_fts_indices_e2e(tmp_path):
    """Test FTS queries against multiple indexed nested string fields."""

    def make_table(ids, text_values, summary_values):
        return pa.table(
            {
                "id": ids,
                "data": pa.StructArray.from_arrays(
                    [
                        pa.array(text_values, type=pa.string()),
                        pa.array(summary_values, type=pa.string()),
                    ],
                    names=["text", "summary"],
                ),
            }
        )

    def result_ids(query):
        return sorted(ds.to_table(full_text_query=query)["id"].to_pylist())

    ds = lance.write_dataset(
        make_table(
            [0, 1, 2, 3],
            [
                "lance nested alpha",
                "plain text",
                None,
                "phrase target here",
            ],
            [
                "metadata only",
                "database nested beta",
                "lance beta",
                "other",
            ],
        ),
        tmp_path,
    )

    ds.create_scalar_index("data.text", index_type="INVERTED", with_position=True)
    ds.create_scalar_index("data.summary", index_type="INVERTED", with_position=False)

    indexed_fields = {
        tuple(index.field_names)
        for index in ds.describe_indices()
        if index.index_type == "Inverted"
    }
    assert indexed_fields == {("data.text",), ("data.summary",)}

    assert result_ids(MatchQuery("alpha", "data.text")) == [0]
    assert result_ids(MatchQuery("beta", "data.summary")) == [1, 2]
    assert result_ids("lance") == [0, 2]
    assert result_ids(MultiMatchQuery("nested", ["data.text", "data.summary"])) == [
        0,
        1,
    ]
    assert result_ids(PhraseQuery("phrase target", "data.text")) == [3]

    ds = lance.write_dataset(
        make_table(
            [4, 5],
            ["fresh lance append", "plain append"],
            ["other", "fresh beta append"],
        ),
        tmp_path,
        mode="append",
    )

    assert result_ids("fresh") == [4, 5]


def test_nested_field_bitmap_index(tmp_path):
    """Test BITMAP index creation and querying on nested fields"""
    # Create dataset with nested categorical field
    data = pa.table(
        {
            "id": range(100),
            "attributes": pa.StructArray.from_arrays(
                [
                    pa.array(["red", "green", "blue"][i % 3] for i in range(100)),
                    pa.array([f"size_{i % 5}" for i in range(100)]),
                ],
                names=["color", "size"],
            ),
        }
    )

    ds = lance.write_dataset(data, tmp_path)

    # Create BITMAP index on nested field
    ds.create_scalar_index("attributes.color", index_type="BITMAP")

    # Verify index was created
    indices = ds.describe_indices()
    assert len(indices) == 1
    assert indices[0].field_names == ["attributes.color"]
    assert indices[0].index_type == "Bitmap"

    # Test equality query
    results = ds.to_table(filter="attributes.color = 'red'", prefilter=True)
    assert results.num_rows == 34  # 0, 3, 6, 9, ... 99 (34 values)

    # Verify the index is being used
    plan = ds.scanner(filter="attributes.color = 'red'", prefilter=True).explain_plan()
    assert "ScalarIndexQuery" in plan

    # Test with different color
    results = ds.to_table(filter="attributes.color = 'green'", prefilter=True)
    assert results.num_rows == 33  # 1, 4, 7, 10, ... 97 (33 values)

    results = ds.to_table(filter="attributes.color = 'blue'", prefilter=True)
    assert results.num_rows == 33  # 2, 5, 8, 11, ... 98 (33 values)

    # Test optimize_indices with nested field BITMAP index
    new_data = pa.table(
        {
            "id": range(100, 150),
            "attributes": pa.StructArray.from_arrays(
                [
                    pa.array(["red", "green", "blue"][i % 3] for i in range(50)),
                    pa.array([f"size_{i % 5}" for i in range(50)]),
                ],
                names=["color", "size"],
            ),
        }
    )
    ds = lance.write_dataset(new_data, tmp_path, mode="append")

    # Optimize indices
    ds.optimize.optimize_indices()

    # Verify query still works after optimization
    results = ds.to_table(filter="attributes.color = 'red'", prefilter=True)
    assert results.num_rows == 51  # 34 + 17 from new data


@pytest.mark.parametrize(
    ("index_type", "values", "predicate", "expected"),
    [
        pytest.param("BLOOMFILTER", [1, 2, None, 2], "{} = 2", [1, 3], id="bloom_eq"),
        pytest.param(
            "BLOOMFILTER", [1, 2, None, 2], "{} IS NULL", [2, 4], id="bloom_is_null"
        ),
        pytest.param(
            "LABEL_LIST",
            [["a", "b"], [], None, ["b", None]],
            "array_has({}, 'b')",
            [0, 3],
            id="label_list",
        ),
        pytest.param(
            "NGRAM",
            ["lance table", "", None, "a lance"],
            "contains({}, 'lance')",
            [0, 3],
            id="ngram",
        ),
        pytest.param(
            "FM",
            ["lance table", "", None, "a lance"],
            "contains({}, 'b')",
            [0],
            id="fm",
        ),
        pytest.param(
            IndexConfig(index_type="listelement", parameters={"keys": ["label"]}),
            [[{"label": "a"}, {"label": "b"}], [], None, [{"label": "b"}, None]],
            "any_element({}, 'label = ''b''')",
            [0, 3],
            id="list_element",
        ),
    ],
)
def test_nested_field_index_types(tmp_path, index_type, values, predicate, expected):
    """Filters on a nested field use its index and return the rows of a scan."""
    predicate = predicate.format("meta.info.value")
    # The last row of every fragment has a null struct above the field.
    info = pa.array([{"value": value} for value in values] + [None])
    num_rows = len(info)

    def table(start):
        meta = pa.StructArray.from_arrays([info], names=["info"])
        return pa.table({"id": range(start, start + num_rows), "meta": meta})

    ds = lance.write_dataset(table(0), tmp_path)
    ds = lance.write_dataset(table(num_rows), tmp_path, mode="append")
    ds.create_scalar_index("meta.info.value", index_type=index_type)

    def check(num_fragments):
        plan = ds.scanner(filter=predicate).explain_plan()
        assert "ScalarIndexQuery" in plan
        rows = [row + num_rows * i for i in range(num_fragments) for row in expected]
        for use_scalar_index in [True, False]:
            result = ds.to_table(
                columns=["id"], filter=predicate, use_scalar_index=use_scalar_index
            )
            assert sorted(result["id"].to_pylist()) == rows

    check(2)
    ds = lance.write_dataset(table(2 * num_rows), tmp_path, mode="append")
    check(3)
    ds.optimize.optimize_indices()
    check(3)


@pytest.mark.parametrize("column", ["text", "doc.text"])
@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_contains_tokens_without_indexed_fragments(
    tmp_path, column, enable_stable_row_ids
):
    """An FTS index whose fragments were all rewritten leaves the filter to a scan."""
    text = pa.array(["lance table", None, "a table"])
    table = pa.table(
        {
            "id": range(3),
            "text": text,
            "doc": pa.StructArray.from_arrays([text], names=["text"]),
        }
    )
    ds = lance.write_dataset(
        table, tmp_path, enable_stable_row_ids=enable_stable_row_ids
    )
    # contains_tokens only uses an index with these tokenizer settings.
    ds.create_scalar_index(
        column,
        index_type="INVERTED",
        base_tokenizer="simple",
        max_token_length=None,
        stem=False,
        remove_stop_words=False,
    )
    predicate = f"contains_tokens({column}, 'table')"
    assert "ScalarIndexQuery" in ds.scanner(filter=predicate).explain_plan()

    ds.merge_insert("id").when_matched_update_all().execute(table)

    assert "ScalarIndexQuery" not in ds.scanner(filter=predicate).explain_plan()
    result = ds.to_table(columns=["id"], filter=predicate)
    assert sorted(result["id"].to_pylist()) == [0, 2]


@pytest.mark.parametrize("base_tokenizer", ["simple", "code"])
@pytest.mark.parametrize(
    ("query", "expected_ids"),
    [
        ("Title,str,harrypotter", []),
        ("Content,str,onc", [0]),
        ("Language,str,english", [0, 1, 2]),
        ("Author,str,tolkien", [2]),
        ("Author,str,rowling;Language,str,french", [0]),
        ("Price,number,89", [2]),
    ],
    ids=["long_token", "stem", "array", "author", "multiple", "number"],
)
def test_json_inverted_match_query(tmp_path, base_tokenizer, query, expected_ids):
    # Prepare dataset with JSON data
    json_data = [
        {
            "Title": "HarryPotter Chapter One",
            "Content": "Once upon a time, there was a boy named Harry.",
            "Author": "J.K. Rowling",
            "Price": 99,
            "Language": ["english", "french"],
        },
        {
            "Title": "HarryPotter Chapter Two",
            "Content": "Nearly ten years had passed since the Dursleys had woken up...",
            "Author": "J.K. Rowling",
            "Price": 128,
            "Language": ["english", "chinese"],
        },
        {
            "Title": "The Hobbit",
            "Content": "In a hole in the ground there lived a hobbit.",
            "Author": "J.R.R. Tolkien",
            "Price": 89,
            "Language": ["english"],
        },
        None,
    ]

    # Convert to JSON strings
    json_strings = pa.array(
        [json.dumps(doc) if doc is not None else None for doc in json_data],
        type=pa.json_(),
    )
    table = pa.table({"json_col": json_strings, "id": range(len(json_data))})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2

    # Create inverted index with JSON tokenizer
    dataset.create_scalar_index(
        "json_col",
        index_type="INVERTED",
        base_tokenizer=base_tokenizer,
        max_token_length=10,
        stem=True,
        lower_case=True,
        remove_stop_words=True,
    )

    results = dataset.to_table(
        columns=["id"],
        full_text_query=MatchQuery(query, "json_col", operator=FullTextOperator.AND),
    )
    assert sorted(results["id"].to_pylist()) == expected_ids


@pytest.mark.parametrize(
    "query",
    [
        "",
        ";",
        ";code,str,fox",
        "code,str,fox;",
        "code,str,fox;;",
        "code,str,fox;;code,str,rabbit",
        "code,str,fox;code,str",
        "code,str,x;y",
        "a,b,str,getUserName",
        "a;b,str,x",
    ],
    ids=[
        "empty",
        "separator",
        "leading",
        "trailing",
        "repeated",
        "interior",
        "incomplete",
        "embedded_semicolon",
        "comma_key",
        "semicolon_key",
    ],
)
def test_json_inverted_rejects_invalid_query_clauses(tmp_path, query):
    table = pa.table(
        {
            "json_col": pa.array(
                ['{"code":"fox"}', None, '{"code":"rabbit"}'], pa.json_()
            )
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2
    dataset.create_scalar_index("json_col", index_type="INVERTED")
    with pytest.raises(pa.ArrowInvalid, match="Invalid triple (format|type)"):
        dataset.to_table(full_text_query=MatchQuery(query, "json_col"))


@pytest.mark.parametrize("base_tokenizer", ["simple", "code", "raw"])
@pytest.mark.parametrize(
    ("json_path", "query"),
    [
        ("code", "return x;"),
        ("code", "x;y"),
        ("a,b", "getUserName"),
        ("a;b", "x,y;z"),
        ('quoted,"key"', 'naïve; "parser", 日本語'),
        ("code", ',json,{"query":"foo;bar"}'),
        ("", "root; value,"),
        ("code", "fox brown"),
    ],
    ids=[
        "trailing",
        "embedded",
        "comma_key",
        "both",
        "unicode",
        "prefix",
        "root",
        "plain",
    ],
)
def test_json_inverted_match_query_reserved_characters(
    tmp_path, base_tokenizer, json_path, query
):
    document = {json_path: query} if json_path else query
    other = {json_path: "unrelated"} if json_path else "unrelated"
    documents = [document, other, None, document]
    table = pa.table(
        {
            "id": range(len(documents)),
            "json_col": pa.array(
                [json.dumps(doc) if doc is not None else None for doc in documents],
                pa.json_(),
            ),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=2)
    assert len(dataset.get_fragments()) == 2
    options = {
        "base_tokenizer": base_tokenizer,
        "stem": False,
        "remove_stop_words": False,
        "max_token_length": None,
        "lower_case": base_tokenizer != "raw",
        "ascii_folding": base_tokenizer != "raw",
    }
    if base_tokenizer == "code":
        options["split_identifiers"] = True
    dataset.create_scalar_index("json_col", index_type="INVERTED", **options)

    result = dataset.to_table(
        columns=["id"],
        full_text_query=MatchQuery(
            query, "json_col", json_path=json_path, operator=FullTextOperator.AND
        ),
    )
    assert sorted(result["id"].to_pylist()) == [0, 3]

    if ";" not in query and not any(char in json_path for char in ",;"):
        legacy = dataset.to_table(
            columns=["id"],
            full_text_query=MatchQuery(
                f"{json_path},str,{query}",
                "json_col",
                operator=FullTextOperator.AND,
            ),
        )
        assert sorted(legacy["id"].to_pylist()) == [0, 3]


@pytest.mark.parametrize(
    "options", [{"fuzziness": 1}, {"fuzziness": None}, {"prefix_length": 1}]
)
def test_json_match_path_requires_exact_query(options):
    with pytest.raises(ValueError, match="json_path.*fuzziness=0.*prefix_length=0"):
        MatchQuery("x;y", "json_col", json_path="a,b", **options)


@pytest.mark.parametrize("column", ["text", "missing"])
@pytest.mark.parametrize("wrapper", ["match", "boolean", "boost", "filter", "mapping"])
def test_json_match_path_requires_json_column(tmp_path, column, wrapper):
    dataset = lance.write_dataset(
        pa.table({"text": ["x;y", None]}), tmp_path, max_rows_per_file=1
    )
    assert len(dataset.get_fragments()) == 2
    query = MatchQuery("x;y", column, json_path="a,b")
    if wrapper == "boolean":
        query = query & MatchQuery("x", "text")
    elif wrapper == "boost":
        query = BoostQuery(MatchQuery("x", "text"), query)

    with pytest.raises(ValueError, match="json_path") as error:
        if wrapper == "filter":
            dataset.to_table(filter=query)
        elif wrapper == "mapping":
            dataset.to_table(full_text_query={"query": query})
        else:
            dataset.to_table(full_text_query=query)
    assert column in str(error.value)


@pytest.mark.parametrize(
    ("format_version", "expected_format_version"),
    [(1, 1), (2, 2), (3, 3), ("v1", 1), ("v2", 2), ("v3", 3)],
)
def test_describe_indices(tmp_path, format_version, expected_format_version):
    data = pa.table(
        {
            "id": range(100),
            "text": [f"document {i} about lance database" for i in range(100)],
            "bitmap": range(100),
            "bloomfilter": range(100),
            "btree": range(100),
            "json": pa.array(
                [json.dumps({"key": f"value_{i}"}) for i in range(100)], pa.json_()
            ),
            "ngram": [f"document {i}" for i in range(100)],
            "zonemap": range(100),
        }
    )
    ds = lance.write_dataset(data, tmp_path)
    ds.create_scalar_index("text", index_type="INVERTED", format_version=format_version)
    indices = ds.describe_indices()
    assert len(indices) == 1

    assert indices[0].name == "text_idx"
    assert indices[0].type_url == "/lance.table.InvertedIndexDetails"
    assert indices[0].index_type == "Inverted"
    assert indices[0].num_rows_indexed == 100
    assert indices[0].fields == [1]
    assert indices[0].field_names == ["text"]
    assert len(indices[0].segments) == 1
    assert indices[0].segments[0].uuid is not None
    assert indices[0].segments[0].fragment_ids == {0}
    assert indices[0].segments[0].dataset_version_at_last_update == 1
    assert indices[0].segments[0].index_version == expected_format_version
    assert indices[0].segments[0].created_at is not None
    assert isinstance(indices[0].segments[0].created_at, datetime)
    assert indices[0].segments[0].size_bytes is not None
    assert indices[0].segments[0].size_bytes > 0
    assert indices[0].total_size_bytes is not None
    assert indices[0].total_size_bytes > 0

    details = indices[0].details
    assert details is not None and len(details) > 0
    assert details["lance_tokenizer"] is None
    assert details["base_tokenizer"] == "simple"
    assert details["language"] == "English"
    assert not details["with_position"]
    assert details["max_token_length"] == 40
    assert details["lower_case"]
    assert details["stem"]
    assert details["remove_stop_words"]
    assert details["ascii_folding"]
    assert details["min_ngram_length"] == 3
    assert details["max_ngram_length"] == 3
    assert not details["prefix_only"]

    ds.create_scalar_index("bitmap", index_type="BITMAP")
    ds.create_scalar_index("bloomfilter", index_type="BLOOMFILTER")
    ds.create_scalar_index("btree", index_type="BTREE")
    ds.create_scalar_index(
        "json",
        IndexConfig(
            index_type="json", parameters={"target_index_type": "btree", "path": "x"}
        ),
    )
    ds.create_scalar_index("ngram", index_type="NGRAM")
    ds.create_scalar_index("zonemap", index_type="ZONEMAP")

    indices = ds.describe_indices()
    # Skip text index since it is already asserted above
    indices = [index for index in indices if index.name != "text_idx"]
    indices.sort(key=lambda x: x.name)

    names = [
        "bitmap_idx",
        "bloomfilter_idx",
        "btree_idx",
        "json_idx",
        "ngram_idx",
        "zonemap_idx",
    ]
    types_urls = [
        "/lance.table.BitmapIndexDetails",
        "/lance.index.pb.BloomFilterIndexDetails",
        "/lance.table.BTreeIndexDetails",
        "/lance.index.pb.JsonIndexDetails",
        "/lance.table.NGramIndexDetails",
        "/lance.table.ZoneMapIndexDetails",
    ]
    index_types = [
        "Bitmap",
        "BloomFilter",
        "BTree",
        "Json",
        "NGram",
        "ZoneMap",
    ]
    details = [
        "{}",
        "{}",
        "{}",
        # `$.x` is absent from every document, so the target type was inferred
        # as utf8, the fallback for an all-null path.
        '{"path":"x","target_data_type":"utf8","target_details":{}}',
        "{}",
        "{}",
    ]
    # BTree only stores row addresses (bumping its on-disk format version to
    # 1) on a dataset with stable row ids; this dataset doesn't enable them,
    # so BTree stays at version 0. New ZoneMap segments are written as
    # version 1 (ordinary bounds plus the NaN sign split).
    index_versions = [0, 0, 0, 0, 0, 1]

    for i in range(len(indices)):
        assert indices[i].name == names[i]
        assert indices[i].type_url == types_urls[i]
        assert indices[i].index_type == index_types[i]
        assert indices[i].num_rows_indexed == 100
        assert indices[i].fields == [i + 2]
        assert indices[i].field_names == [data.column_names[i + 2]]
        assert len(indices[i].segments) == 1
        assert indices[i].segments[0].fragment_ids == {0}
        assert indices[i].segments[0].dataset_version_at_last_update == i + 2
        assert indices[i].segments[0].index_version == index_versions[i]
        assert indices[i].segments[0].created_at is not None
        assert isinstance(indices[i].segments[0].created_at, datetime)
        assert indices[i].segments[0].size_bytes is not None
        assert indices[i].segments[0].size_bytes > 0
        assert indices[i].total_size_bytes is not None
        assert indices[i].total_size_bytes > 0
        assert indices[i].details == json.loads(details[i])

    ds.delete("id < 50")
    indices = ds.describe_indices()
    for index in indices:
        assert index.num_rows_indexed == 50


def _run_fts_format_creation_probe(
    tmp_path, env_value, creation_options=None, expected_format_version=None
):
    script = """
import json
import sys

import lance
import pyarrow as pa

dataset = lance.write_dataset(
    pa.table({"text": ["document about lance database"]}), sys.argv[1]
)
dataset.create_scalar_index(
    "text", index_type="INVERTED", **json.loads(sys.argv[2])
)
expected_format_version = json.loads(sys.argv[3])
if expected_format_version is not None:
    actual_format_version = dataset.describe_indices()[0].segments[0].index_version
    assert actual_format_version == expected_format_version
"""
    env = os.environ.copy()
    if env_value is None:
        env.pop("LANCE_FTS_FORMAT_VERSION", None)
    else:
        env["LANCE_FTS_FORMAT_VERSION"] = env_value
    return subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path),
            json.dumps(creation_options or {}),
            json.dumps(expected_format_version),
        ],
        capture_output=True,
        env=env,
        text=True,
    )


@pytest.mark.parametrize(
    ("env_value", "creation_options", "expected_format_version"),
    [
        ("1", {}, 1),
        ("2", {}, 2),
        ("3", {}, 3),
        ("3", {"block_size": 256}, 3),
    ],
)
def test_create_inverted_index_uses_env_format_version(
    tmp_path, env_value, creation_options, expected_format_version
):
    result = _run_fts_format_creation_probe(
        tmp_path,
        env_value,
        creation_options,
        expected_format_version,
    )

    assert result.returncode == 0, result.stderr


def test_create_inverted_index_explicit_format_version_overrides_env(tmp_path):
    result = _run_fts_format_creation_probe(
        tmp_path,
        "invalid",
        {"format_version": 1},
        1,
    )

    assert result.returncode == 0, result.stderr


def test_create_text_inverted_index_defaults_to_v2_without_env(tmp_path):
    result = _run_fts_format_creation_probe(tmp_path, None, expected_format_version=2)

    assert result.returncode == 0, result.stderr


def test_create_inverted_index_rejects_invalid_env_format_version(tmp_path):
    result = _run_fts_format_creation_probe(tmp_path, "invalid")

    assert result.returncode != 0
    assert "LANCE_FTS_FORMAT_VERSION" in result.stderr
    assert "invalid" in result.stderr


def test_create_inverted_index_rejects_invalid_format_version(tmp_path):
    data = pa.table({"text": ["document about lance database"]})
    ds = lance.write_dataset(data, tmp_path)

    with pytest.raises(ValueError, match="unsupported FTS format version"):
        ds.create_scalar_index("text", index_type="INVERTED", format_version="v5")

    with pytest.raises(ValueError, match="unsupported FTS format version"):
        ds.create_scalar_index("text", index_type="INVERTED", format_version="v4")


def test_vector_filter_fts_search(tmp_path):
    # Create test data
    ids = list(range(1, 301))
    vectors = [[float(i)] * 4 for i in ids]

    # Create text data:
    #   "text <i>" for ids 1-255, 299, 300,
    #   "noop <i>" for 256-298,
    texts = []
    for i in ids:
        if i <= 255:
            texts.append(f"text {i}")
        elif i <= 298:
            texts.append(f"noop {i}")
        else:
            texts.append(f"text {i}")

    categories = []
    for i in ids:
        if i % 3 == 1:
            categories.append("literature")
        elif i % 3 == 2:
            categories.append("science")
        else:
            categories.append("geography")

    table = pa.table(
        {
            "id": ids,
            "vector": pa.array(vectors, type=pa.list_(pa.float32(), 4)),
            "text": texts,
            "category": categories,
        }
    )

    # Write dataset and create indices
    ds = lance.write_dataset(table, tmp_path)

    ds = ds.create_index(
        "vector",
        index_type="IVF_PQ",
        num_partitions=2,
        num_sub_vectors=4,
    )
    ds.create_scalar_index("text", index_type="INVERTED", with_position=True)

    # Create vector_query
    vector_query = {
        "column": "vector",
        "q": np.array([300, 300, 300, 300], dtype=np.float32),
        "k": 5,
        "minimum_nprobes": 20,
        "use_index": True,
    }

    # Case 1: prefiltering fills all five slots from matching rows.
    scanner = ds.scanner(
        prefilter=True, nearest=vector_query, filter=MatchQuery("text", "text")
    )
    result = scanner.to_table()
    assert sorted(result["id"].to_pylist()) == [253, 254, 255, 299, 300]

    # Case 2: search with prefilter=true, search_filter=match("text"),
    #         filter="category='geography'"
    scanner = ds.scanner(
        prefilter=True,
        nearest=vector_query,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": MatchQuery("text", "text"),
        },
    )
    result = scanner.to_table()
    assert [300, 255, 252, 249, 246] == result["id"].to_pylist()

    # Case 3: search with prefilter=false, search_filter=match("text")
    scanner = ds.scanner(
        prefilter=False,
        nearest=vector_query,
        filter=MatchQuery("text", "text"),
    )
    result = scanner.to_table()
    # The approximate IVF_PQ index can return the two nearest "text" matches
    # (299 and 300) in either order, so assert the set of ids, not the order.
    assert sorted(result["id"].to_pylist()) == [299, 300]

    # Case 4: search with prefilter=false, search_filter=match("text"),
    #       filter="category='geography'"
    scanner = ds.scanner(
        prefilter=False,
        nearest=vector_query,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": MatchQuery("text", "text"),
        },
    )
    result = scanner.to_table()
    assert [300] == result["id"].to_pylist()

    # Case 5: search with prefilter=false, search_filter=phrase("text")
    scanner = ds.scanner(
        prefilter=False,
        nearest=vector_query,
        filter=PhraseQuery("text", "text"),
    )
    with pytest.raises(ValueError):
        scanner.to_table()

    # Case 6: search with prefilter=false, search_filter=phrase("text")
    scanner = ds.scanner(
        prefilter=False,
        nearest=vector_query,
        filter={
            "expr_filter": "category='geography'",
            "search_filter": PhraseQuery("text", "text"),
        },
    )
    with pytest.raises(ValueError):
        scanner.to_table()


@pytest.mark.parametrize("index_type", ["BTREE", "BITMAP", "ZONEMAP"])
def test_large_string_scalar_index(tmp_path, index_type):
    """large_string (LargeUtf8) must be accepted by BTREE, BITMAP, and ZONEMAP."""
    table = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int32()),
            "category": pa.array(["alpha", "beta", "alpha"], pa.large_string()),
        }
    )
    ds = lance.write_dataset(table, tmp_path)
    assert ds.schema.field("category").type == pa.large_string()

    # Must not raise TypeError
    ds.create_scalar_index("category", index_type=index_type)

    indices = ds.describe_indices()
    assert any("category" in idx.field_names for idx in indices), (
        f"{index_type} index for large_string column not found in describe_indices()"
    )

    result = ds.scanner(filter="category = 'alpha'").to_table()
    assert result.num_rows == 2
    assert set(result.column("id").to_pylist()) == {1, 3}


def _assert_row_address_query(dataset, value, filter_expression):
    table = dataset.to_table(filter=filter_expression)
    assert table.num_rows == 1
    assert table.column("idx").to_pylist() == [value]

    plan = dataset.scanner(filter=filter_expression).explain_plan()
    assert "ScalarIndexQuery" in plan or "MaterializeIndex" in plan


def _assert_row_address_case(index_type, dataset, value):
    if index_type == "LABEL_LIST":
        filter_expression = f"array_has_any(label_list, ['label{value}'])"
    else:
        filter_expression = f"{index_type.lower()} == {value}"
    _assert_row_address_query(dataset, value, filter_expression)


@pytest.mark.parametrize("index_type", ["BTREE", "BITMAP", "LABEL_LIST"])
def test_row_address_index_maintenance(tmp_path, index_type):
    column = "label_list" if index_type == "LABEL_LIST" else index_type.lower()
    data = pa.table(
        {
            "idx": range(16),
            column: (
                [[f"label{i}"] for i in range(16)]
                if index_type == "LABEL_LIST"
                else range(16)
            ),
        }
    )
    dataset = lance.write_dataset(
        data,
        tmp_path,
        max_rows_per_file=8,
        data_storage_version="2.1",
        enable_stable_row_ids=True,
    )
    dataset.create_scalar_index(column, index_type)
    _assert_row_address_case(index_type, dataset, 7)

    dataset.insert(
        pa.table(
            {
                "idx": [16],
                column: [["label16"]] if index_type == "LABEL_LIST" else [16],
            }
        )
    )
    dataset.optimize.optimize_indices()
    dataset.optimize.compact_files()

    dataset = lance.dataset(tmp_path)
    _assert_row_address_case(index_type, dataset, 7)
    _assert_row_address_case(index_type, dataset, 16)

    # Compaction can leave coverage addressed by stable row ids. Rebuild it so
    # both rows remain available through physical-address coverage as well.
    dataset.optimize.optimize_indices()
    _assert_row_address_case(index_type, dataset, 16)


def test_require_full_scalar_index(tmp_path):
    ds = lance.write_dataset(
        pa.table({"id": [0, None, 2, 3]}), tmp_path, max_rows_per_file=2
    )
    ds.create_scalar_index("id", "BTREE")
    defaults = {"scalar_index_policy": "require_full", "with_row_id": True}
    saved = lance.dataset(tmp_path, default_scan_options=defaults)
    covered = saved.scanner(filter="id IS NULL")
    assert saved.schema.names == ["id", "_rowid"]
    assert covered.dataset_schema == covered.to_table().schema
    with pytest.raises(ValueError, match="require_full.*exact"):
        saved.to_table()

    ds = lance.write_dataset(pa.table({"id": [4, None]}), ds, mode="append")
    opts = dict(filter="id IS NULL", scalar_index_policy="require_full")
    assert ds.to_table(filter="id IS NULL").num_rows == 2
    assert ds.to_table(filter="id IS NULL", fast_search=True).num_rows == 1
    covered = ds.scanner(fragments=ds.get_fragments()[:2], **opts)
    assert covered.to_table().num_rows == 1

    pinned = ds.scanner(**opts)
    for call in (pinned.explain_plan, pinned.count_rows, pinned.to_reader):
        with pytest.raises(ValueError, match="require_full.*2 of 3 fragments"):
            call()

    ds.optimize.optimize_indices()
    assert ds.to_table(**opts).equals(
        ds.to_table(filter="id IS NULL", use_scalar_index=False)
    )
    with pytest.raises(ValueError, match="require_full.*2 of 3 fragments"):
        pinned.to_table()


@pytest.mark.parametrize("bitmaps", [(True, False), (False, True), (True, True)])
def test_require_full_scalar_index_zonemap_nulls(tmp_path, bitmaps):
    ds = lance.write_dataset(
        pa.table({"v": [1, None, 2, None], "id": [1, 2, 3, 4]}),
        tmp_path,
        max_rows_per_file=2,
    )
    segments = [
        ds.create_index_uncommitted(
            column="v",
            index_type=IndexConfig(
                "ZONEMAP", {"rows_per_zone": 2, "store_null_bitmap": bitmap}
            ),
            name="v_z",
            fragment_ids=[fragment.fragment_id],
        )
        for fragment, bitmap in zip(ds.get_fragments(), bitmaps)
    ]
    ds = ds.commit_existing_index_segments("v_z", "v", segments)
    expected = ds.to_table(filter="v IS NULL", use_scalar_index=False)
    assert ds.to_table(filter="v IS NULL").equals(expected)
    assert ds.to_table(filter="v IS NOT NULL").equals(
        ds.to_table(filter="v IS NOT NULL", use_scalar_index=False)
    )
    empty = ds.scanner(
        fragments=[], filter="v IS NULL", scalar_index_policy="require_full"
    )
    assert empty.count_rows() == 0
    assert empty.to_table().equals(expected.slice(0, 0))

    for fragment, bitmap in zip(ds.get_fragments(), bitmaps):
        subset = dict(fragments=[fragment], filter="v IS NULL")
        scan = ds.scanner(**subset, scalar_index_policy="require_full")
        if bitmap:
            assert scan.to_table().equals(
                ds.scanner(**subset, use_scalar_index=False).to_table()
            )
        else:
            with pytest.raises(ValueError, match="require_full.*exact"):
                scan.explain_plan()

    strict = ds.scanner(filter="v IS NULL", scalar_index_policy="require_full")
    if all(bitmaps):
        assert strict.to_table().equals(expected)
    else:
        with pytest.raises(ValueError, match="require_full.*exact"):
            strict.explain_plan()


@pytest.mark.parametrize(
    "predicate", ["id >= 0", pa.compute.field("id") >= 0], ids=["sql", "arrow"]
)
def test_require_full_scalar_index_count_rows(tmp_path, predicate):
    ds = lance.write_dataset(pa.table({"id": [0, 1]}), tmp_path)
    ds.create_scalar_index("id", "BTREE")
    ds = lance.write_dataset(pa.table({"id": [2]}), ds, mode="append")
    strict = {"scalar_index_policy": "require_full"}
    saved = lance.dataset(tmp_path, default_scan_options=strict)
    with pytest.raises(ValueError, match="require_full.*1 of 2 fragments"):
        ds.count_rows(filter=predicate, **strict)
    with pytest.raises(ValueError, match="require_full.*1 of 2 fragments"):
        saved.count_rows(filter=predicate)
    assert saved.count_rows(filter=predicate, scalar_index_policy="auto") == 3

    empty = lance.dataset(tmp_path, default_scan_options={**strict, "fragments": []})
    assert empty.count_rows(filter=predicate) == 0


def test_scalar_index_policy_validation(ts_index_dataset):
    with pytest.raises(ValueError, match="unknown scalar_index_policy 'always'"):
        ts_index_dataset.scanner(scalar_index_policy="always")


@pytest.mark.parametrize(
    "options",
    [{}, {"ordered_index": "off"}, {"use_scalar_index": False}],
    ids=["default", "ordered_index_off", "use_scalar_index_false"],
)
def test_ordered_index_read_serves_order_by_limit(tmp_path, options):
    ts = [None if i % 10 == 3 else i * 7 % 60 for i in range(60)]
    table = pa.table(
        {
            "ts": pa.array(ts, pa.int32()),
            "v": pa.array([None if t is None else t * 10 for t in ts], pa.int64()),
        }
    )
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=20)
    dataset.create_scalar_index("ts", "BTREE", name="ts_idx")
    dataset.delete("ts > 55")
    order_by = [ColumnOrdering("ts", ascending=False, nulls_first=False)]

    scanner = dataset.scanner(columns=["v"], order_by=order_by, limit=10, **options)
    plan = scanner.explain_plan()
    if options:
        assert "SortExec" in plan and "OrderedIndexScan" not in plan, plan
    else:
        node = "OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], fetch=10"
        assert node in plan and "SortExec" not in plan, plan

    live = dataset.to_table(columns=["ts", "v"])
    newest = live.sort_by([("ts", "descending")]).slice(0, 10).select(["v"])
    assert newest["v"].to_pylist() == [550, 540, 530, 520, 500, 490, 480, 470, 460, 450]
    assert scanner.to_table() == newest
    to_table = dataset.to_table(columns=["v"], order_by=order_by, limit=10, **options)
    assert to_table == newest


def test_ordered_index_rejects_unknown_mode(tmp_path):
    dataset = lance.write_dataset(pa.table({"ts": pa.array([2, 1])}), tmp_path)
    expected = (
        "unknown ordered_index mode 'sorted', expected one of: off, auto, required"
    )
    with pytest.raises(ValueError, match=expected):
        dataset.scanner(order_by=["ts"], limit=1, ordered_index="sorted")


def test_ordered_index_read_honors_batch_size(tmp_path):
    ts = pa.array([i * 7 % 48 for i in range(48)], pa.int32())
    dataset = lance.write_dataset(pa.table({"ts": ts}), tmp_path, max_rows_per_file=16)
    assert len(dataset.get_fragments()) == 3
    dataset.create_scalar_index("ts", "BTREE")
    options = {"columns": ["ts"], "order_by": ["ts"], "limit": 16, "batch_size": 2}

    plan = dataset.scanner(**options).explain_plan()
    assert "OrderedIndexScan" in plan and "SortExec" not in plan, plan
    batches = list(dataset.to_batches(**options))
    assert all(batch.num_rows <= 2 for batch in batches), [b.num_rows for b in batches]
    assert pa.Table.from_batches(batches)["ts"].to_pylist() == list(range(16))


@pytest.fixture
def ts_index_dataset(tmp_path):
    table = pa.table({"ts": pa.array(range(59, -1, -1), pa.int32())})
    dataset = lance.write_dataset(table, tmp_path, max_rows_per_file=20)
    dataset.create_scalar_index("ts", "BTREE", name="ts_idx")
    return dataset


def test_ordered_index_required_without_limit(ts_index_dataset):
    reason = (
        "OrderedIndexScan declined: the scan has no limit, so an ordered index read "
        "of column 'ts' could not stop early"
    )
    with pytest.raises(ValueError, match=re.escape(reason)):
        ts_index_dataset.to_table(order_by=["ts"], ordered_index="required")
    required = ts_index_dataset.scanner(order_by=["ts"], ordered_index="required")
    with pytest.raises(ValueError, match=re.escape(reason)):
        required.explain_plan(verbose=True)
    plan = ts_index_dataset.scanner(order_by=["ts"]).explain_plan(verbose=True)
    assert plan.endswith(reason + "\n") and "SortExec" in plan, plan


def test_ordered_index_required_reads_the_index(ts_index_dataset):
    def read(**options):
        summaries = []
        scanner = ts_index_dataset.scanner(
            order_by=["ts"],
            limit=10,
            ordered_index="required",
            scan_stats_callback=summaries.append,
            **options,
        )
        plan = scanner.explain_plan(verbose=True)
        assert "OrderedIndexScan: index=ts_idx" in plan, plan
        assert "declined" not in plan, plan
        ts = scanner.to_table()["ts"].to_pylist()
        stats = summaries[0]
        evaluations = stats.all_counts.get("scalar_index_evaluations", 0)
        return ts, evaluations, stats.indices_loaded

    # A read in key order alone searches no predicate.
    assert read() == (list(range(10)), 0, 0)
    # The filter is one search of the index, which the plan already opened.
    assert read(filter="ts >= 7") == (list(range(7, 17)), 1, 0)


@pytest.mark.parametrize("second_size", [64, 16_384], ids=["equal", "different"])
def test_index_scan_statistics_zonemap_settings(tmp_path, second_size):
    ds = generate_multi_fragment_dataset(
        tmp_path, num_fragments=2, rows_per_fragment=32
    )
    name = "id_zonemap_settings"
    sizes = (64, second_size)
    staged = [
        ds.create_index_uncommitted(
            column="id",
            index_type=IndexConfig(
                index_type="ZONEMAP",
                parameters={"rows_per_zone": size, "use_seeds": False},
            ),
            name=name,
            fragment_ids=[fragment.fragment_id],
        )
        for fragment, size in zip(ds.get_fragments(), sizes)
    ]
    ds = ds.commit_existing_index_segments(name, "id", staged)
    stats = ds.index_scan_statistics(name)
    assert stats.index_type == "ZoneMap"
    expected = dict(zip((segment.uuid for segment in staged), sizes))
    for segment in stats.segments:
        assert segment.details == {
            "rows_per_zone": expected[segment.uuid],
            "use_seeds": False,
            "has_null_bitmap": True,
        }
    assert stats.details == (stats.segments[0].details if second_size == 64 else None)


@pytest.mark.parametrize("include_segment_stats", [False, True])
@pytest.mark.parametrize("stable_row_ids", [False, True], ids=["addresses", "ids"])
def test_index_scan_statistics_json_target_details(
    tmp_path, include_segment_stats, stable_row_ids
):
    values = pa.array(
        ['{"outer": {"x": 7}}', '{"outer": {"x": 9}}', '{"outer": {"x": 7}}'],
        type=pa.json_(),
    )
    ds = lance.write_dataset(
        pa.table({"data": values}),
        tmp_path,
        max_rows_per_file=1,
        enable_stable_row_ids=stable_row_ids,
    )
    for target in ("BTree", "Bitmap"):
        ds.create_scalar_index(
            "data",
            IndexConfig(
                index_type="json",
                parameters={"target_index_type": target, "path": "$.outer.x"},
            ),
            name=f"json_{target}",
        )
    descriptions = {index.name: index for index in ds.describe_indices()}
    for target in ("BTree", "Bitmap"):
        name = f"json_{target}"
        stats = ds.index_scan_statistics(
            name, include_segment_stats=include_segment_stats
        )
        assert stats.index_type == "Json"
        assert stats.details["path"] == "$.outer.x"
        assert stats.details["target_index_type"] == target
        assert isinstance(stats.details["target_index_version"], int)
        assert len(stats.segments) == 1
        assert stats.segments[0].uuid == descriptions[name].segments[0].uuid
        assert stats.segments[0].details == stats.details
        assert "target_index_type" not in descriptions[name].details
        assert "target_index_version" not in descriptions[name].details
        physical = ds.index_scan_statistics(name, include_scalar_stats=True)
        if target == "BTree":
            assert (
                physical.segments[0].scalar.min,
                physical.segments[0].scalar.max,
            ) == (7, 9)
            assert physical.index_entry_count.count == 3
            assert physical.index_entry_count.unit == "btree_row"
        else:
            assert physical.segments[0].scalar.num_bitmaps == 2
            assert physical.index_entry_count is None


def test_index_scan_statistics_scalar_bounds_and_batch(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {
                "id": [0, 1, 2, 3],
                "amount": pa.array(
                    [Decimal("123456789012345678.01"), None, Decimal("9.00"), None],
                    type=pa.decimal128(20, 2),
                ),
            }
        ),
        tmp_path,
        max_rows_per_file=2,
    )
    ds.create_scalar_index(
        "amount",
        IndexConfig(index_type="BTREE", parameters={"zone_size": 1}),
        name="amount_btree",
    )
    ds.create_scalar_index("amount", "BITMAP", name="amount_bitmap")
    prior = ds.checkout_version(ds.version)
    ds.delete("id = 0")

    names = ["amount_bitmap", "amount_btree", "amount_bitmap"]
    bitmap, btree, repeated = prior.index_scan_statistics_many(
        names, include_scalar_stats=True, include_segment_stats=True
    )
    assert [bitmap.index_name, btree.index_name, repeated.index_name] == names
    assert btree.dataset_version == prior.version
    single = prior.index_scan_statistics("amount_btree", include_scalar_stats=True)
    assert btree.segments[0].uuid == single.segments[0].uuid
    assert bitmap.segments[0].uuid == repeated.segments[0].uuid
    assert btree.segments[0].scalar.min == Decimal("9.00")
    assert btree.segments[0].scalar.max == Decimal("123456789012345678.01")
    assert btree.index_entry_count.count == 4
    assert btree.index_entry_count.unit == "btree_row"
    assert bitmap.segments[0].scalar.num_bitmaps == 3
    assert bitmap.index_entry_count is None
    latest = ds.index_scan_statistics(
        "amount_btree", include_scalar_stats=True, resolve_data_file_sizes=True
    )
    assert latest.index_entry_count.count == 4
    assert latest.coverage.covered_fragment_live_rows == 3
    assert latest.coverage.covered_data_bytes == latest.total_data_bytes
    assert ds.index_scan_statistics("amount_btree").segments[0].scalar is None
    assert ds.index_scan_statistics_many([]) == []
    with pytest.raises(KeyError, match="missing_first"):
        ds.index_scan_statistics_many(
            ["amount_btree", "missing_first", "missing_later"]
        )


def test_index_scan_statistics_fts_list_elements(tmp_path):
    ds = lance.write_dataset(
        pa.table(
            {"items": [["alpha alpha beta", "alpha"], ["gamma"], ["alpha gamma"]]}
        ),
        tmp_path,
        max_rows_per_file=1,
    )
    name = "items_fts"
    fragments = [fragment.fragment_id for fragment in ds.get_fragments()]
    segments = [
        ds.create_index_uncommitted(
            "items",
            "INVERTED",
            name=name,
            fragment_ids=fragment_ids,
            document_granularity="list_element",
            with_position=True,
        )
        for fragment_ids in (fragments[:1], fragments[1:])
    ]
    ds = ds.commit_existing_index_segments(name, "items", segments)

    assert all(s.fts is None for s in ds.index_scan_statistics(name).segments)
    stats = ds.index_scan_statistics(name, include_fts_stats=True)
    assert stats.index_entry_count.count == 4
    assert stats.index_entry_count.unit == "fts_document"
    by_documents = sorted(
        (s.fts for s in stats.segments), key=lambda fts: fts.avg_document_length
    )
    assert [fts.document_granularity for fts in by_documents] == [
        "list_element",
        "list_element",
    ]
    assert [fts.num_documents for fts in by_documents] == [2, 2]
    assert [fts.vocab_size for fts in by_documents] == [2, 2]
    assert [fts.total_postings for fts in by_documents] == [3, 3]
    assert [fts.avg_document_length for fts in by_documents] == [1.5, 2.0]

    terms = ["alpha", "gamma", "ALPHA", "alpha", "absent"]
    results = ds.index_term_statistics(name, terms)
    assert [r.term for r in results] == terms
    assert [r.document_frequency for r in results] == [3, 2, 0, 3, 0]
    assert all(r.posting_bytes is None for r in results)
    top = ds.index_top_terms(name, 2)
    assert [(r.term, r.document_frequency) for r in top] == [("alpha", 3), ("gamma", 2)]
    assert ds.index_top_terms(name, 0) == []
    with pytest.raises(KeyError, match="missing"):
        ds.index_term_statistics("missing", ["alpha"])


def test_index_top_terms_ranks_after_combining_segments(tmp_path):
    # The global winner is second in both segments. Token IDs also follow
    # ingestion order, not dictionary order.
    ds = lance.write_dataset(
        pa.table(
            {
                "text": [
                    "zebra common",
                    "zebra common",
                    "zebra",
                    "walnut common",
                    "walnut common",
                    "walnut",
                ]
            }
        ),
        tmp_path,
        max_rows_per_file=3,
    )
    name = "text_fts"
    segments = [
        ds.create_index_uncommitted(
            "text",
            "INVERTED",
            name=name,
            fragment_ids=[fragment.fragment_id],
            stem=False,
            remove_stop_words=False,
        )
        for fragment in ds.get_fragments()
    ]
    ds = ds.commit_existing_index_segments(name, "text", segments)

    def stats(k):
        return [(r.term, r.document_frequency) for r in ds.index_top_terms(name, k)]

    assert stats(1) == [("common", 4)]
    assert stats(20) == [("common", 4), ("walnut", 3), ("zebra", 3)]
    with pytest.raises(KeyError, match="missing"):
        ds.index_top_terms("missing", 1)


@pytest.mark.parametrize(
    ("label_type", "key", "absent", "invalid_keys"),
    [
        (pa.int8(), 7, 9, [128]),
        (pa.uint64(), 2**64 - 1, 0, [-1]),
        (pa.string(), "red", "blue", [7]),
        (pa.bool_(), True, False, [2, 0.25, pa.scalar(2), pa.scalar(0.25)]),
        (
            pa.float64(),
            1.0,
            9.0,
            [
                True,
                pa.scalar(False),
                pa.DictionaryArray.from_arrays(
                    [0], pa.DictionaryArray.from_arrays([0], [True])
                )[0],
            ],
        ),
    ],
    ids=["int8", "uint64", "string", "bool", "float64"],
)
def test_index_scan_statistics_label_postings(
    tmp_path, label_type, key, absent, invalid_keys
):
    tags = pa.array(
        [[key, key, None], [], None, [None], [key]], type=pa.list_(label_type)
    )
    ds = lance.write_dataset(
        pa.table({"tags": tags, "id": range(len(tags))}), tmp_path, max_rows_per_file=2
    )
    ds.create_scalar_index("tags", "LABEL_LIST")
    ds.delete("id = 0")
    assert ds.index_scan_statistics("tags_idx").segments[0].scalar is None
    scan = ds.index_scan_statistics("tags_idx", include_scalar_stats=True)
    stats = scan.segments[0].scalar
    assert stats.num_labels == 1
    assert stats.has_null_element_bitmap
    assert stats.has_null_list_bitmap
    assert scan.index_entry_count is None

    hits = ds.index_label_statistics(
        "tags_idx", [key, absent, pa.scalar(key, type=label_type)]
    )
    assert [hit.label for hit in hits] == [key, absent, key]
    assert [hit.row_count for hit in hits] == [2, 0, 2]
    assert hits[0].serialized_bitmap_bytes == hits[2].serialized_bitmap_bytes > 0
    assert hits[1].serialized_bitmap_bytes == 0
    if pa.types.is_boolean(label_type):
        encoded_keys = pa.DictionaryArray.from_arrays([0], [key])
        encoded_key = pa.DictionaryArray.from_arrays([0], encoded_keys)[0]
        [hit] = ds.index_label_statistics("tags_idx", [encoded_key])
        assert hit.label is True
        assert hit.row_count == 2
    assert ds.index_label_statistics("tags_idx", []) == []
    for invalid in invalid_keys:
        with pytest.raises(ValueError, match="expects labels of type"):
            ds.index_label_statistics("tags_idx", [invalid])
    with pytest.raises(ValueError):
        ds.index_label_statistics("tags_idx", [None])
    with pytest.raises(KeyError):
        ds.index_label_statistics("missing_idx", [])
    with pytest.raises(ValueError, match="native NGram"):
        ds.index_ngram_statistics("tags_idx", [])


def test_index_scan_statistics_rejects_lossy_float_label(tmp_path):
    stored_key = 16777216.0
    lossy_key = 16777217.0
    tags = pa.array([[stored_key], [stored_key]], type=pa.list_(pa.float32()))
    ds = lance.write_dataset(pa.table({"tags": tags}), tmp_path)
    ds.create_scalar_index("tags", "LABEL_LIST")
    assert ds.count_rows("array_has_any(tags, [16777217.0])") == 0

    hits = ds.index_label_statistics(
        "tags_idx",
        [stored_key, int(stored_key), pa.scalar(stored_key, type=pa.float32())],
    )
    assert [hit.row_count for hit in hits] == [2, 2, 2]
    for key in (lossy_key, pa.scalar(lossy_key), 1e40, 1e-50):
        with pytest.raises(ValueError, match="cannot be represented exactly"):
            ds.index_label_statistics("tags_idx", [key])
    with pytest.raises(ValueError):
        ds.index_label_statistics("tags_idx", [int(lossy_key)])


def test_index_scan_statistics_rejects_quieting_signaling_nan(tmp_path):
    signaling, quiet = 0x7FF0000020000000, 0x7FF8000020000000
    labels = pa.array([signaling, quiet, quiet], type=pa.uint64()).view(pa.float64())
    tags = pa.ListArray.from_arrays([0, 1, 2, 3], labels)
    ds = lance.write_dataset(pa.table({"tags": tags}), tmp_path)
    ds.create_scalar_index("tags", "LABEL_LIST")
    hits = ds.index_label_statistics("tags_idx", [labels[0], labels[1]])
    assert [hit.row_count for hit in hits] == [1, 2]

    narrow = pa.array([0x7F800001, 0x7FC00001], type=pa.uint32()).view(pa.float32())
    encoded = pa.DictionaryArray.from_arrays([0, 1], narrow)
    nested = pa.DictionaryArray.from_arrays([0, 1], encoded)
    hits = ds.index_label_statistics("tags_idx", [narrow[1], nested[1]])
    assert [hit.row_count for hit in hits] == [2, 2]
    for key in (narrow[0], nested[0]):
        with pytest.raises(ValueError, match="cannot be represented exactly"):
            ds.index_label_statistics("tags_idx", [key])


def test_index_scan_statistics_empty_label_dictionary(tmp_path):
    tags = pa.array([None, [], [None]], type=pa.large_list(pa.string()))
    ds = lance.write_dataset(
        pa.table({"tags": tags}), tmp_path, enable_stable_row_ids=True
    )
    ds.create_scalar_index("tags", "LABEL_LIST")
    scan = ds.index_scan_statistics("tags_idx", include_scalar_stats=True)
    stats = scan.segments[0].scalar
    assert stats.num_labels == 0
    assert stats.has_null_element_bitmap
    assert stats.has_null_list_bitmap
    assert (scan.index_entry_count.count, scan.index_entry_count.unit) == (
        0,
        "label_list_membership",
    )
    [hit] = ds.index_label_statistics("tags_idx", ["absent"])
    assert (hit.row_count, hit.serialized_bitmap_bytes) == (0, 0)


@pytest.mark.parametrize("stable_row_ids", [False, True], ids=["addresses", "ids"])
def test_index_scan_statistics_ngram_postings(tmp_path, stable_row_ids):
    ds = lance.write_dataset(
        pa.table({"text": ["abc abc", "", None, "abc", "xyz"], "id": range(5)}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=stable_row_ids,
    )
    ds.create_scalar_index("text", "NGRAM")
    ds.delete("id = 0")
    scan = ds.index_scan_statistics("text_idx", include_scalar_stats=True)
    assert scan.segments[0].scalar.num_ngrams == 2
    assert scan.index_entry_count is None
    hits = ds.index_ngram_statistics("text_idx", ["abc", "000", "xyz", "abc"])
    assert [hit.ngram for hit in hits] == ["abc", "000", "xyz", "abc"]
    assert [hit.document_frequency for hit in hits] == [2, 0, 1, 2]
    assert hits[0].serialized_posting_bytes == hits[3].serialized_posting_bytes > 0
    assert hits[1].serialized_posting_bytes == 0
    assert ds.index_ngram_statistics("text_idx", []) == []
    for invalid in ("ABc", "a", "abcd", "a+c", "aéc"):
        with pytest.raises(ValueError, match="three ASCII lowercase"):
            ds.index_ngram_statistics("text_idx", [invalid])
    with pytest.raises(ValueError, match="native LabelList"):
        ds.index_label_statistics("text_idx", [])

    empty = lance.write_dataset(
        pa.table({"text": pa.array(["", None], type=pa.string())}), tmp_path / "empty"
    )
    empty.create_scalar_index("text", "NGRAM")
    stats = empty.index_scan_statistics("text_idx", include_scalar_stats=True)
    assert stats.segments[0].scalar.num_ngrams == 0
    assert (stats.index_entry_count.count, stats.index_entry_count.unit) == (
        0,
        "ngram_posting",
    )


@pytest.mark.skipif(
    not hasattr(pa, "decimal32"), reason="pyarrow before 19 has no decimal32"
)
@pytest.mark.parametrize("index_type", ["BTREE", "BITMAP", "ZONEMAP"])
@pytest.mark.parametrize("width", [32, 64])
def test_decimal32_and_decimal64_scalar_index(tmp_path, index_type, width):
    data_type = pa.decimal32(9, 2) if width == 32 else pa.decimal64(18, 2)
    values = pa.array([Decimal("1.00"), Decimal("-2.00"), None], data_type)
    ds = lance.write_dataset(
        pa.table({"value": values}), tmp_path, data_storage_version="2.3"
    )
    ds.create_scalar_index("value", index_type)

    scanner = ds.scanner(filter="value = -2")
    assert "ScalarIndexQuery" in scanner.explain_plan()
    assert scanner.to_table()["value"].to_pylist() == [Decimal("-2.00")]
