# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import inspect
import json
import multiprocessing
import pickle
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from unittest import mock

import lance
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from helper import ProgressForTest
from lance import (
    FragmentMetadata,
    LanceDataset,
    LanceFragment,
    LanceOperation,
    write_dataset,
)
from lance.dataset import ColumnOrdering
from lance.debug import format_fragment
from lance.file import LanceFileReader, LanceFileWriter
from lance.fragment import DeletionFile, RowIdMeta, RowIdSequence, write_fragments
from lance.progress import FileSystemFragmentWriteProgress
from pyarrow.fs import FileInfo, FileType


def test_fragment_storage_stats(tmp_path: Path):
    table = pa.table({"x": list(range(20)), "y": ["a"] * 20})
    dataset = write_dataset(
        table,
        tmp_path / "stats",
        max_rows_per_file=10,
        data_storage_version="2.1",
    )
    fragments = dataset.get_fragments()
    assert len(fragments) == 2

    totals: dict[int, int] = {}
    for fragment in fragments:
        pairs = fragment.storage_stats()
        assert pairs == sorted(pairs)
        assert pairs
        for field_id, nbytes in pairs:
            assert nbytes > 0
            totals[field_id] = totals.get(field_id, 0) + nbytes

    data_stats = dataset.stats.data_stats()
    assert {field.id: field.bytes_on_disk for field in data_stats.fields} == totals


def _schema_field_ids(dataset: LanceDataset) -> list[int]:
    ids: list[int] = []

    def walk(fields) -> None:
        for field in fields:
            ids.append(field.id())
            walk(field.children())

    walk(dataset.lance_schema.fields())
    return ids


def test_fragment_storage_stats_after_drop_and_aligned_rewrite(tmp_path: Path):
    """Dropped ids stay out, and a rewritten neighbor does not absorb tombstones.

    The untouched column's byte count is the value measured before the rewrite.
    Comparing the two statistics APIs is not enough: they share one reader.
    """
    nrows = 32
    table = pa.table(
        {
            "kept": list(range(nrows)),
            "replaced_a": list(range(100, 100 + nrows)),
            "replaced_b": list(range(200, 200 + nrows)),
            "dropped": [f"row-{i}" for i in range(nrows)],
        }
    )
    dataset_uri = tmp_path / "stats-rewrite"
    dataset = write_dataset(
        table,
        dataset_uri,
        data_storage_version="2.1",
    )
    fragment = dataset.get_fragments()[0]
    assert len(fragment.data_files()) == 1
    kept_id = dataset.lance_schema.field("kept").id()
    replaced_a_id = dataset.lance_schema.field("replaced_a").id()
    replaced_b_id = dataset.lance_schema.field("replaced_b").id()
    dropped_id = dataset.lance_schema.field("dropped").id()
    assert list(fragment.data_files()[0].fields) == [
        kept_id,
        replaced_a_id,
        replaced_b_id,
        dropped_id,
    ]
    kept_bytes = dict(fragment.storage_stats())[kept_id]
    assert kept_bytes > 0

    dataset.drop_columns(["dropped"])
    fragment = dataset.get_fragments()[0]
    # The shared file still stores the dropped id.
    assert dropped_id in fragment.data_files()[0].fields

    rows = fragment.to_table(
        columns=["replaced_a", "replaced_b"], with_row_address=True
    )
    new_values = pa.table(
        {
            "_rowaddr": rows["_rowaddr"],
            "replaced_a": pa.array([7] * rows.num_rows, pa.int64()),
            "replaced_b": pa.array([8] * rows.num_rows, pa.int64()),
        }
    )
    updated_fragment, fields_modified = fragment.update_columns_from_stream(new_values)
    dataset = lance.LanceDataset.commit(
        str(dataset_uri),
        LanceOperation.Update(
            updated_fragments=[updated_fragment],
            fields_modified=fields_modified,
            update_mode="rewrite_columns",
        ),
        read_version=dataset.version,
    )
    fragment = dataset.get_fragments()[0]
    shared = next(
        data_file
        for data_file in fragment.data_files()
        if dropped_id in data_file.fields
    )
    assert list(shared.fields) == [kept_id, -2, -2, dropped_id]

    dataset.add_columns(pa.schema([pa.field("empty", pa.int64())]))
    fragment = dataset.get_fragments()[0]
    empty_id = dataset.lance_schema.field("empty").id()
    stats = fragment.storage_stats()
    stats_map = dict(stats)
    schema_ids = _schema_field_ids(dataset)

    assert stats == sorted(stats)
    assert [field_id for field_id, _ in stats] == sorted(schema_ids)
    assert dropped_id not in stats_map
    assert (2**32 - 2) not in stats_map
    assert stats_map[kept_id] == kept_bytes
    assert stats_map[empty_id] == 0
    assert stats_map[replaced_a_id] > 0
    assert stats_map[replaced_b_id] > 0

    data_stats = dataset.stats.data_stats()
    assert {field.id: field.bytes_on_disk for field in data_stats.fields} == stats_map


def test_fragment_storage_stats_v1_skips_data_files(tmp_path: Path):
    """V1 has no per-field sizes, so fragment stats stay at the initialized zeros.

    Dataset statistics already return those zeros without opening data files.
    Removing the data file makes an accidental open fail.
    """
    dataset = write_dataset(
        pa.table({"x": [1, 2], "y": ["a", "b"]}),
        tmp_path / "v1",
        data_storage_version="legacy",
    )
    data_dir = tmp_path / "v1" / "data"
    removed = 0
    for path in data_dir.glob("*.lance"):
        path.unlink()
        removed += 1
    assert removed > 0

    fragment = dataset.get_fragments()[0]
    stats = fragment.storage_stats()
    schema_ids = _schema_field_ids(dataset)
    assert stats == sorted(stats)
    assert [field_id for field_id, _ in stats] == sorted(schema_ids)
    assert all(nbytes == 0 for _, nbytes in stats)

    data_stats = dataset.stats.data_stats()
    assert {field.id: field.bytes_on_disk for field in data_stats.fields} == dict(stats)


def test_fragment_storage_stats_refreshes_expired_namespace_credentials(tmp_path: Path):
    """Expired Python namespace credentials must not deadlock fragment stats.

    Dataset statistics already release the GIL around this metadata read.
    Fragment stats have to do the same: credential refresh calls back into
    Python, and waiting while the GIL is held stops both sides.
    """
    script = textwrap.dedent(
        """
        import sys
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from pathlib import Path

        import lance
        import pyarrow as pa
        from lance.namespace import LanceNamespace


        class Namespace(LanceNamespace):
            def namespace_id(self):
                return "fragment-stats-gil"

            def describe_table(self, request):
                print("REFRESH_REACHED", flush=True)
                raise RuntimeError("REFRESH_REACHED")


        class MissingManifest(BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_error(404)

            def log_message(self, *args):
                pass


        tmp_path = Path(sys.argv[1])
        local = lance.write_dataset(
            pa.table({"x": [1, 2]}),
            tmp_path / "local",
            data_storage_version="2.1",
        )
        server = HTTPServer(("127.0.0.1", 0), MissingManifest)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            options = {
                "aws_access_key_id": "test",
                "aws_secret_access_key": "test",
                "aws_region": "us-east-1",
                "aws_endpoint": f"http://127.0.0.1:{server.server_port}",
                "allow_http": "true",
                # Valid for the open. refresh_offset 0 keeps that open from
                # refreshing; the sleep below is what makes the stats read the
                # one that has to call describe_table.
                "expires_at_millis": str(int(time.time() * 1000) + 1000),
                "refresh_offset_millis": "0",
                "client_max_retries": "0",
            }
            dataset = lance.LanceDataset(
                "s3://bucket/ds",
                version=local.version,
                serialized_manifest=local._ds.serialized_manifest(),
                storage_options=options,
                namespace_client=Namespace(),
                table_id=["ds"],
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

        time.sleep(1.2)
        try:
            dataset.get_fragments()[0].storage_stats()
        except Exception as error:
            if "REFRESH_REACHED" not in str(error):
                raise SystemExit(f"unexpected error: {error}") from error
        else:
            raise SystemExit("expected refresh error")
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "REFRESH_REACHED" in completed.stdout


def test_write_fragment(tmp_path: Path):
    with pytest.raises(OSError):
        LanceFragment.create(tmp_path, pd.DataFrame([]))
    with pytest.raises(OSError):
        LanceFragment.create(tmp_path, pd.DataFrame([{}]))

    df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
    frag = LanceFragment.create(tmp_path, df)

    assert len(frag.files) == 1
    assert frag.files[0].fields == [0]
    assert frag.physical_rows == 5
    assert frag.row_id_meta is None
    assert frag.deletion_file is None

    meta = frag.to_json()
    assert "id" in meta
    assert "files" in meta
    assert meta["files"][0]["fields"] == [0]


def test_write_fragment_two_phases(tmp_path: Path):
    num_files = 10
    json_array = []
    for i in range(num_files):
        df = pd.DataFrame({"a": [i * 10]})
        frag = LanceFragment.create(tmp_path, df)
        json_array.append(json.dumps(frag.to_json()))

    fragments = [FragmentMetadata.from_json(j) for j in json_array]

    schema = pa.schema([pa.field("a", pa.int64())])

    operation = LanceOperation.Overwrite(schema, fragments)
    dataset = LanceDataset.commit(tmp_path, operation)

    df = dataset.to_table().to_pandas()
    pd.testing.assert_frame_equal(
        df, pd.DataFrame({"a": [i * 10 for i in range(num_files)]})
    )


def _reordered(ds):
    return pa.table({"b": [70, 80], "a": [7, 8]})


def _earlier_column_dropped(ds):
    ds.drop_columns(["a"])
    ds.add_columns({"c": "b * 10"})
    return pa.table({"b": [7, 8], "c": [70, 80]})


def _column_cast(ds):
    ds.alter_columns({"path": "a", "data_type": pa.int32()})
    return pa.table({"a": pa.array([7, 8], pa.int32()), "b": [70, 80]})


def _column_subset(ds):
    return pa.table({"b": [70, 80]})


@pytest.mark.parametrize(
    "evolve", [_reordered, _earlier_column_dropped, _column_cast, _column_subset]
)
@pytest.mark.parametrize("non_reusable_field_ids", [False, True])
def test_overwrite_with_fragments_staged_in_default_mode(
    tmp_path: Path, evolve, non_reusable_field_ids
):
    ds = lance.write_dataset(
        pa.table({"a": [1, 2, 3], "b": [4, 5, 6]}),
        tmp_path,
        enable_non_reusable_field_ids=non_reusable_field_ids,
    )
    data = evolve(ds)

    fragments = [
        FragmentMetadata.from_json(json.dumps(fragment.to_json()))
        for row in range(data.num_rows)
        for fragment in write_fragments(
            data.slice(row, 1), tmp_path, schema=data.schema
        )
    ]
    ds = LanceDataset.commit(tmp_path, LanceOperation.Overwrite(data.schema, fragments))

    ds.validate()
    assert ds.to_table() == data


def test_write_legacy_fragment(tmp_path: Path):
    tab = pa.table({"a": range(1024)})
    frag = LanceFragment.create(tmp_path, tab, data_storage_version="legacy")
    assert "file_major_version=2" not in str(frag)

    tab = pa.table({"a": range(1024)})
    frag = LanceFragment.create(tmp_path, tab, data_storage_version="stable")
    assert "file_major_version=2" in str(frag)


def test_scan_fragment(tmp_path: Path):
    tab = pa.table({"a": range(100), "b": range(100, 200)})
    ds = write_dataset(tab, tmp_path)
    frag = ds.get_fragments()[0]

    for scan in (frag.scanner, frag.to_batches):
        assert inspect.signature(scan).parameters["batch_readahead"].default is None

    actual = frag.to_table(
        columns=["b"],
        filter="a >= 2",
        offset=20,
    )
    expected = pa.table({"b": range(122, 200)})
    assert actual == expected


def test_scan_fragment_with_dynamic_projection(tmp_path: Path):
    tab = pa.table({"a": range(100), "b": range(100, 200)})
    ds = write_dataset(tab, tmp_path)
    frag = ds.get_fragments()[0]

    actual = frag.to_table(
        columns={"b_proj": "b"},
        filter="a >= 2",
        offset=20,
    )
    expected = pa.table({"b_proj": range(122, 200)})
    assert actual == expected


def test_fragment_session(tmp_path: Path):
    tab = pa.table({"a": range(100), "b": range(100, 200)})
    ds = write_dataset(tab, tmp_path)
    frag = ds.get_fragments()[0]

    session = frag.open_session(columns=["a", "b"], with_row_address=False)
    expected = frag.take(indices=range(1, 50), columns=["a", "b"])
    actual = session.take(range(1, 50))
    assert actual == expected

    session = frag.open_session(columns=["a", "b"], with_row_address=True)
    assert session.take(range(1, 5)).schema.names == ["a", "b", "_rowaddr"]


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param(
            pa.array([99] + [3, 0, 3, 1] * 2 + [99], pa.uint64()).slice(1, 8),
            id="slice",
        ),
        pytest.param(pa.chunked_array([[3], [], [0, 3]], pa.int16()), id="tiny_chunks"),
        pytest.param(
            pa.chunked_array([[3, 0, 3, 2] * 2, [2, 1, 1, 0] * 2], pa.uint32()),
            id="separate_chunks",
        ),
    ],
)
def test_fragment_take_arrow_indices(tmp_path: Path, indices):
    table = pa.table({"a": range(5)})
    frag = write_dataset(table, tmp_path).get_fragment(0)
    session = frag.open_session()
    # PyO3 sequence extraction requires integer scalars with __index__.
    if not hasattr(indices[0], "__index__"):
        for take in (frag.take, session.take):
            with pytest.raises(TypeError):
                take(indices)
        return
    expected = table.take(indices.to_pylist())
    assert frag.take(indices) == expected
    assert session.take(indices) == expected


def test_fragment_session_invalid_arrow_indices(tmp_path: Path):
    frag = write_dataset(pa.table({"a": range(5)}), tmp_path).get_fragment(0)
    session = frag.open_session()
    with pytest.raises(TypeError):
        session.take(pa.array([1] * 6 + [None, 2**32]))
    # A later null must not mask an earlier overflow.
    indices = pa.chunked_array([[1] * 7 + [2**32], [None] * 8], pa.uint64())
    error = OverflowError if hasattr(indices[0], "__index__") else TypeError
    with pytest.raises(error):
        session.take(indices)


def test_write_fragments(tmp_path: Path):
    # Should result in two files since each batch is 8MB and max_bytes_per_file is small
    batch_values = [f"{i:08x}" + "0" * 1016 for i in range(1024 * 8)]
    batches = pa.RecordBatchReader.from_batches(
        pa.schema([pa.field("a", pa.string())]),
        [
            pa.record_batch([pa.array(batch_values)], names=["a"]),
            pa.record_batch([pa.array(batch_values)], names=["a"]),
        ],
    )

    progress = ProgressForTest()
    fragments = write_fragments(
        batches,
        tmp_path,
        max_rows_per_group=512,
        max_bytes_per_file=1024,
        progress=progress,
    )
    assert len(fragments) == 2
    assert all(isinstance(f, FragmentMetadata) for f in fragments)
    # progress hook was called for each fragment
    assert progress.begin_called == 2
    assert progress.complete_called == 2


def _write_single_fragment(write_api, batches, uri, **kwargs):
    schema = pa.schema([pa.field("a", pa.int64())])
    reader = pa.RecordBatchReader.from_batches(
        schema,
        [pa.record_batch([pa.array(values)], schema=schema) for values in batches],
    )
    if write_api == "dataset":
        dataset = write_dataset(reader, uri, **kwargs)
        return dataset.get_fragments()[0].metadata
    return write_fragments(reader, uri, **kwargs)[0]


@pytest.mark.parametrize("write_api", ["dataset", "fragments"])
@pytest.mark.parametrize(
    "options,batches,expected_pages",
    [
        pytest.param(
            {"data_cache_bytes": 1},
            [[1, 2, 3], [4, 5, 6]],
            2,
            id="data-cache",
        ),
        pytest.param(
            {"max_page_bytes": 1},
            [[1, 2, 3]],
            3,
            id="max-page",
        ),
    ],
)
def test_write_page_options(
    tmp_path: Path, write_api, options, batches, expected_pages
):
    fragment = _write_single_fragment(
        write_api,
        batches,
        tmp_path,
        data_storage_version="2.0",
        **options,
    )
    data_file = tmp_path / "data" / fragment.files[0].path
    metadata = LanceFileReader(str(data_file)).metadata()
    assert len(metadata.columns[0].pages) == expected_pages


@pytest.mark.parametrize("write_api", ["dataset", "fragments"])
def test_write_rejects_zero_max_page_bytes(tmp_path: Path, write_api):
    with pytest.raises(OSError, match="max_page_bytes must be greater than 0, got 0"):
        _write_single_fragment(
            write_api,
            [[1, 2, 3]],
            tmp_path,
            data_storage_version="2.0",
            max_page_bytes=0,
        )


@pytest.mark.parametrize("write_api", ["dataset", "fragments"])
def test_write_page_options_ignored_for_legacy(tmp_path: Path, write_api):
    fragment = _write_single_fragment(
        write_api,
        [[1, 2, 3]],
        tmp_path,
        data_storage_version="legacy",
        max_page_bytes=0,
    )
    assert fragment.physical_rows == 3


def test_write_fragments_schema_holes(tmp_path: Path):
    # Create table with 3 cols
    data = pa.table({"a": range(3)})
    dataset = write_dataset(data, tmp_path)
    dataset.add_columns({"b": "a + 1"})
    dataset.add_columns({"c": "a + 2"})
    # Delete the middle column to create a hole in the field ids
    dataset.drop_columns(["b"])

    def get_field_ids(fragment):
        return [id for f in fragment.files for id in f.fields]

    field_ids = get_field_ids(dataset.get_fragments()[0].metadata)

    data = pa.table({"a": range(3, 6), "c": range(5, 8)})
    fragment = LanceFragment.create(tmp_path, data)
    assert get_field_ids(fragment) == field_ids

    data = pa.table({"a": range(6, 9), "c": range(8, 11)})
    fragments = write_fragments(data, tmp_path)
    assert len(fragments) == 1
    assert get_field_ids(fragments[0]) == field_ids

    operation = LanceOperation.Append([fragment, *fragments])
    dataset = LanceDataset.commit(tmp_path, operation, read_version=dataset.version)

    assert dataset.to_table().equals(pa.table({"a": range(9), "c": range(2, 11)}))


def test_write_fragment_with_progress(tmp_path: Path):
    df = pd.DataFrame({"a": [10 * 10]})
    progress = ProgressForTest()
    LanceFragment.create(tmp_path, df, progress=progress)
    assert progress.begin_called == 1
    assert progress.complete_called == 1


def failing_write(progress_uri: str, dataset_uri: str):
    # re-create progress so we don't have to pickle it
    progress = FileSystemFragmentWriteProgress(
        progress_uri, metadata={"test_key": "test_value"}
    )
    arr = pa.array(range(100))
    batch = pa.record_batch([arr], names=["a"])

    def data():
        yield batch
        raise Exception("Something went wrong!")

    reader = pa.RecordBatchReader.from_batches(batch.schema, data())
    with pytest.raises(Exception):
        LanceFragment.create(
            dataset_uri,
            reader,
            fragment_id=1,
            progress=progress,
        )


def test_dataset_progress(tmp_path: Path):
    dataset_uri = tmp_path / "dataset"
    progress_uri = tmp_path / "progress"
    data = pa.table({"a": range(100)})
    progress = FileSystemFragmentWriteProgress(progress_uri)
    fragment = LanceFragment.create(
        dataset_uri,
        data,
        progress=progress,
    )

    # In-progress file should be deleted
    assert not (progress_uri / "fragment_0.in_progress").exists()

    # Metadata should be written
    with open(progress_uri / "fragment_0.json") as f:
        metadata = json.load(f)

    assert metadata["id"] == 0
    assert len(metadata["files"]) == 1
    # Fragments aren't exactly equal, because the file was written before
    # physical_rows was known.  However, the paths should be the same.
    assert len(fragment.files) == 1
    deserialized = FragmentMetadata.from_json(json.dumps(metadata))
    assert len(deserialized.files) == 1
    assert fragment.files[0].path == deserialized.files[0].path

    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=failing_write, args=(progress_uri, dataset_uri))
    p.start()
    try:
        p.join()
    except Exception:
        # Allow a crash to happen
        pass

    # In-progress file should be present
    with open(progress_uri / "fragment_1.in_progress") as f:
        progress_data = json.load(f)
    assert progress_data["fragment_id"] == 1
    # progress contains custom metadata
    assert progress_data["metadata"]["test_key"] == "test_value"

    # Metadata should be written
    with open(progress_uri / "fragment_1.json") as f:
        metadata = json.load(f)
    assert metadata["id"] == 1


def test_file_system_progress_clears_marker_of_last_file(tmp_path: Path):
    progress_uri = tmp_path / "progress"
    dataset = write_dataset(
        pa.table({"a": range(7)}),
        tmp_path / "dataset",
        max_rows_per_file=5,
        progress=FileSystemFragmentWriteProgress(progress_uri),
    )

    assert len(dataset.get_fragments()) == 2
    assert list(progress_uri.glob("*.in_progress")) == []
    assert (progress_uri / "fragment_0.json").exists()


def test_file_system_progress_shared_directory(tmp_path: Path):
    fragment = FragmentMetadata(id=0, files=[], physical_rows=0)
    marker = tmp_path / "fragment_0.in_progress"
    first = FileSystemFragmentWriteProgress(tmp_path)
    second = FileSystemFragmentWriteProgress(tmp_path)

    first.begin(fragment)
    second.begin(fragment)
    assert marker.exists()
    first.complete(fragment)
    assert not marker.exists()
    # The marker is already gone: the second writer must not fail for that.
    second.complete(fragment)


def test_file_system_progress_tolerates_only_a_missing_marker(tmp_path: Path):
    fragment = FragmentMetadata(id=0, files=[], physical_rows=0)
    progress = FileSystemFragmentWriteProgress(tmp_path)
    progress.begin(fragment)

    # Another writer can recreate the marker right after this delete failed, so
    # the error alone decides: looking at the marker afterwards would be a race.
    progress._fs = mock.Mock(
        delete_file=mock.Mock(side_effect=FileNotFoundError("gone")),
        get_file_info=mock.Mock(return_value=FileInfo("marker", FileType.File)),
    )
    progress.complete(fragment)

    progress._fs = mock.Mock(delete_file=mock.Mock(side_effect=PermissionError("no")))
    with pytest.raises(PermissionError, match="no"):
        progress.complete(fragment)


def test_fragment_meta():
    # Intentionally leaving off column_indices / version fields to make sure
    # we can handle backwards compatibility (though not clear we need to)
    data = {
        "id": 0,
        "files": [
            {
                "path": "0.lance",
                "fields": [0],
                "file_size_bytes": 100,
                "file_metadata_size_bytes": 25,
            },
            {"path": "1.lance", "fields": [1]},
        ],
        "deletion_file": None,
        "physical_rows": 100,
    }
    meta = FragmentMetadata.from_json(json.dumps(data))

    assert meta.id == 0
    assert len(meta.files) == 2
    first_path = meta.files[0].path
    assert type(first_path) is type(meta.files[1].path)
    with pytest.warns(DeprecationWarning):
        assert first_path() == "0.lance"
    restored_path = pickle.loads(pickle.dumps(first_path))
    assert type(restored_path) is str
    assert restored_path == "0.lance"
    assert meta.files[0].file_metadata_size_bytes == 25
    assert meta.files[1].path == "1.lance"
    assert meta.files[1].file_metadata_size_bytes is None

    assert repr(meta) == (
        "FragmentMetadata(id=0, files=[DataFile(path='0.lance', fields=[0], "
        "column_indices=[], file_major_version=0, file_minor_version=0, "
        "file_size_bytes=100), DataFile(path='1.lance', fields=[1], column_indices=[], "
        "file_major_version=0, file_minor_version=0, file_size_bytes=None)], "
        "physical_rows=100, deletion_file=None, row_id_meta=None, "
        "created_at_version_meta=None, last_updated_at_version_meta=None, overlays=[], "
        "clustering_id=None, metadata={})"
    )


def test_fragment_v2(tmp_path):
    dataset_uri = tmp_path / "dataset"
    tab = pa.table(
        {
            "a": pa.array(range(1024)),
        }
    )
    lance.write_dataset([], dataset_uri, schema=tab.schema)
    fragments = write_fragments(
        tab,
        tmp_path,
        data_storage_version="stable",
    )
    assert len(fragments) == 1
    ds = lance.dataset(dataset_uri)
    assert "major_version: 2" in format_fragment(fragments[0], ds)


def test_mixed_fragment_versions(tmp_path):
    data = pa.table({"a": range(800), "b": range(800)})

    # Create empty v2 dataset
    ds = lance.write_dataset(
        data_obj=[],
        uri=tmp_path / "dataset2",
        schema=data.schema,
        data_storage_version="stable",
    )

    # Add one v1 file and one v2 file
    fragments = []
    fragments.append(
        lance.LanceFragment.create(ds.uri, data, data_storage_version="legacy")
    )
    fragments.append(
        lance.LanceFragment.create(ds.uri, data, data_storage_version="stable")
    )

    # Attempt to commit
    operation = lance.LanceOperation.Overwrite(ds.schema, fragments)
    with pytest.raises(OSError, match="Dataset snapshot mixes V1 and V2 data files"):
        lance.LanceDataset.commit(ds.uri, operation)


def test_create_from_file(tmp_path):
    data = pa.table({"a": range(800), "b": range(800)})
    dataset = lance.write_dataset(
        [], tmp_path, schema=data.schema, data_storage_version="stable"
    )

    # Append first file
    fragment_name = f"{uuid.uuid4()}.lance"
    with LanceFileWriter(str(tmp_path / "data" / fragment_name)) as writer:
        writer.write_batch(data)

    frag = LanceFragment.create_from_file(fragment_name, dataset, 0)
    op = LanceOperation.Append([frag])

    dataset = lance.LanceDataset.commit(dataset.uri, op, read_version=dataset.version)
    frag = dataset.get_fragments()[0]
    assert frag.fragment_id == 0

    assert dataset.count_rows() == 800

    # Append second file (fragment id shouldn't be 0 even though we pass in 0)
    fragment_name = f"{uuid.uuid4()}.lance"
    with LanceFileWriter(str(tmp_path / "data" / fragment_name)) as writer:
        writer.write_batch(data)

    frag = LanceFragment.create_from_file(fragment_name, dataset, 0)
    op = LanceOperation.Append([frag])

    dataset = lance.LanceDataset.commit(dataset.uri, op, read_version=dataset.version)
    frag = dataset.get_fragments()[1]
    assert frag.fragment_id == 1

    assert dataset.count_rows() == 1600

    # Simulate compaction
    compacted_name = f"{uuid.uuid4()}.lance"
    with LanceFileWriter(str(tmp_path / "data" / compacted_name)) as writer:
        for batch in dataset.to_batches():
            writer.write_batch(batch)

    frag = LanceFragment.create_from_file(compacted_name, dataset, 0)
    group = LanceOperation.RewriteGroup(
        old_fragments=[frag.metadata for frag in dataset.get_fragments()],
        new_fragments=[frag],
    )
    op = LanceOperation.Rewrite(groups=[group], rewritten_indices=[])
    dataset = lance.LanceDataset.commit(dataset.uri, op, read_version=dataset.version)

    assert dataset.count_rows() == 1600
    assert len(dataset.get_fragments()) == 1
    assert dataset.get_fragments()[0].fragment_id == 2


def test_fragment_merge(tmp_path):
    schema = pa.schema([pa.field("a", pa.string())])
    batches = pa.RecordBatchReader.from_batches(
        schema,
        [
            pa.record_batch([pa.array(["0" * 1024] * 1024 * 8)], names=["a"]),
            pa.record_batch([pa.array(["0" * 1024] * 1024 * 8)], names=["a"]),
        ],
    )

    progress = ProgressForTest()
    fragments = write_fragments(
        batches,
        tmp_path,
        max_rows_per_group=512,
        max_bytes_per_file=1024,
        progress=progress,
    )

    operation = lance.LanceOperation.Overwrite(schema, fragments)
    dataset = lance.LanceDataset.commit(tmp_path, operation)
    merged = []
    schema = None
    for fragment in dataset.get_fragments():
        table = fragment.scanner(with_row_id=True, columns=[]).to_table()
        table = table.add_column(0, "b", [[i for i in range(len(table))]])
        fragment, schema = fragment.merge(table, "_rowid")
        merged.append(fragment)

    merge = lance.LanceOperation.Merge(merged, schema)
    dataset = lance.LanceDataset.commit(
        tmp_path, merge, read_version=dataset.latest_version
    )

    merged = []
    schema = None
    for fragment in dataset.get_fragments():
        table = fragment.scanner(with_row_address=True, columns=[]).to_table()
        table = table.add_column(0, "c", [[i + 1 for i in range(len(table))]])
        fragment, schema = fragment.merge(table, "_rowaddr")
        merged.append(fragment)

    merge = lance.LanceOperation.Merge(merged, schema)
    dataset = lance.LanceDataset.commit(
        tmp_path, merge, read_version=dataset.latest_version
    )

    merged = []
    for fragment in dataset.get_fragments():
        table = fragment.scanner(columns=["b"]).to_table()
        table = table.add_column(0, "d", [[i + 2 for i in range(len(table))]])
        fragment, schema = fragment.merge(table, "b")
        merged.append(fragment)

    merge = lance.LanceOperation.Merge(merged, schema)
    dataset = lance.LanceDataset.commit(
        tmp_path, merge, read_version=dataset.latest_version
    )
    assert [f.name for f in dataset.schema] == ["a", "b", "c", "d"]


def test_fragment_merge_filtered_parquet_row_group_selection(tmp_path: Path):
    import pyarrow.dataset as pads
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    pq_dir = tmp_path / "frag_subset_pq"
    pq_dir.mkdir()
    pq_path = pq_dir / "part.parquet"
    pq_schema = pa.schema([("key", pa.int64()), ("payload", pa.large_binary())])
    with pq.ParquetWriter(pq_path, pq_schema) as writer:
        writer.write_table(
            pa.table({"key": [0], "payload": [b"excluded_rg0"]}, schema=pq_schema)
        )
        writer.write_table(
            pa.table(
                {"key": [-1, 1], "payload": [b"filtered_out", b"included_rg1"]},
                schema=pq_schema,
            )
        )

    sub_fs = pafs.SubTreeFileSystem(str(pq_dir), pafs.LocalFileSystem())
    fmt = pads.ParquetFileFormat()
    rg1_frag = fmt.make_fragment("part.parquet", filesystem=sub_fs).subset(
        row_group_ids=[1]
    )
    filtered_ds = pads.FileSystemDataset([rg1_frag], pq_schema, fmt, sub_fs).filter(
        pc.field("key") >= 0
    )

    ds = write_dataset(
        pa.table({"key": pa.array([0, 1], type=pa.int64())}), tmp_path / "frag_ds"
    )
    frag = ds.get_fragments()[0]
    merged_frag, new_schema = frag.merge(filtered_ds, "key")
    committed = lance.LanceDataset.commit(
        tmp_path / "frag_ds",
        lance.LanceOperation.Merge([merged_frag], new_schema),
        read_version=ds.latest_version,
    )
    assert committed.to_table() == pa.table(
        {
            "key": pa.array([0, 1], type=pa.int64()),
            "payload": pa.array([None, b"included_rg1"], type=pa.large_binary()),
        }
    )


def test_fragment_merge_fully_filtered_parquet(tmp_path: Path):
    import pyarrow.dataset as pads
    import pyarrow.parquet as pq

    pq_path = tmp_path / "frag_empty_filter.parquet"
    pq.write_table(
        pa.table(
            {
                "key": pa.array([1, 2], type=pa.int64()),
                "payload": pa.array(["a", "b"], type=pa.string()),
            }
        ),
        pq_path,
    )
    rhs = pads.dataset(pq_path, format="parquet").filter(pc.field("key") > 100)
    ds = write_dataset(
        pa.table({"key": pa.array([1, 2], type=pa.int64())}),
        tmp_path / "frag_empty_filter_ds",
    )
    frag = ds.get_fragments()[0]
    merged_frag, new_schema = frag.merge(rhs, "key")
    committed = lance.LanceDataset.commit(
        tmp_path / "frag_empty_filter_ds",
        lance.LanceOperation.Merge([merged_frag], new_schema),
        read_version=ds.latest_version,
    )
    assert committed.to_table() == pa.table(
        {
            "key": pa.array([1, 2], type=pa.int64()),
            "payload": pa.array([None, None], type=pa.string()),
        }
    )


def test_fragment_count_rows(tmp_path: Path):
    data = pa.table({"a": range(800), "b": range(800)})
    ds = write_dataset(data, tmp_path)

    fragments = ds.get_fragments()
    assert len(fragments) == 1

    assert fragments[0].count_rows() == 800
    assert fragments[0].count_rows("a < 200") == 200
    assert fragments[0].count_rows(pc.field("a") < 200) == 200


@pytest.mark.parametrize("ignored_scalar_indices", [None, ["s_btree"]])
def test_fragment_pyarrow_expression_filter(tmp_path: Path, ignored_scalar_indices):
    data = pa.table({"id": [0, 1, 2], "s": ["C:\\temp", "plain", "other"]})
    dataset = write_dataset(data, tmp_path, max_rows_per_file=2)
    dataset.create_scalar_index("s", "BTREE", name="s_btree")
    assert len(dataset.get_fragments()) == 2
    fragment = dataset.get_fragments()[0]
    expression = pc.field("s") != "C:\\temp"

    assert dataset.count_rows(filter=expression) == 2
    assert fragment.count_rows(expression) == 1
    scanner = fragment.scanner(
        filter=expression, ignored_scalar_indices=ignored_scalar_indices
    )
    assert ("ScalarIndexQuery" in scanner.explain_plan(True)) == (
        ignored_scalar_indices is None
    )
    assert scanner.to_table()["id"].to_pylist() == [1]
    assert fragment.to_table(
        filter=expression, ignored_scalar_indices=ignored_scalar_indices
    )["id"].to_pylist() == [1]
    assert fragment.to_table(filter=pc.field("s").isin(["C:\\temp"]))[
        "id"
    ].to_pylist() == [0]


def test_fragment_to_table_preserves_positional_arguments(tmp_path: Path):
    data = pa.table({"id": [0, 1, 2], "s": ["C:\\temp", "plain", "other"]})
    dataset = write_dataset(data, tmp_path, max_rows_per_file=2)
    dataset.create_scalar_index("s", "BTREE", name="s_btree")
    fragment = dataset.get_fragments()[0]

    table = fragment.to_table(
        None,
        pc.field("s") != "C:\\temp",
        None,
        None,
        False,
        False,
        None,
        None,
        None,
        1 << 20,
    )
    assert table["id"].to_pylist() == [1]


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_fragment_metadata_pickle(tmp_path: Path, enable_stable_row_ids: bool):
    ds = write_dataset(
        pa.table({"a": range(100)}),
        tmp_path,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    # Create a deletion file
    ds.delete("a < 50")
    fragment = ds.get_fragments()[0]

    frag_meta = fragment.metadata

    assert frag_meta.deletion_file is not None
    if enable_stable_row_ids:
        assert frag_meta.row_id_meta is not None

    # Pickle and unpickle the fragment metadata
    round_trip = pickle.loads(pickle.dumps(frag_meta))
    assert frag_meta == round_trip

    # JSON round-trip
    json_data = frag_meta.to_json()
    json_round_trip = FragmentMetadata.from_json(json.dumps(json_data))
    assert frag_meta.id == json_round_trip.id
    assert frag_meta.physical_rows == json_round_trip.physical_rows
    if enable_stable_row_ids:
        assert json_round_trip.row_id_meta is not None


def test_deletion_file_with_base_id_serialization():
    """Test that DeletionFile with base_id serializes correctly."""
    from lance.fragment import DeletionFile, FragmentMetadata

    # Create a DeletionFile with base_id
    deletion_file = DeletionFile(
        read_version=1, id=123, file_type="array", num_deleted_rows=10, base_id=456
    )

    # Verify the base_id is set
    assert deletion_file.base_id == 456

    # Test asdict includes base_id
    deletion_dict = deletion_file.asdict()
    assert "base_id" in deletion_dict
    assert deletion_dict["base_id"] == 456

    # Create a FragmentMetadata with the deletion file
    metadata = FragmentMetadata(
        id=1, files=[], physical_rows=1000, deletion_file=deletion_file
    )

    # Test pickle serialization/deserialization
    pickled = pickle.dumps(metadata)
    unpickled = pickle.loads(pickled)

    # Verify the deletion file was correctly deserialized
    assert unpickled.deletion_file is not None
    assert unpickled.deletion_file.base_id == 456
    assert unpickled == metadata

    # Test JSON serialization/deserialization
    json_data = metadata.to_json()
    assert json_data["deletion_file"]["base_id"] == 456

    deserialized = FragmentMetadata.from_json(json.dumps(json_data))
    assert deserialized.deletion_file is not None
    assert deserialized.deletion_file.base_id == 456


def test_deletion_file_explicit_path_json_round_trip():
    explicit_path = f"_deletions/{uuid.uuid4()}.bin"
    explicit = DeletionFile(
        read_version=1,
        id=123,
        file_type="bitmap",
        num_deleted_rows=1,
        path=explicit_path,
    )
    assert explicit.stored_path == explicit_path
    assert explicit.asdict()["path"] == explicit_path
    assert explicit.path(5) == explicit.path(6) == explicit_path
    assert (
        explicit.path(5, "/tmp/ds")
        == explicit.path(6, "/tmp/ds")
        == f"tmp/ds/{explicit_path}"
    )

    fragment = FragmentMetadata(
        id=5,
        files=[],
        physical_rows=10,
        deletion_file=explicit,
    )
    round_tripped = FragmentMetadata.from_json(json.dumps(fragment.to_json()))
    assert round_tripped == fragment
    assert round_tripped.deletion_file is not None
    assert round_tripped.deletion_file.stored_path == explicit_path
    assert round_tripped.deletion_file.path(5) == explicit_path
    assert round_tripped.deletion_file.path(99) == explicit_path

    derived = DeletionFile(
        read_version=1, id=123, file_type="bitmap", num_deleted_rows=1
    )
    assert derived.stored_path is None
    assert derived.asdict()["path"] is None
    derived_frag = FragmentMetadata(
        id=5, files=[], physical_rows=10, deletion_file=derived
    )
    derived_rt = FragmentMetadata.from_json(json.dumps(derived_frag.to_json()))
    assert derived_rt == derived_frag
    assert derived_rt.deletion_file.stored_path is None
    assert derived_rt.deletion_file.path(5) == "_deletions/5-1-123.bin"
    assert derived_rt.deletion_file.path(99) == "_deletions/99-1-123.bin"

    inline = DeletionFile(
        read_version=1,
        id=123,
        file_type="bitmap",
        num_deleted_rows=1,
        inline=b"\x01\x02",
    )
    assert inline.stored_path is None
    inline_frag = FragmentMetadata(
        id=5, files=[], physical_rows=10, deletion_file=inline
    )
    inline_rt = FragmentMetadata.from_json(json.dumps(inline_frag.to_json()))
    assert inline_rt == inline_frag
    assert inline_rt.deletion_file.inline == b"\x01\x02"
    assert inline_rt.deletion_file.path(5) is None

    with pytest.raises(ValueError, match="both path and inline"):
        DeletionFile(
            read_version=1,
            id=123,
            file_type="bitmap",
            num_deleted_rows=1,
            inline=b"\x01",
            path=explicit_path,
        )
    for bad_path in ("", "/_deletions/a.bin", "other/a.bin", "_deletions/a.arrow"):
        with pytest.raises(ValueError, match="deletion file path"):
            DeletionFile(
                read_version=1,
                id=123,
                file_type="bitmap",
                num_deleted_rows=1,
                path=bad_path,
            )


def test_fragment_metadata_json_round_trips_clustering_metadata():
    """clustering_id and the generic map survive to_json/from_json and pickle,
    and JSON written before the fields existed reads back with defaults."""
    from lance.fragment import FragmentMetadata

    metadata = {
        "org.example.cluster.bucket": "3",
        "org.example.unknown": "  opaque value: 東京  ",
        "org.example.empty": "",
    }
    stamped = FragmentMetadata(
        id=0, files=[], physical_rows=1, clustering_id=7, metadata=metadata
    )

    json_data = stamped.to_json()
    assert json_data["clustering_id"] == 7
    assert json_data["metadata"] == metadata
    restored = FragmentMetadata.from_json(json.dumps(json_data))
    assert restored == stamped
    assert restored.clustering_id == 7
    assert restored.metadata == metadata
    assert pickle.loads(pickle.dumps(stamped)) == stamped

    # A fragment without either field writes explicit defaults and reads back.
    plain = FragmentMetadata(id=1, files=[], physical_rows=1)
    plain_json = plain.to_json()
    assert plain_json["clustering_id"] is None
    assert plain_json["metadata"] == {}
    assert FragmentMetadata.from_json(json.dumps(plain_json)) == plain

    # JSON produced before these fields existed carries neither key.
    legacy = {
        k: v for k, v in plain_json.items() if k not in ("clustering_id", "metadata")
    }
    legacy_restored = FragmentMetadata.from_json(json.dumps(legacy))
    assert legacy_restored.clustering_id is None
    assert legacy_restored.metadata == {}
    assert legacy_restored == plain


def test_fragment_update_columns_basic(tmp_path):
    """Test basic fragment update columns functionality."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3, 4],
            "name": ["Alice", "Bob", "Charlie", "David"],
            "value": [10, 20, 30, 40],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_basic"
    dataset = lance.write_dataset(data, dataset_uri)

    # Prepare update data with _rowid (must be UInt64 to match Lance's internal type)
    update_data = pa.table(
        {
            "_rowid": pa.array([0, 2], type=pa.uint64()),
            "name": ["Alice_Updated", "Charlie_Updated"],
            "value": [100, 300],
        }
    )

    # Get the fragment and update columns
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(update_data)

    # Verify fields_modified is returned
    assert isinstance(fields_modified, list)
    assert len(fields_modified) > 0

    # Commit the changes using Update operation

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    # Verify the update
    result = updated_dataset.to_table().to_pydict()
    assert result["name"] == ["Alice_Updated", "Bob", "Charlie_Updated", "David"]
    assert result["value"] == [100, 20, 300, 40]
    assert result["id"] == [1, 2, 3, 4]  # id column should remain unchanged


@pytest.mark.parametrize("strategy", ["auto", "hash", "sort_merge"])
def test_fragment_update_columns_join_options(tmp_path, strategy):
    data = pa.table({"id": [1, 2, 3], "value": [10, 20, 30]})
    dataset_uri = tmp_path / strategy
    dataset = lance.write_dataset(data, dataset_uri)
    updates = pa.table({"id": [1, 3], "value": [100, 300]})

    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(
        updates,
        left_on="id",
        right_on="id",
        strategy=strategy,
        max_hash_rows=1,
        max_hash_bytes=1,
        external_memory_pool_bytes=16 * 1024 * 1024,
        max_temp_directory_bytes=64 * 1024 * 1024,
    )

    assert updated_fragment.id == fragment.fragment_id
    assert fields_modified

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )
    result = updated_dataset.to_table().to_pydict()
    assert result["id"] == [1, 2, 3]
    assert result["value"] == [100, 20, 300]


def test_fragment_update_columns_rejects_invalid_join_options(tmp_path):
    dataset = lance.write_dataset(
        pa.table({"id": [1], "value": [10]}), tmp_path / "invalid_options"
    )
    updates = pa.table({"id": [1], "value": [100]})
    fragment = dataset.get_fragment(0)

    with pytest.raises(ValueError, match="strategy must be one of"):
        fragment.update_columns(
            updates, left_on="id", right_on="id", strategy="nested_loop"
        )

    with pytest.raises(ValueError, match="must be specified together"):
        fragment.update_columns(updates, left_on="id", right_on="id", max_hash_rows=1)


def test_fragment_update_columns_with_custom_join_key(tmp_path):
    """Test fragment update columns with custom join key."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3, 4],
            "name": ["Alice", "Bob", "Charlie", "David"],
            "score": [85, 90, 75, 80],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_custom_join_key"
    dataset = lance.write_dataset(data, dataset_uri)

    # Prepare update data using 'id' as join key
    # Note: We only update 'score', not 'id' itself
    update_data = pa.table(
        {
            "id": [1, 3],
            "name": ["Alan", "Chase"],
            "score": [95, 85],
        }
    )

    # Get the fragment and update columns
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(
        update_data, left_on="id", right_on="id"
    )

    # Commit the changes

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    # Verify the update
    result = updated_dataset.to_table().to_pydict()
    assert result["score"][0] == 95  # id=1 should have score 95
    assert result["score"][2] == 85  # id=3 should have score 85
    assert result["name"][0] == "Alan"  # id=1 should have name Alan
    assert result["name"][2] == "Chase"  # id=3 should have name Chase


def test_fragment_update_columns_with_blob_v2(tmp_path):
    data = pa.table(
        {
            "id": pa.array([1, 2, 3, 4]),
            "payload": lance.blob_array([b"one", b"two", b"", None]),
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_blob_v2"
    dataset = lance.write_dataset(
        data,
        dataset_uri,
        data_storage_version="2.2",
    )

    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(
        pa.table(
            {
                "id": pa.array([2]),
                "payload": lance.blob_array([b"NEW"]),
            }
        ),
        left_on="id",
    )

    operation = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = LanceDataset.commit(
        dataset_uri,
        operation,
        read_version=dataset.version,
    )

    result = updated_dataset.to_table(blob_handling="all_binary")
    assert result["id"].to_pylist() == [1, 2, 3, 4]
    assert result["payload"].to_pylist() == [b"one", b"NEW", b"", None]


def test_fragment_update_columns_with_nested_blob_v2(tmp_path):
    def info_array(names, payloads):
        fields = [pa.field("name", pa.string()), lance.blob_field("blob")]
        return pa.StructArray.from_arrays(
            [pa.array(names), lance.blob_array(payloads)], fields=fields
        )

    dataset_uri = tmp_path / "test_dataset_update_columns_nested_blob_v2"
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array([1, 2]),
                "info": info_array(["a", "b"], [b"one", b"two"]),
            }
        ),
        dataset_uri,
        data_storage_version="2.2",
    )

    updated_fragment, fields_modified = dataset.get_fragment(0).update_columns(
        pa.table(
            {
                "id": pa.array([2]),
                "info": info_array(["B"], [b"NEW"]),
            }
        ),
        left_on="id",
    )
    updated_dataset = LanceDataset.commit(
        dataset_uri,
        LanceOperation.Update(
            updated_fragments=[updated_fragment],
            fields_modified=fields_modified,
        ),
        read_version=dataset.version,
    )

    info = updated_dataset.to_table(blob_handling="all_binary")["info"].combine_chunks()
    assert info.field("name").to_pylist() == ["a", "B"]
    assert info.field("blob").to_pylist() == [b"one", b"NEW"]


def test_fragment_update_columns_preserves_external_blob_v2(tmp_path):
    dataset_uri = tmp_path / "test_dataset_update_columns_external_blob_v2"
    external = tmp_path / "existing-payload.bin"
    external.write_bytes(b"outside")
    dataset = lance.write_dataset(
        pa.table(
            {
                "id": pa.array([1, 2]),
                "payload": lance.blob_array([external.as_uri(), b"two"]),
            }
        ),
        dataset_uri,
        data_storage_version="2.2",
        allow_external_blob_outside_bases=True,
    )

    updated_fragment, fields_modified = dataset.get_fragment(0).update_columns(
        pa.table(
            {
                "id": pa.array([2]),
                "payload": lance.blob_array([b"NEW"]),
            }
        ),
        left_on="id",
    )
    updated_dataset = LanceDataset.commit(
        dataset_uri,
        LanceOperation.Update(
            updated_fragments=[updated_fragment],
            fields_modified=fields_modified,
        ),
        read_version=dataset.version,
    )

    updated_dataset = lance.dataset(
        dataset_uri, read_params={"allow_external_blob_outside_bases": True}
    )

    result = updated_dataset.to_table(blob_handling="all_binary")
    assert result["payload"].to_pylist() == [b"outside", b"NEW"]

    new_external = tmp_path / "new-payload.bin"
    new_external.write_bytes(b"new outside")
    with pytest.raises(ValueError, match="outside registered external bases"):
        updated_dataset.get_fragment(0).update_columns(
            pa.table(
                {
                    "id": pa.array([2]),
                    "payload": lance.blob_array([new_external.as_uri()]),
                }
            ),
            left_on="id",
        )


def test_fragment_update_columns_with_nulls(tmp_path):
    """Test fragment update columns with null values."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3, 4],
            "name": ["Alice", "Bob", "Charlie", "David"],
            "optional_field": ["A", "B", "C", "D"],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_nulls"
    dataset = lance.write_dataset(data, dataset_uri)

    # Prepare update data with null values
    update_data = pa.table(
        {
            "_rowid": pa.array([1, 3], type=pa.uint64()),
            "optional_field": [None, "D_Updated"],
        }
    )

    # Get the fragment and update columns
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(update_data)

    # Commit the changes

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    # Verify the update
    result = updated_dataset.to_table().to_pydict()
    assert result["optional_field"] == ["A", None, "C", "D_Updated"]


def test_fragment_update_columns_partial_update(tmp_path):
    """Test updating only some columns."""
    # Create initial dataset with multiple columns
    data = pa.table(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "age": [25, 30, 35],
            "city": ["NYC", "LA", "SF"],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_partial_update"
    dataset = lance.write_dataset(data, dataset_uri)

    # Update only 'age' column, leaving 'name' and 'city' unchanged
    update_data = pa.table(
        {
            "_rowid": pa.array([0, 2], type=pa.uint64()),
            "age": [26, 36],
        }
    )

    # Get the fragment and update columns
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(update_data)

    # Commit the changes

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    # Verify only age was updated
    result = updated_dataset.to_table().to_pydict()
    assert result["age"] == [26, 30, 36]
    assert result["name"] == ["Alice", "Bob", "Charlie"]  # Unchanged
    assert result["city"] == ["NYC", "LA", "SF"]  # Unchanged


def test_fragment_update_columns_with_offsets_rewrite_columns(tmp_path):
    """update_columns(with_offsets=True) returns matched row offsets that a
    rewrite_columns commit uses to refresh row version metadata for the
    matched rows only."""
    data = pa.table(
        {
            "id": list(range(8)),
            "value": [i * 10 for i in range(8)],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_with_offsets"
    dataset = lance.write_dataset(
        data, dataset_uri, max_rows_per_file=4, enable_stable_row_ids=True
    )
    assert len(dataset.get_fragments()) == 2

    # Update two rows of the second fragment, joining on a user column.
    fragment = dataset.get_fragments()[1]
    update_data = pa.table({"id": [5, 7], "value": [500, 700]})
    updated_fragment, fields_modified, matched_offsets = fragment.update_columns(
        update_data, left_on="id", with_offsets=True
    )
    # Portable RoaringBitmap serialization of {1, 3}: ids 5 and 7 sit at those
    # physical offsets within the second fragment.
    assert matched_offsets == (
        b"\x3a\x30\x00\x00\x01\x00\x00\x00\x00\x00\x01\x00"
        b"\x10\x00\x00\x00\x01\x00\x03\x00"
    )

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
        update_mode="rewrite_columns",
        updated_fragment_offsets={updated_fragment.id: matched_offsets},
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    result = updated_dataset.to_table(
        columns=["id", "value", "_row_last_updated_at_version"]
    ).sort_by("id")
    assert result["value"].to_pylist() == [0, 10, 20, 30, 40, 500, 60, 700]
    # Only the matched rows carry the commit's version.
    versions = result["_row_last_updated_at_version"].to_pylist()
    assert versions == [1, 1, 1, 1, 1, 2, 1, 2]


@pytest.mark.parametrize("skip_null", [False, True])
def test_fragment_update_columns_skip_null(tmp_path, skip_null):
    data = pa.table(
        {
            "id": list(range(8)),
            "name": [f"old{i}" for i in range(8)],
            "score": list(range(8)),
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_skip_null"
    dataset = lance.write_dataset(
        data, dataset_uri, max_rows_per_file=4, enable_stable_row_ids=True
    )

    # id 6 has nulls in every updated column; id 7 is not in the stream.
    update_data = pa.table(
        {
            "id": [4, 5, 6],
            "name": [None, "new5", None],
            "score": [400, None, None],
        }
    )
    fragment = dataset.get_fragments()[1]
    updated_fragment, fields_modified, matched_offsets = fragment.update_columns(
        update_data,
        left_on="id",
        with_offsets=True,
        skip_null=skip_null,
    )
    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
        update_mode="rewrite_columns",
        updated_fragment_offsets={updated_fragment.id: matched_offsets},
    )
    dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    result = dataset.to_table(
        columns=["id", "name", "score", "_row_last_updated_at_version"]
    ).sort_by("id")
    names = result["name"].to_pylist()
    versions = result["_row_last_updated_at_version"].to_pylist()
    assert names[:4] == ["old0", "old1", "old2", "old3"]
    if skip_null:
        assert names[4:] == ["old4", "new5", "old6", "old7"]
        assert result["score"].to_pylist() == [0, 1, 2, 3, 400, 5, 6, 7]
        # An all-null update row is not a match, so its version is unchanged.
        assert versions == [1, 1, 1, 1, 2, 2, 1, 1]
    else:
        assert names[4:] == [None, "new5", None, "old7"]
        assert result["score"].to_pylist() == [0, 1, 2, 3, 400, None, None, 7]
        assert versions == [1, 1, 1, 1, 2, 2, 2, 1]


def test_fragment_update_columns_no_match(tmp_path):
    """Test update when no rows match the join condition."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3],
            "value": [10, 20, 30],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_no_match"
    dataset = lance.write_dataset(data, dataset_uri)

    # Update data with non-existent _rowid
    update_data = pa.table(
        {
            "_rowid": pa.array(
                [100, 200], type=pa.uint64()
            ),  # These rowids don't exist
            "value": [999, 888],
        }
    )

    # Get the fragment and update columns
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified, matched_offsets = fragment.update_columns(
        update_data, with_offsets=True
    )
    assert matched_offsets == b"\x3a\x30\x00\x00\x00\x00\x00\x00"

    # Commit the changes

    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    # Verify nothing was updated (fallback to original values)
    result = updated_dataset.to_table().to_pydict()
    assert result["value"] == [10, 20, 30]  # Unchanged


def test_fragment_update_columns_error_on_nonexistent_column(tmp_path):
    """Test that updating a non-existent column raises an error."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3],
            "value": [10, 20, 30],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_error_on_nonexistent_column"
    dataset = lance.write_dataset(data, dataset_uri)

    # Try to update a column that doesn't exist
    update_data = pa.table(
        {
            "_rowid": pa.array([0, 1], type=pa.uint64()),
            "nonexistent_column": [100, 200],
        }
    )

    fragment = dataset.get_fragment(0)

    # Should raise an error
    with pytest.raises(Exception) as exc_info:
        fragment.update_columns(update_data)

    assert "does not exist" in str(exc_info.value).lower()


def _aligned_values(fragment, batch_size):
    """Yield new values for every live row of ``fragment``, read in scan order."""
    for batch in fragment.to_batches(
        columns=["id"], with_row_address=True, batch_size=batch_size
    ):
        yield pa.record_batch(
            {
                "_rowaddr": batch["_rowaddr"],
                "value": pc.multiply(batch["id"], 100),
                "name": pc.binary_join_element_wise(
                    "new", pc.cast(batch["id"], pa.string()), ""
                ),
            }
        )


def test_fragment_update_columns_from_stream(tmp_path):
    data = pa.table(
        {
            "id": list(range(20)),
            "value": [-1] * 20,
            "name": [f"old{i}" for i in range(20)],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_from_stream"
    dataset = lance.write_dataset(data, dataset_uri, enable_stable_row_ids=True)
    dataset.delete("id < 3 OR id = 11")
    fragment = dataset.get_fragment(0)

    schema = pa.schema(
        [
            pa.field("_rowaddr", pa.uint64()),
            pa.field("value", pa.int64()),
            pa.field("name", pa.string()),
        ]
    )
    reader = pa.RecordBatchReader.from_batches(schema, _aligned_values(fragment, 3))
    updated_fragment, fields_modified, offsets = fragment.update_columns_from_stream(
        reader, batch_size=4, with_offsets=True
    )

    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri),
        LanceOperation.Update(
            updated_fragments=[updated_fragment],
            fields_modified=fields_modified,
            update_mode="rewrite_columns",
            updated_fragment_offsets={updated_fragment.id: offsets},
        ),
        read_version=dataset.version,
    )
    live = [i for i in range(20) if i >= 3 and i != 11]
    result = updated_dataset.to_table(
        columns=["id", "value", "name", "_row_last_updated_at_version"]
    )
    assert result["id"].to_pylist() == live
    assert result["value"].to_pylist() == [i * 100 for i in live]
    assert result["name"].to_pylist() == [f"new{i}" for i in live]
    assert set(result["_row_last_updated_at_version"].to_pylist()) == {
        updated_dataset.version
    }


@pytest.mark.parametrize(
    "drift", ["swap", "skip", "extra"], ids=["swapped", "missing", "surplus"]
)
def test_fragment_update_columns_from_stream_rejects_misaligned_rows(tmp_path, drift):
    data = pa.table({"id": list(range(6)), "value": [-1] * 6})
    dataset_uri = tmp_path / "test_dataset_update_columns_from_stream_misaligned"
    dataset = lance.write_dataset(data, dataset_uri)
    fragment = dataset.get_fragment(0)

    addrs = fragment.to_table(columns=[], with_row_address=True)["_rowaddr"]
    addrs = addrs.to_pylist()
    if drift == "swap":
        addrs[1], addrs[2] = addrs[2], addrs[1]
    elif drift == "skip":
        del addrs[1]
    else:
        addrs.append(addrs[-1] + 1)
    new_values = pa.table(
        {
            "_rowaddr": pa.array(addrs, pa.uint64()),
            "value": pa.array(range(len(addrs)), pa.int64()),
        }
    )

    with pytest.raises(ValueError):
        fragment.update_columns_from_stream(new_values)
    assert lance.dataset(dataset_uri).to_table()["value"].to_pylist() == [-1] * 6


def test_fragment_update_columns_error_on_metadata_column(tmp_path):
    """Test that updating metadata columns raises an error."""
    # Create initial dataset
    data = pa.table(
        {
            "id": [1, 2, 3],
            "value": [10, 20, 30],
        }
    )
    dataset_uri = tmp_path / "test_dataset_update_columns_error_on_metadata_column"
    dataset = lance.write_dataset(data, dataset_uri)

    # Try to update _rowid column (metadata column)
    update_data = pa.table(
        {
            "_rowid": pa.array([0, 1], type=pa.uint64()),
            "_rowaddr": pa.array([999, 888], type=pa.uint64()),  # This should fail
        }
    )

    fragment = dataset.get_fragment(0)

    # Should raise an error
    with pytest.raises(Exception) as exc_info:
        fragment.update_columns(update_data)

    assert (
        "metadata column" in str(exc_info.value).lower()
        or "cannot be updated" in str(exc_info.value).lower()
    )


def test_fragment_deletion_vector_none_without_deletions(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(20)}), tmp_path)
    fragment = dataset.get_fragment(0)
    assert fragment.deletion_file() is None
    assert fragment.num_deletions == 0
    assert fragment.deletion_vector() is None


@pytest.mark.parametrize(
    "num_rows,deleted,expected_type,expected_suffix",
    [
        pytest.param(100, 10, "array", ".arrow", id="arrow_ipc"),
        pytest.param(6_000, 5_100, "bitmap", ".bin", id="roaring_bin"),
    ],
)
def test_fragment_deletion_vector_matches_deleted_offsets(
    tmp_path: Path,
    num_rows: int,
    deleted: int,
    expected_type: str,
    expected_suffix: str,
):
    dataset = write_dataset(pa.table({"a": range(num_rows)}), tmp_path)
    dataset.delete(f"a < {deleted}")
    fragment = dataset.get_fragment(0)
    deletion_file = fragment.metadata.deletion_file
    assert deletion_file is not None
    assert deletion_file.file_type == expected_type
    assert deletion_file.num_deleted_rows == deleted
    path = fragment.deletion_file()
    assert path is not None
    assert path.endswith(expected_suffix)

    vector = fragment.deletion_vector()
    assert vector is not None
    assert vector == list(range(deleted))
    assert fragment.num_deletions == deleted
    remaining = fragment.to_table(with_row_address=True)["_rowaddr"].to_pylist()
    assert set(vector).isdisjoint(addr & 0xFFFFFFFF for addr in remaining)


def test_fragment_deletion_vector_multi_fragment(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(30)}), tmp_path, max_rows_per_file=10)
    dataset.delete("a in (1, 12, 13)")
    fragments = dataset.get_fragments()
    assert len(fragments) == 3

    expected = [{1}, {2, 3}, None]
    for fragment, offsets in zip(fragments, expected, strict=True):
        vector = fragment.deletion_vector()
        live = fragment.to_table()["a"].to_pylist()
        if offsets is None:
            assert vector is None
            assert fragment.deletion_file() is None
            assert fragment.num_deletions == 0
            continue
        assert vector is not None
        assert vector == offsets
        assert fragment.num_deletions == len(offsets)
        deleted_values = {fragment.fragment_id * 10 + offset for offset in offsets}
        assert deleted_values.isdisjoint(live)


def test_fragment_delete_rows(tmp_path: Path):
    # LanceFragment.delete_rows deletes by local row offset (not a predicate):
    # exactly the given rows are removed, the rest survive, and the fragment is
    # gone when every row is deleted.
    data = pa.table({"a": range(100), "b": range(100)})
    dataset = lance.write_dataset(data, tmp_path)
    frag = dataset.get_fragment(0)

    new_meta = frag.delete_rows([0, 5, 99])
    assert new_meta is not None
    op = LanceOperation.Delete(
        updated_fragments=[new_meta],
        deleted_fragment_ids=[],
        predicate="delete_rows([0, 5, 99])",
    )
    dataset = lance.LanceDataset.commit(dataset.uri, op, read_version=dataset.version)

    assert dataset.count_rows() == 97
    remaining = set(dataset.to_table(columns=["a"])["a"].to_pylist())
    assert {0, 5, 99}.isdisjoint(remaining)
    assert {1, 98}.issubset(remaining)

    # Deleting every row removes the fragment entirely (returns None).
    frag = lance.dataset(tmp_path).get_fragment(0)
    assert frag.delete_rows(range(100)) is None

    # Offsets outside the fragment's physical rows are rejected, not silently
    # written to the deletion file.
    frag = lance.dataset(tmp_path).get_fragment(0)
    with pytest.raises(ValueError, match="out of range"):
        frag.delete_rows([100])
    with pytest.raises(ValueError, match="out of range"):
        frag.delete_rows([0, 50, 1000])


def test_fragment_take_with_json_column(tmp_path):
    """Test that FileFragment.take returns JSON columns in Arrow JSON format."""
    json_type = pa.json_()
    data = pa.table(
        {
            "id": pa.array(range(10), type=pa.int64()),
            "meta": pa.array(
                [f'{{"val":{i}}}' for i in range(10)],
                type=json_type,
            ),
        }
    )
    dataset_uri = tmp_path / "test_frag_take_json"
    dataset = lance.write_dataset(data, dataset_uri)

    fragment = dataset.get_fragment(0)
    result = fragment.take([1, 4, 7])

    # Should return arrow.json type (Utf8), not lance.json (LargeBinary)
    meta_field = result.schema.field("meta")
    assert meta_field.type == pa.utf8() or meta_field.type == pa.json_(), (
        f"Expected arrow.json (Utf8), got {meta_field.type}"
    )

    metas = result.column("meta").to_pylist()
    assert metas[0] == '{"val":1}'
    assert metas[1] == '{"val":4}'
    assert metas[2] == '{"val":7}'


@pytest.mark.parametrize("with_deletion", [False, True])
def test_fragment_take_rejects_offsets_above_u32(tmp_path: Path, with_deletion: bool):
    # Offsets above u32::MAX used to wrap modulo 2**32 and return a real row.
    dataset = lance.write_dataset(pa.table({"a": range(10)}), tmp_path)
    if with_deletion:
        dataset.delete("a = 0")
    frag = dataset.get_fragment(0)

    for offset in [2**32, 2**32 + 3]:
        with pytest.raises(ValueError, match=str(offset)):
            frag.take([offset])
        with pytest.raises(ValueError, match=str(offset)):
            frag.take([1, offset], columns=["a"])

    indices = pa.array([1] * 7 + [2**32], pa.uint64())
    if hasattr(indices[0], "__index__"):
        with pytest.raises(ValueError, match=str(2**32)):
            frag.take(indices)
        # Column extraction precedes the fragment's u32 bounds check.
        with pytest.raises(TypeError):
            frag.take(indices, columns=[None])

    # Offsets that fit in u32 but are out of range keep the Rust-side error.
    with pytest.raises(OSError, match=str(2**32 - 1)):
        frag.take([2**32 - 1])
    assert frag.take([2]).to_pydict() == {"a": [3 if with_deletion else 2]}


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_fragment_take_system_columns(tmp_path: Path, enable_stable_row_ids: bool):
    dataset = lance.write_dataset(
        pa.table({"a": range(10)}),
        tmp_path,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    dataset = lance.write_dataset(
        pa.table({"a": range(10, 20)}), tmp_path, mode="append"
    )
    # A deletion makes fragment offsets, row addresses and row ids differ.
    dataset.delete("a = 11")
    frag = dataset.get_fragment(1)

    columns = ["_rowaddr", "a", "_rowid"]
    actual = frag.take([1, 2], columns=columns)
    expected = dataset.take([11, 12], columns=columns)
    assert actual.column_names == columns
    assert actual == expected
    assert actual["a"].to_pylist() == [12, 13]
    assert actual["_rowaddr"].to_pylist() == [(1 << 32) + 2, (1 << 32) + 3]
    if enable_stable_row_ids:
        assert actual["_rowid"].to_pylist() == [12, 13]
    else:
        assert actual["_rowid"] == actual["_rowaddr"]

    by_row_id = dataset._take_rows(actual["_rowid"].to_pylist(), columns=columns)
    assert actual == by_row_id

    # System columns alone, out of order and duplicated offsets.
    for columns in (["_rowid"], ["_rowaddr"], ["_rowid", "_rowaddr"]):
        actual = frag.take([3, 0, 3], columns=columns)
        expected = dataset.take([13, 10, 13], columns=columns)
        assert actual.column_names == columns
        assert actual == expected


def test_fragment_create_with_json_column(tmp_path):
    """Test that LanceFragment.create works with Arrow JSON extension type.

    Previously the single-fragment create path skipped the Arrow JSON (Utf8) ->
    Lance JSON (JSONB LargeBinary) conversion that write_dataset/write_fragments
    perform, so the raw UTF-8 string bytes were written into a column whose schema
    declared JSONB. Reads then miss-decoded the bytes and returned garbage.
    """
    json_type = pa.json_()
    data = pa.table(
        {
            "uid": pa.array(["a", "b", "c", "d"], type=pa.utf8()),
            "payload": pa.array(
                ['{"x":1}', '{"x":2}', '{"y":3}', '{"y":4}'],
                type=json_type,
            ),
        }
    )

    frag = LanceFragment.create(tmp_path, data)
    operation = LanceOperation.Overwrite(data.schema, [frag])
    dataset = LanceDataset.commit(tmp_path, operation)

    result = dataset.to_table()
    assert result.column("uid").to_pylist() == ["a", "b", "c", "d"]
    payloads = result.column("payload").to_pylist()
    assert [json.loads(p) for p in payloads] == [
        {"x": 1},
        {"x": 2},
        {"y": 3},
        {"y": 4},
    ]


def test_fragment_update_columns_with_json_column(tmp_path):
    """Test that fragment update_columns works with Arrow JSON extension type.

    Previously this would fail with a type mismatch error because the
    HashJoiner didn't convert Arrow JSON (Utf8) to Lance JSON (LargeBinary).
    """
    # Create initial dataset with a JSON extension type column
    json_type = pa.json_()
    data = pa.table(
        {
            "id": pa.array([1, 2, 3, 4, 5], type=pa.int64()),
            "name": pa.array(["a", "b", "c", "d", "e"], type=pa.utf8()),
            "meta": pa.array(
                ['{"x":1}', '{"x":2}', '{"x":3}', '{"x":4}', '{"x":5}'],
                type=json_type,
            ),
        }
    )
    dataset_uri = tmp_path / "test_update_cols_json"
    dataset = lance.write_dataset(data, dataset_uri)

    # Prepare update data: update the JSON column for some rows
    update_data = pa.table(
        {
            "_rowid": pa.array([1, 3], type=pa.uint64()),
            "meta": pa.array(
                ['{"updated":true,"id":2}', '{"updated":true,"id":4}'],
                type=json_type,
            ),
        }
    )

    # This should NOT raise a type mismatch error
    fragment = dataset.get_fragment(0)
    updated_fragment, fields_modified = fragment.update_columns(update_data)

    assert len(fields_modified) > 0

    # Commit and verify
    op = LanceOperation.Update(
        updated_fragments=[updated_fragment],
        fields_modified=fields_modified,
    )
    updated_dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )

    result = updated_dataset.to_table()
    ids = result.column("id").to_pylist()
    metas = result.column("meta").to_pylist()

    for i, (id_val, meta_val) in enumerate(zip(ids, metas)):
        meta = json.loads(meta_val) if isinstance(meta_val, str) else meta_val
        if id_val == 2 or id_val == 4:
            assert "updated" in meta_val or meta.get("updated") is True, (
                f"id={id_val} should be updated, got {meta_val}"
            )
        else:
            assert "x" in meta_val or "x" in str(meta), (
                f"id={id_val} should have original value, got {meta_val}"
            )


def test_row_id_sequence_from_range():
    # A step-of-one range is the compact case and must not materialize its ids.
    sequence = RowIdSequence(range(10))

    assert len(sequence) == 10
    assert sequence.to_pyarrow() == pa.array(range(10), type=pa.uint64())
    assert sequence.to_pyarrow().type == pa.uint64()
    assert list(sequence) == list(range(10))


@pytest.mark.parametrize(
    "row_ids",
    [
        pytest.param(pa.array([1, 2, 3]), id="pyarrow_array"),
        pytest.param(pa.array([1, 2, 3], type=pa.uint64()), id="pyarrow_uint64_array"),
        pytest.param(pa.array([1, 2, 3], type=pa.int8()), id="pyarrow_int8_array"),
        pytest.param(pa.array([1, 2, 3], type=pa.uint16()), id="pyarrow_uint16_array"),
        # A slice carries an offset into a larger buffer; only the slice counts.
        pytest.param(pa.array([9, 1, 2, 3, 9]).slice(1, 3), id="pyarrow_sliced_array"),
        pytest.param(pa.chunked_array([[1], [2, 3]]), id="pyarrow_chunked_array"),
        pytest.param((x for x in [1, 2, 3]), id="generator"),
        pytest.param([1, 2, 3], id="list"),
        pytest.param(range(1, 4), id="range"),
        pytest.param(range(3, 0, -1), id="descending_range"),
    ],
)
def test_row_id_sequence_accepts_input_types(row_ids):
    sequence = RowIdSequence(row_ids)

    assert sorted(sequence) == [1, 2, 3]


@pytest.mark.parametrize(
    "row_ids",
    [
        pytest.param([], id="empty_list"),
        pytest.param(range(0), id="empty_range"),
        pytest.param(pa.array([], type=pa.uint64()), id="empty_array"),
    ],
)
def test_row_id_sequence_empty(row_ids):
    sequence = RowIdSequence(row_ids)

    assert len(sequence) == 0
    assert list(sequence) == []
    assert sequence.to_pyarrow() == pa.array([], type=pa.uint64())


@pytest.mark.parametrize(
    "row_ids",
    [
        pytest.param(list(range(4100)), id="contiguous"),
        pytest.param(list(range(0, 8200, 2)), id="gapped"),
        pytest.param(list(range(4100))[::-1], id="unsorted"),
    ],
)
def test_row_id_sequence_iterates_large_sequences(row_ids):
    # Each shape picks a different segment encoding, so all of them have to
    # round-trip through iteration.
    sequence = RowIdSequence(row_ids)

    assert list(sequence) == row_ids
    # Each call must hand back a fresh iterator rather than a spent one.
    assert list(sequence) == row_ids


def test_row_id_sequence_from_range_above_isize():
    # Range bounds are read as isize; beyond that the values are read one at a
    # time instead, which must still cover the whole uint64 row id domain.
    start = 2**63
    sequence = RowIdSequence(range(start, start + 3))

    assert list(sequence) == [start, start + 1, start + 2]


def test_row_id_sequence_unsorted_round_trips():
    sequence = RowIdSequence([12, 11, 10])

    assert list(sequence) == [12, 11, 10]
    assert sequence.to_pyarrow() == pa.array([12, 11, 10], type=pa.uint64())


@pytest.mark.parametrize(
    "row_ids",
    [
        pytest.param([1, 1, 2], id="adjacent"),
        pytest.param([1, 2, 3, 1], id="separated"),
        pytest.param(pa.array([5, 3, 5]), id="unsorted_array"),
    ],
)
def test_row_id_sequence_rejects_duplicates(row_ids):
    with pytest.raises(ValueError, match="Row ids must be unique"):
        RowIdSequence(row_ids)


@pytest.mark.parametrize(
    ("row_ids", "message"),
    [
        pytest.param(pa.array([1, None, 3]), "must not be null", id="null_in_array"),
        pytest.param(pa.array([1.5, 2.5]), "array of integers", id="float_array"),
        pytest.param(pa.array([-1, 2]), "uint64", id="negative_in_array"),
        pytest.param(range(-5, 5), "non-negative", id="negative_range"),
        pytest.param(5, "iterable of integers", id="not_iterable"),
    ],
)
def test_row_id_sequence_rejects_invalid_input(row_ids, message):
    with pytest.raises((ValueError, TypeError), match=message):
        RowIdSequence(row_ids)


def test_row_id_sequence_metadata_round_trip():
    sequence = RowIdSequence([7, 12, 3])

    metadata = sequence.to_inline_metadata()
    assert isinstance(metadata, RowIdMeta)
    assert RowIdSequence.from_inline_metadata(metadata) == sequence


def test_row_id_sequence_equality_and_repr():
    assert RowIdSequence(range(3)) == RowIdSequence([0, 1, 2])
    assert RowIdSequence(range(3)) != RowIdSequence([0, 1])
    # Comparing against an unrelated type is False rather than an error.
    assert RowIdSequence(range(3)) != "not a sequence"

    assert repr(RowIdSequence([1, 2])) == "RowIdSequence([1, 2])"
    assert repr(RowIdSequence(range(12))) == (
        "RowIdSequence([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ...], len=12)"
    )


def test_row_id_sequence_pickle():
    sequence = RowIdSequence([7, 12, 3])

    assert pickle.loads(pickle.dumps(sequence)) == sequence


def _row_ids_by_id(dataset: LanceDataset) -> dict:
    table = dataset.to_table(columns=["id"], with_row_id=True)
    return dict(zip(table["id"].to_pylist(), table["_rowid"].to_pylist()))


def test_row_id_sequence_preserves_ids_in_manual_update(tmp_path: Path):
    # An update assembled externally (delete the old row, append a replacement)
    # keeps the row's identity only if the new fragment carries its row id.
    dataset = write_dataset(
        pa.table({"id": [1, 2, 3, 4], "v": [10, 20, 30, 40]}),
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=True,
    )
    row_ids_before = _row_ids_by_id(dataset)

    updated_fragment = dataset.get_fragments()[0].delete("id = 2")
    (new_fragment,) = write_fragments(pa.table({"id": [2], "v": [99]}), tmp_path)
    new_fragment.row_id_meta = RowIdSequence([row_ids_before[2]]).to_inline_metadata()

    dataset = LanceDataset.commit(
        tmp_path,
        LanceOperation.Update(
            removed_fragment_ids=[],
            updated_fragments=[updated_fragment],
            new_fragments=[new_fragment],
            fields_modified=[],
        ),
        read_version=dataset.version,
    )

    assert _row_ids_by_id(dataset) == row_ids_before
    assert dataset.to_table().sort_by("id").to_pydict() == {
        "id": [1, 2, 3, 4],
        "v": [10, 99, 30, 40],
    }


def test_row_id_sequence_reads_back_fragment_metadata(tmp_path: Path):
    dataset = write_dataset(
        pa.table({"a": range(10)}),
        tmp_path,
        max_rows_per_file=5,
        enable_stable_row_ids=True,
    )

    sequences = [
        RowIdSequence.from_inline_metadata(fragment.metadata.row_id_meta)
        for fragment in dataset.get_fragments()
    ]

    assert [list(sequence) for sequence in sequences] == [
        [0, 1, 2, 3, 4],
        [5, 6, 7, 8, 9],
    ]


def test_fragment_validate(tmp_path: Path):
    dataset = write_dataset(
        pa.table({"a": range(100), "b": range(100)}),
        tmp_path,
        max_rows_per_file=50,
    )
    # A valid fragment validates without raising.
    for fragment in dataset.get_fragments():
        assert fragment.validate() is None


def test_fragment_validate_across_data_files(tmp_path: Path):
    # add_columns writes a second data file per fragment; validate must still
    # pass (field ids increasing and unique across a fragment's data files).
    dataset = write_dataset(pa.table({"a": range(100)}), tmp_path, max_rows_per_file=50)
    dataset.add_columns({"b": "a + 1"})
    for fragment in dataset.get_fragments():
        assert len(fragment.data_files()) > 1
        fragment.validate()


def test_fragment_validate_after_delete(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(100)}), tmp_path, max_rows_per_file=50)
    dataset.delete("a < 10")
    # A fragment carrying a deletion vector still validates.
    for fragment in dataset.get_fragments():
        fragment.validate()


def _dataset_with_scalar_index(tmp_path: Path) -> LanceDataset:
    dataset = write_dataset(
        pa.table({"val": range(10000), "other": range(10000)}),
        tmp_path,
        max_rows_per_file=5000,
    )
    dataset.create_scalar_index("val", index_type="BTREE")
    return dataset


def test_fragment_scanner_use_scalar_index_disables_index_query(tmp_path: Path):
    # A filtered fragment scan on an indexed column plans a dataset-wide
    # ScalarIndexQuery (and caches its index pages) unless the scan opts out.
    dataset = _dataset_with_scalar_index(tmp_path)
    fragment = dataset.get_fragments()[0]
    filt = "val >= 10 AND val <= 20"

    default_plan = fragment.scanner(filter=filt, with_row_id=True).explain_plan(True)
    assert "ScalarIndexQuery" in default_plan

    opted_out_plan = fragment.scanner(
        filter=filt, with_row_id=True, use_scalar_index=False
    ).explain_plan(True)
    assert "ScalarIndexQuery" not in opted_out_plan


@pytest.mark.parametrize("use_scalar_index", [None, True, False])
def test_fragment_scanner_matches_dataset_scanner(tmp_path: Path, use_scalar_index):
    # The fragment scanner must build the same plan as the dataset scanner
    # restricted to that single fragment.
    dataset = _dataset_with_scalar_index(tmp_path)
    fragment = dataset.get_fragments()[0]
    filt = "val >= 10 AND val <= 20"

    frag_plan = fragment.scanner(
        filter=filt, with_row_id=True, use_scalar_index=use_scalar_index
    ).explain_plan(True)
    dataset_plan = dataset.scanner(
        fragments=[fragment],
        filter=filt,
        with_row_id=True,
        use_scalar_index=use_scalar_index,
    ).explain_plan(True)
    assert frag_plan == dataset_plan


def test_fragment_scanner_order_by_column_name(tmp_path: Path):
    data = pa.table({"a": [3, 1, 2], "b": ["c", "a", "b"]})
    dataset = write_dataset(data, tmp_path)
    fragment = dataset.get_fragments()[0]
    expected = data.sort_by("a")

    assert dataset.to_table(order_by=["a"]) == expected
    assert fragment.scanner(order_by=["a"]).to_table() == expected
    assert fragment.to_table(order_by=["a"]) == expected
    assert pa.Table.from_batches(fragment.to_batches(order_by=["a"])) == expected
    descending = [ColumnOrdering("a", ascending=False), "b"]
    assert fragment.to_table(order_by=descending)["a"].to_pylist() == [3, 2, 1]
    with pytest.raises(TypeError, match="must be a list"):
        fragment.scanner(order_by="a")


@pytest.mark.parametrize(
    ("options", "mode"),
    [
        ({}, "replayable"),
        ({"columns": ["b"], "limit": 2, "offset": 1}, "replayable"),
        ({"with_row_id": True, "strict_batch_size": True}, "replayable"),
        ({"filter": "a > 1"}, "streaming"),
        ({"order_by": ["a"]}, "streaming"),
    ],
)
def test_fragment_scanner_is_replayed_like_dataset_scanner(
    tmp_path: Path, options, mode
):
    from lance.types import _coerce_source

    data = pa.table({"a": range(6), "b": range(6)})
    dataset = write_dataset(data, tmp_path, max_rows_per_file=3)
    fragment = dataset.get_fragments()[1]

    of_dataset = _coerce_source(dataset.scanner(fragments=[fragment], **options))
    of_fragment = _coerce_source(fragment.scanner(**options))
    assert of_dataset.mode == mode
    assert of_fragment.mode == mode
    expected = of_dataset.open_reader().read_all()
    assert of_fragment.open_reader().read_all() == expected
    if mode == "replayable":
        assert of_fragment.open_reader().read_all() == expected


def _fragment_with_deletions(tmp_path: Path) -> LanceFragment:
    dataset = write_dataset(pa.table({"a": range(20)}), tmp_path, max_rows_per_file=10)
    dataset.delete("a < 3")
    return dataset.get_fragments()[0]


def test_fragment_scanner_include_deleted_rows(tmp_path: Path):
    fragment = _fragment_with_deletions(tmp_path)
    assert fragment.physical_rows == 10
    assert fragment.num_deletions == 3

    # By default the deleted rows are omitted.
    default = fragment.to_table(with_row_id=True)
    assert default.num_rows == 7
    assert default["a"].to_pylist() == list(range(3, 10))

    # With include_deleted_rows the deleted rows are surfaced with a null _rowid.
    included = fragment.scanner(with_row_id=True, include_deleted_rows=True).to_table()
    assert included.num_rows == fragment.physical_rows
    assert included["a"].to_pylist() == list(range(10))
    assert included["_rowid"].null_count == fragment.num_deletions


def test_fragment_scanner_include_deleted_rows_requires_row_id(tmp_path: Path):
    fragment = _fragment_with_deletions(tmp_path)
    with pytest.raises(ValueError, match="with_row_id"):
        fragment.scanner(include_deleted_rows=True).to_table()


def test_fragment_to_pandas_scan_options(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(8)}), tmp_path, max_rows_per_file=4)
    dataset.delete("a = 5")
    fragment = dataset.get_fragments()[1]

    frame = fragment.to_pandas(
        with_row_id=True,
        include_deleted_rows=True,
        use_scalar_index=False,
        ignored_scalar_indices=["a_idx"],
        io_buffer_size=8192,
        late_materialization=False,
        strict_batch_size=True,
        types_mapper=pd.ArrowDtype,
    )

    assert frame["a"].tolist() == [4, 5, 6, 7]
    assert frame["_rowid"].isna().tolist() == [False, True, False, False]
    assert frame["_rowid"].dtype == pd.ArrowDtype(pa.uint64())


def test_fragment_scanner_include_deleted_rows_matches_dataset_scanner(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(20)}), tmp_path, max_rows_per_file=10)
    dataset.delete("a < 3")
    fragment = dataset.get_fragments()[0]

    frag_plan = fragment.scanner(
        with_row_id=True, include_deleted_rows=True
    ).explain_plan(True)
    dataset_plan = dataset.scanner(
        fragments=[fragment], with_row_id=True, include_deleted_rows=True
    ).explain_plan(True)
    assert frag_plan == dataset_plan


@pytest.mark.parametrize(
    ("late_materialization", "is_late"),
    [
        pytest.param(None, False, id="default"),
        pytest.param(True, True, id="all_late"),
        pytest.param(False, False, id="all_early"),
        pytest.param(["values"], True, id="late_column"),
        pytest.param(["filter"], False, id="early_column"),
    ],
)
def test_fragment_scanner_late_materialization(
    tmp_path: Path, late_materialization, is_late
):
    # With no index, the plan shows whether `values` is fetched late (a take over
    # the row stream) or early (materialized in the scan projection).
    dataset = write_dataset(
        pa.table({"filter": range(2000), "values": range(2000)}),
        tmp_path,
        data_storage_version="stable",
    )
    fragment = dataset.get_fragments()[0]

    plan = fragment.scanner(
        filter="filter % 2 == 0", late_materialization=late_materialization
    ).explain_plan(True)

    if is_late:
        assert "projection=[values], source=stream" in plan
    else:
        assert "projection=[filter, values]" in plan


def test_fragment_scanner_rejects_invalid_late_materialization(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(10)}), tmp_path)
    fragment = dataset.get_fragments()[0]

    with pytest.raises(
        ValueError, match="late_materialization must be a bool or a list of strings"
    ):
        fragment.scanner(late_materialization=123)


def test_fragment_scanner_io_buffer_size_forwarded(tmp_path: Path):
    # io_buffer_size has no plan-visible marker, so assert it is accepted through
    # both scan entry points and leaves results unchanged.
    dataset = write_dataset(pa.table({"val": range(1000)}), tmp_path)
    fragment = dataset.get_fragments()[0]
    filt = "val < 100"
    expected = fragment.to_table(filter=filt)

    assert fragment.to_table(filter=filt, io_buffer_size=4 * 1024 * 1024) == expected

    batched = pa.Table.from_batches(
        list(fragment.to_batches(filter=filt, io_buffer_size=4 * 1024 * 1024))
    )
    assert batched == expected


def test_fragment_scanner_strict_batch_size(tmp_path: Path):
    dataset = write_dataset(pa.table({"a": range(1000)}), tmp_path)
    fragment = dataset.get_fragments()[0]
    filt = "a % 3 == 0"

    # A filtered scan emits uneven, sub-batch_size batches by default.
    loose = [b.num_rows for b in fragment.to_batches(batch_size=100, filter=filt)]
    assert any(n < 100 for n in loose[:-1])

    # strict_batch_size coalesces to exactly batch_size (except the last batch).
    strict = [
        b.num_rows
        for b in fragment.to_batches(
            batch_size=100, filter=filt, strict_batch_size=True
        )
    ]
    assert all(n == 100 for n in strict[:-1])
    assert sum(strict) == sum(loose)


def test_fragment_scanner_batch_size_bytes(tmp_path: Path):
    # A small byte budget over wide rows forces many more batches than the
    # default, without changing the results.
    dataset = write_dataset(pa.table({"s": ["x" * 1024] * 2000}), tmp_path)
    fragment = dataset.get_fragments()[0]

    default_batches = list(fragment.to_batches())
    small_budget = list(fragment.to_batches(batch_size_bytes=64 * 1024))
    assert len(small_budget) > len(default_batches)
    assert pa.Table.from_batches(small_budget) == fragment.to_table()


def test_fragment_scanner_scan_stats_callback(tmp_path: Path):
    dataset = write_dataset(
        pa.table({"a": range(200)}), tmp_path, max_rows_per_file=100
    )
    fragments = dataset.get_fragments()
    assert len(fragments) == 2

    calls = []

    def scan_stats_callback(stats: lance.ScanStatistics):
        calls.append(stats)

    result = fragments[0].scanner(scan_stats_callback=scan_stats_callback).to_table()
    assert result.num_rows == 100
    assert len(calls) == 1, "Callback should have been called exactly once"
    assert calls[0].bytes_read > 0, "Expected some bytes read"
    assert calls[0].iops > 0, "Expected some I/O operations"


@pytest.mark.parametrize("enable_stable_row_ids", [False, True])
def test_merge_commits_staged_new_fragments(
    tmp_path: Path, enable_stable_row_ids: bool
):
    # Regression test for https://github.com/lance-format/lance/issues/7702: a
    # Merge that introduces staged fragments must assign fresh fragment ids
    # and, on stable row id datasets, row ids at commit time.
    tab = pa.table({"id": [1, 2, 3, 4], "v": [10, 20, 30, 40]})
    ds = write_dataset(
        tab,
        tmp_path,
        max_rows_per_file=2,
        enable_stable_row_ids=enable_stable_row_ids,
    )
    new_frags = write_fragments(pa.table({"id": [5, 6], "v": [50, 60]}), tmp_path)
    assert all(f.id == 0 for f in new_frags)

    if enable_stable_row_ids:
        pre = ds.to_table(with_row_id=True)
        pre_row_ids = dict(zip(pre["id"].to_pylist(), pre["_rowid"].to_pylist()))

    all_frags = [f.metadata for f in ds.get_fragments()] + list(new_frags)
    merge = lance.LanceOperation.Merge(all_frags, ds.lance_schema)
    ds = lance.LanceDataset.commit(tmp_path, merge, read_version=ds.version)

    frag_ids = [f.fragment_id for f in ds.get_fragments()]
    assert frag_ids == [0, 1, 2]
    table = ds.to_table(with_row_id=True)
    assert sorted(table["id"].to_pylist()) == [1, 2, 3, 4, 5, 6]
    row_ids = table["_rowid"].to_pylist()
    assert len(set(row_ids)) == 6
    if enable_stable_row_ids:
        assert sorted(row_ids) == list(range(6))
        assert all(f.metadata.row_id_meta is not None for f in ds.get_fragments())
        # Pre-existing rows keep their exact row ids through the merge.
        post_row_ids = dict(zip(table["id"].to_pylist(), row_ids))
        assert {i: post_row_ids[i] for i in pre_row_ids} == pre_row_ids


def test_fragment_update_columns_streams_pyarrow_dataset(tmp_path: Path):
    import pyarrow.dataset as ds
    import pyarrow.parquet as pq

    table = pa.table(
        {
            "id": list(range(16)),
            "payload": [bytes([i % 251]) * 1024 for i in range(16)],
        }
    )
    dataset_uri = tmp_path / "ds_stream_update"
    dataset = lance.write_dataset(table, dataset_uri)
    dataset.delete("id IN (1, 5, 11)")

    # Write a Parquet dataset and feed it as a pyarrow.dataset.Dataset into
    # update_columns.
    update_pq = tmp_path / "update.parquet"
    pq.write_table(
        pa.table(
            {
                "id": [0, 4, 8, 12],
                "payload": [b"U" * 1024 for _ in range(4)],
            }
        ),
        update_pq,
    )
    pa_ds = ds.dataset(update_pq, format="parquet")

    fragment = dataset.get_fragment(0)
    updated_meta, fields_modified, matched_offsets = fragment.update_columns(
        pa_ds, left_on="id", with_offsets=True
    )
    op = LanceOperation.Update(
        updated_fragments=[updated_meta],
        fields_modified=fields_modified,
        update_mode="rewrite_columns",
        updated_fragment_offsets={updated_meta.id: matched_offsets},
    )
    dataset = lance.LanceDataset.commit(
        str(dataset_uri), op, read_version=dataset.version
    )
    res = dataset.to_table(columns=["id", "payload"]).sort_by("id")
    by_id = dict(zip(res["id"].to_pylist(), res["payload"].to_pylist()))
    assert len(by_id) == 13
    for row_id in [0, 4, 8, 12]:
        assert by_id[row_id] == b"U" * 1024
    assert by_id[2] == bytes([2]) * 1024

    # Also feed a pyarrow.dataset.Dataset into update_columns_from_stream with
    # deletions.
    live_rows = dataset.get_fragment(0).to_table(columns=["id"], with_row_address=True)
    stream_pq = tmp_path / "aligned_update.parquet"
    pq.write_table(
        pa.table(
            {
                "_rowaddr": live_rows["_rowaddr"],
                "payload": [
                    bytes([(rid + 7) % 251]) * 1024
                    for rid in live_rows["id"].to_pylist()
                ],
            }
        ),
        stream_pq,
    )
    stream_ds = ds.dataset(stream_pq, format="parquet")
    updated_meta2, fields_modified2, matched_offsets2 = dataset.get_fragment(
        0
    ).update_columns_from_stream(stream_ds, with_offsets=True)
    op2 = LanceOperation.Update(
        updated_fragments=[updated_meta2],
        fields_modified=fields_modified2,
        update_mode="rewrite_columns",
        updated_fragment_offsets={updated_meta2.id: matched_offsets2},
    )
    dataset = lance.LanceDataset.commit(
        str(dataset_uri), op2, read_version=dataset.version
    )
    res2 = dataset.to_table(columns=["id", "payload"]).sort_by("id")
    by_id2 = dict(zip(res2["id"].to_pylist(), res2["payload"].to_pylist()))
    assert len(by_id2) == 13
    for rid, val in by_id2.items():
        assert val == bytes([(rid + 7) % 251]) * 1024
