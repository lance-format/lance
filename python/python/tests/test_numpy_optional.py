# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""numpy is an optional dependency: lance must import and work without it."""

import subprocess
import sys
import textwrap

import pytest


def _run_without_numpy(code: str) -> subprocess.CompletedProcess:
    # Hide numpy from both `import` and `find_spec`, then run the snippet in a
    # fresh interpreter.
    guard = textwrap.dedent(
        """
        import sys

        class _BlockNumpy:
            def find_spec(self, name, path=None, target=None):
                if name == "numpy" or name.startswith("numpy."):
                    raise ModuleNotFoundError("No module named 'numpy'")
                return None

        sys.meta_path.insert(0, _BlockNumpy())
        """
    )
    return subprocess.run(
        [sys.executable, "-c", guard + code],
        capture_output=True,
        text=True,
    )


def test_import_lance_without_numpy():
    result = _run_without_numpy(
        textwrap.dedent(
            """
            import lance  # noqa: F401
            from lance.dependencies import _NUMPY_AVAILABLE
            assert _NUMPY_AVAILABLE is False
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_round_trip_without_numpy(tmp_path):
    # Write, read, take and vector search must all work with numpy blocked.
    uri = str(tmp_path / "ds.lance")
    result = _run_without_numpy(
        textwrap.dedent(
            f"""
            import pyarrow as pa
            import lance

            vec = pa.FixedSizeListArray.from_arrays(
                pa.array([0.0, 0.0, 1.0, 1.0, 5.0, 5.0], type=pa.float32()), 2
            )
            table = pa.table({{"id": [0, 1, 2], "vec": vec}})
            lance.write_dataset(table, {uri!r})
            ds = lance.dataset({uri!r})

            assert ds.to_table().num_rows == 3
            assert ds.take([0, 2]).column("id").to_pylist() == [0, 2]
            assert ds.scanner().take([1]).column("id").to_pylist() == [1]
            assert ds.scanner().take(pa.array([0, 2]))["id"].to_pylist() == [0, 2]

            hits = ds.to_table(nearest={{"column": "vec", "q": [1.0, 1.0], "k": 1}})
            assert hits.column("id").to_pylist() == [1]
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_add_columns_without_numpy(tmp_path):
    uri = str(tmp_path / "ds.lance")
    result = _run_without_numpy(
        textwrap.dedent(
            f"""
            import pyarrow as pa
            import lance

            ds = lance.write_dataset(pa.table({{"a": [1, 2]}}), {uri!r})

            def as_table(name):
                def transform(batch):
                    return pa.RecordBatch.from_arrays([batch["a"]], names=[name])

                return transform

            ds.add_columns({{"sql": "a + 1"}})
            ds.add_columns(as_table("inferred"), read_columns=["a"])
            schema = pa.schema([("declared", pa.int64())])
            ds.add_columns(lance.batch_udf(output_schema=schema)(as_table("declared")))
            ds.add_columns(pa.table({{"reader": [5, 6]}}).to_reader())
            row = {{"a": 2, "sql": 3, "inferred": 2, "declared": 2, "reader": 6}}
            assert ds.to_table().to_pylist()[1] == row

            fragment = ds.get_fragments()[0]
            _, schema = fragment.merge_columns(as_table("merged"), columns=["a"])
            assert "merged" in schema.to_pyarrow().names
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


@pytest.mark.parametrize(
    "source",
    [
        '[{"x": 2}]',
        '[{"x": 2.0}]',
        '{"x": [2]}',
        '{"x": [2.0]}',
        '{"x": iter([2.0])}',
    ],
)
def test_write_integer_schema_without_numpy(tmp_path, source):
    # The check for fractions looks for NumPy values, which cannot exist here.
    uri = str(tmp_path / "ds.lance")
    result = _run_without_numpy(
        textwrap.dedent(
            f"""
            import pyarrow as pa
            import lance

            schema = pa.schema([("x", pa.int64())])
            ds = lance.write_dataset({source}, {uri!r}, schema=schema)
            assert ds.to_table().to_pylist() == [{{"x": 2}}]

            try:
                lance.write_dataset([{{"x": 1.5}}], {uri!r}, schema=schema)
            except ValueError as error:
                assert "would drop the fraction" in str(error)
            else:
                raise AssertionError("the fraction was not refused")
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
