# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""pandas is an optional dependency: lance.arrow must import without it."""

import subprocess
import sys
import textwrap


def _run_without_pandas(code: str) -> subprocess.CompletedProcess:
    # A meta-path finder makes "pandas" unresolvable in a fresh interpreter
    # without touching site-packages, so concurrent test workers keep their own
    # pandas.
    guard = textwrap.dedent(
        """
        import sys

        class _BlockPandas:
            def find_spec(self, name, path=None, target=None):
                if name == "pandas" or name.startswith("pandas."):
                    raise ModuleNotFoundError("No module named 'pandas'")
                return None

        sys.meta_path.insert(0, _BlockPandas())
        """
    )
    return subprocess.run(
        [sys.executable, "-c", guard + code],
        capture_output=True,
        text=True,
    )


def test_import_lance_arrow_without_pandas():
    result = _run_without_pandas(
        textwrap.dedent(
            """
            import lance.arrow
            from lance.arrow import BFloat16
            from lance.dependencies import _PANDAS_AVAILABLE

            assert _PANDAS_AVAILABLE is False
            assert "PandasBFloat16Array" not in lance.arrow.__all__
            assert not hasattr(lance.arrow, "PandasBFloat16Array")

            values = lance.arrow.bfloat16_array([1.0, 2.0]).to_pylist()
            assert values == [BFloat16(1.0), BFloat16(2.0)]
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_bf16_pandas_requires_pandas():
    result = _run_without_pandas(
        textwrap.dedent(
            """
            import lance.arrow

            try:
                lance.arrow.BFloat16Type().to_pandas_dtype()
            except ImportError as err:
                assert "pandas" in str(err), err
            else:
                raise AssertionError("to_pandas_dtype should need pandas")
            print("ok")
            """
        )
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
