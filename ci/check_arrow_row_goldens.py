#!/usr/bin/env python3
"""Compare the mirrored Arrow row version 1 case tables in the workspace."""

import sys
from difflib import unified_diff
from pathlib import Path
from textwrap import dedent

ARROW_ORDERING = Path("rust/lance/tests/arrow_ordering.rs")
CODEC = Path("rust/lance-index/src/scalar/btree/arrow_row.rs")


def golden_cases(path, test_name):
    """Read the rstest attributes above a named golden test."""
    source = path.read_text(encoding="utf-8")
    before_test, signature, _ = source.partition(f"fn {test_name}(")
    _, rstest, cases = before_test.rpartition("#[rstest]")
    if not signature or not rstest or not cases.lstrip().startswith("#[case::"):
        raise ValueError(f"{path}: cannot find the golden cases for {test_name}")
    return (dedent(cases).strip() + "\n").splitlines(keepends=True)


def main():
    try:
        ordering = golden_cases(ARROW_ORDERING, "row_converter_bytes_match_baseline")
        codec = golden_cases(CODEC, "golden_bytes_match_arrow_row_v1")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    if ordering == codec:
        return 0
    print(
        "Arrow row version 1 golden cases must match (btree.md, Encoding Stability).",
        file=sys.stderr,
    )
    sys.stderr.writelines(
        unified_diff(ordering, codec, str(ARROW_ORDERING), str(CODEC))
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
