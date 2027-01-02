"""Unit tests for the .proto multi-line comment style check.

Run with: pytest ci/test_check_proto_comments.py
"""

import pytest

from check_proto_comments import rewrite

HEADER = "// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright The Lance Authors\n"


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(HEADER, id="license_header"),
        pytest.param("// A single line comment.\nmessage M {}\n", id="single_line"),
        pytest.param("/// A single doc comment.\nmessage M {}\n", id="single_doc_line"),
        pytest.param(
            "message M {\n  int32 a = 1; // Trailing.\n  int32 b = 2; // Also trailing.\n}\n",
            id="trailing",
        ),
        pytest.param(
            "/* Already a block\n * comment.\n */\nmessage M {}\n", id="already_block"
        ),
    ],
)
def test_leaves_compliant_comments_alone(source):
    assert rewrite(source) == source


def test_rewrites_multi_line_run_as_block():
    source = "// First line.\n// Second line.\nmessage M {}\n"
    assert rewrite(source) == "/* First line.\n * Second line.\n */\nmessage M {}\n"


def test_preserves_content_columns_and_indent():
    source = "message M {\n  // Offsets are laid out as:\n  //   i == 0: 0\n  //   i >  0: prev\n  int32 a = 1;\n}\n"
    assert rewrite(source) == (
        "message M {\n  /* Offsets are laid out as:\n   *   i == 0: 0\n   *   i >  0: prev\n   */\n  int32 a = 1;\n}\n"
    )


def test_blank_comment_lines_carry_no_trailing_whitespace():
    source = "// First paragraph.\n//\n// Second paragraph.\nmessage M {}\n"
    assert (
        rewrite(source)
        == "/* First paragraph.\n *\n * Second paragraph.\n */\nmessage M {}\n"
    )


def test_rewrites_doc_comment_run():
    source = "/// First line.\n/// Second line.\nmessage M {}\n"
    assert rewrite(source) == "/* First line.\n * Second line.\n */\nmessage M {}\n"


def test_splits_runs_at_differing_indent():
    source = "// Outer.\n// Outer continued.\nmessage M {\n  // Inner.\n  // Inner continued.\n  int32 a = 1;\n}\n"
    assert rewrite(source) == (
        "/* Outer.\n * Outer continued.\n */\nmessage M {\n  /* Inner.\n   * Inner continued.\n   */\n  int32 a = 1;\n}\n"
    )


def test_keeps_license_header_when_file_starts_with_it():
    source = HEADER + "\n// Doc line one.\n// Doc line two.\nmessage M {}\n"
    assert (
        rewrite(source)
        == HEADER + "\n/* Doc line one.\n * Doc line two.\n */\nmessage M {}\n"
    )


def test_is_idempotent():
    once = rewrite("// First line.\n// Second line.\nmessage M {}\n")
    assert rewrite(once) == once


def test_converts_a_comment_run_that_abuts_the_license_header():
    source = HEADER + "// Doc line one.\n// Doc line two.\nmessage M {}\n"
    assert (
        rewrite(source)
        == HEADER + "/* Doc line one.\n * Doc line two.\n */\nmessage M {}\n"
    )


def test_keeps_examples_inside_blocks_and_fixes_following_run():
    example = 'option java_package = "example"; /* Example:\n// foo\n// bar\n */\n'
    source = example + "// Real\n// docs\nmessage M {}\n"
    fixed = example + "/* Real\n * docs\n */\nmessage M {}\n"
    assert rewrite(source) == fixed
    assert rewrite(fixed) == fixed


def test_ignores_block_markers_in_strings_and_line_comments():
    prefix = (
        'option (example) = "escaped \\" /*";\n'
        "option (example) = '/*';\n"
        "message A {} // This is not a block /*\n"
    )
    assert rewrite(prefix + "// One\n// Two\n") == prefix + "/* One\n * Two\n */\n"


def test_requires_manual_edit_for_unsafe_block_body(tmp_path, capsys):
    from check_proto_comments import main

    for marker in ("**/*.json", "dir/*", "// divider"):
        source = f"// Example\n//{marker}\nmessage M {{}}\n"
        path = tmp_path / "test.proto"
        path.write_text(source + "// Real\n// docs\nmessage Other {}\n")
        assert main(["--fix", str(path)]) == 1
        assert path.read_text() == source + "/* Real\n * docs\n */\nmessage Other {}\n"
        captured = capsys.readouterr()
        assert "manual" in captured.err
        assert "rewrote 1" in captured.out


def test_file_proto_declares_sorted_map_logical_type():
    from pathlib import Path

    from check_proto_comments import violations

    path = Path(__file__).resolve().parents[1] / "protos" / "file.proto"
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if "Logical type of the field" in line)
    end = next(i for i, line in enumerate(lines) if "string logical_type = 5" in line)
    block = "\n".join(lines[start:end])
    assert '"map:sorted"' in block
    assert "only in file version 2.3 or later" in block
    assert list(violations(lines)) == []
