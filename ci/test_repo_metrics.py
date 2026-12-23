"""Unit tests for the repo-health metrics collectors.

Run with: pytest ci/test_repo_metrics.py
"""

import json
import subprocess

import pytest
from repo_metrics import (
    SourceScanner,
    child_module_dir,
    crate_of,
    daily_points,
    job_durations,
    merge_records,
    scan_blob,
    nextest_times,
    unit_times,
)
from rustc_timing_wrapper import unit_kind


@pytest.mark.parametrize(
    "src, inline, paths, path_attrs",
    [
        pytest.param("fn a() {}\n", 0, (), (), id="no_tests"),
        pytest.param("fn a() {}\n#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n",
                     len("#[cfg(test)]\nmod tests {\n    fn t() {}\n}"), ("tests",), (), id="inline"),
        pytest.param('#[cfg(test)] mod t { const S: &str = "}"; const C: char = \'}\'; }',
                     len('#[cfg(test)] mod t { const S: &str = "}"; const C: char = \'}\'; }'), ("t",), (),
                     id="braces_in_literals"),
        pytest.param('#[cfg(test)] mod t { // }\n const R: &str = r#"}"#; /* } */ }',
                     len('#[cfg(test)] mod t { // }\n const R: &str = r#"}"#; /* } */ }'), ("t",), (),
                     id="braces_in_comments_and_raw_strings"),
        pytest.param("#[cfg(test)] mod t { fn f<'a>(x: &'a str) {} }",
                     len("#[cfg(test)] mod t { fn f<'a>(x: &'a str) {} }"), ("t",), (), id="lifetimes"),
        pytest.param("#[cfg(test)]\nmod tests;\n", 0, ("tests",), (), id="out_of_line"),
        pytest.param('#[cfg(all(feature = "aws", test))]\nmod s3_test;\n', 0, ("s3_test",), (), id="cfg_all"),
        pytest.param("#[cfg(all(not(test), unix))]\nmod real;\n", 0, (), (), id="cfg_not_test"),
        pytest.param('#[cfg(test)]\n#[path = "x_tests.rs"]\nmod x_tests;\n', 0, (), ("x_tests.rs",), id="path_attr"),
        pytest.param("#[cfg(test)]\npub(crate) mod test_util;\n", 0, ("test_util",), (), id="pub_crate"),
        pytest.param("mod tests;\n", 0, (), (), id="not_cfg_test"),
    ],
)  # fmt: skip
def test_scan_blob(src, inline, paths, path_attrs):
    scan = scan_blob(src.encode())
    assert (scan.inline_test_bytes, scan.test_mod_paths, scan.test_mod_path_attrs) == (
        inline,
        paths,
        path_attrs,
    )


@pytest.mark.parametrize(
    "path, expected",
    [
        ("rust/lance/src/lib.rs", "rust/lance/src"),
        ("rust/lance/src/index/mod.rs", "rust/lance/src/index"),
        ("rust/lance/src/index.rs", "rust/lance/src/index"),
    ],
)
def test_child_module_dir(path, expected):
    assert str(child_module_dir(path)) == expected


def test_crate_of():
    assert crate_of("rust/lance-io/src/lib.rs") == ("lance-io", "src/lib.rs")
    assert crate_of("python/src/lib.rs") == ("pylance", "src/lib.rs")
    assert crate_of("java/lance-jni/src/lib.rs") == ("lance-jni", "src/lib.rs")
    assert crate_of("rust/Cargo.toml") is None


def test_source_bytes(tmp_path, monkeypatch):
    inline = "#[cfg(test)]\nmod tests {\n    mod nested;\n}"
    files = {
        "rust/a/src/lib.rs": "pub mod index;\n" + inline + "\n",
        # `mod nested;` inside the inline test module lives under tests/.
        "rust/a/src/tests/nested.rs": "fn n() {}\n",
        "rust/a/src/index.rs": '#[cfg(test)]\nmod util;\n#[cfg(test)]\n#[path = "index_tests.rs"]\nmod t;\n',
        "rust/a/src/index/util.rs": "fn u() {}\n",
        "rust/a/src/index/util/deeper.rs": "fn d() {}\n",
        "rust/a/src/index_tests.rs": "fn t() {}\n",
        "rust/a/src/prod.rs": "fn p() {}\n",
        "rust/a/tests/it.rs": "fn i() {}\n",
        "rust/a/benches/b.rs": "fn b() {}\n",
        "rust/a/README.md": "not rust\n",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def git(*args):
        subprocess.run(["git", "-C", tmp_path, *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    monkeypatch.chdir(tmp_path)

    size = {name: len(content) for name, content in files.items()}
    test_files = sum(
        size[f"rust/a/src/{name}"]
        for name in (
            "tests/nested.rs",
            "index/util.rs",
            "index/util/deeper.rs",
            "index_tests.rs",
        )
    )
    prod = (
        size["rust/a/src/lib.rs"]
        + size["rust/a/src/index.rs"]
        + size["rust/a/src/prod.rs"]
    )
    assert SourceScanner().source_bytes("HEAD") == {
        "a": {
            "prod": prod - len(inline),
            "test_inline": len(inline),
            "test_files": test_files,
            "integration": size["rust/a/tests/it.rs"],
            "benches": size["rust/a/benches/b.rs"],
        }
    }


def test_test_times(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text(
        """<testsuites>
  <testsuite name="lance"><testcase name="a" time="1.5"/><testcase name="b" time="0.5"/></testsuite>
  <testsuite name="lance::integration"><testcase name="c" time="2"/></testsuite>
  <testsuite name="lance-io"><testcase name="d" time="0.25"/></testsuite>
</testsuites>"""
    )
    assert nextest_times(junit) == {
        "lance": {"total_s": 4.0, "max_s": 2.0, "tests": 3},
        "lance-io": {"total_s": 0.25, "max_s": 0.25, "tests": 1},
    }


def test_unit_times(tmp_path):
    log = tmp_path / "units.jsonl"
    records = [
        {"crate": "lance", "unit": "lib-test", "wall_s": 130, "max_rss_mb": 14000},
        {"crate": "lance", "unit": "lib", "wall_s": 1, "max_rss_mb": 900},
        {"crate": "arrow", "unit": "lib", "wall_s": 20, "max_rss_mb": 1000},
        {"crate": "arrow", "unit": "lib", "wall_s": 25, "max_rss_mb": 1100},
        {"crate": "tiny", "unit": "lib", "wall_s": 2, "max_rss_mb": 50},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    # The lance units are kept even when outside the top N.
    assert list(unit_times(log, top=1)) == ["lance lib-test", "lance lib"]
    assert unit_times(log, top=2)["arrow lib"] == {"wall_s": 25, "max_rss_mb": 1100}


def test_job_durations():
    def job(name, conclusion="success"):
        return {
            "name": name,
            "conclusion": conclusion,
            "started_at": "2026-12-18T10:00:00Z",
            "completed_at": "2026-12-18T10:20:00Z",
            "steps": [
                {"name": "Build", "started_at": "2026-12-18T10:00:00Z", "completed_at": "2026-12-18T10:12:00Z"},
                {"name": "Checkout", "started_at": "2026-12-18T10:00:00Z", "completed_at": "2026-12-18T10:00:05Z"},
            ],
        }  # fmt: skip

    jobs = [job("clippy"), job("linux-build", "cancelled"), job("other")]
    assert job_durations(jobs, ["clippy", "linux-build"]) == {
        "clippy": {
            "seconds": 1200.0,
            "conclusion": "success",
            "steps": {"Build": 720.0},
        }
    }


def test_merge_records(tmp_path):
    def write(sha, collector, date, metrics):
        path = tmp_path / sha / f"{collector}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"sha": sha, "date": date, "metrics": metrics}))

    write("bbb", "source", "2026-12-02T00:00:00Z", {"x": 1})
    write("bbb", "ci", "2026-12-02T00:00:00Z", {"y": 2})
    write("aaa", "source", "2026-12-03T00:00:00Z", {"x": 3})
    assert merge_records(tmp_path) == [
        {
            "sha": "bbb",
            "date": "2026-12-02T00:00:00Z",
            "ci": {"y": 2},
            "source": {"x": 1},
        },
        {"sha": "aaa", "date": "2026-12-03T00:00:00Z", "source": {"x": 3}},
    ]


def test_daily_points():
    commits = [
        {"sha": "a", "date": "2026-12-01T09:00:00Z", "source": 1, "ci": 1},
        # 23:30 -08:00 is the next UTC day.
        {"sha": "b", "date": "2026-12-01T23:30:00-08:00", "source": 2},
        {"sha": "c", "date": "2026-12-02T10:00:00Z", "source": 3, "units": 3},
    ]
    assert daily_points(commits) == [
        {"sha": "a", "date": "2026-12-01T12:00:00Z", "source": 1, "ci": 1},
        {"sha": "c", "date": "2026-12-02T12:00:00Z", "source": 3, "units": 3},
    ]


@pytest.mark.parametrize(
    "args, expected",
    [
        (
            ["--crate-name", "lance", "--crate-type", "lib", "rust/lance/src/lib.rs"],
            "lib",
        ),
        (["--crate-name", "lance", "--test", "rust/lance/src/lib.rs"], "lib-test"),
        (["--crate-name", "scan", "--test", "rust/lance/tests/scan.rs"], "test:scan"),
        (["--crate-name", "lance", "--crate-type", "bin", "src/main.rs"], "bin:lance"),
        (
            ["--crate-name", "build_script_build", "--crate-type", "bin", "build.rs"],
            "build-script",
        ),
    ],
)
def test_unit_kind(args, expected):
    assert unit_kind(args) == expected
