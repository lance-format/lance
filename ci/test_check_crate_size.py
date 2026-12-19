"""Unit tests for the crate lib-test size feedback.

Run with: pytest ci/test_check_crate_size.py
"""

import subprocess

from check_crate_size import CrateGrowth, compare, main, notice, render_summary


def sizes(prod=0, test_inline=0, test_files=0, integration=0, benches=0):
    return {
        "prod": prod,
        "test_inline": test_inline,
        "test_files": test_files,
        "integration": integration,
        "benches": benches,
    }


def test_compare_ignores_integration_and_benches():
    before = {"a": sizes(prod=100), "b": sizes(prod=100), "gone": sizes(prod=5)}
    after = {
        "a": sizes(prod=100, integration=999, benches=999),
        "b": sizes(prod=150, test_files=50),
        "new": sizes(prod=10),
    }
    assert [(g.crate, g.delta) for g in compare(before, after)] == [
        ("b", 100),
        ("new", 10),
        ("gone", -5),
    ]


def test_notice_estimates_lance_check_time():
    growth = CrateGrowth(
        "lance",
        sizes(prod=10_000_000, test_inline=10_000_000, test_files=10_000_000),
        sizes(prod=10_100_000, test_inline=10_400_000, test_files=10_500_000),
    )
    message = notice(growth)
    assert "by +1,000 KB (+3.3%)" in message
    assert "+100 KB production code, +900 KB unit tests" in message
    assert "roughly 4.3 s" in message
    assert "put them in that crate" in message


def test_notice_without_test_growth_or_estimate():
    message = notice(CrateGrowth("lance-io", sizes(prod=100_000), sizes(prod=200_000)))
    assert "roughly" not in message
    assert "that crate" not in message


def test_summary_hides_small_changes():
    growths = [
        CrateGrowth("big", sizes(prod=0), sizes(prod=20_000)),
        CrateGrowth("small", sizes(prod=0), sizes(prod=5_000)),
    ]
    summary = render_summary(growths)
    assert "`big`" in summary
    assert "`small`" not in summary
    assert "No crate" in render_summary([])


def test_main_never_fails(tmp_path, monkeypatch, capsys):
    def git(*args):
        subprocess.run(["git", "-C", tmp_path, *args], check=True, capture_output=True)

    def commit(content):
        path = tmp_path / "rust/a/src/lib.rs"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        git("add", "-A")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")

    git("init", "-q", "-b", "main")
    commit("fn a() {}\n")
    git("switch", "-q", "-c", "pr")
    commit("fn a() {}\n#[cfg(test)]\nmod tests {\n" + "    fn t() {}\n" * 100 + "}\n")

    monkeypatch.chdir(tmp_path)
    summary = tmp_path / "summary.md"
    assert (
        main(["main", "HEAD", "--notice-bytes", "1000", "--summary", str(summary)]) == 0
    )
    out = capsys.readouterr().out
    assert out.count("::notice title=Larger a lib-test unit::") == 1
    assert main(["main", "HEAD", "--notice-bytes", "100000"]) == 0
    assert "::notice" not in capsys.readouterr().out
