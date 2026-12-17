"""Regression tests for the contributor review report."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from io import StringIO
import json
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

import new_contributors
import review_stats as report


def test_review_cache_refreshes_truncated_entries_once():
    cache = {"pr_reviews": {"1": ["alice"] * 30, "2": ["bob"]}}
    output = StringIO()
    with (
        patch.object(report, "load_cache", return_value=cache),
        patch.object(report, "save_cache"),
        patch.object(report, "get_prs_last_30_days", return_value=[1, 2, 3]),
        patch.object(report, "get_collaborators_with_write", return_value=set()),
        patch.object(report.subprocess, "run") as api,
        redirect_stdout(output),
        redirect_stderr(StringIO()),
    ):
        api.side_effect = [
            CompletedProcess([], 0, "alice\n" * 30 + "carol\n"),
            CompletedProcess([], 0, "bob\n" * 30),
        ]
        report.main()
        report.main()

    assert api.call_count == 2
    assert all("--paginate" in call.args[0] for call in api.call_args_list)
    assert cache["pr_reviews"]["1"][-1] == "carol"
    assert cache["pr_reviews"]["2"] == ["bob"]
    assert output.getvalue().count("carol") == 2


def test_partial_review_response_is_not_cached():
    cache = {}
    with (
        patch.object(report, "load_cache", return_value=cache),
        patch.object(report, "save_cache") as save,
        patch.object(report, "get_prs_last_30_days", return_value=[5]),
        patch.object(report, "get_collaborators_with_write", return_value=set()),
        patch.object(report.subprocess, "run") as api,
        redirect_stdout(StringIO()),
        redirect_stderr(StringIO()),
    ):
        api.return_value = CompletedProcess([], 1, "alice\n" * 30, "timeout")
        try:
            report.main()
        except SystemExit as error:
            assert "5" in str(error)
        else:
            raise AssertionError("report silently accepted a failed page")
    save.assert_not_called()
    assert not cache.get("pr_reviews")


@pytest.mark.parametrize("module", [new_contributors, report])
def test_failed_collaborator_lookup_is_not_an_empty_list(module):
    partial = CompletedProcess([], 1, "Alice\n", "timeout")
    with (
        patch.object(module.subprocess, "run", return_value=partial),
        pytest.raises(SystemExit, match="timeout"),
    ):
        module.get_collaborators_with_write()


def test_failed_second_search_page_stops_the_review_report():
    with (
        patch.object(report, "load_cache", return_value={}),
        patch.object(report, "save_cache") as save,
        patch.object(report.subprocess, "run") as api,
        patch.object(report, "get_reviews_for_pr", return_value=[]),
        patch.object(report, "get_collaborators_with_write", return_value=set()),
        redirect_stderr(StringIO()),
        pytest.raises(SystemExit, match="page 2.*timeout"),
    ):
        api.side_effect = [
            _page(101, range(1, 101)),
            CompletedProcess([], 1, "", "timeout"),
        ]
        report.main()
    save.assert_not_called()


def _page(total, numbers, *, incomplete=False):
    data = {
        "total_count": total,
        "incomplete_results": incomplete,
        "numbers": list(numbers),
    }
    return CompletedProcess([], 0, json.dumps(data), "")


def test_search_partitions_large_ranges_without_gaps_or_overlap():
    def search(cmd, **kwargs):
        query = next(arg for arg in cmd if arg.startswith("q="))
        dates = query.split("merged:")[-1]
        page = int(next(arg for arg in cmd if arg.startswith("page=")).split("=")[1])
        assert 1 <= page <= 10
        numbers = {
            "2026-11-14..2026-12-14": range(1185),
            "2026-11-14..2026-11-29": range(1000),
            "2026-11-30..2026-12-14": range(1000, 1185),
        }[dates]
        return _page(len(numbers), numbers[(page - 1) * 100 : page * 100])

    with patch.object(report.subprocess, "run", side_effect=search) as api:
        assert report._merged_prs(date(2026, 11, 14), date(2026, 12, 14)) == list(
            range(1185)
        )
    assert api.call_count == 13


@pytest.mark.parametrize(
    "page, message",
    [
        (_page(1001, []), "Over 1,000"),
        (_page(1, [], incomplete=True), "Incomplete"),
        (_page(2, [1, 1]), "Inconsistent"),
        (_page(2, [1]), "Inconsistent"),
    ],
)
def test_search_rejects_incomplete_results(page, message):
    day = date(2026, 12, 14)
    with patch.object(report.subprocess, "run", return_value=page):
        with pytest.raises(SystemExit, match=message):
            report._merged_prs(day, day)


def test_search_rejects_disagreement_between_parent_and_child_counts():
    pages = [_page(1001, range(100)), _page(1, [1]), _page(1, [2])]
    with patch.object(report.subprocess, "run", side_effect=pages):
        with pytest.raises(SystemExit, match="Inconsistent"):
            report._merged_prs(date(2026, 12, 13), date(2026, 12, 14))
