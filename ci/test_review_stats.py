"""Regression tests for the contributor review report."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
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
    page = "".join(f"{number}\n" for number in range(1, 101))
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
            CompletedProcess([], 0, page, ""),
            CompletedProcess([], 1, "", "timeout"),
        ]
        report.main()
    save.assert_not_called()
