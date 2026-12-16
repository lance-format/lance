"""Unit tests for ci/new_contributors.py."""

from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import new_contributors as report


def test_counts_each_email_once_per_commit():
    commits = [
        {
            "hash": "abc",
            "author_name": "Alice",
            "author_email": "Alice@example.com",
            "body": (
                "Co-authored-by: Alice <alice@example.com>\n"
                "Co-authored-by: Bob <bob@example.com>\n"
                "Co-authored-by: Bob <BOB@example.com>"
            ),
        },
        {
            "hash": "def",
            "author_name": "Bob",
            "author_email": "bob@example.com",
            "body": "Co-authored-by: Carol <carol@example.com>",
        },
    ]
    output = StringIO()
    with (
        patch.object(report, "get_commits_last_year", return_value=commits),
        patch.object(report, "load_username_cache", return_value={}),
        patch.object(report, "save_username_cache"),
        patch.object(report, "resolve_usernames_via_api", return_value={}),
        patch.object(report, "get_collaborators_with_write", return_value=set()),
        redirect_stdout(output),
    ):
        report.main()

    counts = {
        line.split()[-1]: int(line.split()[0])
        for line in output.getvalue().splitlines()
        if line.endswith("@example.com")
    }
    assert counts == {
        "alice@example.com": 1,
        "bob@example.com": 2,
        "carol@example.com": 1,
    }
