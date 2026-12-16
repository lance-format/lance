#!/usr/bin/env python3
"""
Usage: python ci/review_stats.py

Counts code reviews by contributors in the last 30 days.
Users without write permission are marked with an asterisk (*).
"""

import json
import subprocess
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

REPO = "lance-format/lance"
CACHE_DIR = Path.home() / ".cache" / "lance"
CACHE_FILE = CACHE_DIR / "review_stats_cache.json"


def load_cache() -> dict:
    """Load cached data."""
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def save_cache(cache: dict) -> None:
    """Save data to cache."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=2)
    except OSError as e:
        print(f"Warning: Could not save cache: {e}", file=sys.stderr)


def get_prs_last_30_days() -> list[int]:
    """Get all merged PRs in the reporting window, including the cutoff day."""
    today = datetime.now(timezone.utc).date()
    print("Fetching PRs from the last 30 days...", file=sys.stderr)
    return _merged_prs(today - timedelta(days=30), today)


def _merged_prs(start: date, end: date) -> list[int]:
    """Split inclusive date ranges before hitting GitHub Search's 1,000 results."""
    query = f"repo:{REPO} is:pr is:merged merged:{start}..{end}"
    numbers = []
    per_page = 100
    for page in range(1, 11):
        result = subprocess.run(
            [
                "gh",
                "api",
                "search/issues",
                "-X",
                "GET",
                "-f",
                f"q={query}",
                "-f",
                f"per_page={per_page}",
                "-f",
                f"page={page}",
                "-f",
                "sort=created",
                "-f",
                "order=asc",
                "--jq",
                "{total_count, incomplete_results, numbers: [.items[].number]}",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"Could not fetch merged PRs on page {page}: {result.stderr.strip()}"
            )
        data = json.loads(result.stdout)
        if data["incomplete_results"]:
            raise SystemExit(f"Incomplete GitHub search for {start}..{end}")
        total = data["total_count"]
        if total > 1000:
            if start == end:
                raise SystemExit(f"Over 1,000 merged PRs on {start}")
            mid = start + (end - start) // 2
            numbers = _merged_prs(start, mid) + _merged_prs(
                mid + timedelta(days=1), end
            )
            break

        numbers.extend(data["numbers"])
        if page * per_page >= total:
            break
    if len(numbers) != total or len(set(numbers)) != total:
        raise SystemExit(f"Inconsistent GitHub search for {start}..{end}")
    return numbers


def get_reviews_for_pr(pr_number: int) -> list[str]:
    """Get list of reviewer usernames for a PR."""
    result = subprocess.run(
        [
            "gh",
            "api",
            f"repos/{REPO}/pulls/{pr_number}/reviews",
            "--paginate",
            "--jq",
            ".[].user.login",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"Could not fetch all reviews for PR #{pr_number}: {result.stderr.strip()}"
        )

    return [u for u in result.stdout.strip().split("\n") if u]


def get_collaborators_with_write() -> set[str]:
    """Get set of GitHub usernames with write permission."""
    result = subprocess.run(
        [
            "gh",
            "api",
            f"repos/{REPO}/collaborators",
            "--paginate",
            "--jq",
            ".[] | select(.permissions.push == true or .permissions.admin == true or .permissions.maintain == true) | .login",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"Could not fetch collaborators: {result.stderr.strip()}")

    return {line.lower() for line in result.stdout.splitlines() if line}


def main():
    cache = load_cache()

    # Get PRs from the last 30 days
    pr_numbers = get_prs_last_30_days()
    print(f"Found {len(pr_numbers)} merged PRs", file=sys.stderr)

    # Get reviews for each PR
    print("Fetching reviews...", file=sys.stderr)
    review_counts: dict[str, int] = defaultdict(int)
    cached_prs = cache.get("pr_reviews", {})
    if not cache.get("reviews_paginated"):
        # Old entries may be a single full page or a failed request saved as [].
        cached_prs = {
            key: users for key, users in cached_prs.items() if 0 < len(users) < 30
        }
    uncached_count = 0

    for i, pr_num in enumerate(pr_numbers):
        pr_key = str(pr_num)
        if pr_key in cached_prs:
            reviewers = cached_prs[pr_key]
        else:
            reviewers = get_reviews_for_pr(pr_num)
            cached_prs[pr_key] = reviewers
            uncached_count += 1

        for reviewer in reviewers:
            review_counts[reviewer.lower()] += 1

        if (i + 1) % 50 == 0:
            print(f"  Processed {i + 1}/{len(pr_numbers)} PRs...", file=sys.stderr)

    cache["pr_reviews"] = cached_prs
    cache["reviews_paginated"] = True
    save_cache(cache)

    if uncached_count > 0:
        print(
            f"  Fetched {uncached_count} PRs via API, {len(pr_numbers) - uncached_count} from cache",
            file=sys.stderr,
        )

    # Get collaborators with write permission
    print("Fetching repository collaborators...", file=sys.stderr)
    write_collaborators = get_collaborators_with_write()
    print(
        f"Found {len(write_collaborators)} collaborators with write access",
        file=sys.stderr,
    )

    # Build results list
    reviewers = []
    for username, count in review_counts.items():
        has_write = username in write_collaborators
        reviewers.append(
            {
                "username": username,
                "reviews": count,
                "has_write": has_write,
            }
        )

    # Sort by review count descending
    reviewers.sort(key=lambda x: x["reviews"], reverse=True)

    # Print results
    print("\nCode reviews by contributor (sorted by review count):\n")
    print("* = no write permission\n")
    print(f"{'Reviews':<10} {'Username':<30}")
    print("-" * 40)
    for reviewer in reviewers:
        marker = "" if reviewer["has_write"] else "*"
        print(f"{reviewer['reviews']:<10} {reviewer['username']:<30} {marker}")

    total_with_write = sum(1 for r in reviewers if r["has_write"])
    total_without_write = len(reviewers) - total_with_write
    print(
        f"\nTotal: {len(reviewers)} reviewers ({total_with_write} with write access, {total_without_write} without)"
    )


if __name__ == "__main__":
    main()
