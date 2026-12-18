#!/usr/bin/env python3
"""Tell PR authors how a change grows each crate's lib-test compilation unit.

Checking a crate's lib-test unit compiles everything under its `src/`,
production code and unit tests alike, and the `lance` lib-test unit is the
slowest step of a workspace check. This compares each crate's `src/` bytes
between the merge base and head and, when a crate grows by more than the
threshold, emits one notice saying by how much and, for `lance`, roughly how
much check time that costs.

It never fails: the aim is feedback, not a gate. Results are a GitHub
workflow notice per crate over the threshold plus an optional markdown
summary. Only git objects are read.
"""

import argparse
import subprocess
import sys
from dataclasses import dataclass

from repo_metrics import SourceScanner

# From June to December 2026, 2% of commits on main grew a crate's lib-test
# source by 100 KB or more, and 6% by 50 KB or more.
NOTICE_BYTES = 100_000
SUMMARY_BYTES = 10_000
# Measured on 2026-12-18: checking the `lance` lib-test unit took about 130 s
# for 30.4 MB of `src/`. Check time is not linear in bytes, so this is only
# an order-of-magnitude estimate for the notice.
CHECK_SECONDS_PER_MB = {"lance": 130 / 30.4}

LIB_TEST_KINDS = ("prod", "test_inline", "test_files")


@dataclass(frozen=True)
class CrateGrowth:
    crate: str
    before: dict
    after: dict

    def lib_test(self, sizes):
        return sum(sizes.get(kind, 0) for kind in LIB_TEST_KINDS)

    @property
    def delta(self):
        return self.lib_test(self.after) - self.lib_test(self.before)

    def kind_delta(self, kind):
        return self.after.get(kind, 0) - self.before.get(kind, 0)


def compare(before, after):
    """Return a CrateGrowth for every crate whose lib-test source changed."""
    growths = []
    for crate in sorted(before.keys() | after.keys()):
        growth = CrateGrowth(crate, before.get(crate, {}), after.get(crate, {}))
        if growth.delta:
            growths.append(growth)
    return sorted(growths, key=lambda g: -g.delta)


def kb(n):
    return f"{n / 1000:+,.0f} KB"


def notice(growth):
    before = growth.lib_test(growth.before)
    after = growth.lib_test(growth.after)
    percent = f" ({growth.delta / before:+.1%})" if before else ""
    test_delta = growth.kind_delta("test_inline") + growth.kind_delta("test_files")
    message = (
        f"This PR grows the `{growth.crate}` lib-test unit (everything under "
        f"src/) by {kb(growth.delta)}{percent}, to {after / 1e6:,.1f} MB: "
        f"{kb(growth.kind_delta('prod'))} production code, {kb(test_delta)} "
        "unit tests."
    )
    if seconds_per_mb := CHECK_SECONDS_PER_MB.get(growth.crate):
        message += (
            f" That adds roughly {growth.delta / 1e6 * seconds_per_mb:,.1f} s to "
            "every check and clippy run that builds its tests."
        )
    if test_delta > 0:
        message += (
            " If the new tests exercise code that lives in another crate, put "
            "them in that crate."
        )
    return message


def render_summary(growths, summary_bytes=SUMMARY_BYTES):
    shown = [g for g in growths if abs(g.delta) >= summary_bytes]
    lines = ["### Crate lib-test source size", ""]
    if not shown:
        lines.append(
            f"No crate's lib-test source changed by more than "
            f"{summary_bytes / 1000:,.0f} KB."
        )
        return "\n".join(lines) + "\n"
    lines += [
        "| Crate | Change | Production | Unit tests | Size after |",
        "|---|---:|---:|---:|---:|",
    ]
    for g in shown:
        test_delta = g.kind_delta("test_inline") + g.kind_delta("test_files")
        lines.append(
            f"| `{g.crate}` | {kb(g.delta)} | {kb(g.kind_delta('prod'))} | "
            f"{kb(test_delta)} | {g.lib_test(g.after) / 1e6:,.2f} MB |"
        )
    return "\n".join(lines) + "\n"


def escape(value):
    """Escape a workflow command value (https://github.com/actions/toolkit/issues/193)."""
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="base commit the change is compared against")
    parser.add_argument("head", nargs="?", default="HEAD", help="head commit")
    parser.add_argument("--notice-bytes", type=int, default=NOTICE_BYTES)
    parser.add_argument("--summary", help="append a markdown summary to this file")
    args = parser.parse_args(argv)

    merge_base = subprocess.run(
        ["git", "merge-base", args.base, args.head],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    scanner = SourceScanner()
    growths = compare(scanner.source_bytes(merge_base), scanner.source_bytes(args.head))
    for growth in growths:
        if growth.delta >= args.notice_bytes:
            print(
                f"::notice title=Larger {growth.crate} lib-test unit::"
                f"{escape(notice(growth))}"
            )
    if args.summary:
        with open(args.summary, "a") as f:
            f.write(render_summary(growths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
