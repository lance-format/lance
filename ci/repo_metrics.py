#!/usr/bin/env python3
"""Collect repo-health metrics for the trend page (see #13036).

Each collector prints, or writes with --out, one JSON record for a commit:

* source: Rust source bytes per crate, split by kind (git objects only).
* tests:  test wall time per crate, from a nextest JUnit report.
* units:  rustc wall time and peak RSS per compilation unit, from the log
          written by ci/rustc_timing_wrapper.py.
* wheel:  Python wheel size and the uncompressed size of its native library.
* ci:     job and step durations of a GitHub Actions workflow run.

`render` merges the per-commit records in a data directory into one
metrics.json, one point per day, for the page (ci/repo_health.html).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

# Crate roots outside rust/ that hold Rust sources of their own.
EXTRA_CRATES = {"python": "pylance", "java/lance-jni": "lance-jni"}

KINDS = ("prod", "test_inline", "test_files", "integration", "benches")

_CFG_TEST = rb"#\[cfg\((?:test\b|all\([^\]]*(?<!not\()\btest\b)[^\]]*\]\s*((?:#\[[^\]]*\]\s*)*)(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*"
PATH_ATTR = re.compile(rb'#\[path\s*=\s*"([^"]+)"\]')
INLINE_TEST_MOD = re.compile(_CFG_TEST + rb"\{")
OUT_OF_LINE_TEST_MOD = re.compile(_CFG_TEST + rb";")


def git(*args, input=None):
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, input=input
    ).stdout


# --- source ---------------------------------------------------------------


def _block_end(src, open_brace):
    """Return the index after the brace matching `src[open_brace]`.

    Skips comments, strings, raw strings and char literals, which is enough
    for rustfmt-formatted code; it does not need to be a full lexer.
    """
    depth = 0
    i = open_brace
    n = len(src)
    while i < n:
        c = src[i]
        if c == 0x7B:  # {
            depth += 1
        elif c == 0x7D:  # }
            depth -= 1
            if depth == 0:
                return i + 1
        elif src.startswith(b"//", i):
            i = src.find(b"\n", i)
            if i < 0:
                return n
        elif src.startswith(b"/*", i):
            end = src.find(b"*/", i + 2)
            if end < 0:
                return n
            i = end + 1
        elif c == 0x22:  # "
            i += 1
            while i < n and src[i] != 0x22:
                i += 2 if src[i] == 0x5C else 1
        elif c == 0x72 and re.match(rb'r(#*)"', src[i : i + 8]):  # r"..." / r#"..."#
            hashes = re.match(rb'r(#*)"', src[i : i + 8]).group(1)
            end = src.find(b'"' + hashes, i + 2 + len(hashes))
            if end < 0:
                return n
            i = end + len(hashes)
        elif c == 0x27 and i + 2 < n and (src[i + 2] == 0x27 or src[i + 1] == 0x5C):
            # A char literal like 'x' or '\n'; a lone ' is a lifetime.
            end = src.find(b"'", i + 2)
            if end < 0:
                return n
            i = end
        i += 1
    return n


@dataclass(frozen=True)
class BlobScan:
    inline_test_bytes: int
    # Paths, relative to the file's child module directory, of the files and
    # directories that belong to its test modules.
    test_mod_paths: tuple = ()
    # `#[path = ".."]` test modules, relative to the file's own directory.
    test_mod_path_attrs: tuple = ()


def scan_blob(src):
    """Measure inline `#[cfg(test)] mod x { .. }` blocks and find test module files.

    Out-of-line test modules are `#[cfg(test)] mod x;` and any `mod y;`
    nested in an inline test module, which lives under `x/`.
    """
    inline = 0
    paths = []
    pos = 0
    while m := INLINE_TEST_MOD.search(src, pos):
        end = _block_end(src, m.end() - 1)
        inline += end - m.start()
        paths.append(m.group(2).decode())
        pos = end
    path_attrs = []
    for m in OUT_OF_LINE_TEST_MOD.finditer(src):
        if attr := PATH_ATTR.search(m.group(1)):
            path_attrs.append(attr.group(1).decode())
        else:
            paths.append(m.group(2).decode())
    return BlobScan(inline, tuple(paths), tuple(path_attrs))


def crate_of(path):
    """Return (crate, path within the crate) or None for non-crate files."""
    for root, name in EXTRA_CRATES.items():
        if path.startswith(root + "/"):
            return name, path[len(root) + 1 :]
    parts = path.split("/", 2)
    if len(parts) == 3 and parts[0] == "rust":
        return parts[1], parts[2]
    return None


def child_module_dir(path):
    """Directory where the out-of-line child modules of `path` live."""
    p = PurePosixPath(path)
    if p.name in ("lib.rs", "main.rs", "mod.rs"):
        return p.parent
    return p.parent / p.stem


@dataclass
class SourceScanner:
    """Scans commits, caching per-blob results so backfills stay fast."""

    cache: dict = field(default_factory=dict)

    def _read_blobs(self, shas):
        missing = [s for s in shas if s not in self.cache]
        if not missing:
            return
        out = git("cat-file", "--batch", input=("\n".join(missing) + "\n").encode())
        pos = 0
        for sha in missing:
            header_end = out.index(b"\n", pos)
            size = int(out[pos:header_end].split()[2])
            body = out[header_end + 1 : header_end + 1 + size]
            self.cache[sha] = scan_blob(body)
            pos = header_end + 1 + size + 1

    def source_bytes(self, commit):
        roots = ["rust", *EXTRA_CRATES]
        entries = []
        for line in git("ls-tree", "-r", "--long", "-z", commit, "--", *roots).split(
            b"\0"
        ):
            if not line:
                continue
            meta, path = line.decode().split("\t", 1)
            _, kind, sha, size = meta.split()
            if kind == "blob" and path.endswith(".rs"):
                entries.append((path, sha, int(size)))
        self._read_blobs([sha for _, sha, _ in entries])

        test_roots = set()
        for path, sha, _ in entries:
            scan = self.cache[sha]
            base = child_module_dir(path)
            test_roots.update(str(base / name) for name in scan.test_mod_paths)
            parent = PurePosixPath(path).parent
            test_roots.update(
                str((parent / attr).with_suffix(""))
                for attr in scan.test_mod_path_attrs
            )

        def is_test_file(path):
            p = PurePosixPath(path)
            stem = str(p.parent / p.stem)
            # x.rs, x/mod.rs and anything under x/ belong to test module x.
            return any(
                stem == root or path.startswith(root + "/") for root in test_roots
            )

        crates = defaultdict(lambda: dict.fromkeys(KINDS, 0))
        for path, sha, size in entries:
            located = crate_of(path)
            if located is None:
                continue
            crate, rel = located
            top = rel.split("/", 1)[0]
            totals = crates[crate]
            if top == "tests":
                totals["integration"] += size
            elif top in ("benches", "examples"):
                totals["benches"] += size
            elif is_test_file(path):
                totals["test_files"] += size
            else:
                inline = self.cache[sha].inline_test_bytes
                totals["test_inline"] += inline
                totals["prod"] += size - inline
        return {crate: crates[crate] for crate in sorted(crates)}


def commit_info(commit):
    sha, date = git("log", "-1", "--format=%H %cI", commit).decode().split()
    return {"sha": sha, "date": date}


def first_parent_commits(ref, since):
    out = git("rev-list", "--first-parent", "--reverse", f"--since={since}", ref)
    return out.decode().split()


# --- tests ----------------------------------------------------------------


def nextest_times(junit_path):
    """Sum and max test wall time per crate from a nextest JUnit report.

    nextest names each test suite after its binary id: `crate`,
    `crate::integration_test`, or `crate::bin/name`.
    """
    per_crate = defaultdict(lambda: {"total_s": 0.0, "max_s": 0.0, "tests": 0})
    for suite in ET.parse(junit_path).getroot().iter("testsuite"):
        crate = suite.get("name", "").split("::", 1)[0]
        for case in suite.iter("testcase"):
            seconds = float(case.get("time") or 0)
            entry = per_crate[crate]
            entry["total_s"] += seconds
            entry["max_s"] = max(entry["max_s"], seconds)
            entry["tests"] += 1
    return {
        crate: {k: round(v, 3) if isinstance(v, float) else v for k, v in e.items()}
        for crate, e in sorted(per_crate.items())
    }


# --- units ----------------------------------------------------------------


def unit_times(log_path, top=20):
    """Top units by rustc wall time from the timing wrapper's JSON-lines log.

    A unit is a crate plus what rustc built: `lib`, `lib-test`, `test:<name>`
    etc. The `lance` lib and lib-test units are always kept.
    """
    units = {}
    with open(log_path) as f:
        for line in f:
            record = json.loads(line)
            key = f"{record['crate']} {record['unit']}"
            # A unit can be compiled twice (e.g. a build script and the
            # crate); keep the slowest.
            if key not in units or record["wall_s"] > units[key]["wall_s"]:
                units[key] = {
                    "wall_s": record["wall_s"],
                    "max_rss_mb": record["max_rss_mb"],
                }
    ranked = sorted(units, key=lambda k: -units[k]["wall_s"])
    keep = set(ranked[:top]) | {"lance lib", "lance lib-test"}
    return {k: units[k] for k in ranked if k in keep}


# --- wheel ----------------------------------------------------------------


def wheel_sizes(wheel_path):
    with zipfile.ZipFile(wheel_path) as wheel:
        native = sum(
            info.file_size
            for info in wheel.infolist()
            if info.filename.endswith((".so", ".pyd", ".dylib"))
        )
    return {
        "file": os.path.basename(wheel_path),
        "wheel_bytes": os.path.getsize(wheel_path),
        "native_lib_bytes": native,
    }


# --- ci -------------------------------------------------------------------


def github_get(url, token):
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request) as response:
        return json.load(response)


def _seconds(start, end):
    if not start or not end:
        return None
    return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()


def job_durations(jobs, names=None):
    """Durations of completed jobs, plus their steps over one minute."""
    durations = {}
    for job in jobs:
        if names and job["name"] not in names:
            continue
        if job.get("conclusion") not in ("success", "failure"):
            continue
        steps = {
            step["name"]: seconds
            for step in job.get("steps") or []
            if (seconds := _seconds(step.get("started_at"), step.get("completed_at")))
            and seconds >= 60
        }
        durations[job["name"]] = {
            "seconds": _seconds(job["started_at"], job["completed_at"]),
            "conclusion": job["conclusion"],
            "steps": steps,
        }
    return durations


def run_jobs(repo, run_id, token):
    jobs = []
    page = 1
    while True:
        data = github_get(
            f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs"
            f"?per_page=100&page={page}",
            token,
        )
        jobs += data["jobs"]
        if len(jobs) >= data["total_count"] or not data["jobs"]:
            return jobs
        page += 1


# --- render ---------------------------------------------------------------


def merge_records(data_dir):
    """Merge data/<sha>/<collector>.json into a date-sorted list of commits."""
    commits = {}
    for sha in sorted(os.listdir(data_dir)):
        commit_dir = os.path.join(data_dir, sha)
        if not os.path.isdir(commit_dir):
            continue
        merged = {"sha": sha}
        for name in sorted(os.listdir(commit_dir)):
            if name.endswith(".json"):
                with open(os.path.join(commit_dir, name)) as f:
                    record = json.load(f)
                merged["date"] = record.get("date", merged.get("date"))
                merged[name[: -len(".json")]] = record["metrics"]
        commits[sha] = merged
    return sorted(commits.values(), key=lambda c: c.get("date") or "")


def daily_points(commits):
    """One point per UTC day, holding each collector's latest record that day.

    Collectors run on different commits (CI per run, units nightly), and a
    per-commit series is too large for the page at ~30 commits a day.
    """
    days = {}
    for commit in commits:
        date = commit.get("date")
        if not date:
            continue
        day = datetime.fromisoformat(date).astimezone(timezone.utc).date().isoformat()
        point = days.setdefault(day, {})
        point.update(commit)
        point["date"] = f"{day}T12:00:00Z"
    return [days[day] for day in sorted(days)]


# --- CLI ------------------------------------------------------------------


def write_record(out_dir, collector, commit, metrics):
    record = {**commit, "collector": collector, "metrics": metrics}
    if out_dir is None:
        json.dump(record, sys.stdout, indent=1)
        print()
        return
    path = os.path.join(out_dir, commit["sha"], f"{collector}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument("--commit", default="HEAD", help="commit the record is for")
        p.add_argument("--out", help="data directory; prints to stdout if omitted")
        return p

    p = add("source", "source bytes per crate")
    p.add_argument(
        "--since",
        help="backfill every first-parent commit of --commit since this date",
    )
    add("tests", "test time per crate").add_argument("junit")
    p = add("units", "rustc time and RSS per unit")
    p.add_argument("log")
    p.add_argument("--top", type=int, default=20)
    add("wheel", "Python wheel size").add_argument("wheel")
    p = add("ci", "job durations of a workflow run")
    p.add_argument("--repo", default="lance-format/lance")
    p.add_argument("--run-id", required=True)
    p.add_argument("--jobs", nargs="*", help="only these jobs")
    p = sub.add_parser("render", help="merge a data directory into metrics.json")
    p.add_argument("data_dir")
    p.add_argument("output")
    args = parser.parse_args(argv)

    if args.command == "render":
        with open(args.output, "w") as f:
            json.dump(
                daily_points(merge_records(args.data_dir)), f, separators=(",", ":")
            )
        return 0

    if args.command == "source":
        scanner = SourceScanner()
        commits = (
            first_parent_commits(args.commit, args.since)
            if args.since
            else [args.commit]
        )
        for commit in commits:
            info = commit_info(commit)
            if args.out and os.path.exists(
                os.path.join(args.out, info["sha"], "source.json")
            ):
                continue
            write_record(args.out, "source", info, scanner.source_bytes(info["sha"]))
        return 0

    commit = commit_info(args.commit)
    if args.command == "tests":
        metrics = nextest_times(args.junit)
    elif args.command == "units":
        metrics = unit_times(args.log, args.top)
    elif args.command == "wheel":
        metrics = wheel_sizes(args.wheel)
    else:
        token = os.environ["GITHUB_TOKEN"]
        metrics = job_durations(run_jobs(args.repo, args.run_id, token), args.jobs)
    write_record(args.out, args.command, commit, metrics)
    return 0


if __name__ == "__main__":
    sys.exit(main())
