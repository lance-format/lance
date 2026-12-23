#!/usr/bin/env python3
"""RUSTC_WRAPPER that logs wall time and peak RSS of each crate compilation.

`cargo --timings` reports time per unit but not memory, and the `lance`
lib-test unit is bounded by both. Use it as:

    RUSTC_WRAPPER=ci/rustc_timing_wrapper.py \
    REPO_METRICS_RUSTC_LOG=units.jsonl cargo check ...

Each compilation appends one JSON line to the log; `repo_metrics.py units`
summarizes it. Invocations that compile nothing (version queries) are passed
through unlogged.
"""

import json
import os
import subprocess
import sys
import time


def unit_kind(args):
    """Classify a rustc invocation as lib, lib-test, test:<name>, bin:<name> or build-script."""
    crate_name = args[args.index("--crate-name") + 1] if "--crate-name" in args else ""
    if crate_name.startswith("build_script_"):
        return "build-script"
    if "--test" in args:
        source = next((a for a in args if a.endswith(".rs")), "")
        return "lib-test" if source.endswith("src/lib.rs") else f"test:{crate_name}"
    crate_types = [args[i + 1] for i, a in enumerate(args) if a == "--crate-type"]
    if "bin" in crate_types:
        return f"bin:{crate_name}"
    return "lib"


def main():
    rustc, *args = sys.argv[1:]
    package = os.environ.get("CARGO_PKG_NAME")
    log_path = os.environ.get("REPO_METRICS_RUSTC_LOG")
    if not package or not log_path or "--crate-name" not in args:
        os.execvp(rustc, [rustc, *args])

    start = time.monotonic()
    process = subprocess.Popen([rustc, *args])
    _, status, usage = os.wait4(process.pid, 0)
    wall = time.monotonic() - start
    record = {
        "crate": package,
        "unit": unit_kind(args),
        "wall_s": round(wall, 2),
        # ru_maxrss is in KiB on Linux.
        "max_rss_mb": round(usage.ru_maxrss / 1024),
    }
    # One short O_APPEND write per line keeps concurrent rustc processes from
    # interleaving records.
    fd = os.open(log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, (json.dumps(record) + "\n").encode())
    finally:
        os.close(fd)
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main())
