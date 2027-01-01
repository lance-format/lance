#!/usr/bin/env python3
"""Fail if a crate that must not depend on the `datafusion` crate does.

`datafusion` is slow to build and waits for every `datafusion-*` crate. A crate
that depends on it, even through another crate, cannot start compiling until all
of DataFusion has finished. Only normal dependencies count: dev-dependencies do
not delay the library.

The check lists everything in the workspace that depends on `datafusion` and
looks for the protected crates there. It covers the whole workspace with all
features, because building the workspace can turn on features of a crate that
building it alone would not. Asking about one crate instead
(`cargo tree -p lance-index -i datafusion`) is ambiguous: once `datafusion` is
gone, that may fail just as it does for an unrelated error. In the workspace,
other crates always depend on `datafusion`, so any failure is a real one.
"""

import subprocess
import sys

BANNED = "datafusion"
# The crates lance-index uses, such as lance-datafusion-exec, are covered too:
# if one of them depended on `datafusion`, so would lance-index.
PROTECTED = ("lance-index",)

ADVICE = f"""
These crates must not depend on `{BANNED}`, directly or through another crate
such as `lance-datafusion`: they could then not start compiling until all of
DataFusion has finished, which slows down every build of Lance.

Instead, use the smaller `datafusion-*` crates (`datafusion-common`,
`datafusion-expr`, `datafusion-physical-plan`, ...), or put shared code that only
needs those in `lance-datafusion-exec`. For something that does need the SQL
planner, declare a trait in `lance-datafusion-exec` and implement it in
`lance-datafusion`, as `AnyElementUdf` does. If only tests need it, use
[dev-dependencies].
"""


def cargo_tree(*args):
    """Run `cargo tree` over normal dependencies; its errors go to stderr."""
    command = ["cargo", "tree", "--locked", "--all-features", "--target", "all"]
    command += ["--edges", "normal", *args]
    return subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout


def package_names(tree):
    """Return the names in the output of `cargo tree --prefix none`."""
    return {line.split()[0] for line in tree.splitlines() if line.strip()}


def main():
    try:
        dependents = package_names(
            cargo_tree("--workspace", "--invert", BANNED, "--prefix", "none")
        )
    except subprocess.CalledProcessError as error:
        print(f"`cargo tree` failed, so nothing was checked: {error}", file=sys.stderr)
        return 2
    # An empty tree is not a pass: cargo succeeds with "nothing to print" when
    # its filters leave nothing.
    if BANNED not in dependents:
        print(
            f"`{BANNED}` is not in the workspace's dependencies, so nothing was "
            "checked. If that is intended, remove this check.",
            file=sys.stderr,
        )
        return 2

    offenders = [crate for crate in PROTECTED if crate in dependents]
    if not offenders:
        print(f"No `{BANNED}` in the normal dependencies of: {', '.join(PROTECTED)}")
        return 0

    for crate in offenders:
        print(f"{crate} depends on `{BANNED}`:")
        try:
            path = cargo_tree("--package", crate, "--invert", BANNED)
        except subprocess.CalledProcessError:
            path = ""
        # The crate alone may be fine when another crate's features cause it.
        print(path or "only when built with the rest of the workspace\n")
    # Keep the findings above the advice when CI interleaves the two streams.
    sys.stdout.flush()
    print(ADVICE, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
