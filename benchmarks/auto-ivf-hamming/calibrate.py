# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors
"""Select the Hamming probe profiles on one half of the queries, test the other.

Usage: calibrate.py CORPUS.npz... [--check CORPUS.npz...] [--output FILE.json]

The profiles must reach the target on every CORPUS. A corpus after --check takes
no part in the selection, so all its queries test the result.
"""

import argparse
import json
from bisect import bisect_left
from functools import partial
from pathlib import Path

import numpy as np

ENDPOINTS = [1, 10, 100, 200, 500, 1_000, 10_000, 100_000]
TARGET = 0.96
EFFORT_TARGETS = (0.81, 0.91)
MARGINS = np.arange(241) / 400
# Bounds about 4% apart.
BOUNDS = np.unique(np.geomspace(1, 4_096, 220).round().astype(int)).tolist()


class Corpus:
    def __init__(self, path, selects=True):
        data = np.load(path)
        scores = data["scores"].astype(np.float64)
        nearest = scores[:, :1]
        self.name = Path(path).stem
        # At zero distance only ties are inside the margin.
        self.gaps = np.divide(
            scores - nearest,
            nearest,
            out=np.where(scores > nearest, np.inf, 0.0),
            where=nearest > 0,
        )
        self.k = data["k"].tolist()
        self.found = data["found"]
        self.rows = data["rows"]
        self.partitions = scores.shape[1]
        order = np.random.default_rng(2249).permutation(len(scores))
        self.selection, self.test = np.split(order, [len(order) // 2 * selects])

    def recall(self, queries, k):
        """Recall of each query for 1, 2, ... partitions."""
        return self.found[queries, self.k.index(k)] / k

    def budgets(self, queries, profile):
        margin, floor, cap = profile
        selected = (self.gaps[queries] <= margin).sum(axis=1)
        return np.minimum(np.clip(selected, floor, cap), self.partitions)


def mean_recall(recall, budgets):
    return np.take_along_axis(recall, budgets.reshape(len(recall), -1) - 1, 1).mean(0)


def select_profile(corpora, k):
    """The profile with the fewest partitions, each corpus counting the same."""
    recalls = [corpus.recall(corpus.selection, k) for corpus in corpora]
    best = (np.inf, None)
    for margin in MARGINS.tolist():
        inside = [
            (corpus.gaps[corpus.selection] <= margin).sum(axis=1) for corpus in corpora
        ]

        def budgets(floor, cap, inside=inside):
            return [
                np.minimum(np.clip(selected, floor, cap), corpus.partitions)
                for corpus, selected in zip(corpora, inside)
            ]

        def reaches_target(floor, cap, budgets=budgets):
            return all(
                mean_recall(recall, budget) >= TARGET
                for recall, budget in zip(recalls, budgets(floor, cap))
            )

        for floor in BOUNDS:
            # Recall and cost grow with the cap: take the smallest one that is enough.
            caps = [cap for cap in BOUNDS if cap >= floor]
            at = bisect_left(caps, True, key=partial(reaches_target, floor))
            if at < len(caps):
                cost = sum(budget.mean() for budget in budgets(floor, caps[at]))
                best = min(best, (cost, (margin, floor, caps[at])))
            if at == 0:
                break
    return best[1]


def profile_at(profiles, k):
    return profiles[next(end for end in ENDPOINTS if end >= k)]


def select_fraction(corpora, profiles, k, target):
    """The smallest fraction of the budget that reaches a lower target."""
    chosen = 0.001
    for corpus in corpora:
        recall = corpus.recall(corpus.selection, k)
        auto = corpus.budgets(corpus.selection, profile_at(profiles, k))
        while mean_recall(recall, np.ceil(auto * chosen).astype(int)) < target:
            chosen = round(chosen + 0.001, 3)
    return chosen


def fractions_at(anchors, k):
    """Interpolated in log(k) and geometrically, as in `effort_scales`."""
    logs = np.log(list(anchors))
    values = np.log(list(anchors.values()))
    return [np.exp(np.interp(np.log(k), logs, values[:, i])).item() for i in range(2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpora", nargs="+")
    parser.add_argument("--check", nargs="+", default=[])
    parser.add_argument("--output")
    arguments = parser.parse_args()
    corpora = [Corpus(path) for path in arguments.corpora]
    checks = [Corpus(path, selects=False) for path in arguments.check]
    profiles = {k: select_profile(corpora, k) for k in ENDPOINTS}
    print("profiles (margin, floor, cap):", profiles, flush=True)
    points = [1_500, 3_000, 7_500, 15_000, 30_000]
    anchors = {
        k: [select_fraction(corpora, profiles, k, target) for target in EFFORT_TARGETS]
        for k in corpora[0].k
        if k not in points
    }
    print("fractions for effort 0.1 and 0.25:", anchors, flush=True)
    results = []
    for corpus in corpora + checks:
        for k in corpus.k:
            recall = corpus.recall(corpus.test, k)
            auto = corpus.budgets(corpus.test, profile_at(profiles, k))
            for effort, fraction in zip(
                (0.1, 0.25, 0.5), [*fractions_at(anchors, k), 1]
            ):
                budgets = np.ceil(auto * fraction).astype(int)
                reached = mean_recall(recall, budgets).item()
                fixed = int(np.searchsorted(recall.mean(axis=0), reached)) + 1
                rows = corpus.rows[corpus.test, budgets - 1].mean()
                results.append(
                    {
                        "corpus": corpus.name,
                        "k": k,
                        "effort": effort,
                        "recall": round(reached, 4),
                        "partitions": round(budgets.mean().item(), 1),
                        "fixed": fixed,
                        "rows": round((rows / corpus.rows[0, -1]).item(), 4),
                    }
                )
                print(json.dumps(results[-1]), flush=True)
    if arguments.output:
        parts = [
            '"profiles": ' + json.dumps(profiles),
            '"fractions": ' + json.dumps(anchors),
            '"held_out": [\n' + ",\n".join(map(json.dumps, results)) + "\n]",
        ]
        Path(arguments.output).write_text("{\n" + ",\n".join(parts) + "\n}\n")


if __name__ == "__main__":
    main()
