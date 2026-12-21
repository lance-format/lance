#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

# Run from the workspace root with a FineWeb cache containing at least 1,032
# text rows. Only the FineWeb benchmark fetches the public shard listing.
set -euo pipefail
shopt -s failglob
cache=$(cd "${1:?Usage: bash test_writer_budgets.sh FINEWEB_CACHE_DIR}" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# The merged-index baseline writes to the cache. Keep the input shards reusable.
ln -s "$cache"/*.parquet "$work/"

bench() {
    local target=$1
    shift
    cargo test --locked --profile ci -p lance --bench "$target" -- --cache-dir "$work" "$@"
}

fineweb=mem_wal_fineweb_fts
read_bench=mem_wal_fts_read_bench
write_args=(--seed-rows 16 --batch-rows 16 --calls 2)
bench "$fineweb" "${write_args[@]}" --output "$work/write.json"
jq -e '.ingested_rows == 32' "$work/write.json"

bench "$fineweb" --phase read --read-rows 32 --top-k 32 \
    --num-token-queries 2 --num-phrase-queries 0 --output "$work/read.json"
jq -e '.active_rows == 32 and .num_token_queries == 2 and .consistency_min == 1' "$work/read.json"

# Equal byte limits leave no space for the index reservation. Never promote
# this explicit ceiling to the default, even when the input is tiny.
if bench "$fineweb" "${write_args[@]}" --max-memtable-size 1048576 \
    --max-unflushed-memtable-bytes 1048576 >"$work/rejected.log" 2>&1; then
    echo "Expected an insufficient writer budget to fail" >&2
    exit 1
fi
grep 'InvalidInput.*max_unflushed_memtable_bytes=1048576' "$work/rejected.log"

# The first five documents are the whole tier probe: two full generations
# and one active row. The extra quartz rows serve only the default row cap.
printf '%s\n' garnet garnet cobalt cobalt >"$work/corpus.txt"
awk 'BEGIN {for (i = 4; i < 50000; i++) print "quartz"}' >>"$work/corpus.txt"
table=(--uri "$work/base" --base-rows 1 --corpus-file "$work/corpus.txt")
bench "$read_bench" --phase prepare "${table[@]}"
bench "$read_bench" --phase search "${table[@]}" --max-memtable-rows 2 \
    --batch-rows 1 --queries 3 --k 3 --include-hits --with-baseline --output "$work/tiers.json"
# These are the only three terms in the probe. Key 0 is the base row;
# keys 1,2 and 3,4 are in successive SSTables; key 5 is only in active.
jq -e '.sstables == 2 and .active_rows == 1 and .queries == 3 and
    (.local.hit_ids | map_values(sort)) == {garnet: [0,1,2], cobalt: [3,4], quartz: [5]} and
    .jaccard_local_vs_merged == 1' "$work/tiers.json"

# Leave the row cap at its CLI default; zero SSTables needs only the half-full
# active generation, not another 200,000 rows.
bench "$read_bench" --phase search "${table[@]}" --sstables 0 --queries 2 \
    --output "$work/default.json"
jq -e '.max_memtable_rows == 100000 and .sstables == 0 and .active_rows == 50000 and .queries > 0' \
    "$work/default.json"
