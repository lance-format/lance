# Compaction Algorithm

Compaction improves read and scan performance by consolidating small fragments, materializing soft deletions and data overlays, reclaiming dead columns, and repacking fragment column files. See [Compact data files](read_and_write.md#compact-data-files) for Python, Rust, and Java usage examples.

```text
Manifest fragments (ordered by fragment ID)
  │
  ▼
1. Per-fragment candidacy ──► CompactItself / CompactWithNeighbors / Skip
  │
  ▼
2. Adjacency & hard boundaries ──► split on non-candidates, exclusions,
  │                                unreadable indices, dictionary limits
  ▼
3. Index coverage boundaries ──► split where covering user indices differ
  │
  ▼
4. No-op pruning & size split ──► drop lone CompactWithNeighbors; cut at
  │                               target_rows_per_fragment (when tail >= target)
  ▼
5. Column repack planning ──► inspect un-rewritten fragments (reclaim / file count)
  │
  ▼
6. Source-budget admission ──► admit whole tasks in order (hard or soft mode)
  │
  ▼
7. Execute & commit ──► optional ReserveFragments, Rewrite, then DataReplacement
```

## Fragment rewrite planning

When `scope` is `"all"` (default) or `"rewrite_fragments"`, the default planner (`DefaultCompactionPlanner`) inspects fragments in ascending fragment ID order.

### 1. Per-fragment candidacy

Each non-excluded fragment is evaluated in strict priority order:

1. **Excess data overlays** (`max_overlays_per_fragment`, default `10`): If `overlays.len() > max_overlays_per_fragment`, the fragment is marked **compact itself**. Set `max_overlays_per_fragment` to `0` (`Some(0)`) to compact every fragment carrying an overlay, or disable the trigger (`None` in Rust, `"none"` in manifest config).
2. **Dead user columns pinned by row lineage** (skipped when `compaction_mode` is `"force_binary_copy"`): If a fragment has a data file that holds spilled row-lineage columns (`_rowid`, `_row_created_at_version`, or `_row_last_updated_at_version`) alongside dead/dropped user columns and zero live schema columns, the fragment is marked **compact itself** so cleanup can drop that file.
3. **Deletion materialization** (`materialize_deletions`, default `true`; `materialize_deletions_threshold`, default `0.1`): If enabled and `num_deletions / physical_rows > materialize_deletions_threshold`, the fragment is marked **compact itself**. Setting the threshold `<= 0.0` materializes any fragment with deletions; setting it `>= 1.0` disables deletion materialization.
4. **Small-fragment consolidation** (`target_rows_per_fragment`, default `1,048,576`; `min_bytes_per_file`, default `95%` of `max_bytes_per_file`, where `max_bytes_per_file` defaults to `90 GiB` on 64-bit targets): If `physical_rows < target_rows_per_fragment` and the fragment's main-file byte size is either `< min_bytes_per_file` or unknown (such as multi-file, deleted, overlaid, or obsolete-column layouts), the fragment is marked **compact with neighbors**.
5. **Otherwise**: The fragment is skipped.

### 2. Adjacency and hard boundaries

In whole-dataset planning, Lance only combines **contiguous runs** of adjacent candidate fragments. Row order is preserved within each rewritten task, though global fragment order can change: rewritten outputs receive fresh IDs at the end of the manifest, and the manifest orders fragments by ID (for example, merging fragments `0` and `1` into `3` while keeping fragment `2` produces `[2, 3]`). Several hard boundaries terminate the current run:

- **Non-candidates**: Any skipped fragment ends the active run. For example, if fragments have `5,000,000`, `100`, and `5,000,000` rows, the middle 100-row fragment is left uncompacted because neither neighbor needs compaction.
- **Excluded fragment IDs** (`excluded_fragment_ids`): Excluded fragments are skipped and act as boundaries so fragments on opposite sides are never combined into one task.
- **Unreadable indices**: When `defer_index_remap` is `false`, fragments covered by any user index that the current build cannot read or remap are held back as exclusions, preventing compaction from stranding that index on deleted fragment IDs.
- **Narrow dictionary overflow boundaries**: If the immediately preceding commit was a compaction (`Operation::Rewrite`) that wrote adjacent fragments into separate files because narrow (`< 32`-bit key) dictionary columns could not share one dictionary, the planner inserts a boundary between that pair so the next run does not repeat the same ineffective rewrite. Each fragment can still merge with its other neighbor, and any later non-compaction commit clears this check.

### 3. Index coverage boundaries

Next, each candidate run is split wherever adjacent fragments differ in the set of user index segments covering them. System indices (such as the fragment reuse index) do not create boundaries.

- For example, if fragments `0..=2` are covered by an index `idx_a` and fragment `3` is unindexed, the planner splits the run into `[0, 1, 2]` and `[3]` rather than mixing indexed and unindexed fragments in one rewrite task.
- **Atomic vector segment replacement**: When `defer_index_remap` is `false`, the table does not use stable row IDs, and the commit remapper supports atomic vector segment replacement, compatible vector segments across a shared candidate window can be grouped so they no longer force a split.

To diagnose an empty or unexpectedly small whole-dataset rewrite plan, enable debug logging for
`lance_table_runtime::optimize::planning` (for example, set
`RUST_LOG=lance_table_runtime::optimize::planning=debug` with a Rust logger that reads `RUST_LOG`).
The `Compaction index coverage` message compares `candidate_runs` with `constrained_bins`
before size and budget checks. Each entry in `boundaries_preview` gives the adjacent fragment IDs
and the coverage positions that changed. Look up those positions in `segments_preview`
to find the index names and segment UUIDs. Compatible vector segments can share a position.
Each preview lists at most 100 items, including up to 100 changed positions per boundary.

For example, if eight small fragments are split before fragments `2`, `4`, `6`, and `7`,
one run becomes five bins. Only `6` and `7` count toward `isolated_singletons` because the
index splits leave them without a neighbor. A fragment that was already alone or needs a
rewrite on its own does not count.

### 4. No-op pruning and task splitting

After boundary splitting:

- **No-op pruning**: Any single-fragment bin whose candidacy is only **compact with neighbors** is discarded, because rewriting a single small fragment without neighbors does not consolidate files. Single-fragment **compact itself** bins (triggered by overlays, dead lineage-pinned columns, or deletions) are kept.
- **Splitting by live rows**: Each surviving bin is walked in fragment order, counting **live rows** (`physical_rows - num_deletions`). A bin is split into a separate task whenever the accumulated task has reached at least `target_rows_per_fragment` live rows **and** the remaining live rows in the bin are also at least `target_rows_per_fragment`. Requiring both sides to meet the target avoids creating tiny tail tasks.

### 5. Explicit fragment groups

Rust callers using `DefaultCompactionPlanner::plan_groups` (or `plan_groups_with_output_bases`) can supply mutually disjoint, ascending-ID groups of fragments that need not be adjacent in the manifest:

- Inside each group, the same candidacy rules, index-coverage boundaries, no-op pruning, and live-row splitting apply.
- Unlike whole-dataset planning, a non-candidate member (for example, an over-target fragment) is skipped without terminating the group's run, whereas a member held back due to an unreadable index still splits the run.
- Fragments from different groups are never mixed, and `scope` / `max_data_files_per_fragment` are not consulted (only fragment rewrites are planned).

## Column repack planning

When `scope` is `"all"` or `"repack_columns"`, the planner inspects fragments that were neither selected by a rewrite task nor listed in `excluded_fragment_ids`:

- Repack planning runs after rewrite planning and is disabled under `"force_binary_copy"` (since repacking re-encodes moved columns).
- **Dead-column reclamation** (`reclaim_dead_columns=True`) takes precedence per fragment over **file-count repacking** (`max_data_files_per_fragment`). `min_dead_bytes_ratio` raises the share of a file's dead bytes required before it is reclaimed; the default reclaims any dead slot, and the option is ignored when reclamation is off.
- Repacking preserves fragment IDs, row order, deletions, overlays, and index coverage, so no index remapping is performed. See [Repack columns](read_and_write.md#repack-columns) for trigger eligibility and file-retention rules.

## Source budgets and incremental compaction

You can cap the work admitted by a single planning pass using three cumulative source limits:

- `max_source_fragments`: Maximum total source fragments across admitted tasks.
- `max_source_rows`: Maximum total live source rows across admitted tasks.
- `max_source_bytes`: Maximum total manifest-recorded bytes across admitted tasks. For fragment rewrites, this sums live data files and overlay files (excluding files holding only dropped columns, deletion files, and separate Blob v2 payload files). For column repacks, it counts only the data files holding columns moved by the repack.

Tasks are checked **whole** in plan order — rewrite tasks first, then column repack tasks — and admission behavior depends on `source_budget_mode`:

| `source_budget_mode` | First task exceeds a budget | Missing file size when `max_source_bytes` is set |
| --- | --- | --- |
| `"hard"` (default) | Rejects the task and stops; returns an empty plan if the first task is oversized. | Returns an invalid-input error. |
| `"soft"` | Always admits the first indivisible task to guarantee forward progress, then stops immediately if it exceeded a budget. Later tasks use `"hard"` cumulative checks. | Admits only if it is the first task and stops; otherwise stops before the unmeasurable task. |

Rust callers can inspect `SourceBudgetSummary` via `DefaultCompactionPlanner::plan_with_budget` to see whether a plan exhausted a budget or which limit blocked the first task.

## Execution modes: re-encode vs. binary copy

Each rewrite task writes new data files using the mode configured by `compaction_mode`:

| Value | Behavior |
| --- | --- |
| `"reencode"` (default) | Decodes batches and re-encodes them with the target file writer. |
| `"try_binary_copy"` | Uses page-level binary copy when eligible, falling back to `"reencode"` otherwise. |
| `"force_binary_copy"` | Requires page-level binary copy and fails if any task is ineligible. |

Page-level binary copy (`can_use_binary_copy`) bypasses decoding and re-encoding only when **all** of the following hold for a task:

- The target file format is V2 (not legacy V1) and every input data file uses that exact file version.
- The dataset schema contains no blob columns.
- No input fragment carries a deletion file or data overlays.
- Every input data file shares the exact physical column layout (`fields`, `column_indices`, and physical column count) expected for the current schema and target file version.
- Input files contain no unrecognized extra global buffers (only recognized zone write seeds are carried according to per-column rules).

## Index remapping and commit phases

Rewriting fragments changes physical row addresses (`_rowaddr`), whereas repacking columns does not.

- **Eager vs. deferred remapping**: By default (`defer_index_remap=False`), compaction remaps existing indices before committing. `index_remap_mode` controls how the address map is built (`"compact"` default stores per-fragment rank structures for lower peak memory; `"direct"` materializes per-row mappings). Eager compaction is rejected if the dataset's fragment reuse index still has pending remaps from an earlier deferred run.
- **Deferred remapping** (`defer_index_remap=True`): Records old-to-new row moves in the fragment reuse index instead of remapping indices inline, so indices can be updated later. On tables with stable row IDs, deferred remapping requires every index to store row addresses and [support the fragment reuse index](performance.md#tables-with-stable-row-ids). The table must also not require a tagged history.
- **Commit phases**: Completed fragment rewrites first reserve output fragment IDs in a `ReserveFragments` commit (both when row addresses are captured, which deferred rewrites require, and in eager mode without captured addresses so index bitmaps can be updated) and then publish an `Operation::Rewrite`; column repacks publish next as an `Operation::DataReplacement`. A successful run committing both rewrites and repacks therefore publishes three dataset versions (`ReserveFragments`, `Rewrite`, and `DataReplacement`); if the repack commit fails, the rewrite version remains committed and any remaining tasks must be replanned.
- **Distributed execution**: Callers can serialize a `CompactionPlan`, execute its tasks on workers, and commit results via `commit_compaction`. Committing a subset of completed tasks is valid: remaining tasks whose source fragments are disjoint from already-committed rewrites can still be committed in subsequent batches without replanning. Column repack tasks can also rebase without replanning past deletion-vector-only deletes (as long as the target fragment survives) and past concurrent replacements of disjoint fields on the same fragment; tasks that conflict with intervening commits must be replanned.
- **Table config defaults**: Manifest config entries prefixed with `lance.compaction.` (such as `lance.compaction.target_rows_per_fragment` or `lance.compaction.max_overlays_per_fragment`) can store dataset-wide compaction defaults. The Python binding loads these keys automatically via `CompactionOptions::from_dataset_config` (explicit call arguments override manifest config, which overrides built-in defaults); Rust's `compact_files` uses the supplied `CompactionOptions` directly (`Default::default()` ignores manifest settings unless the caller explicitly loads them with `CompactionOptions::from_dataset_config`).
