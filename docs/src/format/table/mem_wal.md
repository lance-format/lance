# MemTable & WAL Specification (Experimental)

Lance MemTable & WAL (MemWAL) specification describes a Log-Structured-Merge (LSM) tree architecture for Lance tables, enabling high-performance streaming write workloads while maintaining indexed read performance for key workloads including
scan, point lookup, vector search and full-text search.

## Overall Architecture

![MemWAL Overview](../../images/mem_wal_overview.png)

A Lance table is called the **base table** in this document.
The base table may have an [unenforced primary key](index.md#unenforced-primary-key) in its schema.
Primary keys are required for primary-key lookups and last-write-wins upsert semantics.
Append-only MemWAL tables may omit a primary key.

MemWAL adds a set of shards on top of the base table.
Writers append to shards.
Each shard keeps recent data in an in-memory MemTable, persists writes to a per-shard WAL, flushes MemTables as small Lance datasets, and later compacts those SSTables into the base table.

The base table manifest contains one MemWAL system index entry named `__lance_mem_wal`.
This index stores MemWAL configuration and global progress metadata inline in `IndexMetadata.index_details`.
Each shard's own manifest remains authoritative for shard-local mutable state.

### MemWAL Shard

A **MemWAL shard** is the unit of horizontal write scaling.
Each shard has exactly one active writer epoch at a time.
Writers claim a shard, append WAL entries, update the in-memory MemTable, and publish SSTable generations by updating the shard manifest.

For primary-key tables, all rows for the same primary key must map to the same shard.
If one primary key can appear in multiple shards, asynchronous compaction order between shards can make an older row overwrite a newer row.
Append-only tables without a primary key do not rely on last-write-wins conflict resolution and may use any deterministic shard assignment suitable for the workload.

### MemWAL Index

The MemWAL index is a system index entry on the base table.
It has `name = "__lance_mem_wal"`, no indexed fields, and no index files.
`IndexMetadata.files` is `None`.
All MemWAL index data is stored in the `MemWalIndexDetails` protobuf message in `IndexMetadata.index_details`.

The index stores:

- **Configuration**: `sharding_specs`, `maintained_indexes`, `maintain_all_indexes`, and `writer_config_defaults`.
- **Compaction progress**: `compacted_sstables`, the last SSTable compacted into the base table for each shard.
- **Index catchup progress**: `index_catchup`, the compacted SSTable generation covered by each base-table index.
- **Shard snapshots**: optional point-in-time snapshot fields for read optimization.

Shard snapshots are not authoritative.
Readers that need the latest shard set list `_mem_wal/` and read each shard's latest manifest.

## Shard Architecture

![Shard Architecture](../../images/mem_wal_shard.png)

Within a shard, writes first enter an in-memory **MemTable** and are durably appended to the shard **write-ahead log (WAL)**.
The MemTable is periodically **flushed** to storage as a Lance dataset.
SSTables are asynchronously **compacted** into the base table.

### MemTable

A MemTable holds rows inserted into a shard before those rows are flushed to storage.
It serves two purposes:

1. It buffers data and per-MemTable indexes before an SSTable is written.
2. It lets readers access data that has not been flushed yet when strong consistency is required.

The storage format does not prescribe the in-memory MemTable layout.
Conceptually, a MemTable is an append log of Arrow record batches.
Later appends have larger in-memory row positions.
For primary-key tables, in-memory reads use the largest visible row position as the newest row for a key.

### SSTable Generation

Within each shard, SSTables have monotonically increasing generation numbers starting from 1.
When a MemTable is flushed, the resulting SSTable is assigned the shard manifest's `current_generation`, and `current_generation` advances to the next SSTable generation.
A MemTable does not have a generation.

SSTable generation numbers order persisted data freshness within one shard:

- Base table data is modeled as generation 0.
- Higher SSTable generations are newer.
- The active MemTable is newer than every published SSTable.
- Within the active MemTable, higher row positions are newer.
- Within an SSTable, flush-time deletion vectors hide older duplicate primary-key rows, so readers see at most the newest row for each primary key.

## WAL

The WAL is the durable append log for a shard.
Every durable WAL append creates one **WAL entry**.

### WAL Entry Positions

WAL entry positions are 1-based.
The first WAL position is 1.
Position 0 is reserved as the sentinel value meaning no WAL entry has been covered.

Writers assign WAL entry positions in strictly increasing order and must not durably acknowledge entry `N + 1` (or advance durability past `N`) before entry `N` and all earlier entries are durable.

When pipelined WAL writes are enabled (`max_in_flight_wal_puts > 1` in `writer_config_defaults`; default `1`, maximum `4`), a writer may have multiple conditional WAL PUTs in flight at consecutive positions at once.
The span of allocated uncommitted positions `[next_commit_pos, next_pos)` — counting both in-flight PUTs and completed out-of-order PUTs waiting for an earlier position to commit — must stay at most `max_in_flight_wal_puts` (never exceeding the protocol ceiling of `4`), so the writer must not allocate a new position while `next_pos - next_commit_pos >= max_in_flight_wal_puts` until the contiguous durable prefix advances.
This bounded uncommitted window guarantees that any post-gap entries left by a crashed pipelined writer stay within `max_in_flight_wal_puts - 1` positions (at most 3) past the first missing position.
If a pipelined writer crashes or fails mid-flight, entries may exist after a missing position (a gap) — for example, entry `N + 1` may exist without entry `N` — though none of those post-gap entries were durably acknowledged.
When `max_in_flight_wal_puts` is `1`, at most one PUT is in flight at a time, so entry `N + 1` is not written before entry `N` completes.

Recovery replays from `replay_after_wal_entry_position + 1` and stops at the first missing position (for read-only recovery) or at the claiming writer's primary fence sentinel (see [Writer Fencing](#writer-fencing)), so unacknowledged entries after a gap are never replayed.
When claiming a shard after a pipelined crash, the new writer writes its primary fence sentinel at the first empty position, fills every subsequent empty slot up through the highest post-gap entry with fence sentinels, and writes a closing fence sentinel after the last such entry before appending new data entries.

### WAL Entry Format

Each WAL entry is an Apache Arrow IPC stream file.
The Arrow schema metadata includes:

- `writer_epoch`: decimal string containing the writer epoch that created the entry.
  Writers always overwrite this key (along with the other reserved WAL entry metadata keys) and strip caller-supplied values.
  Serial writers (`max_in_flight_wal_puts = 1`) and fence sentinels encode the epoch in canonical decimal form without a leading zero (for example `"6"`).
  Pipelined writers (`max_in_flight_wal_puts > 1`) encode data entries with a leading zero (`"0{epoch}"`, for example `"06"` for epoch 6), which still parses numerically as the epoch while marking the entry as pipelined (any value starting with `'0'` of length greater than 1).
- `generation`: decimal string containing the memtable generation the entry's batches belong to. A flush drains one memtable, so an entry never spans two generations. A reader rebuilds generation boundaries from this value. Absent in WAL-only mode, which holds no memtable.
- `fence_sentinel`: optional marker (`"true"`) for a data-less fence sentinel entry.
  A fence sentinel uses an empty Arrow schema, zero record batches, canonical `writer_epoch` (no leading zero), and `fence_sentinel = "true"`.
- `oldest_write_millis`: decimal string containing a writer wall-clock time, in UTC milliseconds since the Unix epoch, no later than the start of any write in the entry, including uploads of the Managed blob payloads the entry references. Writers stamp entries in WAL order. Absent on entries written before this key existed.

A normal WAL entry contains one or more record batches.
A fence sentinel entry contains no batches and is skipped during replay (though its `writer_epoch` still participates in fencing checks and epoch tracking).
Sentinels are used so an older writer collides on the next WAL position and discovers that it has been fenced, and to bridge post-gap holes left by a crashed pipelined writer.

During replay, readers track `max_seen_epoch`, the highest `writer_epoch` observed at any earlier WAL position, and enforce two epoch rules:

- **Higher epoch aborts replay**: if any entry has `writer_epoch` greater than the writer's claimed epoch (or, for read-only recovery, the snapshot manifest's `writer_epoch`), replay must abort (the writer has been fenced, or the read-only reader must reload the manifest and retry).
- **Lower-epoch pipelined orphans are skipped**: if an entry is marked as pipelined (leading-zero `writer_epoch`) and its `writer_epoch < max_seen_epoch`, replay must skip it without applying its batches, validating its generation order, or advancing the replayed WAL position.
  Such entries are unacknowledged post-gap orphans left by a crashed pipelined writer whose gap was bridged by a newer epoch's fence sentinel.
  Unmarked (canonical decimal) entries are never skipped by this rule, preserving acknowledged writes from non-pipelined writers.
  When `replay_after_wal_entry_position > 0` and replay encounters a pipelined entry, `max_seen_epoch` must also incorporate the epoch of the boundary entry at `replay_after_wal_entry_position` (or, if that entry was removed by WAL garbage collection, the highest `writer_epoch` among surviving entries at positions `<= replay_after_wal_entry_position`; if no earlier anchor survives while a pipelined entry remains above it, replay must fail rather than risk resurrecting an unacknowledged orphan).

### WAL Storage Layout

WAL entries live under `_mem_wal/{shard_id}/wal/`.
Filenames use bit-reversed 64-bit binary names with the `.arrow` suffix:

```text
_mem_wal/{shard_id}/wal/{bit_reversed_position}.arrow
```

The bit-reversal spreads sequential positions across object-store keyspace.
For example, position 5 is encoded as:

```text
1010000000000000000000000000000000000000000000000000000000000000.arrow
```

## SSTable

An SSTable is the immutable result of flushing a MemTable.
It is stored as a Lance dataset under its shard directory.
Its table columns carry the base table's field ids as of the MemTable's schema, not ids numbered afresh, since readers and the compactor match them to the base table's columns by field id.

!!! note
    Unlike a classic LSM sorted string table, a MemWAL SSTable is not sorted by key; random access is instead served by its BTree primary-key sidecar. It is called an SSTable because it is an immutable, persisted, indexed run.

### SSTable Storage Layout

An SSTable with generation `i` is written to:

```text
_mem_wal/{shard_id}/{random8}_gen_{i}/
```

`{random8}` is an 8-character random hex value generated for each flush attempt.
If a flush attempt fails, a retry writes a different directory instead of reusing a partially written one.
The shard manifest records the successful directory name in the SSTable's `path`.

### SSTable Accounting

Alongside `generation` and `path`, a shard manifest entry may record what the
SSTable holds, as the writer's MemTable accounted for it at flush:

- `in_memory_bytes`: payload size of the rows, summed over the MemTable's
  buffers as the window each one holds, plus the payload of the blob values
  the generation keeps in packed and dedicated sidecar files.
- `physical_rows`: rows held, counting the older duplicates of a primary key
  that the generation's deletion vector masks. A scan applying the deletion
  vector yields fewer.
- `primary_key_bytes`: total payload size of the primary-key columns over every
  row in `physical_rows`. Not a per-row size, which varies for a
  variable-length key.
- `oldest_write_millis`: earliest write wall-clock time covered by the SSTable,
  in UTC milliseconds since the Unix epoch. Writers record it from the clock
  before the MemTable's first write uploads any payload. After a crash they
  recover it from the oldest replayed WAL entry's `oldest_write_millis`, or
  record 0 if a replayed entry lacks the key. Base-table cleanup uses it to
  protect MemWAL managed blobs under `_blobs/` (see
  [Blob v2 Garbage Collection](blob.md#garbage-collection)).
- `blob_bytes`: total payload size of out-of-line blob values (managed blobs or
  legacy sidecars) referenced by the SSTable, summed over every row in
  `physical_rows`. Absent when the SSTable has no out-of-line blobs or predates
  this field.

The size fields are estimates of payload, not bounds on what reading the SSTable
costs: they exclude the per-array structure a reader materializes, and
`primary_key_bytes` is not the size of any encoded form of the key. A consumer
budgeting memory from them adds its own headroom.

All five fields are optional. An entry written before they existed records none
of them, and a reader must not treat an absent value as zero;
`primary_key_bytes` is also absent on a table with no primary key, and
`blob_bytes` is absent when the SSTable has no out-of-line blobs. When
`oldest_write_millis` is absent on an SSTable in the shard manifest, base-table
cleanup must treat the SSTable's write age as unbounded and keep every
`_blobs/` object for that run.

The SSTable directory is a standard Lance dataset written with the base table's data storage version.
Each SSTable is written as one fragment.
Additional MemWAL sidecars may be present:

```text
{random8}_gen_{i}/
├── _versions/
│   └── {version}.manifest
├── _deletions/                         # Present when within-SSTable dedup deletes rows
├── _indices/                           # Present when maintained user indexes are built
│   └── {index_uuid}/
├── _pk_index/                          # Primary-key sidecar BTree, not a manifest index
└── bloom_filter.bin                    # Primary-key bloom filter
```

The exact Lance dataset internals follow the [Lance table storage layout](layout.md).

### SSTable Row Order

SSTable rows are written in forward insert order.
Physical row offsets increase with write time.
For a duplicate primary key within one SSTable, the newest row has the largest physical offset.

Primary-key SSTables use a deletion vector to expose last-write-wins semantics.
During flush, the writer scans rows in forward order, keeps the last occurrence of each primary key, and marks all earlier duplicate offsets deleted.
The deletion vector is attached to fragment 0 in the SSTable's Lance manifest.

Append-only SSTables without a primary key do not perform primary-key deduplication and retain every row.

### Tombstone Rows

Delete operations are represented as rows with the internal `_tombstone` column.
Tombstone rows follow the same forward row ordering and deletion-vector rules as ordinary rows.
If the newest row for a primary key is a tombstone, the deletion vector keeps that tombstone row and hides older rows for the key.
Read planning then filters `_tombstone = false`, so the key is absent from query results.

### SSTable Primary-Key Sidecars

Primary-key MemTables maintain an implicit BTree for primary-key deduplication, independent of `maintained_indexes`.
When a primary-key MemTable is flushed, the SSTable writes two primary-key sidecars:

- `bloom_filter.bin` stores the SSTable's primary-key bloom filter and lets point lookups skip SSTables that cannot contain the queried key.
- `_pk_index/` stores a standalone BTree over primary-key values to forward row ids.

The `_pk_index/` sidecar is not a maintained user index, is not registered in the SSTable's Lance manifest, and has no manifest UUID.
Its identity is its immutable SSTable path.
Readers open it directly from `{sstable_path}/_pk_index`.

The `_pk_index/` directory is a Lance scalar BTree index store:

```text
_pk_index/
├── page_data.lance
└── page_lookup.lance
```

Readers load this directory as a BTree index using `BTreeIndexDetails` with default parameters.
The primary-key index type is the Arrow type of the primary-key column for a single-column primary key, or `Binary` for a composite primary key.

The `page_lookup.lance` file has the following schema:

| Column       | Type                    | Nullable | Description                                    |
|--------------|-------------------------|----------|------------------------------------------------|
| `min`        | {PrimaryKeyIndexType}   | true     | Minimum primary-key index value in the page    |
| `max`        | {PrimaryKeyIndexType}   | true     | Maximum primary-key index value in the page    |
| `null_count` | UInt32                  | false    | Number of null values in the page              |
| `page_idx`   | UInt32                  | false    | Page number pointing into `page_data.lance`    |

The `page_data.lance` file has the following schema:

| Column   | Type                  | Nullable | Description                                                       |
|----------|-----------------------|----------|-------------------------------------------------------------------|
| `values` | {PrimaryKeyIndexType} | true     | Sorted primary-key index values                                   |
| `ids`    | UInt64                | false    | Forward row ids corresponding to each primary-key index value     |

For a single-column primary key, the indexed value stores the primary-key scalar directly.
For a composite primary key, the indexed value stores an order-preserving binary tuple encoding of all primary-key columns in primary-key column order.
Each tuple column is encoded as:

- `0x00` for null.
- `0x01` followed by the non-null value encoding otherwise.

Supported non-null value encodings are:

- Signed integers and date values: sign-flipped 8-byte big-endian integer bytes.
- Unsigned integers: 8-byte big-endian unsigned integer bytes.
- Boolean: one byte, `0x00` for false and `0x01` for true.
- UTF-8 and binary values: raw bytes, with each `0x00` byte escaped as `0x00 0xff`, followed by a `0x00 0x00` terminator.

This encoding is injective and preserves primary-key tuple ordering under lexicographic byte comparison.
Composite primary-key columns must use one of the supported encodings above.

The sidecar row ids are in the same forward row-position space as the data files, deletion vector, and maintained user indexes.
The sidecar is used for cross-generation membership and block-list checks.
It is not used to choose the newest row inside the same SSTable; the deletion vector has already hidden older same-generation duplicates.

### Maintained User Indexes

When the MemWAL index names indexes to maintain -- in `maintained_indexes`, or every index the table has when `maintain_all_indexes` is set -- flush may build matching indexes inside the SSTable.
These index files live in the SSTable's `_indices/{index_uuid}/` directory and are recorded in the SSTable's Lance manifest.
The implicit primary-key BTree sidecar is not included in `maintained_indexes` and does not live under `_indices/`.

These indexes use the same row-position space as the forward-written data files.
If the SSTable has a primary key, its deletion vector masks stale duplicate rows for indexed reads as well.

### SSTable Compaction

SSTables are compacted into the base table in ascending generation order within each shard.
Lower generation numbers are older and must be compacted before higher generation numbers.
SSTable compaction uses merge-insert semantics so newer rows overwrite older rows for the same primary key.

## Shard Manifest

Each shard has a versioned manifest.
The latest shard manifest is the source of truth for shard-local state.

### Shard Manifest Contents

The manifest contains:

- **Identity**: `shard_id`, `shard_spec_id`, and `shard_field_entries`.
- **Fencing state**: `writer_epoch`.
- **WAL pointers**: `replay_after_wal_entry_position` and `wal_entry_position_last_seen`.
- **SSTable generation state**: `current_generation` and `sstables`.
- **Lifecycle state**: `status`, either `ACTIVE` or `SEALED`.

`shard_field_entries` stores computed shard field values as raw Arrow scalar bytes keyed by `ShardingField.field_id`.
The matching `ShardingField.result_type` determines how to decode each value.
For example, `int32` values are four little-endian bytes and `utf8` values are raw UTF-8 bytes.

`replay_after_wal_entry_position` is the most recent 1-based WAL position covered by an SSTable.
The default value 0 means no WAL entry has been covered and recovery starts at position 1.

`wal_entry_position_last_seen` is a best-effort hint for a WAL position within the contiguous durable prefix observed at manifest update time.
It may lag behind the true tail because it is not updated on every WAL write, so recovery must still probe or list WAL files to find the actual tail.
However, writers must never advance `wal_entry_position_last_seen` past the first missing WAL position (gap) in the contiguous durable prefix — otherwise a claiming writer probing forward from the hint could place its primary fence sentinel beyond an earlier gap and cause MemTable replay to abort.

`current_generation` is the generation number to assign to the next SSTable created by flushing the MemTable.
Each entry in `sstables` records a published SSTable's `generation` and `path`.

`status = SEALED` marks a reversible in-flight drop-table operation.
Sealed shards refuse new writer claims.

The manifest is serialized as the `ShardManifest` protobuf message.

<details>
<summary>ShardManifest protobuf message</summary>

```protobuf
%%% mem_wal.message.ShardManifest %%%
```

</details>

### Shard Manifest Versioning

Manifest versions start at 1.
Each update writes a new immutable protobuf file:

```text
_mem_wal/{shard_id}/manifest/{bit_reversed_version}.binpb
```

Writers use put-if-not-exists or atomic rename, depending on storage support.
If two processes race to write the same next version, one wins and the other reloads and retries.

After a successful version write, the writer best-effort updates:

```json
{"version": <new_version>}
```

in:

```text
_mem_wal/{shard_id}/manifest/version_hint.json
```

Readers use `version_hint.json` as a starting point and then probe subsequent versions until a version is missing.
The latest manifest is the last existing version.

## MemWAL Index Details

The MemWAL index is stored inline in the base table's `IndexMetadata`.
It is a system index with no file directory.
The `index_details` field contains a `MemWalIndexDetails` protobuf message.

Important fields:

- `sharding_specs`: sharding configuration used by writers and shard pruning.
- `maintained_indexes`: names of base-table indexes to maintain in MemTables and SSTables. Ignored when `maintain_all_indexes` is set.
- `maintain_all_indexes`: maintain every index the table has rather than the names above. The set is resolved from the table's indexes each time a MemTable is built, so an index created after the MemWAL was installed is picked up and a dropped one falls out. An index the writer cannot mirror is skipped, so introducing one does not make the table unwritable; a name in `maintained_indexes` that it cannot mirror is an error instead, because the caller asked for that index. The field carries presence: absent and empty `maintained_indexes` mean maintain nothing, while set and empty means maintain everything.
- `writer_config_defaults`: string map of default writer configuration values persisted for all writers.
- `compacted_sstables`: per-shard compaction progress, updated atomically with base-table compaction commits.
- `index_catchup`: per-index coverage progress after data has been compacted into the base table.
- `snapshot_ts_millis`, `num_shards`, and `inline_snapshots`: optional shard snapshot fields for read optimization.

A shard absent from `index_catchup` for an index means that index is *not* known
to have caught up, so the shard's SSTables must be retained until some commit
records that it has.

Catch-up is derived at commit time, not reported by the writer. An index whose segments together span every fragment live at the transaction's read version holds every row compaction had copied into the base table by then, so the commit records it as caught up to that version's `compacted_sstables`. That is the only proof available — nothing maps a compaction generation to the fragments its rows landed in — so covering the table as the transaction read it is how an index shows it covered those rows. Fragments appended since that read are a later catch-up gap and are not required.

Two rules bound what a commit may record. It never credits more than its own `compacted_sstables`, and it clamps to that value, so a position can only describe generations the base table has actually taken in. Otherwise it never lowers a position an index already held, provided that index is unchanged by this commit. "Unchanged" compares each segment's UUID together with its fragment bitmap, not the UUID alone, because an operation can prune the bitmap in place while keeping the UUID; the remaining metadata does not affect which rows the index answers for. An index this commit changes keeps no position it cannot re-earn.

Because the position is derived rather than transmitted, it cannot go stale between inspection and commit, and it survives rebase — `read_version` is fixed for a transaction's life, so what a commit can prove does not move, though a rebased attempt may record a different result because the head it commits against has changed. Any commit can earn a position, so an ordinary index build that happens to cover the table records catch-up as a side effect. A dedicated repair is still needed where no such commit occurs, or where an index does not yet span the table.

An index trivially covers a read version with no fragments, so a table whose rows have all been deleted is credited and its SSTables can be retired.

The read version's `compacted_sstables` count only when its MemWAL index has the same `dir_id` as the one this commit publishes. A MemWAL disabled and set up again may reuse shard ids and generations, and the old WAL's progress says nothing about the new one's rows.

Shard snapshots, when present, use the following Lance file schema:

| Column                     | Type                         | Nullable | Description                                            |
|----------------------------|------------------------------|----------|--------------------------------------------------------|
| `shard_id`                 | Utf8                         | false    | Shard UUID string                                      |
| `shard_spec_id`            | UInt32                       | false    | Sharding spec that produced the shard                  |
| `shard_field_{field_id}`   | `ShardingField.result_type`  | false    | Computed shard field value for the given sharding field |

The MemWAL index data is stored inline.
Readers discover the latest shard set by listing `_mem_wal/` shard directories and reading shard manifests.

<details>
<summary>MemWalIndexDetails protobuf message</summary>

```protobuf
%%% mem_wal.message.MemWalIndexDetails %%%
```

</details>

## Sharding

A **ShardingSpec** defines how rows map to shards.
Each spec has a positive `spec_id` and one or more `ShardingField` entries.
Each shard manifest records the `shard_spec_id` and the computed shard field values for that shard.
`spec_id = 0` means the shard was manually created and is not governed by a sharding spec.

Each `ShardingField` contains:

- `field_id`: stable identifier for the computed shard field.
- `source_ids`: field IDs of source columns in the Lance schema.
- `transform`: well-known transform name, when using built-in transform evaluation.
- `expression`: reserved custom expression text, mutually exclusive with `transform`.
- `result_type`: Arrow type name for the computed value.
- `parameters`: transform-specific string parameters.

The supported built-in transforms are:

- `unsharded`: takes no source columns, always returns `int32` value 0, and creates one shard.
- `bucket`: takes one source column and `num_buckets`, hashes the value, and returns an `int32` bucket id in `[0, num_buckets)`.
- `identity`: takes one source column and returns the raw scalar value as the shard value.

`bucket` computes a deterministic 32-bit hash with seed 0 and then computes:

```text
(hash & i32::MAX) % num_buckets
```

`num_buckets` must be in `[1, 1024]`.
Null bucket values hash to 0 and therefore map to bucket 0.
See [Appendix 3: Bucket Hashing](#appendix-3-bucket-hashing) for the exact hash algorithm and test vectors.

The `bucket` transform supports scalar boolean, integer, floating-point, date32, time, timestamp, utf8, and large_utf8 source types.
The `identity` transform supports scalar boolean, integer, utf8, and large_utf8 source types.

The `year`, `month`, `day`, `hour`, `multi_bucket`, and `truncate` transform names are not supported MemWAL sharding transforms and must not be used in `ShardingSpec.transform`.

## Storage Layout

The MemWAL storage layout is:

```text
{table_path}/
├── _versions/
│   └── ...                              # Base table manifests, including __lance_mem_wal index metadata
├── _indices/
│   └── ...                              # Ordinary base table index files; MemWAL index has no files
└── _mem_wal/
    └── {shard_id}/
        ├── manifest/
        │   ├── {bit_reversed_version}.binpb
        │   └── version_hint.json
        ├── wal/
        │   ├── {bit_reversed_position}.arrow
        │   └── ...
        └── {random8}_gen_{generation}/
            ├── _versions/
            │   └── {version}.manifest
            ├── _deletions/
            ├── _indices/
            │   └── {index_uuid}/
            ├── _pk_index/
            └── bloom_filter.bin
```

Some SSTable subdirectories are conditional.
For example, `_deletions/` is present only when the SSTable's Lance manifest references a deletion vector, `_indices/` is present only when maintained user indexes are built, and `_pk_index/` plus `bloom_filter.bin` are meaningful for primary-key tables.

## Implementation Expectation

This document specifies the storage layout and observable reader and writer invariants.
Implementations may choose different in-memory structures, buffering policies, background scheduling, and query execution plans.

An implementation is compatible when it:

1. Writes WAL entries, shard manifests, SSTables, and MemWAL index metadata using the documented layout.
2. Preserves WAL position, writer fencing, and manifest versioning invariants.
3. Exposes last-write-wins semantics for primary-key tables.
4. Preserves append-only semantics for tables without primary keys.
5. Maintains generation ordering when compacting SSTables into the base table.

## Writer Expectations

A writer operates on one shard and is responsible for:

1. Claiming the shard with epoch-based fencing.
2. Appending WAL entries in sequential 1-based positions.
3. Maintaining in-memory MemTable state.
4. Flushing MemTables to SSTable Lance datasets.
5. Updating the shard manifest after an SSTable is durably written.

### Writer Fencing

Writers use `writer_epoch` to enforce single-writer semantics per shard.

To claim a shard:

1. Load the latest shard manifest.
2. Verify the shard is `ACTIVE`.
3. Increment `writer_epoch`.
4. Atomically write a new manifest version.
5. If the manifest write loses a race, reload and retry.
6. Unless this is the first epoch (`writer_epoch == 1`, a fresh shard with no predecessor), write a fence sentinel at the first empty WAL position at or after `replay_after_wal_entry_position + 1`, **before replaying**:
    - Re-check the latest manifest epoch before attempting the put-if-not-exists; abort if a higher epoch has claimed the shard.
    - If the put collides, re-check the manifest epoch (aborting if fenced), find the next empty WAL position, and retry.
    - After the primary fence sentinel lands at `p_fence`, inspect for any post-gap entries beyond `p_fence` left by a crashed pipelined writer (across all listed positions when using a directory listing, or across `(p_fence, p_fence + 4)` — the protocol ceiling of 4 in-flight PUTs — when probing forward from the contiguous-prefix `wal_entry_position_last_seen` hint).
      If any exist, fill every subsequent empty slot with a fence sentinel and write a closing fence sentinel at `p_tail` past the highest existing entry, re-checking the manifest epoch before each put and advancing past any colliding slot.
      Otherwise `p_tail = p_fence`.
7. When recovering MemTable state, replay the WAL from `replay_after_wal_entry_position + 1` up to (and stopping at) `p_fence`, then re-check the manifest epoch before accepting writes:
    - Replay covers every valid entry strictly before `p_fence`, including entries an older epoch wrote after the manifest claim before the sentinel landed.
    - A missing entry at or before `p_fence` violates the contiguous pre-fence prefix and must abort replay (after checking fencing).
    - Unacknowledged post-gap entries beyond `p_fence` are not replayed.
    - Subsequent WAL appends by this writer begin at `p_tail + 1` (in WAL-only mode, skip MemTable replay, seed the next append position at `p_tail + 1`, and re-check the manifest epoch before starting background WAL PUTs).

Before a manifest update, a writer verifies its local epoch is still current:

- If `local_writer_epoch == stored_writer_epoch`, the writer may proceed.
- If `local_writer_epoch < stored_writer_epoch`, the writer has been fenced and must abort.

WAL append conflicts also detect fencing.
If an older writer collides with a newer writer's WAL entry at the same position, it reloads the manifest and observes the higher epoch.
Fence sentinel entries make this collision path explicit without storing data batches.

After writing a startup fence sentinel at `p_fence`, a pipelined writer (`max_in_flight_wal_puts > 1`) keeps WAL PUT concurrency at `1` until both its next position to commit (`next_commit_pos`) and its next position to allocate (`next_pos`) reach `p_fence + 4` (the protocol ceiling of 4 in-flight PUTs) — that is, positions `p_fence + 1` through `p_fence + 3` commit serially, and pipelining begins at position `p_fence + 4`.
During this serial warm-up, a collision with a late predecessor orphan advances to the next position after verifying the manifest epoch is still current; once past the warm-up window, any first-attempt slot collision self-fences the writer.

## Background Job Expectations

Background jobs compact SSTables into the base table and remove obsolete shard data.

### SSTable Compactor

SSTables must be compacted into the base table in ascending generation order within each shard.
The compaction uses Lance merge-insert semantics and updates `compacted_sstables[shard_id]` atomically with the base-table commit.

On commit conflict, a compactor reloads the conflicting base-table version:

- If the committed `compacted_sstables[shard_id]` is already greater than or equal to the generation being compacted, the compactor skips that generation.
- Otherwise, the compactor retries from the latest base-table version.

### Garbage Collector

The garbage collector may remove obsolete SSTables after:

1. The SSTable has been compacted into the base table.
2. Every index a query may rely on has caught up to cover the SSTable's generation, or the SSTable is no longer needed for indexed reads. An index absent from `index_catchup` has *not* caught up, so this condition is not met for it.
3. No retained base-table version needs the SSTable for time travel or consistency.

!!! warning
    Deleting WAL files can weaken writer fencing and pipelined orphan filtering.

    Fencing detects a stalled writer when its put-if-not-exists for the next WAL entry collides with a newer writer's entry at the same position.
    If garbage collection has removed that WAL file, the stalled writer may write into empty space with an old `writer_epoch`.
    Implementations that garbage collect WAL files must compensate for fencing by re-checking fence state after WAL writes, partitioning WAL positions by epoch, or otherwise preventing stale writers from landing at positions that have been garbage collected.

    Removing `replay_after_wal_entry_position` (or deleting the highest-epoch entries at or before `replay_after_wal_entry_position`) when `replay_after_wal_entry_position > 0` and higher pipelined entries exist or may subsequently be written weakens or removes the boundary epoch anchor required by replay — causing replay to abort if no entry `<= replay_after_wal_entry_position` survives, or risking resurrection of a lower-epoch pipelined orphan if only lower-epoch entries survive at or before `replay_after_wal_entry_position`.
    Whenever `replay_after_wal_entry_position > 0` and higher pipelined entries exist or may subsequently be written, implementations that garbage collect WAL files must preserve either the boundary entry at `replay_after_wal_entry_position` or a surviving entry at or before `replay_after_wal_entry_position` whose `writer_epoch` equals the maximum `writer_epoch` across all entries at positions `<= replay_after_wal_entry_position` (not merely an arbitrary lower-epoch entry).

## Restore

Restoring a table with a MemWAL to an earlier version is not supported: a restore is rejected when the current or the target version has a MemWAL. A restore rolls back the base table and the MemWAL index (`compacted_sstables`, `index_catchup`) but not shard state: SSTables, WAL entries and MemTables written since remain visible, and SSTables garbage-collected since may leave compacted rows unreadable. Catch-up credit likewise assumes rows a transaction read as deleted stay deleted.

## Reader Expectations

### LSM Tree Merging Read

For primary-key tables, readers merge rows from the base table, SSTables, and optionally in-memory MemTables by primary key.
The newest row wins.

Freshness ordering within one shard is:

1. The active MemTable wins over every SSTable and the base table.
2. Among SSTables, higher generation wins.
3. Any uncompacted SSTable wins over the base table.
4. Within the active MemTable, higher row position wins.
5. Within an SSTable, its deletion vector has already hidden older duplicate primary-key rows.

For freshness comparisons, the base table uses the sentinel generation 0.
SSTable generations are positive.
This ordering applies only to sources selected for the same read plan.
Readers must not include an SSTable that is already covered by the base table according to `compacted_sstables[shard_id]`, because otherwise the positive SSTable generation would incorrectly outrank base-table rows during deduplication.
Rows from different shards do not need primary-key deduplication if the sharding spec guarantees that each primary key maps to exactly one shard.

Append-only tables without a primary key do not perform primary-key deduplication.
Rows from all selected sources are distinct appended rows.

### Tombstones

Readers must treat `_tombstone = true` rows as delete markers.
In SSTables, deletion vectors first resolve same-generation duplicate primary keys.
Then query planning filters tombstone rows from user-visible results.
In active in-memory MemTables, the newest visible row position for a primary key wins; if that row is a tombstone, the key is absent.

### Reader Consistency

Reader consistency depends on:

1. Whether the reader can access active in-memory MemTables.
2. Whether shard metadata comes from latest shard manifests or from an older MemWAL index snapshot.

Strong consistency requires active in-memory MemTable access for relevant shards and direct reads of latest shard manifests.
Otherwise, reads are eventually consistent because unflushed data or newly-created shards may be absent from the read plan.

Reading a stale MemWAL index snapshot does not corrupt last-write-wins ordering, but it can reduce freshness:

- If a compacted SSTable is still listed, readers must skip it when `generation <= compacted_sstables[shard_id]`.
    For primary-key tables, including it would let an older SSTable row outrank newer base-table contents because SSTable generations are positive and the base table is modeled as generation 0.
    For append-only tables, including it would return the same append twice.
- If a garbage-collected SSTable is still listed, readers may skip it after failing to open it because its data must already be in the base table or be filtered out by `compacted_sstables`.
- If a new SSTable is not listed, the read is consistent with the older snapshot but may miss fresher data.

Readers that require latest shard membership should list `_mem_wal/` and read shard manifests instead of relying only on snapshots.

### Query Planning

A query planner collects sources from:

1. The base table.
2. SSTables that are not yet safely replaceable by base-table indexed reads.
3. Active in-memory MemTables, when available and required by the requested consistency level.

Each source is tagged with its shard and freshness tier.
SSTable sources are also tagged with their generation.
For primary-key reads, the planner applies LSM deduplication across selected sources.
For append-only reads, the planner concatenates selected sources without primary-key deduplication.

Bloom filters and `_pk_index/` sidecars help prune SSTables during point lookups and cross-generation deduplication.

### Shard Pruning

When sharding specs are available, the planner evaluates query predicates against shard fields and skips shards whose computed shard values cannot match.

For example, with `bucket(user_id, 10)` and predicate `user_id = 123`:

1. Compute the bucket id for `123`.
2. Scan only shards whose manifest has the same computed bucket value.
3. Skip all other bucket shards.

### Indexed Read Plan

When data is compacted from an SSTable into the base table, base-table indexes may lag behind the data commit.
`index_catchup` records which compacted generation each base-table index covers.

If an indexed query needs index `I` and `I` has only caught up to generation `G` while `compacted_sstables[shard_id]` is higher, the planner should read the gap from SSTable indexes instead of scanning unindexed base-table rows.
Once index `I` catches up, the planner can use the base-table index for those compacted rows.

## Appendices

### Appendix 1: Writer Fencing Example

Initial shard manifest:

```text
version: 1
writer_epoch: 5
replay_after_wal_entry_position: 10
wal_entry_position_last_seen: 12
status: ACTIVE
```

Writer A loads version 1, claims epoch 6, and writes manifest version 2.
Before replaying entries 11 and 12 (from epoch 5), Writer A writes a fence sentinel at position 13 (`writer_epoch = "6"`, `fence_sentinel = "true"`), stops replay at sentinel 13, and appends WAL data entries 14 and 15 with `writer_epoch = "6"`.

Writer B then loads version 2, claims epoch 7, and writes manifest version 3.
Before replaying, Writer B writes a fence sentinel at position 16 (`writer_epoch = "7"`, `fence_sentinel = "true"`).
(If Writer A had raced and written entry 16 first, Writer B's put at 16 would collide; Writer B would re-check manifest version 3, confirm epoch 7 is still current, place its sentinel at 17 instead, and replay through 16 so Writer A's acknowledged write is included.)
With its sentinel at 16, Writer B replays entries 11 through 15 (skipping sentinel 13), stops at sentinel 16, and appends WAL data entries 17 and 18 with `writer_epoch = "7"`.

When Writer A later tries to append at position 16, its put-if-not-exists collides with Writer B's sentinel at 16, so it reloads the manifest, sees stored epoch 7 while its local epoch is 6, and aborts.
The same epoch check fences Writer A if it tries to flush or update the shard manifest.

Recovery starts from `replay_after_wal_entry_position + 1`, which is entry 11.
Entries 11, 12, 14, 15, 17, and 18 are valid replay inputs (sentinels 13 and 16 contain no batches and are skipped).

If Writer A had instead used pipelined WAL writes (`max_in_flight_wal_puts > 1`), it would first commit Zone-1 serial warm-up entries 14, 15, and 16 (`writer_epoch = "06"`) after sentinel 13 and begin pipelining at position 17 (`p_fence + 4`).
If Writer A then crashed after persisting entry 18 (`writer_epoch = "06"`) while entry 17 failed, Writer B (epoch 7) would write its primary fence sentinel at 17, bridge the post-gap tail by writing a closing fence sentinel at 19, stop its own replay at 17 (replaying entries 11, 12, 14, 15, and 16), and append new data starting at 20.
Any subsequent replay traversing past position 17 observes `max_seen_epoch = 7` at sentinel 17 and skips entry 18 (`"06"`, epoch `6 < 7`), preventing the unacknowledged write from being resurrected.

### Appendix 2: Concurrent Compactor Example

Initial state:

```text
MemWAL index:
  compacted_sstables: {shard: 5}

Shard manifest:
  current_generation: 8
  sstables:
    - generation: 6, path: "abc12345_gen_6"
    - generation: 7, path: "def67890_gen_7"
```

Two compactors both try to compact the SSTable at generation 6.
Compactor A commits first and updates `compacted_sstables[shard]` to 6 in the same base-table commit as the data.
Compactor B then hits a commit conflict, reloads the latest MemWAL index, sees `compacted_sstables[shard] >= 6`, skips generation 6, and continues with generation 7.

The MemWAL index is the authoritative compaction-progress record because it is committed atomically with the base-table data changes.

### Appendix 3: Bucket Hashing

The bucket transform hash uses 32-bit wrapping arithmetic with these mixing functions.
Right shifts in `fmix` are logical shifts of the `u32` bit pattern.

```text
mix_k1(k) = rotl32(k * 0xcc9e2d51, 15) * 0x1b873593
mix_h1(h, k) = rotl32(h ^ k, 13) * 5 + 0xe6546b64
fmix(h, len) =
    h = h ^ len
    h = (h ^ (h >> 16)) * 0x85ebca6b
    h = (h ^ (h >> 13)) * 0xc2b2ae35
    h ^ (h >> 16)
```

Signed and unsigned casts use two's-complement wrapping.
Values are normalized and hashed as follows:

- `bool`: `false` as `0`, `true` as `1`, then `hash_i32`.
- `int8`, `int16`, `int32`, `uint8`, `uint16`, `uint32`, `date32`, `time32`: cast to `i32`, then `hash_i32`.
- `int64`, `uint64`, `timestamp`, `time64`: cast to `i64`, then `hash_i64`.
- `float32`: `-0.0` and `+0.0` normalize to bits `0`; all NaNs normalize to `0x7fc00000`; other values use IEEE 754 bits cast to `i32`, then `hash_i32`.
- `float64`: `-0.0` and `+0.0` normalize to bits `0`; all NaNs normalize to `0x7ff8000000000000`; other values use IEEE 754 bits cast to `i64`, then `hash_i64`.
- `utf8` and `large_utf8`: hash the UTF-8 bytes with `hash_bytes`.

The helper hashes are:

```text
hash_i32(v) = fmix(mix_h1(0, mix_k1(v)), 4)

hash_i64(v) =
    low = low 32 bits of v as i32
    high = high 32 bits of v as i32
    fmix(mix_h1(mix_h1(0, mix_k1(low)), mix_k1(high)), 8)

hash_bytes(bytes) =
    h = 0
    for each complete 4-byte little-endian chunk:
        h = mix_h1(h, mix_k1(chunk_as_i32))
    for each remaining byte:
        h = mix_h1(h, mix_k1(sign_extend_i8(byte)))
    fmix(h, byte_length)
```

Test vectors for `num_buckets = 8`:

- `int32` or `date32`: `1 -> 2`, `2 -> 7`, `null -> 0`, `3 -> 1`.
- `utf8`: `"a" -> 1`, `"b" -> 5`, `null -> 0`.
- `bool`: `true -> 2`.
- `float32`: `1.25 -> 0`.
- `float64`: `1.25 -> 0`.
