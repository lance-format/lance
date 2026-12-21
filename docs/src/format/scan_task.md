# Portable Scan Tasks

!!! warning "Experimental"

    This protocol may change incompatibly without a separate vote. The PMC
    may request such changes during stabilization. If the stabilization vote
    fails or expires, the feature will be removed. Scan tasks exist only
    during execution, so changing or removing the protocol requires no table
    rewrite. Design discussion: [#13433](https://github.com/lance-format/lance/discussions/13433).

A coordinator divides a scan of one published table version into tasks.
It sends the same `ScanDescriptorProto` to every worker and a separate
`ScanAssignmentProto` for each task. Executing every task once must return
the same rows, with the same multiplicities, as the original scan. The
protocol defines no ordering across tasks.

[`protos/scan_task.proto`](https://github.com/lance-format/lance/blob/main/protos/scan_task.proto)
defines the messages. Deploy the same Lance version on the coordinator
and workers. Workers check `protocol_version`, which is 1 in both the
descriptor and the assignment. Any incompatible change to the encoding
or semantics requires a new protocol version in both messages.

## Scan request

The descriptor's `request` contains the encoded `ScanRequestProto`.
In protocol version 1, the coordinator must supply exactly three fields
of [`TableIdentifier`](https://github.com/lance-format/lance/blob/main/protos/table_identifier.proto)
in `request.table` — `uri` (string, field 1), `version` (uint64, field 2)
and `manifest_etag` (string, field 3). It must omit `serialized_manifest`
(field 4) and leave `storage_options` (field 5) empty. Workers open the
planned version with their own storage options.

The coordinator must copy the [table UUID](table/index.md#table-uuid) into
`table_uuid` when present and must omit the field otherwise.

### Snapshot identity

The coordinator must set `snapshot_id` if the manifest has both a
nonzero commit timestamp and a `transaction_file` of the form
`<read-version>-<uuid>.txn`. Otherwise it must omit the field. The read
version is one or more ASCII decimal digits. The UUID must be non-nil.
Accept 32 hexadecimal digits or the hyphenated form (8-4-4-4-12), the
latter optionally enclosed in braces or prefixed by `urn:uuid:`. Hex digits
and the prefix are case-insensitive. Preserve the original filename.

Encode a JSON array with these elements in order.

1. The string `lancedb-query-snapshot-v1`.
2. The exact table URI string.
3. The exact manifest object path within the store, including the table
   path but excluding any scheme, authority or leading slash.
4. The manifest version as an unsigned decimal JSON number.
5. The complete `transaction_file` string.
6. The commit timestamp in nanoseconds since the Unix epoch as a decimal
   **string**.

Use UTF-8 without a byte order mark, whitespace outside strings or a
trailing newline. Write decimal integers without leading zeros. Escape
quotes and backslashes as `\"` and `\\`. Use `\b`, `\t`, `\n`, `\f` and
`\r` for their respective control characters and lowercase `\u00xx` for
other characters below U+0020. Leave all other characters unchanged.
Prefix the lowercase hexadecimal SHA-256 digest of these bytes with `v1:`.

For the exact input
`["lancedb-query-snapshot-v1","s3://example/t","t/_versions/1.manifest",1,"0-12345678-1234-4123-8123-123456789abc.txn","1700000000000000000"]`
the snapshot identity is
`v1:a2c0256ab566d1daa8bc86a939ca405b31d8dbac4bdb0f379c4745ff954e3d8b`.

### Projection and predicates

`columns` specifies the projection in output order. Each entry must be a
top-level field name, a dot-separated nested field path, a system column
name or the wildcard `*`. Enclose a path component containing a literal
dot or backtick in backticks. Double each backtick inside the component.

`*` expands in place to all stored top-level fields in table order.
For every other entry, the output column name is the exact entry string.
Output names must be unique after expansion. An empty list preserves
the matching row count with zero output columns.

System columns must be requested explicitly. Version 1 supports `_rowid`,
`_rowaddr` and `_rowoffset`. Tables with [stable row IDs](table/row_id_lineage.md)
also support `_row_created_at_version` and `_row_last_updated_at_version`.

Each entry in `predicates` encodes a Substrait `ExtendedExpression` with
exactly one Boolean scalar expression. Workers keep a row only when every
predicate evaluates to true. An empty predicate list accepts every live
row in the assigned slices.

Version 1 builds the predicate base schema from stored fields in table
order. Drop each top-level field containing a FixedSizeList, Decimal32
or Decimal64, including inside a List, LargeList, Map or Struct. Field
references use positions in the resulting schema. This rule applies only
to predicates.

The coordinator rejects volatile functions and binds time-dependent values
such as `now()` to one query start time across all predicates. It must
reject a predicate unless every zoned timestamp literal, cast and try-cast
retains its time unit and time zone in the expression the worker evaluates
after decoding. This includes timestamps nested in compound types. Any
fragment pruning must use the predicates decoded from the request.

## Tasks and assignments

For a plan with `N` tasks, the coordinator must assign consecutive task IDs
from zero through `N - 1`. Each `FragmentSliceProto` selects the half-open
physical range `[row_offset, row_offset + row_count)` in `fragment_id`.
Deleted rows still occupy offsets. The end must fit within both the
fragment's physical row count and `2^32`.

The coordinator must ensure that each `ScanTaskProto` contains at least
one slice, every `row_count` is positive and slices of the same fragment
are disjoint within and across tasks. Workers need not repeat these three
checks.

The descriptor contains one `task_digests` entry per task in task ID
order. Each assignment carries the same `task_set_id` and exactly one
`AssignedScanTaskProto` in `tasks`. Its `task_id` indexes the digest list
and its `task` holds the encoded `ScanTaskProto`. A plan with no tasks
has an empty digest list and no assignments.

## Task digests and task-set ID

Use the exact bytes in `request` and `task`. Re-encoding a decoded protobuf
message can change its bytes. Encode context strings in UTF-8 without a
terminator. All hashes below produce 32 raw bytes.

1. For each task, apply BLAKE3 in derive-key mode with context
   `lance scan task v1` and the task bytes as key material. Store the
   result at `task_digests[task_id]`.
2. Hash the request bytes with unkeyed BLAKE3. Append `N` as an unsigned
   64-bit little-endian integer to that hash, then append all task digests
   in task ID order without separators.
3. Use the resulting bytes as key material for BLAKE3 in derive-key mode
   with context `lance scan task set v1`. The result is `task_set_id`.

These checks detect mixed plans and altered tasks. They provide no
authentication of the coordinator.

### Test vector

For a request with no optional identities and two tasks, the following
values are hexadecimal. Each task selects the first three physical rows
of the fragment with the same ID as the task.

| Value | Bytes |
|---|---|
| `request` | `0a150a0e73333a2f2f6578616d706c652f7410011a016512026964` |
| Unkeyed request hash | `d4db2c54d35eb8ec49807329b18f1f82706ca0d3cc7355fd34272d4a8975753f` |
| Task 0 | `0a021803` |
| `task_digests[0]` | `774cc2b9f436f55494a68619bb96bdd2c2e442b746146713bf07e8a4633aa174` |
| Task 1 | `0a0408011803` |
| `task_digests[1]` | `c43b23bc04155054a59e7ffcdea8c48402335a72df71e61d319c5b07c32baf6a` |
| `task_set_id` | `be4c3b1fe60171f735cd314cab2fea3ac4142a228e9e73680130cf37f917a9ac` |

## Worker validation

Before scanning rows, the worker must reject malformed protobuf messages
and refuse execution if any of the following checks fail.

1. Both protocol versions equal 1 and every task digest is 32 bytes long.
2. The assignment's task-set ID matches the ID computed from the descriptor.
   The assignment contains exactly one task, its ID is in range and the
   digest of its bytes matches the indexed digest.
3. The worker's table version equals the requested version. The URI and
   manifest ETag must match byte for byte without normalization. A missing ETag
   on either side prevents execution. The worker must apply the
   [snapshot identity rules](#snapshot-identity) to its own snapshot.
   Each of `table_uuid` and `snapshot_id` must be absent on both sides
   or present on both sides with the same value.
4. The projection and predicates resolve against the planned table, and
   each slice names an existing fragment and lies within its bounds.

The worker applies the table's deletions and the scan predicates to the
assigned slices. The caller must select the correct store. Without a table
UUID or snapshot identity, independent stores can have identical URIs,
versions and manifest ETags.
