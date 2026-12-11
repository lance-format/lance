# N-gram Index

N-gram indices break text into overlapping sequences (trigrams) for efficient substring matching.
They provide fast text search by indexing all 3-character sequences in the text after
applying ASCII folding and lowercasing.

## Index Details

```protobuf
%%% proto.message.NGramIndexDetails %%%
```

## Storage Layout

The N-gram index stores tokenized text as trigrams with their posting lists:

1. `ngram_postings.lance` - Trigram tokens and their posting lists

From format version 1 (`NGRAM_INDEX_VERSION`) onward, a segment stores physical
row addresses in `posting_list` instead of the dataset's logical row id.

Format version 2 has the same layout as format version 1. It is the outer
version gate for the ASCII folding policy: a segment whose
`NGramIndexDetails.ascii_folding_policy` is present and is not
`ASCII_FOLDING_POLICY_HISTORICAL` must be committed at format version 2 or
later, so that a reader that supports at most version 1 skips it as an
unsupported version.

## ASCII Folding

After lowercasing and before splitting into trigrams, the indexed text and the
query text are folded with the algorithm in
[Full Text Search Index: ASCII Folding](fts.md#ascii-folding), using the
segment's `ascii_folding_policy`. N-gram segments always fold, so the policy
always applies. An absent value selects `ASCII_FOLDING_POLICY_HISTORICAL`, the
folding of every segment written before the field existed; readers treat a
present `ASCII_FOLDING_POLICY_HISTORICAL` the same way, and writers leave the
field absent for it.

- A reader must not use a segment whose policy value it does not recognize; it
  falls back to scanning the fragments the segment covers.
- A writer that adds, merges, optimizes or remaps segments of an existing index
  tokenizes the new or rewritten data with the policy of the segments it
  extends, and keeps that policy and its format version on the result.
  Segments with different policies are never merged by combining their posting
  lists; changing the policy of an index means rebuilding it from the column
  data.
- A writer that does not support format version 2 does not rewrite, merge or
  remap a version 2 segment.
- An N-gram index inside a JSON index always uses historical folding. A reader
  checks only the JSON segment's format version before it loads the N-gram
  index inside it, so no version would gate another policy there.

### File Schema

| Column         | Type   | Nullable | Description                                       |
|----------------|--------|----------|---------------------------------------------------|
| `tokens`       | UInt32 | true     | Hashed trigram token                              |
| `posting_list` | Binary | false    | Compressed bitmap of physical row addresses (`fragment_id << 32 \| offset`) containing the token. A segment persisted before format version 1 (`IndexMetadata::index_version`) stores row ids here instead. |

## Accelerated Queries

The N-gram index provides inexact results for the following query types:

| Query Type     | Description              | Operation                                             | Result Type |
|----------------|--------------------------|-------------------------------------------------------|-------------|
| **contains**   | Substring search in text | Finds all trigrams in query, intersects posting lists | AtMost      |
| **regexp_like** / **regexp_match** | Regular-expression match | Derives a necessary trigram condition from the pattern (AND of intersections, OR of unions), then rechecks the true regex | AtMost |
| **LIKE** (infix) | Wildcard match such as `%foo%bar%` | Uses the literal segments of the pattern as a trigram condition, then rechecks the LIKE | AtMost |

Patterns from which no trigram can be derived - for example `a.b`, `.*`,
case-insensitive matches, or literal runs shorter than three characters - fall
back to rechecking every row. This is always correct, just not accelerated.
