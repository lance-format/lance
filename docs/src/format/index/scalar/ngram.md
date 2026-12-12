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

Format version 2 has the same layout as format version 1. It changes only the
ASCII folding algorithm: a segment whose `IndexMetadata.index_version` is 2 or
later folds with the preserving algorithm, and a segment at an earlier version
folds with the historical algorithm. A reader that supports at most version 1 skips a version
2 segment as an unsupported version. Format version 2 is specified here but is
not yet implemented.

## ASCII Folding

After lowercasing and before splitting into trigrams, the indexed text and the
query text are folded with the algorithms in
[Full Text Search Index: ASCII Folding](fts.md#ascii-folding). N-gram segments
always fold. Segments at index version 1 or earlier use the historical
algorithm, and segments at index version 2 or later use the preserving
algorithm.

- A reader folds query text searched against a segment with the algorithm that
  the segment's `IndexMetadata.index_version` selects.
- A writer that adds, merges, optimizes or remaps segments of an existing index
  folds the new or rewritten data with the algorithm of the segments it
  extends. It may write the result at a different index version when the
  layout allows it, as long as that version selects the same algorithm.
  Segments whose index versions select different algorithms are never merged
  by combining their posting lists; moving an index to the preserving
  algorithm means rebuilding it from the column data at index version 2 or
  later.
- A writer that does not support index version 2 does not rewrite, merge or
  remap a version 2 segment.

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
