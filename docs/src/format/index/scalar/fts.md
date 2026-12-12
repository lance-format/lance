# Full Text Search Index

The full text search (FTS) index (a.k.a. inverted index) provides efficient text search by mapping terms to the documents containing them.
It's designed for high-performance text search with support for various scoring algorithms and phrase queries.

## Index Details

```protobuf
%%% proto.message.InvertedIndexDetails %%%
```

### Flattened JSON documents

`InvertedIndexDetails.json_tokenizer_mode` selects how the index represents a
JSON row. An absent value or `single_document` selects the original
representation. The mode is also stored in the JSON `params` of
`metadata.lance` and is preserved on rebuild.

Writers mark `flattened_sub_docs` segments with `IndexMetadata.index_version = 5`.
As in version 4, the row identity is a physical row address and
`posting_format_version` selects the posting codec. Single-document indices
retain their existing version selection. Readers that do not support version 5
must skip or reject the segment before interpreting its tokens.

#### Write the element tree and postings

Traverse each source row depth-first. Start with the whole JSON value, an
empty path and root node 0. Each recursive visit carries a normalized path
and a node ID local to that row.

1. **Object.** Visit each field on the current node. Append a dot if the path
   is nonempty, then append the escaped field name.
2. **Array.** For each element at zero-based index `i`, assign the next
   row-local node ID, starting at one. Record the current node as its parent
   and emit `path$idx,ordinal,i` on the child, using the path to the array
   before this step. Visit the element on the child node with a dot appended
   to the path. Each sibling starts from the same parent. Two sibling arrays
   of lengths M and N therefore add M + N element nodes.
3. **Scalar.** Emit the `path,type,value` tokens on the current node. String
   values pass through the index's lexical tokenizer. The `ordinal` type is
   reserved for array positions; a numeric field named `path$idx` uses
   `number`.

Both kinds of posting list contain **flattened document IDs**. Each ID
addresses an entry in its partition's `docs.lance` with the source row
address, token count, row-local node ID and row-local parent ID. The root's
parent ID is zero. A root with no tokens may be implicit. During a merge,
posting document IDs may change while the row-local parent links retain
their meaning. See the [document file schema](#document-file-schema).

#### Read postings at their shared array level

Build a prefix tree from the query paths' array steps. Attach each value
lookup to its enclosing element, or to the root for a value outside arrays.
Each fixed subscript adds an ordinal lookup at that step. A wildcard adds
no ordinal lookup.

Evaluate the tree from the leaves up. Resolve each local posting hit through
`docs.lance` to its `(row address, node ID)` and parent ID. For each child
result, follow one parent link and deduplicate the resulting parent identities.
Local hits and projected child hits now identify elements at the same level.
Intersect required conditions at that level and union alternatives. A fixed
subscript constrains its own predicate before that predicate contributes to
an OR. At the root, return distinct source rows.

For an exact lookup of `foo[0].bar[1] = "y"`, intersect `foo..bar.,str,y` and
`foo..bar$idx,ordinal,1` on the inner element. Follow its parent link and
check `foo$idx,ordinal,0` on the outer element. The query `foo[0].bar[*] = "y"`
uses the same value and outer ordinal lookups.

For sibling paths, consider one AND query for a red item and a VIP coupon in
the same order. Assume the analyzer preserves `red` and `VIP`. The diagram
shows two source rows in one partition. F0–F6
are example posting document IDs. Node IDs start over in each row.

```text
row 0                                       row 1
root (node 0)                               root (node 0)
  +-- order (node 1, F0)                      +-- order (node 1, F4)
  |     +-- item (node 2, F1) color=red             +-- item (node 2, F5) color=red
  +-- order (node 3, F2)                            +-- coupon (node 3, F6) code=VIP
        +-- coupon (node 4, F3) code=VIP

lookup token                  postings    (row, node)      parent orders
orders..items..color,str,red  [F1, F5] -> (0,2), (1,2) -> (0,1), (1,1)
orders..coupons..code,str,VIP [F3, F6] -> (0,4), (1,3) -> (0,3), (1,1)
```

Only order `(1,1)` occurs in both parent sets, so the query returns row 1.
Projecting straight to source rows would also return row 0, whose hits
belong to different orders.

#### Path and query escaping

In a field name, encode `.`, `\`, `[`, `]` and `,` as `\.`, `\\`, `\[`, `\]`
and `\,`, respectively. Encode an empty field name as `\e`. Queries use the
same field-name escapes. Only unescaped bracketed indices and wildcards
denote array steps. For example, `a[*].b` looks up `a..b,number,1` when
searching for 1, while the literal key `a..b` uses `a\.\.b,number,1`.

In a stored token, the first unescaped comma ends the path and the next comma
ends the type. With raw string values, `{"a":"x,number,1"}` produces
`a,str,x,number,1`, while `{"a,str,x":1}` produces `a\,str\,x,number,1`.

In query text, an unescaped semicolon separates predicates. Write `\;` for
a literal semicolon in a field name or value, and `\\` for a literal
backslash in a value. The query parser removes this quoting before lookup.
For example, with raw string values, `b\;c,str,x\;y` looks up `b;c,str,x;y`.

## Storage Layout

The FTS index consists of multiple files storing the token dictionary, document information, and posting lists:

1. `tokens.lance` - Token dictionary mapping tokens to token IDs
2. `docs.lance` - Document metadata including token counts
3. `invert.lance` - Compressed posting lists for each token
4. `metadata.lance` - Index metadata and configuration

An FTS index may contain multiple partitions. Each partition has its own set of token, document, and posting list files, prefixed with the partition ID (e.g. `part_0_tokens.lance`, `part_0_docs.lance`, `part_0_invert.lance`). The `metadata.lance` file lists all partition IDs in the index. At query time, every partition must be searched and the results combined to produce the final ranked output. Fewer partitions generally means better query performance, since each partition requires its own token dictionary lookup and posting list scan. The number of partitions is controlled by the training configuration -- specifically `LANCE_FTS_TARGET_SIZE` determines how large each merged partition can grow (see [Training Process](#training-process) for details).

Manifest index versions 4 and 5 store physical row addresses in `docs.lance._rowaddr`. Earlier versions use `docs.lance._rowid`. The posting codec is selected separately.

### Token Dictionary File Schema

| Column      | Type   | Nullable | Description                     |
|-------------|--------|----------|---------------------------------|
| `_token`    | Utf8   | false    | The token string                |
| `_token_id` | UInt32 | false    | Unique identifier for the token |

### Document File Schema

| Column        | Type   | Nullable | Description                      |
|---------------|--------|----------|----------------------------------|
| `_rowid`      | UInt64 | false    | Document row ID (only if format version <= 3) |
| `_rowaddr`    | UInt64 | false    | Physical row address (`fragment_id << 32 \| offset`) of the document (only if format version >= 4) |
| `_num_tokens` | UInt32 | false    | Number of tokens in the document |

For v5 flattened JSON, the complete document schema is

```python
pa.schema([
    pa.field("_rowaddr", pa.uint64(), nullable=False),
    pa.field("_num_tokens", pa.uint32(), nullable=False),
    pa.field("_doc_index_0", pa.uint32(), nullable=False),  # row-local node ID
    pa.field("_doc_index_1", pa.uint32(), nullable=False),  # row-local parent ID
])
```

Partitioned `docs.lance` files may include the optional schema metadata key
`total_tokens`. Its decimal `UInt64` value is the sum of `_num_tokens` in that
file. `_num_tokens` remains the canonical per-document data. Readers use the
metadata value to construct exact corpus statistics without scanning the column;
when the key is absent, they compute the sum from `_num_tokens`. Writers produce
the key from the same document table in the same file commit. A present value
that cannot be parsed, or that differs when `_num_tokens` is subsequently
loaded, is file corruption.

### Optional covering columns

An FTS segment that indexes each dataset row as a single document
(`InvertedIndexDetails.document_granularity = ROW`) can carry additional columns.
The segment declares their dataset field IDs in `IndexMetadata.covering_fields`.
The manifest must use [independent covering declarations](../index.md#activating-independent-declarations).

Eligible fields are top-level Arrow numeric and temporal primitives, Boolean,
Utf8, LargeUtf8, Binary, LargeBinary and FixedSizeBinary. Writers must exclude
blob fields and readers must take their values from the table.

In `part_<id>_docs.lance`, the document address and token count remain the
first two columns. Each trailing column has the same data type as its dataset
field and one value per document ordinal. A merge may retain an ordinal for a
document deleted since indexing. Its carried value may be null even when the
dataset field is non-nullable. Readers must apply the queried version's
[fragment and deletion metadata](../index.md#handling-deleted-and-invalidated-rows)
before serving values. For every visible document, a stored null must be the
field's actual value.

The schema metadata key `covering_field_ids` is present exactly when the file
holds carried columns. It lists one distinct dataset field ID per trailing
column, in physical column order, separated by single commas. Each ID is a
nonnegative signed 32-bit integer in decimal, with no sign, leading zeros
or whitespace (`0` represents zero). Eligible fields have no child IDs.

Each physical column name must be unique. The reserved names in this file are
`_rowid`, `_rowaddr`, `_rowoffset`, `_row_created_at_version`,
`_row_last_updated_at_version`, `_num_tokens`, `_score`, `_doc_index` and
every name starting with `_doc_index_`.

If a dataset field has a reserved name, the writer gives the physical column
an alias and records its original field ID. For example, the following document
file carries field 3 (`id`) and field 7 (a dataset field named `_doc_index_0`).

```python
pa.schema(
    [
        pa.field("_rowid", pa.uint64(), nullable=False),
        pa.field("_num_tokens", pa.uint32(), nullable=False),
        pa.field("id", pa.string()),
        pa.field("__covering_7", pa.uint32()),
    ],
    metadata={"covering_field_ids": "3,7"},
)
```

Scoring and row-ID retrieval must project only the required system columns.
A reader uses the hit's document ordinal as the row number in its segment's
partition file. Before serving a carried value, it must verify the two system
columns and the file's complete mapping. Every ID must occur in the segment's
`covering_fields`, and every trailing column must have a distinct, nonreserved
name. If any check fails, all carried columns in that file are unavailable.
This includes a missing or malformed list, a wrong ID count, duplicate IDs
or names, an undeclared ID and a reserved payload name. Ordinary FTS reads
still follow the document file rules above, including the corruption checks
for `total_tokens`.

For the requested field, the reader must verify that the ID still identifies
the same eligible field in the queried version and that its data type matches,
including type parameters. The physical name and top-level nullability may
differ from the dataset field's. A rename preserves field identity.
On a table that permits [field ID reuse](../../table/schema.md#field-ids),
matching the current ID and type alone cannot establish identity. From the
snapshot that supplied the values to the queried snapshot, the reader may
rely on non-reusable IDs in effect throughout that lineage or verify that the
field survived every intervening schema change. Copying the column to a new
file does not establish a new source snapshot. If the reader cannot establish
the binding, it must take the value from the queried snapshot. Values for
unindexed hits also come from that snapshot. The combined hits must retain
their rank order.

A writer merging partitions must align each carried value with the output
ordinal used in its document's postings. For each visible document it must
either copy an input value whose binding is valid for that row and field in
the snapshot being indexed, or read the value from that snapshot's table
using the document's verified row identity.
If neither source supplies a value for a visible document, the writer must
omit that column and its ID from the output file. When compaction removes a
document, it must remove the corresponding value from every retained column.
A change of row address alone preserves the document's values.

A manifest that removes or replaces a declared field must drop the affected
FTS segment in the same commit, even if a replacement has the same ID and
type. A writer may instead reject the schema change. Before publishing,
rebasing or reusing staged files, a writer must establish that each dependency
still identifies the field it did at build time. If it cannot, it must rebuild
the affected data or discard it. A restore must pair the index section with
the schema of the restored version. For updates, overlays and withdrawal of
physical columns, the [common serving rules](../index.md#serving-carried-columns)
apply. A withdrawn field may remain in `covering_fields`.

### FTS List File Schema

| Column                 | Type                    | Nullable | Description                                                      |
|------------------------|-------------------------|----------|------------------------------------------------------------------|
| `_posting`             | List<LargeBinary>       | false    | Compressed posting lists (delta-encoded document IDs and frequencies). A document ID is a dense, partition-local `u32` assigned when the document is appended, not a row id or row address; it is resolved to the document's row through `docs.lance._rowid` or `docs.lance._rowaddr`. |
| `_max_score`           | Float32                 | false    | Maximum score for the token (for query optimization)             |
| `_length`              | UInt32                  | false    | Number of documents containing the token                         |
| `_compressed_position` | List<List<LargeBinary>> | true     | Optional compressed position lists for phrase queries            |

The posting-list file schema metadata includes `posting_block_size`, the number of documents encoded per compressed posting block. Older indexes that do not have this metadata use the legacy block size `128`.

### Metadata File Schema

The metadata file contains JSON-serialized configuration and partition information:

| Key          | Type          | Description                                              |
|--------------|---------------|----------------------------------------------------------|
| `partitions` | Array<UInt64> | List of partition IDs for distributed index organization |
| `params`     | JSON Object   | Serialized InvertedIndexParams with tokenizer config     |

#### InvertedIndexParams Structure

| Field                | Type           | Default            | Description                                                    |
|----------------------|----------------|--------------------|----------------------------------------------------------------|
| `lance_tokenizer`    | String?        | null               | Document-level tokenizer: `text` for string documents, `json` for JSON string documents. When absent, it is inferred from the Arrow field type during index build. |
| `base_tokenizer`     | String         | "simple"           | Lexical tokenizer type (see Tokenizers section)                |
| `language`           | String         | "English"          | Language for stemming and non-ICU built-in stop words           |
| `with_position`      | Boolean        | false              | Store term positions for phrase queries (increases index size) |
| `max_token_length`   | UInt32?        | 40                 | Remove tokens whose UTF-8 byte length is greater than or equal to this value. Null disables the limit. |
| `lower_case`         | Boolean        | true               | Convert tokens to lowercase                                    |
| `stem`               | Boolean        | true (code: false) | Apply language-specific stemming                               |
| `remove_stop_words`  | Boolean        | true (code: false) | Remove stop words using the custom or built-in list             |
| `custom_stop_words`  | Array<String>? | null               | Replace the built-in stop word list when `remove_stop_words` is true. Null uses the multilingual built-in list for `icu` and `icu/split`, or the list for `language` for other tokenizers. |
| `ascii_folding`      | Boolean        | true               | Convert accented characters to ASCII equivalents               |
| `min_ngram_length`   | UInt32         | 3                  | Minimum n-gram length (only for ngram tokenizer)               |
| `max_ngram_length`   | UInt32         | 3                  | Maximum n-gram length (only for ngram tokenizer)               |
| `prefix_only`        | Boolean        | false              | Generate only prefix n-grams (only for ngram tokenizer)        |
| `block_size`         | UInt32         | 128                | Documents per compressed posting block. Must be 128 or 256. Missing values from older indexes read as 128. `256` is experimental and may introduce breaking changes. |
| `split_identifiers`  | Boolean        | false              | Split code identifiers into subwords (code tokenizer only)     |
| `split_on_numerics`  | Boolean        | false (code: true) | Split identifier subwords at letter/number boundaries (code tokenizer only) |
| `preserve_original`  | Boolean        | false (code: true) | Index the complete identifier in addition to its subwords (code tokenizer only) |
| `index_operators`    | Boolean        | false              | Index operator tokens such as `::`, `->`, and `!=` (code tokenizer only) |

The defaults above are for the text analyzer profile (`base_tokenizer = "simple"`); entries marked `(code: ...)` show the `code` profile's values. The `ngram` tokenizer disables stemming and stop word removal unless they are set explicitly. The `analyzer` key (`"text"` or `"code"`) is an input-only preset that is expanded into `base_tokenizer` and the flags above before params are persisted.

The `document_granularity` field is persisted in the index details, not in this params object. `memory_limit` (build memory cap in MiB), `num_workers` (build worker count), and the input `format_version` are creation-time fields accepted for builds but omitted from the params object. Creation resolves `format_version` as: explicit value, then the `LANCE_FTS_FORMAT_VERSION` environment variable, then the configuration default -- code analysis writes format version 3; text analysis writes version 2 with block size 128 and version 3 with block size 256. The resolved value is persisted in `metadata.lance` schema metadata and in `InvertedIndexDetails.posting_format_version`. Code analysis always requires format version 3. Existing indexes keep their format version when they are updated or optimized.

## Tokenizers

The full text search index supports multiple tokenizer types for different text processing needs:

### Base Tokenizers

| Tokenizer      | Description                                                               | Use Case               |
|----------------|---------------------------------------------------------------------------|------------------------|
| **simple**     | Splits on whitespace and punctuation, removes non-alphanumeric characters | General text (default) |
| **whitespace** | Splits only on whitespace characters                                      | Preserve punctuation   |
| **raw**        | No tokenization, treats entire text as single token                       | Exact matching         |
| **code**       | Code-aware tokenization of identifiers, with optional subword splitting   | Source code search     |
| **ngram**      | Breaks text into overlapping character sequences                          | Substring/fuzzy search |
| **icu**        | ICU dictionary-based Unicode word segmentation                            | Mixed-language text    |
| **icu/split**  | ICU segmentation with simple-style delimiter splitting                    | Mixed-language identifiers |
| **jieba/***    | Chinese text tokenizer with word segmentation                             | Chinese text           |
| **lindera/***  | Japanese text tokenizer with morphological analysis                       | Japanese text          |

#### ICU Tokenizer (Mixed-language text)

The ICU tokenizer uses Unicode word boundary rules and dictionary-based segmentation for complex scripts. It is useful for mixed-language text where the default `simple` tokenizer would keep an unspaced CJK span as one large token.

By default, Lance preserves ICU word segments as returned by ICU. Use `base_tokenizer: "icu/split"` to split ICU word segments again on non-alphanumeric delimiters such as underscores and punctuation. For example, `hello_world こんにちは世界` is tokenized as `hello`, `world`, `こんにちは`, and `世界`.

- **Models**: Uses compiled ICU4X segmenter data bundled with Lance
- **Usage**: Specify as `icu`, or `icu/split` to split punctuation-delimited identifiers
- **Features**:
  - Unicode-aware word boundary detection
  - Dictionary-based segmentation for Chinese, Japanese, Khmer, Lao, Myanmar, and Thai
  - No external language model download required

#### Code Tokenizer (Source code)

The `code` tokenizer lexes source code instead of natural language: whitespace and punctuation delimit tokens, identifiers are kept whole by default, and identifiers can optionally be split into subwords. Select it with `base_tokenizer: "code"`, or with the `analyzer: "code"` preset in client SDKs, which also applies the code profile defaults. Stemming and stop word removal are disabled by default for this tokenizer.

- **Flags** (only valid for the `code` tokenizer):
  - `split_identifiers` (default `false`): split each identifier into subwords, e.g. `getUserName` becomes `get`, `user`, and `name`.
  - `split_on_numerics` (default `true` for the code tokenizer): split subwords at letter/number boundaries, e.g. `HTML2JSON` becomes `html`, `2`, and `json`.
  - `preserve_original` (default `true` for the code tokenizer): also index the complete identifier, e.g. `getUserName` in addition to its subwords.
  - `index_operators` (default `false`): also index operator tokens such as `::`, `->`, and `!=`.
- **Word delimiter stage**: when `split_identifiers` is enabled, a word-delimiter filter splits identifiers at case, digit, and delimiter boundaries. A preserved original shares the position of its first subword, and the remaining subwords follow at consecutive positions.
- **Format version**: the `code` tokenizer requires on-disk FTS format version 3. Creating a code index with an explicit lower `format_version`, or while `LANCE_FTS_FORMAT_VERSION` is set to `1` or `2`, fails; without an override, code indexes default to version 3.

#### Jieba Tokenizer (Chinese)

Jieba is a popular Chinese text segmentation library that uses a dictionary-based approach with statistical methods for word segmentation.

- **Configuration**: Uses a `config.json` file in the model directory
- **Models**: Must be downloaded and placed in the Lance home directory under `jieba/`
- **Usage**: Specify as `jieba/<model_name>` or just `jieba` for the default model
- **Config Structure**:
  ```json
  {
    "main": "path/to/main/dictionary",
    "users": ["path/to/user/dict1", "path/to/user/dict2"]
  }
  ```
- **Features**:
  - Accurate word segmentation for Simplified and Traditional Chinese
  - Support for custom user dictionaries
  - Multiple segmentation modes (precise, full, search engine)

#### Lindera Tokenizer (Japanese)

Lindera is a morphological analysis tokenizer specifically designed for Japanese text. It provides proper word segmentation for Japanese, which doesn't use spaces between words.

- **Configuration**: Uses a `config.yml` file in the model directory
- **Models**: Must be downloaded and placed in the Lance home directory under `lindera/`
- **Usage**: Specify as `lindera/<model_name>` where `<model_name>` is the subdirectory containing the model files
- **Features**:
  - Morphological analysis with part-of-speech tagging
  - Dictionary-based tokenization
  - Support for custom user dictionaries

### Token Filters

Token filters are applied in sequence after the base tokenizer:

| Filter           | Description                                 | Configuration                   |
|------------------|---------------------------------------------|---------------------------------|
| **WordDelimiter** | Splits identifier tokens into subwords at case, digit, and delimiter boundaries (`code` tokenizer only; applied before the filters below) | `split_identifiers`, `split_on_numerics`, `preserve_original` |
| **RemoveLong**   | Removes tokens whose UTF-8 byte length is greater than or equal to `max_token_length` | `max_token_length`              |
| **LowerCase**    | Converts tokens to lowercase                | `lower_case` (default: true)    |
| **Stemmer**      | Reduces words to their root form            | `stem`, `language`              |
| **StopWords**    | Removes common words like "the", "is", "at" | `remove_stop_words`, `language` |
| **AsciiFolding** | Converts accented characters to ASCII       | `ascii_folding` (default: true) |

### Supported Languages

For stemming and stop word removal, the following languages are supported:
Arabic, Danish, Dutch, English, Finnish, French, German, Greek, Hungarian, Italian, Norwegian, Portuguese, Romanian, Russian, Spanish, Swedish, Tamil, Turkish

## Document Type
Lance supports 2 kinds of documents: text and json. Different document types have different tokenization rules, and
parse tokens in different format.

### Text Type
Text type includes text and list of text. Tokens are generated by base_tokenizer.

The example below shows how text document is parsed into tokens. 
```text
Tom lives in San Francisco.
```

The tokens are below.
```text
Tom
lives
in
San
Francisco
```

### Json Type
Json is a nested structure, lance breaks down json document into tokens in triplet format `path,type,value`. The valid
types are: str, number, bool, null.

In scenarios where the triplet value is a str, the text value will be further tokenized using the base_tokenizer,
resulting in multiple triplet tokens.

During querying, the Json Tokenizer uses the triplet format instead of the json format, which simplifies the query
syntax.

The following example uses `single_document` mode, which preserves literal dots in field names:
```json
{
  "name": "Lance",
  "legal.age": 30,
  "address": {
    "city": "San Francisco",
    "zip:us": 94102
  }
}
```

After parsing, the document will be tokenized into the following tokens:
```
name,str,Lance
legal.age,number,30
address.city,str,San
address.city,str,Francisco
address.zip:us,number,94102
```

Then we do full text search in triplet format. To search for "San Francisco," we can search with one of the triplets
below:
```
address.city:San Francisco
address.city:San
address.city:Francisco
```

## Training Process

Building an FTS index is a multi-phase pipeline: the source column is scanned, documents are tokenized in parallel, intermediate results are spilled to part files on disk, and the part files are merged into final output partitions.

### Phase 1: Tokenization

The input column is read as a stream of record batches and dispatched to a pool of tokenizer worker tasks. Each worker tokenizes documents independently, accumulating tokens, posting lists, and document metadata in memory.

When a worker's accumulated data reaches the partition size limit or the document count hits `u32::MAX`, it flushes the data to disk as a set of part files (`part_<id>_tokens.lance`, `part_<id>_invert.lance`, `part_<id>_docs.lance`). A single worker may produce multiple part files if it processes enough data.

### Phase 2: Merge

After all workers finish, the part files are merged into output partitions. Part files are streamed with bounded buffering so that not all data needs to be loaded into memory at once. For each part file, the token dictionaries are unified, document sets are concatenated, and posting lists are rewritten with adjusted IDs.

When a merged partition reaches the target size, it is written to the destination store and a new one is started. After all part files are consumed the final partition is flushed, and a `metadata.lance` file is written listing the partition IDs and index parameters.

### Configuration

| Environment Variable       | Default                          | Description                                                                                                           |
|----------------------------|----------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| `LANCE_FTS_NUM_SHARDS`     | Number of compute-intensive CPUs | Number of parallel tokenizer worker tasks. Higher values increase indexing throughput but use more memory.             |
| `LANCE_FTS_PARTITION_SIZE` | 256 (MiB)                        | Maximum uncompressed size of a worker's in-memory buffer before it is spilled to a part file.                         |
| `LANCE_FTS_TARGET_SIZE`    | 4096 (MiB)                       | Target uncompressed size for merged output partitions. Fewer, larger partitions improve query performance.             |

### Memory and Performance Considerations

Memory usage is primarily determined by two factors:

- **`LANCE_FTS_NUM_SHARDS`** -- Each worker holds an independent in-memory buffer. Peak memory is roughly `NUM_SHARDS * PARTITION_SIZE` plus the overhead of token dictionaries and posting list structures.
- **`LANCE_FTS_PARTITION_SIZE`** -- Larger values reduce the number of part files and make the merge phase cheaper. Smaller values reduce per-worker memory at the cost of more part files.

Merge phase memory is bounded by the streaming approach: part files are loaded one at a time with a small concurrency buffer. The merged partition's in-memory size is bounded by `LANCE_FTS_TARGET_SIZE`.

Building an FTS index requires temporary disk space to store the part files generated during tokenization. The amount of temporary space depends heavily on whether position information is enabled. An index with `with_position: true` stores the position of every token occurrence in every document, which can easily require 10x the size of the original column or more in temporary disk space. An index without positions tends to be smaller than the original column and will typically need less than 2x the size of the column in total disk space.

Performance tips:

- Larger `LANCE_FTS_TARGET_SIZE` produces fewer output partitions, which is beneficial for query performance because queries must scan every partition's token dictionary. When memory allows, prefer fewer, larger partitions.
- `with_position: true` significantly increases index size because term positions are stored for every occurrence. Only enable it when phrase queries are needed.
- The ngram tokenizer generates many more tokens per document than word-level tokenizers, so expect larger index sizes and higher memory usage.

### Distributed Training

The FTS index supports distributed training where different worker nodes each index a subset of the data and the results are assembled afterward.

1. Each distributed worker is assigned a **fragment mask** (`(fragment_id as u64) << 32`) that is OR'd into the partition IDs it generates, ensuring globally unique IDs across workers.
2. Workers set `skip_merge: true` so they write their part files directly without running the merge phase.
3. Instead of a single `metadata.lance`, each worker writes per-partition metadata files named `part_<id>_metadata.lance`.
4. After all workers finish, a coordinator merges the metadata files: it collects all partition IDs, remaps them to a sequential range starting from 0 (renaming the corresponding data files), and writes the final unified `metadata.lance`.

This allows each worker to operate independently during the tokenization phase. Only the final metadata merge requires a single-node step, and it is lightweight since it only renames files and writes a small metadata file.

## Accelerated Queries

Lance SDKs provide dedicated full text search APIs to leverage the FTS index capabilities. 
These APIs support complex query types beyond simple token matching, 
enabling sophisticated text search operations.
Here are the query types enabled by the FTS index:

| Query Type          | Description                                                                              | Example Usage                                        | Result Type |
|---------------------|------------------------------------------------------------------------------------------|------------------------------------------------------|-------------|
| **contains_tokens** | Basic token-based search (UDF) with BM25 scoring and automatic result ranking            | SQL: `contains_tokens(column, 'search terms')`       | AtMost      |
| **match**           | Match query with configurable AND/OR operators and relevance scoring                     | `{"match": {"query": "text", "operator": "and/or"}}` | AtMost      |
| **phrase**          | Exact phrase matching with position information (requires `with_position: true`)         | `{"phrase": {"query": "exact phrase"}}`              | AtMost      |
| **boolean**         | Complex boolean queries with must/should/must_not clauses for sophisticated search logic | `{"boolean": {"must": [...], "should": [...]}}`      | AtMost      |
| **multi_match**     | Search across multiple fields simultaneously with unified scoring                        | `{"multi_match": [{"field1": "query"}, ...]}`        | AtMost      |
| **boost**           | Boost relevance scores for specific terms or queries by a configurable factor            | `{"boost": {"query": {...}, "factor": 2.0}}`         | AtMost      |
