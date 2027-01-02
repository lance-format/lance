# Full Text Search Index

The full text search (FTS) index (a.k.a. inverted index) provides efficient text search by mapping terms to the documents containing them.
It's designed for high-performance text search with support for various scoring algorithms and phrase queries.

## Index Details

```protobuf
%%% proto.message.InvertedIndexDetails %%%
```

## Storage Layout

The FTS index consists of multiple files storing the token dictionary, document information, and posting lists:

1. `tokens.lance` - Token dictionary mapping tokens to token IDs
2. `docs.lance` - Document metadata including token counts
3. `invert.lance` - Compressed posting lists for each token
4. `metadata.lance` - Index metadata and configuration

An FTS index may contain multiple partitions. Each partition has its own set of token, document, and posting list files, prefixed with the partition ID (e.g. `part_0_tokens.lance`, `part_0_docs.lance`, `part_0_invert.lance`). The `metadata.lance` file lists all partition IDs in the index. At query time, every partition must be searched and the results combined to produce the final ranked output. Fewer partitions generally means better query performance, since each partition requires its own token dictionary lookup and posting list scan. The number of partitions is controlled by the training configuration -- specifically `LANCE_FTS_TARGET_SIZE` determines how large each merged partition can grow (see [Training Process](#training-process) for details).

From index version 4 onward, a segment stores a physical row address (`fragment_id << 32 | offset`) in `docs.lance._rowaddr` instead of a logical row id in `docs.lance._rowid`. A segment persisted before version 4 stores a row id there instead. Index version 4 is implemented and is the training default on datasets with stable row ids; datasets without stable row ids use a legacy index version. Index version is distinct from the posting format version described below, whose maximum is 3.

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

The table above is the format-version-1 list-file schema; format versions 2 and 3 store one shared position stream per token instead of nested position lists. The posting-list file schema metadata includes `posting_block_size`, the number of documents encoded per compressed posting block; older indexes that do not have this metadata use the legacy block size `128`. It also includes `posting_tail_codec` (`fixed32_v1` or `varint_delta_v1`) and `format_version`, the posting format number (`1`, `2` or `3`). When the positions use a shared stream, it additionally includes `positions_layout` (`shared_stream_v2`) and `positions_codec`; readable values are `varint_doc_delta_v2` and `packed_delta_v1`, and versions 2 and 3 write `packed_delta_v1`. `packed_delta_lengths_v1` is used by length-aware indexes. See [Position Lengths](#position-lengths).

### Position Lengths

An occurrence of a preserved original covers several consecutive positions; every other occurrence covers exactly one. `InvertedIndexDetails.position_lengths` declares whether an index stores those lengths. A false or absent value describes every index written before this field existed: all occurrences have length 1, and phrase matching uses start positions only. A true value is valid only with `base_tokenizer = "code"`, `with_position = true`, `split_identifiers = true`, `preserve_original = true` and posting format 3. The flag, the `positions_codec` metadata value `packed_delta_lengths_v1` and the `_position_lengths` column must agree in every partition, including partitions with no length records. The capability is independent of index version 3 or 4 and of the packed position stream; length records are never stored inside `_compressed_position`.

When the flag is true, each partition's `invert.lance` file has the following schema:

```python
pa.schema(
    [
        pa.field("_posting", pa.list_(pa.large_binary()), nullable=False),
        pa.field("_max_score", pa.float32(), nullable=False),
        pa.field("_length", pa.uint32(), nullable=False),
        pa.field("_impacts", pa.list_(pa.large_binary()), nullable=False),
        pa.field("_compressed_position", pa.large_binary(), nullable=False),
        pa.field("_position_block_offset", pa.list_(pa.uint32()), nullable=False),
        pa.field("_position_lengths", pa.large_binary(), nullable=True),
    ],
    metadata={
        "posting_tail_codec": "varint_delta_v1",
        "format_version": "3",
        "posting_block_size": "128",
        "positions_layout": "shared_stream_v2",
        "positions_codec": "packed_delta_lengths_v1",
    },
)
```

Under `packed_delta_lengths_v1`, `_compressed_position` and `_position_block_offset` encode the shared position stream exactly as under `packed_delta_v1`; only `_position_lengths` is added. `posting_block_size` is 128 or 256. A reader obtains partition IDs from `metadata.lance`, opens `part_<id>_invert.lance` for each partition, and reads `format_version`, `posting_tail_codec`, `positions_layout` and `positions_codec` from that file's schema metadata before decoding `_compressed_position` with `_position_block_offset`. It addresses `_position_lengths` by the same token row ordinal used for `_posting` and `_compressed_position`. Readers should load the column's validity bitmap with the partition's per-token metadata so a phrase query whose tokens have no length records issues no additional column read. A null value, or a missing column in an index whose flag is false, means the token has no occurrence longer than 1 in that partition.

The value for a token is a sequence of triples `(doc_delta, start, len_minus_2)`, each component an unsigned LEB128 varint with no padding and no trailing bytes:

- `doc_delta` is the difference between the triple's partition-local document ID and the previous triple's document ID, or the document ID itself for the first triple.
- `start` is the absolute token position of the occurrence within that document, as stored in `_compressed_position`.
- `len_minus_2` is the occurrence's position length minus 2, so a stored length of 2 encodes as 0. Lengths are at least 2; an occurrence of length 1 has no record.

Entries are strictly ordered by the pair `(document ID, start)`; neither component is reset between documents. An index or record is malformed and must be rejected with an explicit error, never clamped, dropped or defaulted, when any of the following holds: the entries are not strictly ordered by `(document ID, start)`; a `(document ID, start)` pair is absent from the token's decoded positions; a document ID, start or length exceeds `u32` or a decoded length overflows; the codec is `packed_delta_lengths_v1` but the column is missing, or the column is present with a different codec; `packed_delta_lengths_v1` appears without `format_version` 3 or without `positions_layout` `shared_stream_v2`; the details flag disagrees with the codec; or two segments of one index disagree on the flag.

For a phrase query, occurrences are grouped into clauses of same-position alternatives as today, but a candidate is the pair `(start, last)` with `last = start + length - 1`. For consecutive clause groups, let `query_delta` be the difference between their query positions. An occurrence of the next group at `position` extends the candidate chain when `last + query_delta <= position <= last + query_delta + slop`. Query-side tokens always have length 1. Occurrences that share a start but have different lengths remain distinct candidates. When every stored length is 1, `last = start` and the result is identical to start-only phrase matching. Slop therefore counts only the positions between the end of the previous clause and the start of the next. Scores and BM25 statistics are unchanged.

A length-aware index is produced only by creating or replacing an index. Appending to, optimizing or merging an existing index preserves that index's flag and codec; an old index is upgraded only by an explicit rebuild. Readers that do not know `packed_delta_lengths_v1` reject the partition when they parse `positions_codec` while opening `part_<id>_invert.lance`, before serving any query on that index. On a dataset with stable row ids, a reader that skips an unrecognized index-version 4 segment instead falls back to a flat scan with start-only semantics and must not reinterpret the new segment; its own optimize and append operations likewise leave the length-aware segment untouched. On a dataset without stable row ids, the same reader fails on every FTS query against the index, and its compaction withdraws the index from the rewritten fragments instead of remapping it. Writers must therefore upgrade readers before rebuilding an index with this capability.

#### Storage and Query Cost

| Item | Cost |
| --- | --- |
| `invert.lance` | One added nullable `_position_lengths` column per partition: one more column metadata block, one more offset-table entry and one more field in the stored schema. Data bytes are only the triples of tokens that have occurrences of length at least 2; null tokens cost only their encoded validity and offsets. |
| Per record | One triple of three unsigned LEB128 varints, 3 to 15 bytes; 3 bytes when `doc_delta`, `start` and `len_minus_2` are all below 128. |
| Other files | `tokens.lance`, `docs.lance`, `metadata.lance`, `_compressed_position`, posting lists, scores and BM25 statistics are unchanged. |
| Build | Only create and replace write records, as described above. |
| Query | Phrase queries on tokens without records cost nothing beyond the validity bitmap. Tokens with records need one extra value read, and matching compares `(start, last)` instead of `start`. |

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
- **Word delimiter stage**: when `split_identifiers` is enabled, a word-delimiter filter splits identifiers at case, digit, and delimiter boundaries. A preserved original shares the position of its first subword, and the remaining subwords follow at consecutive positions. The original's position length is the number of those positions (the number of subwords), while each subword has length 1; see [Position Lengths](#position-lengths) for how an index may persist the lengths of these occurrences.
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

The example below shows how the json document is tokenized. Assume we have the following json document:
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
