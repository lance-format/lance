# Full Text Search Index

The full text search (FTS) index (a.k.a. inverted index) provides efficient text search by mapping terms to the documents containing them.
It's designed for high-performance text search with support for various scoring algorithms and phrase queries.

## Index Details

```protobuf
%%% proto.message.InvertedIndexDetails %%%
```

### Flattened JSON documents

Suppose an order contains a white item in size 42 and a red item in size 41.
A search for a red item in size 42 can return this order because the default
`single_document` mode puts both items in one FTS document.
With `json_tokenizer_mode = "flattened_sub_docs"`, the writer gives each
array element its own sub-document. The reader can then check both conditions
on the same item.

#### Write the index

A value can occur at any array position. To support both exact positions
and wildcards, the writer indexes the value and its position separately.
Consider two source rows with case-preserving raw tokenization.

```text
row 0  {"orders":[{"items":[{"color":"white","size":42},{"color":"red","size":41}]},
                  {"coupons":[{"code":"VIP"}]}]}
row 1  {"orders":[{"coupons":[{"code":"VIP"}],"items":[{"color":"red","size":42}]}]}
```

Start each row with an empty path and a root sub-document. Object fields
stay in the current sub-document. Each array element starts a new one.
The writer emits two kinds of tokens.

1. **Path-value token** `path,type,value`. Append each escaped field name
   with a separating dot if the path is nonempty. Replace each array subscript
   with one dot. Thus `orders[0].items[1].color` becomes `orders..items..color`.
   Emit one token per scalar on the current sub-document, or one per
   lexical term for strings.
2. **Array ordinal token** `path$idx,ordinal,i`. On entering element `i`,
   emit its zero-based position on the new sub-document. Use the normalized
   path to the array *before* appending the element's dot. The reserved type
   `ordinal` distinguishes a position from a numeric field ending in `$idx`.

Assign each indexed sub-document a partition-local **flattened doc ID**.
Append that ID to the FTS posting list for each distinct token it contains.
For example, the red item in row 0 contributes its ID, F2, to three lists.

```text
orders[0].items[1]      Token                            Doc ID
  +-- color = "red"  -> orders..items..color,str,red  -> F2
  +-- size = 41      -> orders..items..size,number,41 -> F2
  +-- position = 1   -> orders..items$idx,ordinal,1   -> F2
```

To record which order owns each item or coupon, give every array element
a nonzero **node ID** unique within its source row.
Its parent is the nearest enclosing array element or the
root (node 0, parent 0). Every element must have a document entry.
Readers must not assume that IDs are consecutive or ordered.
The flattened doc ID locates an entry in [`docs.lance`](#document-file-schema)
with the source row address, token count, node ID and parent ID.
Writers must omit the root from `docs.lance` if it emits no tokens and
store it otherwise. An omitted root still has node ID 0.

Writers must keep all sub-documents of a source row in the same partition,
including during merges and compaction. This lets a reader follow every
parent link within the partition that produced the hit.

```text
Sub-documents in one partition          docs.lance (token counts omitted)
                             doc ID     row   node   parent
row 0
  +-- orders[0]                F0        0      1       0
  |     +-- items[0]           F1        0      2       1
  |     +-- items[1]           F2        0      3       1
  +-- orders[1]                F3        0      4       0
        +-- coupons[0]         F4        0      5       4
row 1
  +-- orders[0]                F5        1      1       0
        +-- coupons[0]         F6        1      2       1
        +-- items[0]           F7        1      3       1
```

Sibling arrays of lengths M and N add M + N nodes. Partition merges may
renumber flattened doc IDs while preserving the row-local parent links.

#### Read the index

**One clause.** Split the `MatchQuery` text on unescaped semicolons. For each
`path,type,value` clause, generate lookup tokens with the writer's path
normalization and tokenizer. Look up each token's flattened doc IDs in FTS.
Each fixed subscript adds an ordinal lookup at its own array level. `[*]`
allows any position and skips that lookup while preserving each hit's identity.

```text
Clause                              Lookup token                   Posting list
orders[*].items[*].color,str,red -> orders..items..color,str,red   [F2, F7]
orders[*].items[0].color,str,red -> orders..items..color,str,red   [F2, F7]
                                AND orders..items$idx,ordinal,0    [F1, F7]
```

The wildcard finds red items in both rows. For `items[0]`, intersect the two
posting lists on flattened doc ID. Only F7 survives, which maps to row 1.
A fixed outer subscript such as `orders[0]` requires checking
`orders$idx,ordinal,0` on the parent order.

**Preserving JSON context.** In a single `MatchQuery` with `AND`, clauses
that share an array path must match the same element at that path. The
deepest array step they share determines where to intersect their hits.
Consider two ways to extend the wildcard query for a red item.

- **Same item.** Add `orders[*].items[*].size,number,42`. Both paths share
  `orders[*].items[*]`. Intersect the red items `[F2, F7]` with the size-42
  items `[F1, F7]`. Only F7 satisfies both.
- **Same order.** Add `orders[*].coupons[*].code,str,VIP` instead. The paths
  diverge into sibling arrays at `orders[*]`. Items and coupons have different
  flattened doc IDs, so follow their parent links and intersect on
  `(row address, order node ID)`.

```text
Query prefix tree                   Postings    (row, node)     (row, parent)
root
  +-- orders[*]  AND
        +-- items[*].color = red    [F2, F7] -> (0,3) (1,3) -> (0,1) (1,1)
        +-- coupons[*].code = VIP   [F4, F6] -> (0,5) (1,2) -> (0,4) (1,1)

AND on order identity -> (1,1) -> source row 1
```

Row 0 fails both queries. Its red item and size-42 item are different items,
and its red item and VIP coupon belong to different orders. In either case,
a Boolean AND of two separate `MatchQuery` instances would intersect by
source row and return both rows.

**General rule.** Build a prefix tree of the normalized array paths, rooted
at the source row. Attach each value lookup to its innermost array step or
to the root. Attach each ordinal lookup to its own step. Evaluate the tree
from the leaves up independently in each partition.

1. Resolve local flattened doc IDs through the partition's `docs.lance` to
   `(row address, node ID)` pairs.
2. For each child, follow one parent link per match and deduplicate the
   resulting pairs. Each edge in the query tree represents one array step.
3. Intersect the local and projected sets for `AND` or take their union
   for `OR`. Apply fixed subscripts within each clause before taking a union.
   Return the resulting pairs to the parent. At the root, return distinct rows.

For `z[*].a[*].b[*].c = "x"` and `z[*].e = "y"`, the hit on `b` gives the
ID of `a`. Find `(row address, a node ID)` in the same partition's
`docs.lance` to recover its parent `z`, then intersect with the `e` hits on
`(row address, z node ID)`. Combine the resulting rows across partitions.

**Scoring.** The BM25 document count `N` equals the number of `docs.lance`
entries. A tokenless root therefore affects neither `N` nor the average
document length (`total_tokens / N`). Document frequency counts the
sub-documents containing the term.

Within a `MatchQuery`, sum matching clause scores at their shared node.
For each array step, propagate only the highest matching child score to
each parent. Rank distinct rows by their root scores before applying the
result limit.

#### Path and query escaping

In `path,type,value`, the first unescaped comma ends the path and the next
comma ends the type. In `MatchQuery` text, an unescaped semicolon separates
clauses. In both field names and values, `\;` becomes a literal semicolon.

- **Field names.** Encode `.`, `\`, `[`, `]` and `,` as `\.`, `\\`, `\[`,
  `\]` and `\,`. Encode an empty name as `\e`. These escapes stay in the
  lookup token. Reject unrecognized path escapes. Only unescaped bracketed
  indices and wildcards denote array steps.
- **Values.** Decode `\\` to one backslash before tokenization. Apart from
  `\\` and `\;`, preserve backslashes literally, so `x\y` stays `x\y`.

The table shows query text as received by Lance and stored tokens with
the case-preserving `raw` tokenizer.

| Case | JSON document | MatchQuery text | Stored value token |
| --- | --- | --- | --- |
| Array wildcard | `{"a":[{"b":1}]}` | `a[*].b,number,1` | `a..b,number,1` |
| Dots in a key | `{"a..b":1}` | `a\.\.b,number,1` | `a\.\.b,number,1` |
| Brackets in a key | `{"a[0]":1}` | `a\[0\],number,1` | `a\[0\],number,1` |
| Backslash in a key | `{"a\\b":1}` | `a\\b,number,1` | `a\\b,number,1` |
| Empty key | `{"":1}` | `\e,number,1` | `\e,number,1` |
| Commas in a key | `{"a,str,x":1}` | `a\,str\,x,number,1` | `a\,str\,x,number,1` |
| Commas in a value | `{"a":"x,number,1"}` | `a,str,x,number,1` | `a,str,x,number,1` |
| Semicolons in a key and value | `{"b;c":"x;y"}` | `b\;c,str,x\;y` | `b;c,str,x;y` |
| Backslash in a value | `{"a":"x\\y"}` | `a,str,x\\y` | `a,str,x\y` |
| Unrecognized escape in a value | `{"a":"x\\y"}` | `a,str,x\y` | `a,str,x\y` |

## Storage Layout

The FTS index consists of multiple files storing the token dictionary, document information, and posting lists:

1. `tokens.lance` - Token dictionary mapping tokens to token IDs
2. `docs.lance` - Document metadata including token counts
3. `invert.lance` - Compressed posting lists for each token
4. `metadata.lance` - Index metadata and configuration

An FTS index may contain multiple partitions. Each partition has its own set of token, document, and posting list files, prefixed with the partition ID (e.g. `part_0_tokens.lance`, `part_0_docs.lance`, `part_0_invert.lance`). The `metadata.lance` file lists all partition IDs in the index. At query time, every partition must be searched and the results combined to produce the final ranked output. Fewer partitions generally means better query performance, since each partition requires its own token dictionary lookup and posting list scan. The number of partitions is controlled by the training configuration -- specifically `LANCE_FTS_TARGET_SIZE` determines how large each merged partition can grow (see [Training Process](#training-process) for details).

From `IndexMetadata.index_version` 4 onward, a segment stores the physical
row address (`fragment_id << 32 | offset`) in `docs.lance._rowaddr`.
Earlier versions store the dataset's logical row ID in `docs.lance._rowid`.
`InvertedIndexDetails.posting_format_version` independently selects the
posting list encoding.

### Flattened JSON compatibility

Flattened JSON is experimental and opt-in. A segment must set
`FLAG_FLATTENED_JSON` (bit 0 of `IndexMetadata.index_feature_flags`) if and
only if `InvertedIndexDetails.json_tokenizer_mode` is `FLATTENED_SUB_DOCS`.
Flattened segments require `IndexMetadata.index_version >= 4`. Even on
datasets without stable row IDs, writers must use the row-address layout
and must not downgrade flattened segments to an earlier row-ID version.

Any segment that declares a JSON mode in `InvertedIndexDetails` or
`metadata.lance` must explicitly store `lance_tokenizer = "json"` in the
`params` of `metadata.lance` and use `document_granularity = ROW`.
Writers may infer the tokenizer from the Arrow field during the build.
Readers must reject a declared mode if the stored tokenizer is absent or
not `json`, or if the granularity is `LIST_ELEMENT`.

For JSON, an absent mode defaults to `SINGLE_DOCUMENT`. The modes in the
two locations must agree after applying defaults. Writers must reject
incompatible options. Readers must reject unknown modes and inconsistent
declarations before interpreting postings.

The [index feature flag rules](../index.md#index-feature-flags) apply.
A reader that understands the manifest flag but lacks the segment capability
skips the segment. A client that lacks the manifest flag cannot open that
snapshot. Single-document indices keep their existing version and leave
the flattened JSON bit clear.

### Token Dictionary File Schema

| Column      | Type   | Nullable | Description                     |
|-------------|--------|----------|---------------------------------|
| `_token`    | Utf8   | false    | The token string                |
| `_token_id` | UInt32 | false    | Unique identifier for the token |

### Document File Schema

Each document has one identity column selected by `IndexMetadata.index_version`.
All columns are non-nullable. A dash indicates an absent column.

| Column | Type | `ROW` (single document) | `LIST_ELEMENT` | `ROW` (flattened JSON) |
| --- | --- | --- | --- | --- |
| `_rowid` (`index_version <= 3`) | UInt64 | Logical row ID | Logical row ID | — |
| `_rowaddr` (`index_version >= 4`) | UInt64 | Physical row address | Physical row address | Physical row address |
| `_num_tokens` | UInt32 | Token count | Token count | Token count |
| `_doc_index_0` | UInt32 | — | Outermost list ordinal | Node ID |
| `_doc_index_1` | UInt32 | — | Nested list ordinal, if present | Parent node ID |
| `_doc_index_N` (N ≥ 2) | UInt32 | — | Ordinal at list depth N + 1, if present | — |

`LIST_ELEMENT` uses one zero-based ordinal per Arrow list level to identify
the matching element. Flattened JSON uses two coordinates at any depth to
follow parent links and returns distinct source rows.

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
| `lance_tokenizer`    | String?        | null               | Document tokenizer (`text` or `json`). A declared JSON mode requires an explicit `json` value here, even if inferred at build time. |
| `json_tokenizer_mode` | String?        | `single_document` | For JSON with `ROW` granularity only. The strings `single_document` and `flattened_sub_docs` correspond to the protobuf enum values. Rebuilds preserve the mode. |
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

### JSON Type

A JSON value token has the form `path,type,value`. Scalar types are `str`,
`number`, `bool` and `null`. The base tokenizer splits strings into terms.
[Flattened JSON documents](#flattened-json-documents) also use `ordinal`
tokens for array positions.

In `single_document` mode, literal dots in field names and nested field
separators have the same spelling. For example, the key `legal.age` below
produces the same path as the nested field `age` under `legal`.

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

Splitting on whitespace and preserving case produces the following tokens.

```
name,str,Lance
legal.age,number,30
address.city,str,San
address.city,str,Francisco
address.zip:us,number,94102
```

Use the same triplet format in a `MatchQuery`. For example,
`address.city,str,San Francisco` generates the two city tokens above.

## Training Process

Building an FTS index is a multi-phase pipeline: the source column is scanned, documents are tokenized in parallel, intermediate results are spilled to part files on disk, and the part files are merged into final output partitions.

### Phase 1: Tokenization

The input column is read as a stream of record batches and dispatched to a pool of tokenizer worker tasks. Each worker tokenizes documents independently, accumulating tokens, posting lists, and document metadata in memory.

When a worker's accumulated data reaches the partition size limit or the document count hits `u32::MAX`, it flushes the data to disk as a set of part files (`part_<id>_tokens.lance`, `part_<id>_invert.lance`, `part_<id>_docs.lance`). A single worker may produce multiple part files if it processes enough data.

For flattened JSON, flush only between source rows. If the remaining document
IDs cannot accommodate the next row, start a new partition first. Reject a
row that cannot fit in a single partition.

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
