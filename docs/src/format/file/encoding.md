# Lance Encoding Strategy

The encoding strategy determines how array data is encoded into a disk page. The encoding strategy tends to evolve
more quickly than the file format itself.

## Older Encoding Strategies

The 0.1 and 2.0 encoding strategies are no longer documented. They were significantly different from future encoding
strategies and describing them in detail would be a distraction.

## Terminology

An array is a sequence of values. An array has a data type which describes the semantic interpretation of the values.
A layout is a way to encode an array into a set of buffers and child arrays. A buffer is a contiguous sequence of
bytes. An encoding describes how the semantic interpretation of data is mapped to the layout. An encoder converts
data from one layout to another.

Data types and layouts are orthogonal concepts. An integer array might be encoded into two completely different
layouts which represent the same data.

![Multiple Encodings](../../images/encoding_v_array.png)

### Data Types

Lance uses a subset of Arrow's type system for data types. An Arrow data type is both a data type and an encoding.
When writing data Lance will often normalize Arrow data types. For example, a string array and a large string array
might end up traveling down the same path (variable width data). In fact, most types fall into two general paths. One
for fixed-width data and one for variable-width data (where we recognize both 32-bit and 64-bit offsets).

At read time, the Arrow data type is used to determine the target encoding. For example, a string array and large
string array might both be stored in the same layout but, at read time, we will use the Arrow data type to determine
the size of the offsets returned to the user. There is no requirement the output Arrow type matches the input Arrow
type. For example, it is acceptable to write an array as "large string" and then read it back as "string".

## Reader Validation

A reader is given bytes it did not produce. Files are written by many implementations and versions, and a file can be
truncated by a failed write, so every length, offset, count, and type in the metadata must be treated as untrusted.

Two outcomes must be distinguished, and neither is a crash:

- **Corruption.** The bytes are not a valid encoding of what the metadata declares: a buffer shorter than the range
  addressed in it, a count that disagrees with the payload length, a range that overflows its buffer or the file, a
  required child or buffer that the layout names but the file lacks, or a value outside the domain its field declares.
  A reader reports these as corruption of the file, naming the encoding and the offending value or size.
- **Input error.** The request, rather than the file, is wrong: a request to decode no values where values were
  expected, or a requested output type that cannot be produced from the stored type. A reader reports these as an
  error in the request, not as corruption.

A reader must never panic, abort, or return partially initialized data because of the bytes it was given. Every check
on a file-supplied value is part of the encoding contract: an implementation that cannot satisfy it reports one of the
two outcomes above, for every layout, codec, and nesting depth alike.

## Search Cache

The search cache is a key component of the Lance file reader. Random access requires that we locate the physical
location of the data in the file. To do so we need to know information such as the encoding used for a column,
the location of the page, and potentially other information. This information is collectively known as the "search
cache" and is implemented as a basic LRU cache. We define a "initialization phase" which is when we load the various indexing information into the search cache. The cost of initialization is assumed to be amortized over the lifetime
of the reader.

When performing full scans (i.e. not random access), we should be able to ignore the search cache and sometimes
can avoid loading it entirely. We _do_ want to optimize for cold scans as the initialization phase is often not
amortized over the lifetime of the reader.

## Structural Encoding

The first step in encoding an array is to determine the structural encoding of the array. A structural encoding
breaks the data into smaller units which can be independently decoded. Structural encodings are also responsible
for encoding the "structure" (struct validity, list validity, list offsets, etc.) typically utilizing repetition
levels and definition levels.

Structural encoding is fairly complicated! However, the goal is to suck out all the details related to I/O
scheduling so that compression libraries can focus on compression. This keeps our compression traits simple
without sacrificing our ability to perform random access.

Lance 2.1 and 2.2 describe structural encodings with `lance.encodings21.PageLayout`.
Their protobuf schema contains only stable layouts and codecs.
Sparse planes, Range, and MonotonicDelta belong to 2.3.
Lance 2.3 uses the independent planes described in [Planar Page Layout](#planar-page-layout).

```protobuf
%%% proto.message.PageLayout %%%
```

### Repetition and Definition Levels

Repetition and definition levels are an alternative to validity bitmaps and offset arrays for expressing struct
and list information. They have a significant advantage in that they combine all of these buffers into a single
buffer which allows us to avoid multiple IOPS.

A more extensive explanation of repetition and definition levels can be found in the code. One particular note
is that we use 0 to represent the "inner-most" item and Parquet uses 0 to represent the "outer-most" item. Here
is an example:

#### Definition Levels

Consider the following array:

```text
[{"middle": {"inner": 1]}}, NULL, {"middle": NULL}, {"middle": {"inner": NULL}}]
```

In Arrow we would have the following validity arrays:

```text
Outer validity : 1, 0, 1, 1
Middle validity: 1, ?, 0, 1
Inner validity : 1, ?, ?, 0
Values         : 1, ?, ?, ?
```

The ? values are undefined in the Arrow format. We can convert these into definition levels as follows:

| Values | Definition | Notes                |
| ------ | ---------- | -------------------- |
| 1      | 0          | Valid at all levels  |
| ?      | 3          | Null at outer level  |
| ?      | 2          | Null at middle level |
| ?      | 1          | Null at inner level  |

#### Repetition Levels

Consider the following list array with 3 rows

```text
[{<0,1>, <>, <2>}, {<3>}, {}], [], [{<4>}]
```

We would have three offsets arrays in Arrow:

```text
Outer-most ([]): [0, 3, 3, 4]
Middle     ({}): [0, 3, 4, 4, 5]
Inner      (<>): [0, 2, 2, 3, 4, 5]
Values         : [0, 1, 2, 3, 4]
```

We can convert these into repetition levels as follows:

| Values | Repetition | Notes                                     |
| ------ | ---------- | ----------------------------------------- |
| 0      | 3          | Start of outer-most list                  |
| 1      | 0          | Continues inner-most list (no new lists)  |
| ?      | 1          | Start of new inner-most list (empty list) |
| 2      | 1          | Start of new inner-most list              |
| 3      | 2          | Start of new middle list                  |
| ?      | 2          | Start of new inner-most list (empty list) |
| ?      | 3          | Start of new outer-most list (empty list) |
| 4      | 3          | Start of new outer-most list              |

### Mini Block Page Layout

The mini block page layout is the default layout for smallish types. This fits most of the classical data types
(integers, floats, booleans, small strings, etc.) that Parquet and related formats already handle well. As is no
surprise, the approach used is pretty similar to those formats.

![Mini Block Layout](../../images/miniblock.png)

Each mini-block contains a power-of-two number of values, except for the last mini-block. Readers fetch an entire
mini-block to read one value, so smaller blocks reduce the cost of random access. Each block starts with a header
that records buffer lengths, and each buffer is padded to an 8-byte boundary.

`MiniBlockLayout.has_large_chunk` determines the width of each value-buffer length in the header and each
mini-block metadata word. Lance 2.1 leaves the flag false and stores both as little-endian `u16`.
A padded mini-block can occupy up to 32 KiB in 2.1. Lance 2.2 requires the flag to be true and stores both
as little-endian `u32`, even for small blocks. Repetition and definition buffer lengths use `u16` in both
versions. In memory, `MiniBlockChunk.buffer_sizes` holds `u32` lengths. The reader widens the 2.1 lengths
to `u32` when it decodes the header.

Lance 2.3 `ChunkedValues` pages share the Lance 2.2 layout for buffers 0 and 1.
See [Planar Chunked Framing](#planar-chunked-framing).

The repetition and definition levels are sliced up and stored in the mini-blocks along with the compressed buffers.
Since we need to read an entire mini-block there is no need to zip up the various buffers and they are stored
one after the other (repetition, definition, values, ...).

#### Buffer 1 (Mini Blocks)

Each mini-block starts with the following little-endian header fields, in order.
The page's `MiniBlockLayout` specifies which level buffers are present and how many value buffers follow.

| Header field             | Bytes in 2.1 | Bytes in 2.2 | Meaning                                                       |
| ------------------------ | ------------ | ------------ | ------------------------------------------------------------- |
| Level count              | 2            | 2            | `num_levels` (repetition/definition events, zero if none)     |
| Repetition buffer length | 2            | 2            | Byte length, present only when `rep_compression` is set       |
| Definition buffer length | 2            | 2            | Byte length, present only when `def_compression` is set       |
| Value-buffer length      | 2            | 4            | Byte length of one value buffer, repeated `num_buffers` times |

The repetition and definition buffers, when present, precede the value buffers in header order.
Pad the header and each buffer to an 8-byte boundary with `0xFE` bytes. Buffer lengths exclude this padding.

#### Buffer 0 (Mini Block Metadata)

Buffer 0 contains one little-endian metadata word per mini-block, in the same order as Buffer 1.
Readers load this lookup into the search cache at initialization.

| Bits in 2.1 | Bits in 2.2 | Meaning                                               |
| ----------- | ----------- | ----------------------------------------------------- |
| Upper 12    | Upper 28    | Number of 8-byte words in the padded block, minus one |
| Lower 4     | Lower 4     | `log2(num_values)`, or zero for the final block       |

The padded block size in bytes is `((word >> 4) + 1) * 8`. A zero size field therefore means 8 bytes,
including for the final block. Add this size to the block's start offset to locate the next block.

The lower four bits must be nonzero for every non-final block. To get the final block's value count,
subtract the preceding blocks' counts from `MiniBlockLayout.num_items`. If the final block's lower four bits
are nonzero, they must encode that count.

#### Buffer 2 (Dictionary, optional)

Dictionary encoding is an encoding that can be applied at many different levels throughout a file. For example,
it could be used as a compressive encoding or it could even be entirely external to the file. We've found the
most convenient simple place to apply dictionary encoding is at the structural level. Since dictionary indices are
small we always use the mini block layout for dictionary encoding. When we use dictionary encoding we store the
dictionary in the buffer at index 2. We require the dictionary to be full loaded and decoded at initialization time.
This means we don't have to load the dictionary during random access but it does require the dictionary be placed
in the search cache.

Dictionary values are stored as a single buffer and compressed through the block compression path. The compression
scheme for dictionary values can be configured separately (see `lance-encoding:dict-values-compression` below).

#### Buffer 2 (or 3) (Repetition Index, optional)

If there is repetition (list levels) then we need some way to translate row offsets into item offsets. The mini
blocks always store items. During a full scan the list offsets are restored when we decode the repetition levels.
However, to support random access, we don't have the repetition levels available. Instead we store a repetition
index in the next available buffer (index 2 or 3 depending on whether the dictionary is present).

The repetition index is a flat buffer of u64 values. We have N \* D values where N is the number of mini blocks
and D Is the desired depth of random access plus one. For example, to support 1-dimensional lookups (random access
by rows) then D is 2. To support two-dimensional lookups (e.g. rows\[50\]\[17\]) then we could set D to 3.

Currently we only support 1-dimensional random access.
Currently we do not compress the repetition index.

This may change in future versions.

| Bytes | Meaning                            |
| ----- | ---------------------------------- |
| 8     | Number of rows in block 0          |
| 8     | Number of partial items in block 0 |
| 8     | Number of rows in block 1          |
| 8     | Number of partial items in block 1 |
| ...   | ...                                |
| 8     | Number of rows in block N          |
| 8     | Number of partial items in block N |

The last 8 bytes of each block stores the number of "partial" items. These are items leftover after the last
complete row. We don't require rows to be bounded by mini-blocks so we need to keep track of this. For example,
if we have 10,000 items per row then we might have several mini-blocks with only partial items and 0 rows.

At read time we can use this repetition index to translate row offsets into item offsets.

#### Mini Block Compression

The mini block layout relies on the compression algorithm to handle the splitting of data into mini-blocks. This
is because the number of values per block will depend on the compressibility of the data. As a result, there is
a special trait for mini block compression.

The data compression algorithm is the algorithm that decides chunk boundaries. The repetition and definition levels
are then sliced appropriately and sent to a block compressor. This means there are no constraints on how the repetition
and definition levels are compressed.

Beyond splitting the data into mini-blocks, there are no additional constraints. We expect to fully decode mini
blocks as opaque chunks. This means we can use any compression algorithm that we deem suitable.

#### Protobuf

```protobuf
%%% proto.message.MiniBlockLayout %%%
```

The protobuf for the mini block layout describes the compression of the various buffers. It also tells us
some information about the dictionary (if present) and the repetition index (if present).

### Full Zip Page Layout

The full zip page layout is a layout for larger values (e.g. vector embeddings) which are large but not so large
that we can justify a single IOP per value. In this case we are trying to avoid storing a large amount of "chunk
overhead" (both in terms of buffer space and the RAM space in the search cache that we would need to store the
repetition index). As a tradeoff, we are introducing a second IOP per-range for random access reads (unless the
data is fixed-width such as vector embeddings).

We currently use 256 bytes as the cutoff for the full zip layout. At this point we would only be fitting 16 values
in a 4KiB disk sector and so creating a mini-block descriptor for every 16 values would be too much overhead.

As a further consequence, we must ensure that the compression algorithm is "transparent" so that we can index
individual values after compression has been applied. This prevents us from using compression algorithms such
as delta encoding. If we want to apply general compression we have to apply them on a per-value basis. The way
we enforce this is by requiring the compression to return either a flat fixed-width or variable-width layout
so that we know the location of each element.

The repetition and definition levels, along with all compressed buffers, are all zipped together into a single
buffer.

#### Data Buffer (Buffer 0)

![Full Zip Layout](../../images/fullzip.png)

The data buffer is a single buffer that contains the repetition, definition, and value data, all zipped into a
single buffer. The repetition and definition information are combined and byte packed into a control word.
Each of `bits_repetition` and `bits_definition` is in `0..=16`; when both are zero, no control word is written.
Otherwise, the control word occupies 1, 2, or 4 bytes (the smallest power-of-two byte width covering
`bits_repetition + bits_definition`), stored little-endian with definition bits in the low bits and repetition bits
above them.

Value framing after the control word depends on whether the zipped stream is variable-width or fixed-width:

- **Variable-width (`bits_per_offset`):** Nulls and invisible events (such as empty lists) store only the control word.
  Valid values store a 4-byte (`bits_per_offset = 32`) or 8-byte (`bits_per_offset = 64`) little-endian length prefix
  followed by the value bytes.
- **Fixed-width (`bits_per_value`):** Visibility is determined by `max_visible_level`, the sum of definition
  levels from the leaf outward up to (not crossing) the innermost list layer. An event is **visible** when its
  definition level satisfies `def <= max_visible_level` (so a null leaf or a null enclosing struct with no
  intervening list layer is still visible). Every visible event stores a full `bits_per_value / 8`-byte value
  frame after its control word (or zero payload bytes when `bits_per_value = 0`). Only invisible events
  (`def > max_visible_level`, such as empty lists or nulls in an enclosing list layer) store the control word
  alone.

| Bytes | Meaning        |
| ----- | -------------- |
| 0-4   | Control word 0 |
| 0/4/8 | Value 0 size   |
| \*    | Value 0 data   |
| ...   | ...            |
| 0-4   | Control word N |
| 0/4/8 | Value N size   |
| \*    | Value N data   |

Note: a fixed-width data type that has no validity information (e.g. non-nullable vector embeddings) is simply a
flat buffer of data.

#### Repetition Index (Buffer 1)

![Full Zip Layout](../../images/fullzip_rep.png)

If there is repetition information or the values are variable width then we need additional help to locate values
in the disk page. The repetition index is an array of u64 values. There is one value per row and the value is an
offset to the start of that row in the data buffer. To perform random access we require two IOPS. First we issue
an IOP into the repetition index to determine the location and then a second IOP into the data buffer to load the
data. Alternatively, the entire repetition index can be loaded into memory in the initialization phase though this
can lead to high RAM usage by the search cache.

The repetition index must have a fixed width (or else we would need a repetition index to read the repetition
index!) and be transparent. As a result the compression options are limited. That being said, there is little
value (in terms of performance) in compressing the repetition index. It is never read in its entirety as it is
not needed for full scans. Currently the repetition index is always compressed with simple (non-chunked) byte
packing into 1,2,4, or 8 byte values.

#### Protobuf

```protobuf
%%% proto.message.FullZipLayout %%%
```

The protobuf for the full zip layout describes the compression of the data buffer. It also tells us the
size of the control words and how many bits we have per value (for fixed-width data) or how many bits we
have per offset (for variable-width data).

### Planar Page Layout

The **Lance 2.3** format uses `lance.encodings23.PlanarLayout` as every primitive page's
encoding description. Both the structure and value planes are required. Lance 2.0, 2.1, and 2.2
retain their original metadata and physical grammars.

`encodings_v2_3.proto` defines the complete 2.3 metadata grammar, including the recursive
`lance.encodings23.CompressiveEncoding` tree and repetition/definition layer interpretations.
It does not import the stable `encodings_v2_1.proto`. Range, MonotonicDelta, generic variable-width
offsets, and generic unsigned sequence compositions belong to 2.3. The stable `lance.encodings21` package
contains only the 2.1/2.2 grammar; matching codec names across packages do not imply that their
allowed compositions are interchangeable.

```text
PlanarLayout
+-- structure
|   +-- Dense: repetition/definition layer interpretations
|   +-- Sparse: outer-to-inner slot-domain mappings
+-- values
    +-- Chunked: independently compressed mini-blocks, optional dictionary
    +-- Zipped: individually addressable fixed- or variable-width values
    +-- Indexed: sparse slot indices into individually addressable dictionary items
    +-- Constant: one inline non-null scalar
    +-- None: no materialized leaf values
```

| Structure | Chunked | Zipped | Indexed | Constant | None |
|---|---|---|---|---|---|
| Dense | Dense levels alongside values | Control words alongside values | Not supported | Trivial all-valid layers only | Single null leaf only |
| Sparse | All terminal slots or only materialized leaf values | Only materialized leaf values | All terminal slot indices; addressed dictionary items | Scalar at materialized leaf positions | No materialized values, or an empty-struct leaf |

Dense layers run from inner-most to outer-most. Dense chunked and zipped values retain the existing
u32 mini-block and full-zip physical grammars. Their dense level metadata lives in `DenseChunkLevels`
or `DenseZipLevels`; these messages must be absent with sparse structure. Compression descriptors,
including generic variable-width offsets, follow the 2.3 compression grammar.

When chunks share a page dictionary, `ChunkedValues.dictionary` contains its item `compression`
and positive item count `num_items`. Otherwise the field is absent.

A materialized leaf position is valid in every ancestor layer and in the terminal validity layer.
Null structs and fixed-size lists exclude all their child positions. Readers derive this set from
structure, without an additional stored leaf-position map. Sparse zipped values follow these
positions in increasing order. A null-only selection requires no value I/O after structural initialization.

Indexed values require sparse structure and a binary or string leaf. The first buffer contains
one encoded unsigned 32-bit index for every terminal slot, including null slots. The remaining two
buffers contain the zipped dictionary items (with `items.bits_per_offset` equal to 32 or 64 for each item's
length prefix) and a separate item byte-offset table holding `items.num_items + 1` little-endian entries of
1, 2, 4, or 8 bytes each (entry width derived from `offset_buffer_bytes / (items.num_items + 1)`).
`items.num_items` must be positive (`1..=u32::MAX`) and equal to `items.num_visible_items`, and every index is
less than `items.num_items`. Indices use the typed unsigned sequence grammar; metadata-only encodings have an
empty first buffer. Items have no dense controls (`levels` absent) and no nested dictionary. Readers initialize
indices and item offsets, validate their domains, then fetch only dictionary items referenced by the
selected slots. Repeated indices may share one item read. Null semantics remain entirely structural.

Constant stores exactly one non-null fixed-width scalar, between 1 and 32 bytes, whose width matches
the leaf type. Boolean uses one byte: Lance 2.3 writers emit `0x00` (false) or `0x01` (true), and readers
inspect bit 0. It excludes nested values and variable-width scalars. Constant
and None have no value buffers; sparse structural buffers may still be required.

Blob v1 binary pages are not part of the 2.3 grammar. Blob v2 descriptor structs use ordinary planar
pages for their descriptor fields; external blob storage and lifecycle remain unchanged.

Writers choose the two planes independently. The current writer uses sparse structure for an explicit
`sparse` request with nontrivial structure, dense structural-budget overflow, complex constants,
structural-only pages, and mostly-null wide values. Trivial all-valid pages remain dense. Narrow
sparse values use chunked storage; wide values use zipped storage. Dictionary and variable-width
packed structs can compose with sparse structure. Codec selection is a writer policy, not a reader restriction.

```protobuf
%%% proto.message.PlanarLayout %%%
```

```protobuf
%%% proto.message.StructuralPlane %%%
```

```protobuf
%%% proto.message.DenseStructure %%%
```

```protobuf
%%% proto.message.ValuePlane %%%
```

```protobuf
%%% proto.message.IndexedValues %%%
```

```protobuf
%%% proto.message.ChunkedValues %%%
```

```protobuf
%%% proto.message.ChunkedDictionary %%%
```

```protobuf
%%% proto.message.DenseChunkLevels %%%
```

```protobuf
%%% proto.message.ZippedValues %%%
```

```protobuf
%%% proto.message.DenseZipLevels %%%
```

```protobuf
%%% proto.message.ConstantValue %%%
```

```protobuf
%%% proto.message.NoValues %%%
```

#### Planar Chunked Framing

Lance 2.3 `ChunkedValues` pages always use large-chunk framing (`u32` chunk metadata words and `u32` value-buffer
lengths) for both dense and sparse structures:

- **Buffer 0 (Chunk Metadata):** A sequence of little-endian `u32` words, one per chunk. Each word describes a
  chunk of `8 * ((word >> 4) + 1)` bytes (including alignment padding). For every non-final chunk of `n` values,
  the low 4 bits store `log2(n)` and must be nonzero. The final chunk gets its value count from the page total
  (`ChunkedValues.num_items`, or the terminal sparse slot domain for sparse pages when `ChunkedValues.num_items` is
  zero) minus the preceding chunk counts; if its low 4 bits are nonzero, they must agree with that count. The sum of
  chunk byte lengths must equal the size of Buffer 1.
- **Buffer 1 (Mini-Block Chunks):** Each chunk starts with an outer header followed by its buffers, with the end
  of the outer header and the end of each buffer padded to an 8-byte boundary using `0xFE` bytes:
  1. `u16` (little-endian) `num_levels`: the number of repetition/definition **events** in the chunk (`0` when
     neither repetition nor definition is present; always `0` for sparse chunks). Whether repetition and/or
     definition buffers are present is determined by `DenseChunkLevels.repetition` and `DenseChunkLevels.definition`.
  2. One `u16` (little-endian) unpadded byte length for each present repetition and definition buffer, in that order.
  3. One `u32` (little-endian) unpadded byte length for each of the `ChunkedValues.num_buffers` value buffers
     (empty value buffers still have a `0` length entry).
  4. `0–7` bytes of `0xFE` padding to an 8-byte boundary.
  5. Repetition buffer (if present), definition buffer (if present), and the `num_buffers` value buffers in order,
     each followed by `0–7` bytes of `0xFE` padding to an 8-byte boundary.

Lance 2.2 `MiniBlockLayout` pages use the same framing: the value buffer count is `MiniBlockLayout.num_buffers`,
repetition and definition lengths are present when `rep_compression` and `def_compression` are present, and the
page total is `MiniBlockLayout.num_items`.

#### Dense Chunk Levels and Repetition Index

The repetition index is buffer 2 without a dictionary and buffer 3 with a dictionary. Padding outside
the buffer does not contribute to its recorded size. At zero depth the index descriptor and buffer
are absent. For dense chunked pages with a repetition stream, the writer uses depth one.

Let `n` be the number of 4-byte chunk metadata words in buffer 0 and `stride` be `repetition_index_depth + 1`.
Each chunk has `stride` unsigned entries. When `repetition_index` is absent at positive depth, the
buffer contains `n * stride` contiguous little-endian `u64` values in chunk order.
A packed index requires a repetition stream and a depth between 1 and the number of list layers,
inclusive, with a maximum depth of 65,535. Each entry fits in 16 bits. Each chunk packs consecutive
pairs of entries into `u32` values, with the first entry in the low 16 bits and the second in the high
16 bits. If `stride` is odd, the final high half of each chunk is zero. The `n * ceil(stride / 2)` values
follow the [generic unsigned block contract](#generic-unsigned-blocks) with width `u32`. A metadata-only
codec has a zero-length index buffer at the same ordinal. A payload-bearing codec stores its single
payload in that buffer. Decoding a page's index requires no other page.

For top-level row lookup, entry 0 (`ends`) counts rows ending in the chunk. A nonzero entry 1
(`partial`) indicates a trailer, where a row continues into the next chunk. At depth one, `partial`
counts the suffix of the chunk's repetition levels starting at the last top-level repetition marker,
including that marker. If the row continues and the chunk contains no such marker, `partial` counts
all its repetition levels. When the last row in the chunk ends at the chunk boundary or at the end of
the page, `partial` is zero. Entries at index 2 and above are opaque to top-level lookup and packing
preserves their values.

A chunk has a preamble if the preceding chunk has a trailer. The first chunk has no preamble.
The number of rows starting in a chunk is `ends` plus the trailer indicator minus the preamble
indicator. The prefix sum gives each chunk's first row. In a packed index, `ends + partial` must be
at most 65,535, and a chunk with no row starts must continue a preceding row. Readers verify that
the prefix sum ends at the page row count and the last chunk has no trailer. Readers reject mismatched
counts or payload arity, nonzero unused halves, and overflow in lengths, cardinalities, or row calculations.

#### Fixed-Size List Values

A `FixedSizeList` compression descriptor preserves one layer of a fixed-size list of fixed-width items
in the value plane. Its nested dimensions must match the fixed-size list layers of the leaf column.
Let `c_i` be the product of the dimensions from the outermost value layer through layer `i`, and let
`D` be the product through the innermost layer. Dimensions are positive. A value-plane row is one
complete fixed-size list value, with `D` leaf items. Counts and byte sizes derived from dimensions
must fit without overflow.

The structure plane represents enclosing lists and structs and the validity of the fixed-size list value
itself. Each `has_validity` flag describes that layer's *children*, with `c_i` validity bits per value-plane
row. Child validity beneath this boundary is stored in the value-plane bitmaps. In sparse structure the
terminal domain contains complete fixed-size list values in leaf-column order. Each dimension belongs
to its matching schema layer in exactly one plane. For a fixed-size list of structs with a fixed-size
list field, the outer dimension belongs to a `SparseFixedSizeListLayer`, and the field's dimensions
belong to `FixedSizeList` compression descriptors. Readers validate the structural layers and the
value descriptor against their respective portions of the schema path.

In `ChunkedValues`, each mini-block contains whole value-plane rows. The chunk count in Buffer 0
counts those rows, so a chunk with `N` rows decodes `N * D` leaf items. With dense structure,
`num_items` counts the value-plane rows across the page, excluding structural events with no value.
With sparse structure, each stored fixed-size list occupies one slot under the sparse chunk counting
rules below. Each chunk stores the validity buffers in
outermost-to-innermost order, followed by the leaf codec's buffers. Each validity buffer occupies
`ceil(N * c_i / 8)` bytes, with the least significant bit of the first byte describing the first child.
`ChunkedValues.num_buffers` is the number of present validity buffers plus the number of leaf buffers.

The innermost descriptor uses one of these leaf codecs:

- `Flat` with a positive bit width uses one buffer.
- `Constant` with absent `value` represents all-null children of the last described layer and uses
  zero leaf buffers. An all-null child can itself be a fixed-size list.
- `OutOfLineBitpacking` uses one buffer of 1024-item FastLanes blocks over the flattened chunk.
  Blocks run across fixed-size list rows within the chunk. Its `compressed_bits_per_value` is
  at most the original 8-, 16-, 32-, or 64-bit width. The final
  partial block can be raw or padded to 1024 items and packed. Its byte length selects the
  representation, with equal lengths interpreted as raw.
- `InlineBitpacking` uses one buffer. It consists of `ceil(N * D / 1024)`
  consecutive segments. Each segment starts with its packed bit width as an unsigned little-endian
  word of the original 8-, 16-, 32-, or 64-bit width, followed by `128 * packed_width` bytes containing
  1024 FastLanes-packed items. Its packed width is at most the original width. Only the last segment
  may contain padding items. Readers consume exactly the number of segments and bytes implied by the
  item count and segment widths. Each standalone scalar `InlineBitpacking` mini-block still has one
  segment.
- `Rle` uses the mini-block run values and run lengths buffers, in that order, with the existing
  fixed-width child grammar.
- `ByteStreamSplit` uses one buffer. Its `bits_per_value` is 16, 32, or 64.
- `ShiftedBitpacking` uses one buffer that packs the flattened chunk of `N * D` items as one sequence.
  See [Shifted Bitpacking](#shifted-bitpacking).
- `Alp` uses four buffers for 32- or 64-bit floating-point items. All chunks share the page's ALP
  descriptor and buffer count. The codec decodes the flattened chunk count, and exception positions
  are 16-bit indices into that flattened chunk.
- `General` wraps one of the payload-bearing leaf codecs above other than `ShiftedBitpacking` and
  compresses its first buffer.
  It appears inside the fixed-size list layers, after all validity buffers. The other leaf buffers
  retain the inner codec's framing.

In fixed-width `ZippedValues`, a fixed-size list can also use `OutOfLineBitpacking` with the same
width descriptor. Each row starts a fresh sequence of 1024-item blocks. With original width `w` and
packed width `b`, each complete block uses `128 * b` bytes. A tail of `r = D % 1024` items uses
`min(r * w / 8, 128 * b)` bytes. Writers store it raw when `r * w / 8` is at most `128 * b`, and readers
interpret equal lengths as raw. A row starts with one `ceil(c_i / 8)`-byte child validity bitmap for each
layer with `has_validity`, in outermost-to-innermost order, followed by the packed leaf frame. Bits in
each bitmap are stored least-significant bit first. `bits_per_value` must equal the width in bits derived
from those bitmaps and the leaf frame, be positive, and be divisible by eight. Readers reject a mismatch.
A fixed-size list in fixed-width `ZippedValues` can also use a `ShiftedBitpacking` leaf. Each row packs
its `D` items as one independent sequence, so the leaf frame has the constant length given in
[Shifted Bitpacking](#shifted-bitpacking) and has no raw tail.

With dense structure, `num_items` counts control events, including events without a visible value (such
as an empty enclosing list). `num_visible_items` counts the visible fixed-size list slots, including
visible null slots. Each visible event in a fixed-width stream carries a row frame, including when the
list itself is null. A control word precedes each event when repetition or definition levels are present.
Its bytes are outside `bits_per_value`. The repetition index locates top-level rows when repetition
levels are present. For an unindexed stream with zero repetition and definition bits, the shared dense
full-zip reader also accepts one zero padding byte before each fixed-width frame when the total buffer
length matches that stride.

With sparse structure, `num_items` and `num_visible_items` both count materialized fixed-size list slots.
Frames follow the materialized positions in order, without control words or frames for null slots.

Outer `General` wraps each complete fixed-width row independently in variable-width `ZippedValues`.
A fixed-size list with a `ShiftedBitpacking` leaf cannot be wrapped in an outer `General` row frame.
It requires `bits_per_offset` addressing, with the usual variable-width length prefixes and byte index.
The child describes the uncompressed row width, including child validity and the leaf frame. In dense
streams the control word remains outside the compressed frame. A valid visible event carries a length
prefix and a frame. A visible null event stores its control word alone and contributes one slot to
`num_visible_items`. The reader reconstructs an empty payload for that slot, represented by equal
adjacent offsets in memory, and restores null validity from the control word.

`Pcodec` and `AxisDelta` retain their own plain `Flat` leaf grammar when wrapping fixed-size list
layers. The new leaf codecs and compositions apply only to Lance 2.3 planar values.
Lance 2.1 and 2.2 fixed-size list descriptors retain nested `FixedSizeList` with a `Flat` or `Constant`
leaf.

#### Per-Value Packed Struct, Constant, and Fixed-Length Variable Values

In Lance 2.3 planar `ZippedValues`, three additional per-value compositions reuse existing
`encodings_v2_3.proto` messages without adding buffers (`ZippedValues` always uses one value buffer,
plus a second repetition index buffer only when `bits_per_offset` addressing is used or dense
`bits_repetition` is positive):

- **Per-value `Constant` (`bits_per_value = 0`):** A `Constant` descriptor in a 2.3 fixed per-value
  position (either top-level in `ZippedValues` or as a `VariablePackedStruct` child with
  `bits_per_value = 0`) must carry a present `value` scalar (`Some(bytes)`). It contributes zero
  bytes per row to the zipped value buffer. For a fixed-width Arrow type (excluding structs and
  fixed-size lists), `value.len()` must equal the type's byte width (one byte for `Boolean`, where
  Lance 2.3 writers emit `0x00` for false and `0x01` for true and readers treat zero as false and
  any nonzero byte as true). For `Utf8`, `LargeUtf8`, `Binary`, and `LargeBinary`, `value`
  stores the raw scalar bytes (an empty string or binary is `Some(b"")`), and UTF-8 types validate
  UTF-8. Materializing `N` rows validates `N * value.len()` against signed Arrow offset limits
  (`i32::MAX` for 32-bit offsets, `i64::MAX` for 64-bit offsets). Readers reject absent `value`
  (`None`), mismatched byte widths, invalid UTF-8, and offset overflow. Stable Lance 2.2 keeps its
  existing `Constant(None)` behavior.
- **Fixed-length per-value `Variable` (`bits_per_value = L * 8`):** A `Variable` descriptor in a 2.3
  fixed per-value position encodes equal-length binary or string values with
  `offsets` set to `Range { uncompressed_bits_per_value: 32 | 64, start: 0, step: L }` where `L > 0`
  and `L * 8` fits in `u64`. The offset bit width must match the target Arrow type (`32` for
  `Utf8`/`Binary`, `64` for `LargeUtf8`/`LargeBinary`). Each value stores `L` raw payload bytes
  directly in the zipped row frame with no per-value length prefix. Decoding `N` values checks exact
  buffer length `N * L`, signed Arrow offset ceilings (`i32::MAX` / `i64::MAX`), and valid UTF-8
  boundaries on every individual `L`-byte slice for string types. Among per-value and buffer-backed
  block positions, `Range` offsets are permitted only in fixed per-value `Variable.offsets` and
  remain rejected in variable-width per-value and buffer-backed block positions.
- **Fixed-width `VariablePackedStruct` promotion (including `bits_per_value = 0`):** When every
  field in a non-empty `VariablePackedStruct` uses `bits_per_value(b_i)` with `b_i % 8 == 0`
  (allowing `b_i == 0` for `Constant` children and `b_i == L * 8` for fixed-length
  `Variable(Range(0, L))` children) and the checked sum `B = sum(b_i)` fits in `u32`, the struct is
  valid in fixed-width `ZippedValues { addressing: bits_per_value(B) }`. Each child's declared `b_i`
  must match its child codec width, and plain `Flat(0)` remains rejected. If any child uses
  `bits_per_length`, the struct remains in variable-width `ZippedValues(bits_per_offset)`, where
  zero-width `Constant` and fixed-length `Variable(Range)` children are still permitted alongside
  variable-length children.

For fixed-width `ZippedValues` with `bits_per_value = B`, `B == 0` is permitted only when the value
compression is a `Constant` or an all-zero-width `VariablePackedStruct`. Buffer 0 byte length must
equal `num_items * bytes_per_cw + num_visible_items * (B / 8)` with dense structure (or the legacy
single-byte-padded stride when `B > 0` and control words are absent) and `num_items * (B / 8)` with
sparse structure. When `B == 0` and dense `bits_repetition > 0` or `bits_definition > 0`, Buffer 0
still holds `num_items * bytes_per_cw` control-word bytes (and Buffer 1 still holds the repetition
index when `bits_repetition > 0`). Readers skip reading Buffer 0 only when both `bytes_per_cw == 0`
and `B == 0` (where Buffer 0 length must be zero). Repetition index endpoints must be monotonically
non-decreasing and within Buffer 0's byte length.

#### Sparse Structural Domains

A domain is a layer-local coordinate space `[0, size)`. Layers are ordered from outer-most to inner-most:

- validity preserves the domain and identifies null slots
- list maps non-empty parent slots to variable-size child ranges
- fixed-size-list maps each parent slot to `dimension` children

The outer domain contains logical page rows. To obtain its size, divide the page metadata's row count by the product
of all structural-plane `SparseFixedSizeListLayer` dimensions (including dimensions below variable-size lists,
excluding value-plane `FixedSizeList` layers). Dimensions must be positive,
the product must not overflow, and the division must be exact. With no fixed-size-list layers the product is one.

Each layer's parent size is the preceding child size. Validity preserves that size; fixed-size-list multiplies it by
`dimension`; list supplies `num_child_slots`, which must equal the sum of its counts. Keeping this list summary permits
downstream domains to be determined without reading structural payloads. The terminal domain is the leaf slot count,
including null leaf slots. The layer list may be empty for a flat, non-nullable page.

A valid list slot absent from `non_empty_positions` is an empty list. Null list slots have no children.
Maps use the same structural contract as lists.

#### Structural Sequences

Positions and list counts are [generic unsigned blocks](#generic-unsigned-blocks) with inline `CompressiveEncoding`
descriptors and unsigned 64-bit values. Positions are absolute, strictly increasing, and below their parent-domain
size. Counts are positive child counts in non-empty-position order. Sparse applies no additional transform.

`SparseValiditySet.num_positions` supplies the validity sequence cardinality.
`SparseListLayer.num_non_empty_positions` supplies both the non-empty position and count sequence cardinalities.
Descriptors are required even for empty sequences; encoding and payload rules follow the generic block contract.

Every layer has validity with one of two meanings:

- `SPARSE_VALIDITY_NULL_POSITIONS`: stored positions are null; all other positions are valid
- `SPARSE_VALIDITY_VALID_POSITIONS`: stored positions are valid; all other positions are null

The unspecified meaning is invalid. Non-empty list positions must be valid.

#### Sparse Buffers

Value buffers precede structural buffers:

- Chunked uses the shared u32 mini-block grammar: chunk metadata, chunk data, then an optional dictionary.
  Chunk metadata uses the same packed size/count words as dense mini-blocks. There are no
  repetition/definition streams or repetition index. `num_buffers` describes the value codec's buffers
  per chunk. The optional dictionary is shared by all value chunks.
  When `num_items` is zero, chunks contain one value or dictionary key per terminal slot, including
  null placeholders. A positive `num_items` must equal the number of materialized leaf positions and
  be smaller than the terminal slot count. Chunks then store only those values or keys in increasing
  position order. Readers map each materialized position to its zero-based rank in that order and
  restore omitted slots from the sparse structure.
- Fixed-width zipped uses one value buffer. Each materialized value occupies `bits_per_value / 8`
  bytes. The buffer length must equal that width times `num_items`.
- Variable-width zipped uses the full-zip value buffer and byte index. There are no control words;
  each value retains the full-zip length prefix. The index contains `num_items + 1` absolute byte
  offsets, using the width derived from the index buffer's length. Both zipped counts equal the
  number of materialized leaf positions.
- Constant and None use no value buffers.

Remaining buffers contain zero or one payload per generic structural sequence. Sequences are visited in
outer-to-inner layer order. Within a list layer the order is non-empty positions, counts, then validity positions.
Validity and fixed-size-list layers contain only their validity sequence. Each sequence consumes the payload count
specified by its generic codec; missing or extra buffers are invalid.

The structural domains map row selections to terminal leaf ranges. Chunked reads fetch only intersecting
mini-blocks. Zipped reads map selected materialized leaf positions to byte ranges. Empty terminal selections
require no value payload. Cache placement is an implementation choice.

#### Validation

Readers reject missing planes and layer variants, invalid scalar widths, inconsistent codec/buffer counts,
overflowing buffer ranges and domain arithmetic, invalid validity meanings, unordered or out-of-bounds positions,
and list counts that disagree with their child domain. Zipped value counts must agree with the materialized
positions. None requires no materialized positions, except for an empty-struct leaf. Structural payload validation
follows the generic unsigned block contract; chunked and zipped values follow their shared value grammars.

```protobuf
%%% proto.message.SparseStructure %%%
```

```protobuf
%%% proto.message.SparseStructuralLayer %%%
```

```protobuf
%%% proto.message.SparseListLayer %%%
```

```protobuf
%%% proto.message.SparseFixedSizeListLayer %%%
```

```protobuf
%%% proto.message.SparseValiditySet %%%
```

### Constant Page Layout

This layout is used when all (visible) values in the page are the same scalar value.

The all-null case is represented by a constant page without an inline scalar value. Surprisingly, this does not
mean there is no data. If there are any levels of struct or list then we need to store the rep/def levels so that
we can distinguish between null structs, null lists, empty lists, and null values.

#### Repetition and Definition Levels (Buffers 0 and 1)

Note: We currently store rep levels in the first buffer with a flat layout of 16-bit values and def levels
in the second buffer with a flat layout of 16-bit values. This will likely change in future versions.

#### Protobuf

```protobuf
%%% proto.message.ConstantLayout %%%
```

All we need to know is the meaning of each rep/def level and (when present) the inline scalar value bytes.

### Blob Page Layout

This section describes the earlier two-field blob layout. Blob v2 uses a
five-field packed struct descriptor; see the [Blob v2 Specification](../table/blob.md)
for its schema, null semantics, and payload storage rules.

The blob page layout is a layout for large binary values where we would only have a few values per disk page.
The actual data is stored out-of-line in external buffers. The disk page stores a "description" which is a
struct array of two fields: `position` and `size`. The `position` is the absolute file offset of the blob and
the `size` is the size (in bytes) of the blob. The inner page layout describes how the descriptions are encoded.

The validity information (definition levels) is smuggled into the descriptions. If the size and position are
both zero then the value is empty. Otherwise, if the size is zero and the position is non-zero then the
value is null and the position is the definition level.

This layout is only recommended when you can justify a single IOP per value. For example, when values are 1MiB
or larger.

This layout has no buffers of its own and merely wraps an inner layout.

#### Protobuf

```protobuf
%%% proto.message.BlobLayout %%%
```

Since we smuggle the validity into the descriptions we don't need to store it in the inner layout and so the
rep/def meaning is stored in the blob layout and the rep/def meaning in the inner layout will be 1 all valid item
layer.

## Semi-Structural Transformations

There are some data transformations that are applied to the data before (or during) the structural encoding process.
These are described here.

### Dictionary Encoding

Dictionary encoding is a technique that can be applied to any kind of array. It is useful when there are not very
many unique values in the array. First, a "dictionary" of unique values is created. Then we create a second array
of indices into the dictionary.

Dictionary encoding is also known as "categorical encoding" in other contexts.

Dictionary encoding could be treated as simply another compression technique but, when applied, it would be an
opaque compression technique which would limit its usability (e.g. in a full zip context). As a result, we apply
it before any structural encoding takes place. This allows us to place the dictionary in the search cache for
random access.

### Struct Packing

Struct packing is an alternative representation to apply to struct values. Instead of storing that struct in a
columnar fashion it will be stored in a row-major fashion. This will reduce the number of IOPS needed for random
access but will prevent the ability to read a single field at a time. This is useful when all fields in the struct
are always accessed together.

Packed struct is always opt-in (see section on configuration below).

In Lance 2.1, packed struct is limited to fixed-width children (`PackedStruct`).
Starting with Lance 2.2, variable-width children are also supported via `VariablePackedStruct`.
In Lance 2.3 planar pages, `VariablePackedStruct` may also be promoted to fixed-width
`ZippedValues` when all children are fixed-width (including zero-byte `Constant` and fixed-length
`Variable(Range)` children); see [Per-Value Packed Struct, Constant, and Fixed-Length Variable Values](#per-value-packed-struct-constant-and-fixed-length-variable-values).

### Fixed Size List

Fixed size lists are an Arrow data type that needs specialized handling at the structural level. If the underlying
data type is primitive then the fixed size list will be primitive (e.g. a tensor). If the underlying data type
is structural (struct/list) then the fixed size list is structural and should be treated the same as a
variable-size list.

We don't want compression libraries to need to worry about the intricacies of fixed-size lists. As a result we
flatten the list as part of structural encoding. This complicates random access as we must translate between
rows (an entire fixed size list) and items (a single item in the list).

If the items in a fixed size list are nullable then we do not treat that validity array as a repetition or
definition level. Instead, we store the validity as a separate buffer. For example, when encoding nullable fixed
size lists with mini-block encoding the validity buffer is another buffer in the mini-block. When encoding
nullable fixed size lists with full-zip encoding the validity buffer is zipped together with the values.

The good news is that fixed size lists are entirely a structural encoding concern. Compression techniques are
free to pretend that the fixed-size list data type does not exist.

## Compression

Generic block compression (including Range, MonotonicDelta, block dictionary compositions and generic
mini-block offsets) was introduced in **Lance 2.3**. It is not part of the 2.0, 2.1 or 2.2 contracts.

Once a structural encoding is chosen we must determine how to compress the data. There are various buffers that
might be compressed (e.g. data, repetition, definition, dictionary, etc.). The available compression algorithms
are also constrained by the structural encoding chosen. For example, when using the full zip layout we require
transparent compression. As a result, each encoding technique may or may not be usable in a given scenario. In
addition, the same technique may be applied in a different way depending on the encoding chosen.

In implementation terms we have a trait for each compression constraint. The techniques then implement the traits
that they can be applied to. To start with, here is a summary of compression techniques which are implemented in
at least one scenario and a list of which traits the technique implements. A ❓ is used to indicate that the
technique should be usable in that context but we do not yet do so while a ❌ indicates that the technique is
not usable because it is not transparent. Note, even though a technique is not transparent it can still be applied
on a per-value basis. We use ☑️ to mark a technique that is applied on a per-value basis:

| Compression     | Used in Block Context | Used in Full Zip Context | Used in Mini-Block Context |
| --------------- | --------------------- | ------------------------ | -------------------------- |
| Flat            | ✅ (2.1)              | ✅ (2.1)                 | ✅ (2.1)                   |
| Variable        | ✅ (2.1)              | ✅ (2.1)                 | ✅ (2.1)                   |
| Constant        | ✅ (2.1)              | ✅ (2.3)                 | ❓                         |
| Range           | ✅ (2.3)              | ❌                       | ❌                         |
| MonotonicDelta  | ✅ (2.3)              | ❌                       | ❌                         |
| Dictionary      | ✅ (2.3)              | ❌                       | ❌                         |
| Bitpacking      | ✅ (2.1)              | ❓                       | ✅ (2.1)                   |
| Fsst            | ✅ (2.3)              | ✅ (2.1)                 | ✅ (2.1)                   |
| Rle             | ✅ (2.2)              | ❌                       | ✅ (2.1)                   |
| ByteStreamSplit | ❓                    | ❌                       | ✅ (2.1)                   |
| ALP             | ❓                    | ❌                       | ✅ (2.3)                   |
| Pcodec          | ❓                    | ❌                       | ✅ (2.3)                   |
| ShiftedBitpacking | ❌                  | ☑️ (2.3, FSL leaf only)  | ✅ (2.3, FSL leaf only)    |
| AxisDelta       | ❌                    | ☑️ (2.3)                 | ❌                         |
| General         | ✅ (2.2)              | ☑️ (2.1)                 | ✅ (2.1)                   |

In the following sections we will describe each technique in a bit more detail and explain how it is utilized
in various contexts.

### Flat

Flat compression is the uncompressed representation of fixed-width data. There is a single buffer of data
with a fixed number of bits per value.

When applied in a mini-block context we find the largest power of 2 number of values that will be less than
8,186 bytes and use that as the block size.

In Lance 2.3, `Flat` has no leaf `BufferCompression` field; general compression uses a `General` wrapper at a permitted position.

### Variable

Variable compression is the uncompressed representation of variable-width data. There is a buffer of values and
a buffer of offsets.

In Lance 2.3 buffer-backed block positions and variable-width `Zipped` value positions, `Variable.offsets` must
be `Flat` with `bits_per_value` equal to 32 or 64. In buffer-backed block positions, the single serialized block
payload is framed as:

```text
u32/u64 bits_per_offset       (little-endian, width matches Flat.bits_per_value: 32 or 64)
u32/u64 bytes_start_offset    (little-endian byte offset from start of block to raw values)
(num_values + 1) * (bits_per_offset / 8) bytes of little-endian offsets starting at 0
raw value bytes starting at bytes_start_offset
```

The header's `bits_per_offset` must agree with `Variable.offsets.flat.bits_per_value`.

In fixed-width `ZippedValues` positions
(top-level or as a fixed-width `VariablePackedStruct` field), `Variable.offsets` uses
`Range { uncompressed_bits_per_value: 32 | 64, start: 0, step: L }` with `L > 0` (see
[Per-Value Packed Struct, Constant, and Fixed-Length Variable Values](#per-value-packed-struct-constant-and-fixed-length-variable-values)).
Beyond fixed-width per-value `Range` offsets,
the generic offset encodings described below are supported only in mini-block positions.

When applied in a mini-block context each block may have a different number of values. We walk through the values
until we find the point that would exceed 4,096 bytes and then use the most recent power of 2 number of values that
we have passed.

Lance 2.1 and 2.2 store each variable-width mini-block in the legacy interleaved form. `Variable.offsets` is a
plain `Flat` encoding, and each chunk has one buffer:

```text
chunk buffer
├── chunk-relative offsets
└── value bytes
```

The first legacy offset points past the offset table to the first value byte. The chunk is padded to an 8-byte
boundary.

Starting with Lance 2.3, a mini-block writer may instead encode the offsets as an independently decodable generic
block when that produces fewer complete serialized bytes, including the descriptor, chunk header, buffer entries
and padding.
Every chunk in the page uses the same offset codec. Its offset sequence contains `num_values + 1` unsigned values,
starts at zero, is non-decreasing, and ends at the length of that chunk's value buffer.

The writer first chooses the same power-of-two chunk boundaries as the legacy layout. For each chunk it subtracts
the first offset, then collects range, delta, run and bounded-cardinality statistics in one pass. It evaluates the
permitted codecs over the complete family of chunks, including metadata and aligned payload costs, and selects one
codec for the page. The writer serializes both the legacy and selected generic candidates and emits the generic
candidate only when its complete serialized size is strictly smaller. A tie preserves the legacy bytes.

```text
metadata-only offset codec       payload-bearing offset codec
└── value buffer                 ├── offset payload buffer
                                 └── value buffer
```

A non-`Flat` `Variable.offsets` descriptor identifies this generic form and follows the
[generic unsigned block contract](#generic-unsigned-blocks). `Flat` remains the legacy interleaved signal; writers
do not emit a separate generic `Flat` container.
Readers fetch and decode only the selected mini-block, so the additional logical buffer does not change random-read
granularity.

In Lance 2.3 mini-block positions, value bytes are stored without leaf `BufferCompression`; the offsets must follow
the layout-specific contract above.

### Generic Unsigned Blocks

A generic unsigned block has a `CompressiveEncoding` descriptor and zero or one payload buffer. Its container supplies
the unsigned width (`u32` or `u64`) and cardinality. The codec alone determines transforms, scalar representation,
child grammar and payload framing; the container defines the meaning and constraints of the decoded values.

An empty sequence uses `Constant` with an absent scalar and no payload. Non-empty `Constant` stores one little-endian
scalar of the declared width. `Range` and other metadata-only expressions consume no payload, including
`MonotonicDelta(Constant)`. Each payload-bearing root consumes exactly one buffer. RLE and dictionary roots frame
their children inside that buffer. These rules apply to both variable-width offsets and sparse structural sequences.

The generic fixed-width decoder accepts one composite root at most:

```text
generic unsigned block root
├── leaf: Flat, Constant, Range, InlineBitpacking, OutOfLineBitpacking
├── MonotonicDelta(leaf)
├── General(Flat)
├── Rle(values=leaf, run_lengths=u32 leaf)
└── Dictionary(indices=u32 leaf, items=sequence-width leaf)
```

`Range` and `MonotonicDelta` require `num_values >= 2`; `MonotonicDelta` decodes `num_values - 1` child values.

When either RLE child has a payload, the frame starts with the `values` payload length as an 8-byte
little-endian integer, followed by that many `values` payload bytes, then the `run_lengths` payload through
the end of the frame. A metadata-only child contributes zero payload bytes. If both children are metadata-only,
the entire frame, including its length prefix, is omitted.

RLE children have the same run cardinality, all run lengths are positive, and their checked sum equals `num_values`.
To recover that run cardinality, block RLE
requires either `run_lengths` encoded as `Constant` or `Range`, or at least one plain `Flat` child (`values` or
`run_lengths`, with no `BufferCompression`). Constant run lengths must divide `num_values` exactly; Range run lengths
must have a positive start and step and an integer run count whose arithmetic-series sum is `num_values`.
Otherwise, the run count is the plain child's payload byte length divided by its declared byte width. Two bitpacked
children are invalid because neither supplies the run count. A `Range` child in either position requires at least
two recovered runs.

Dictionary indices have `num_values` entries and every index is less than the declared dictionary item count.
General compression must decode exactly the byte length implied by the containing cardinality and sequence width.
Readers reject missing children, incompatible widths, unsupported nesting, wrong payload arity, malformed framing
and arithmetic overflow.

### Constant

For [generic unsigned blocks](#generic-unsigned-blocks), Constant repeats one scalar for the container-supplied
cardinality without a payload. The generic block contract also defines the empty-sequence representation.
Other containers, such as all-null encodings, define their own Constant semantics.

### Range

Range is a metadata-only block encoding for unsigned `u32` and `u64` arithmetic sequences of at least two values.
It stores the first value and a positive step; the containing block supplies the number of values. Readers compute
value `i` as `start + step * i` and reject invalid widths, non-positive steps, or arithmetic overflow.

```protobuf
--8<-- "protos/encodings_v2_3.proto:encoding-range"
```

### MonotonicDelta

MonotonicDelta encodes a non-decreasing unsigned `u32` or `u64` sequence as its first value and the `n - 1`
adjacent differences, requiring at least two input values. A child block codec represents those differences.
MonotonicDelta has a payload exactly when its child has one. Readers reconstruct values with checked prefix sums.

```protobuf
%%% proto.message.MonotonicDelta %%%
```

### Block Dictionary

A block dictionary represents unsigned `u32` or `u64` values with a `u32` indices child and a dictionary-items
child (`1 <= num_dictionary_items <= 4096`). Both children are concrete block codecs. When either child has a payload, the outer payload is framed as:

```text
u64 indices_payload_bytes
u64 items_payload_bytes
indices payload
dictionary-items payload
```

A metadata-only child has a zero framed length. If both children are metadata-only, the dictionary itself has no
payload. Readers validate the frame boundaries, child widths and cardinalities, and every dictionary index.

### Bitpacking

Bitpacking is a compression technique that removes the unused bits from a set of values. For example, if we have
a u32 array and the maximum value is 5000 then we only need 13 bits to store each value.

When used in a mini-block context we always use 1024 values per block. In addition, we store the compressed bit
width inline in the block itself.

Lance 2.1 and later bitpack values whose `uncompressed_bits_per_value` is 8, 16, 32 or 64. Starting in 2.3,
`InlineBitpacking` and `OutOfLineBitpacking` also allow `uncompressed_bits_per_value = 128`, which writers use for
16-byte fixed-width values such as `Decimal128`. Readers of 2.1 and 2.2 files reject a bitpacking encoding whose
`uncompressed_bits_per_value` is greater than 64.

In Lance 2.3 mini-block positions, `InlineBitpacking.uncompressed_bits_per_value` must be 8, 16, 32, 64, or 128.
In generic unsigned block positions, it must be 32 or 64 (matching the container's unsigned sequence width).

Values are packed in blocks of 1024. Every value in a block is below `2^w`, where `w` is the packed width. Values of
8, 16, 32 and 64 bits use the transposed layout below with `k` equal to the value width. A 128-bit value is treated
as an unsigned 128-bit integer, so a block that contains a negative `Decimal128` value has `w = 128`. A 128-bit
block is `128 * w` bytes, laid out by `w`:

| `w`       | Layout of a 128-bit packed block                                                                     |
| --------- | ---------------------------------------------------------------------------------------------------- |
| 0         | Empty. Every value is zero.                                                                          |
| 1 to 64   | The low `k` bits of each value in the transposed layout, with `k = 32` when `w` is at most 32 and `k = 64` otherwise. |
| 65 to 127 | The low 64 bits of the 1024 values as little-endian 64-bit words in value order, not transposed, followed by the high `w - 64` bits of each value in the transposed layout with `k = 64` at width `w - 64`. |
| 128       | The 1024 values as little-endian 16-byte integers.                                                   |

The transposed layout packs 1024 `k`-bit values at width `w` (`0 < w <= k`) into `w * 1024 / k` little-endian `k`-bit
words. Let `L = 1024 / k` be the number of lanes. Lane `l` (from 0 to `L - 1`) owns words `j * L + l` for `j` from 0
to `w - 1`. Taken in that order, least significant bit first, those words form a bit stream in which row `r` (from 0
to `k - 1`) occupies bits `r * w` to `(r + 1) * w - 1`. Row `r` of lane `l` holds value
`O[r / 8] * 16 + (r % 8) * 128 + l`, where `O = [0, 4, 2, 6, 1, 5, 3, 7]`. When `w = k` the block is still this
permutation of the values, not a plain copy. A block with `w = 0` is empty.

A standalone `InlineBitpacking` buffer holds at most 1024 values. It starts with one little-endian word of the
uncompressed width holding `w`, followed by one packed block. For 128-bit values the header is 16 bytes
and `w` is from 0 to 128. Each chunk has its own `w`. A buffer of fewer than 1024 values is zero-padded to 1024 before
packing, and readers keep the leading values. A buffer that holds no values (`num_values = 0`) is 0 bytes, with no
header, and readers return no values without reading it. Readers reject a
header above the uncompressed width and a packed block of any other length. Lance writers set `w` to the uncompressed
width minus the leading zero bits of the bitwise OR of the chunk's values.

An `OutOfLineBitpacking` payload of `n` values packs every block at one width `w`. Lance 2.3 stores `w` in
`compressed_bits_per_value`. Writers must set this field even when `w = 0`, and readers reject a missing width.
Lance 2.1 and 2.2 store it in `values.flat.bits_per_value` with no buffer compression.
`w` is from 0 to the uncompressed width, which is
0 to 128 for 128-bit values. Inside a [generic unsigned block](#generic-unsigned-blocks), which only holds `u32` or
`u64` values, `w` is from 1 to the uncompressed width minus 1. The payload is `n / 1024` (rounded down) packed blocks
back to back with no headers, followed by the remaining `t` values, if any. The tail is either zero-padded to 1024
values and packed, or stored as `t` raw little-endian values. Lance writers pack the tail only when the packed block
is smaller than the raw values; for 128-bit values that is `128 * w < 16 * t`. Readers pick the tail layout from the
payload length, treat the tail as raw when both lengths are equal, and reject any other length.

Fixed-width Zipped values in Lance 2.3 support out-of-line bitpacking for fixed-size list leaves,
with one independently addressable frame per row. See [Fixed-Size List Values](#fixed-size-list-values).

### Integer Bitpacking

`IntegerBitpacking` is a value codec in Lance 2.3. It is valid only as the direct
`ChunkedValues.compression` in `PlanarLayout`, with `num_buffers = 1` and no dictionary. It supports
8-, 16-, 32-, and 64-bit integer and temporal leaf values. `bits_per_value` is the leaf's physical width `W`.
The codec treats the original value bits as words modulo `2^W`. Signedness, time unit, and time zone
are defined by the column schema. The dense or sparse structure determines which slots are null.

Let `n` be the value count given by the enclosing mini-block metadata. Each chunk has `1 <= n <= 1024`.
The writer uses a uniform power-of-two count for nonfinal chunks on a page, with at most that count
in the final chunk. The existing mini-block index locates chunks by their byte ranges. Flat pages with
uniform counts locate a value's chunk by division. The codec can decode each chunk independently.

The first `W / 8` bytes of the sole value buffer hold a little-endian control word. Its low two bits
are the mode, and all remaining bits give the unsigned packed width `b`. The mode determines the
reference words and logical residuals that follow. Reference words are little-endian and `W` bits wide.

- Mode 0 (frame of reference) stores a base word `a` and `n` residuals `x[i] - a`, in value order.
  Restore `x[i]` by adding the base to residual `i`.
- Mode 1 (delta with frame of reference) requires at least two values. It stores the first value `x[0]`,
  a reference delta `d`, and `n - 1` residuals. Residual `i - 1` is `x[i] - x[i - 1] - d` for
  `1 <= i < n`. Restore `x[i]` by adding `d` and residual `i - 1` to the restored `x[i - 1]`.

All subtractions and additions wrap modulo `2^W`. The writer chooses the reference words and can
use any reference for which every residual fits in `b` bits. A chunk must satisfy both `0 <= b <= W`
and the 8186-byte value buffer limit below. At width zero all residuals are zero and the packed
payload is empty. For delta mode this represents a constant stride, so a reader can compute
`x[i] = x[0] + i * d` modulo `2^W` directly.

A chunk with `n = 1024` packs 1024 residual positions. Delta mode requires the entire final residual
position to be zero. For `b > 0`, the payload is `128 * b` bytes organized as little-endian `W`-bit words.
Set `L = 1024 / W` and `O = [0, 4, 2, 6, 1, 5, 3, 7]`. Lane `l`, for `0 <= l < L`, owns words
`j * L + l` for `0 <= j < b`. Read those words in that order, least significant bit first within each
word. Row `r`, for `0 <= r < W`, occupies bits `r * b` through `(r + 1) * b - 1` of that lane's
bit stream. It holds the residual at position `O[floor(r / 8)] * 16 + (r mod 8) * 128 + l`.
This ordering applies at `b = W` whenever the resulting buffer fits the length limit.

For `n < 1024`, pack just the logical residuals consecutively, least significant bit first within each
residual and within each byte. A count of `m` residuals uses `ceil(m * b / 8)` bytes. All unused high
bits in the final payload byte must be zero. This layout also applies to shorter nonfinal chunks.

The exact value buffer length is `2 * (W / 8) + payload_bytes` in mode 0 and
`3 * (W / 8) + payload_bytes` in mode 1. It must be at most 8186 bytes before the enclosing
mini-block applies its usual 8-byte buffer alignment. With `n = 1024` and `b = W = 64`, the value
buffer would require 8208 bytes in mode 0 or 8216 bytes in mode 1, so both chunks are invalid.
Readers reject unsupported leaf widths and locations, invalid counts, modes 2 and 3, widths above
`W`, and lengths that differ from the expected length or exceed the maximum. Readers must also reject
a nonzero final residual position in a 1024-value delta chunk or nonzero unused high bits in the
final payload byte of a shorter chunk.
Lance 2.0–2.2 retain their existing value codecs and on-disk representations.

### Shifted Bitpacking

`ShiftedBitpacking` is a lossless leaf codec in Lance 2.3. It is valid only as the leaf of one
or more `FixedSizeList` layers in `PlanarLayout`, either in `ChunkedValues` or in fixed-width
`ZippedValues`. It cannot be wrapped by `General` (either directly or via an outer `General` row frame
around the enclosing `FixedSizeList`), used without a `FixedSizeList` layer, or used in
stable Lance 2.1 and 2.2 files. It applies to any fixed-width leaf type whose physical width is 16, 32,
or 64 bits, including integers and IEEE-754 floating-point values.

Let `W` be `uncompressed_bits_per_value`, `b` be `compressed_bits_per_value`, and `z` be
`trailing_zero_bits`. A valid descriptor has `W` equal to 16, 32, or 64, `b >= 1`, `z >= 1`, and
`z + b <= W`. The codec operates on the unsigned `W`-bit word formed by each element's little-endian
bit pattern. Every encoded element `x` must have bits `0` through `z - 1` equal to zero and bits
`z + b` through `W - 1` equal to zero. The writer packs the `b`-bit window `w = x >> z`. The reader
unpacks each `b`-bit window as an unsigned word `w` and restores `x = w << z`. Decoding therefore
reproduces the original bit pattern exactly, including subnormals, signed zeros, infinities, and NaN
payloads. Null child items still occupy element positions, and writers must store a bit pattern that
satisfies the same constraint, such as zero.

The codec packs a sequence of `n` elements. In `ChunkedValues` a chunk with `N` rows is one sequence of
`n = N * D` elements, and blocks run across rows within the chunk. In fixed-width `ZippedValues` each
row is an independent sequence of `n = D` elements, preceded by the row's child validity bitmaps. Set
`q = floor(n / 1024)` and `r = n mod 1024`. The sequence payload is:

1. `q` full blocks. Block `j` contains elements `j * 1024` through `j * 1024 + 1023`, packed at width `b`
   into `128 * b` bytes using the transposed layout described in [Bitpacking](#bitpacking) with `k = W`.
2. If `r > 0`, the remaining `r` windows, packed consecutively in element order, least significant bit
   first within each window and within each byte, in `ceil(r * b / 8)` bytes. All unused high bits in the
   final byte must be zero.

The exact payload length is `q * 128 * b + ceil(r * b / 8)` bytes. There are no headers, block widths,
or padding elements. In `ChunkedValues` this is the length of the leaf buffer. In fixed-width
`ZippedValues` the row frame is the child validity bytes followed by this payload, and
`ZippedValues.bits_per_value` must equal eight times the frame length. Because the length depends only
on `n` and `b`, every fixed-width row has the same stride, including list dimensions that are not
multiples of 1024. Readers reject unsupported widths, widths that violate the constraints above,
unsupported locations, payload lengths that differ from the exact length, and nonzero unused bits in the
final byte of a remainder.

### Fsst

Fsst is a fast and transparent compression algorithm for variable-width data. It is the primary compression
algorithm that we apply to variable-width data.

Currently we use a single FSST symbol table per disk page and store that symbol table in `Fsst.symbol_table`.
This is for historical reasons and is not ideal and will likely change in future versions.

`Fsst.symbol_table` must be exactly **2,312 bytes** (`8 + 256 * 8 + 256`), encoded little-endian as:

```text
bytes              0..8              u64 header: (0x46535354 << 32)
                                               | (encoder_switch << 24)
                                               | (suffix_lim << 16)
                                               | (terminator << 8)
                                               | n_symbols
bytes              8..(8 + 8*n)      n = n_symbols little-endian u64 symbols (0 <= n <= 255)
bytes     (8 + 8*n)..(8 + 9*n)       n single-byte symbol lengths (each in 1..=8)
bytes     (8 + 9*n)..2312            zero padding to 2,312 bytes
```

When `encoder_switch == 0` (compression disabled for the page), `n_symbols` is `0` and the underlying `Variable`
buffers hold the raw uncompressed input bytes directly.

When FSST is applied in a mini-block context we simply compress the data and let the underlying compressor (always
`Variable` at the moment) handle the chunking.

In Lance 2.3, a chunked page can store its variable-width dictionary items as one `Fsst` block.
`Fsst.values` is `Variable` with uncompressed `Flat` offsets and no values compression. The single
payload starts with two little-endian integers of the offset width (32 or 64 bits). The first
records that width in bits and the second is the byte position of the data region, measured from
the start of the block. Between the header and data are exactly `num_items + 1` nondecreasing
signed little-endian offsets into the encoded data, starting at zero and ending at its byte length. Equal offsets
represent an empty item. Page levels carry nulls separately from dictionary items.

The 2,312-byte `Fsst.symbol_table` starts with a little-endian 64-bit header. From low to high
it contains the symbol count N, terminator, suffix limit and enabled flag (0 or 1, one byte each), then
`0x46535354` (32 bits). Next come N eight-byte symbol slots and N one-byte lengths (1–8),
followed by unused space. When enabled, decode each item independently. For a code i below N,
emit the first length[i] bytes of slot i. Code 255 emits the next byte literally
within the same item. Other codes and incomplete escapes are invalid. When disabled, copy each
item verbatim. The writer disables substitution for fewer than 32 KiB of dictionary data.

### Run Length Encoding (RLE)

Run length encoding is a compression technique that compresses large runs of identical values into an array
of values and an array of run lengths. This is currently used in the mini-block context. To determine if we
should apply run-length encoding we look at the number of runs divided by the number of values. If the ratio is
below a threshold (by default 0.5) then we apply run-length encoding.

### Byte Stream Split (BSS)

Lance 2.3 stores the input width in `ByteStreamSplit.bits_per_value`, which must be 16, 32, or 64.
For a chunk of `n` physical values of `B = W / 8` bytes each, `output[j * n + i]` is byte `j` of
value `i`, for `0 <= j < B` and `0 <= i < n`. Byte `0` is the first physical byte (the
least-significant byte of a little-endian numeric value). Streams restart for each chunk. For a
[fixed-size list leaf](#fixed-size-list-values) with flattened dimension `D` and `N` rows in the
chunk, `n = N * D`. For 16-bit values — including Arrow `Float16` and `lance.bfloat16` stored as
`FixedSizeBinary(2)` — `B = 2` and the two physical bytes are transposed directly without
floating-point conversion. Lance 2.1 and 2.2 store the width in `values.flat.bits_per_value` with no
buffer compression and support only 32 and 64.

Byte stream split is a compression technique that splits multi-byte values by byte position, creating separate streams
for each byte position across all values. This is a rudimentary and simple form of translating floating point values
into a more compressible format because it tends to cluster the mantissa bits together which are often consistent
across a column of floating point values. It does not actually make the data smaller by itself. As a result, BSS is
only applied if general compression is also applied on the column.

We currently determine whether or not to apply BSS by looking at an entropy statistics. There is a configurable
sensitivity parameter. A sensitivity of 0.0 means never apply BSS and a sensitivity of 1.0 means always apply BSS.

### ALP

ALP (Adaptive Lossless floating-Point) losslessly compresses IEEE-754 `f32` and `f64` mini-block values in the
**Lance 2.3** format. The `Alp` message declares the value width, 32 or 64 bits. Each chunk stores its
own reconstruction parameters.

```protobuf
%%% proto.message.Alp %%%
```

#### ALP Chunk Framing

A standalone ALP chunk has four value buffers, so `ChunkedValues.num_buffers` is `4`, using the shared `u32`
framing defined in [Planar Chunked Framing](#planar-chunked-framing). Empty value buffers still have a `0`
length entry. When `General` wraps `Alp`, decompress value buffer 0 with the declared general codec before
interpreting its ALP contents. The standalone ALP writer emits 1024 values per chunk, with a shorter final
chunk if needed (writing `10` for a full chunk and `0` for a shorter final chunk in the low 4 bits of Buffer 0).

For a [fixed-size list leaf](#fixed-size-list-values), the chunk metadata counts whole list values, and the four
ALP buffers follow any child validity buffers. In the ALP reconstruction below, `n` counts the flattened leaf
items in the chunk.

The reader rejects a mismatched declared buffer count, truncated outer chunk headers, and buffers that extend
past the chunk boundary. The chunk lengths must sum to the size of the page's chunk data buffer. A zero-value
call to the ALP codec returns an empty result before inspecting its value buffers.

The first byte of value buffer 1 is the control byte. Exactly `0x04` selects ALP-RD, which requires `f64`.
All other bytes select decimal ALP. For decimal ALP, bit 0 selects Delta when set and Frame-of-Reference
(FOR) when clear. Bit 1 selects divide when set and multiply when clear. The writer clears bits 2 through 7 in
decimal mode. The reader uses bits 0 and 1 for decimal headers.

| Value buffer | Decimal ALP | ALP-RD |
| ------------ | ----------- | ------ |
| 0 | Unsigned FOR or Delta offsets | Unsigned right parts |
| 1 | Decimal header | ALP-RD header |
| 2 | Exception positions | Dictionary of high parts |
| 3 | Original IEEE-754 bits for exceptions | Unsigned dictionary indices |

#### Decimal ALP

Value buffer 1 stores the control byte, exponent `e`, exponent `f`, and packed offset width `w` as one-byte
fields at offsets 0, 1, 2, and 3, respectively. The remaining fields are signed little-endian two's-complement
integers.

| Value type | Mode | Header bytes | Field at byte 4 | Second field |
| ---------- | ---- | ------------ | --------------- | ------------ |
| `f32` | FOR | 8 | `min` (`i32`) | |
| `f32` | Delta | 12 | `first` (`i32`) | `min_delta` (`i32`) at byte 8 |
| `f64` | FOR | 12 | `min` (`i64`) | |
| `f64` | Delta | 20 | `first` (`i64`) | `min_delta` (`i64`) at byte 12 |

The reader requires the exact header length. Both exponents must be at most 10 for `f32` or 18 for `f64`.
Multiply requires `f < e`. Divide checks the bound on `f` and ignores it during reconstruction. The writer
sets `f = 0` in divide mode. The reader accepts `w` from 0 to 31 for `f32` and from 0 to 63 for `f64`.
The writer uses widths of at least 1 and only emits `f64` FOR widths up to 62.

- FOR stores `n` offsets in value buffer 0. For each unsigned offset `o[i]`, reconstruct the integer
  `x[i] = min + o[i]`.
- Delta stores `n - 1` offsets in value buffer 0. Start with `x[0] = first` and reconstruct
  `x[i + 1] = x[i] + min_delta + o[i]` for each unsigned offset `o[i]`. A one-value Delta chunk has an empty
  offset buffer.

Use modulo `2^32` or `2^64` addition according to the value width, and interpret each result as a signed
integer. The offset stream uses [ALP packed streams](#alp-packed-streams) with the word width set to the value
width.

Convert the signed integer to the declared floating-point type. Let `p(k)` be the exact decimal power `10^k`
rounded to that type. Multiply mode multiplies by `p(f)` and then by `p(-e)`, rounding after each operation.
Divide mode divides by `p(e)` in a single operation. The conversion and each operation use round-to-nearest,
ties-to-even in the declared type. The writer checks that the decimal transform round-trips the original
bits and stores exceptions for values it cannot represent this way.

Value buffer 2 holds zero-based chunk-relative positions as consecutive little-endian `u16` entries. Value
buffer 3 holds one raw little-endian IEEE-754 word per position, in the same order. Each word is 4 bytes for
`f32` or 8 bytes for `f64`. After reconstructing the whole chunk, replace the value at each position with those
bits. This preserves patterns such as NaN payloads, subnormals, and negative zero. The integer placeholders
at exception positions participate in the Delta calculation.

For `k` exceptions the buffers must have lengths `2 * k` and `(bits_per_value / 8) * k`, and every position
must be less than `n`. The writer emits positions in strictly increasing order. The reader applies entries in
stored order, so on a repeated position the last entry takes effect.

#### ALP-RD

The ALP-RD header is exactly 8 bytes. Bytes 0 through 3 hold `0x04`, the right-part width `d`, the index width
`index_bits`, and a reserved byte set to zero by the writer and skipped by the reader. Bytes 4 through 7 hold
the little-endian `u32` dictionary length `dict_len`.

Treat each original `f64` word `b` as an unsigned bit pattern. Its right part is `b & ((1 << d) - 1)` and its
high part is `(b >> d) << d`. Value buffer 2 stores the distinct high parts in ascending unsigned order as
`dict_len` little-endian `u64` words. The stored words already have their low `d` bits cleared. Value buffer 0
stores `n` right parts with packed width `d`. When `index_bits > 0`, value buffer 3 stores `n` zero-based
indices into the dictionary at that packed width. Both streams use 64-bit words in the
[ALP packed streams](#alp-packed-streams) layout.

The writer uses the number of bits needed to represent `dict_len - 1` for `index_bits`. A one-entry dictionary
has `index_bits = 0` and a zero-length buffer 3. Reconstruct each word as `dictionary[index] | right`, using
index 0 for every value when `index_bits = 0`. This split represents every IEEE-754 bit pattern, including
NaNs, infinities, and signed zero. The writer sweeps right-part widths from 8 to 56 in steps of 8 and chooses
the candidate with the fewest value-buffer bytes that fits the chunk budget and is smaller than the raw chunk.

The reader requires `1 <= d <= 63`, `0 <= index_bits <= 31`, `dict_len > 0`, and a dictionary buffer of
exactly `8 * dict_len` bytes. With `index_bits > 0` the width must cover `dict_len - 1`, the stream must have
the expected length, and each decoded index must be less than `dict_len`. With `index_bits = 0` the reader
uses the first entry and skips buffer 3 even if the dictionary contains more entries or buffer 3 has bytes.

#### ALP Packed Streams

ALP uses out-of-line FastLanes bitpacking. The following layout specializes [Bitpacking](#bitpacking) to the
32-bit and 64-bit words used by ALP. For `m` unsigned values in `B`-bit words and packed width `w` from the
chunk header, each complete group of 1024 values takes exactly `128 * w` bytes.

Each complete packed group consists of `w * L` little-endian `B`-bit words, where `L = 1024 / B` is the lane
count. For a lane `l` from 0 to `L - 1`, words `l`, `L + l`, through `(w - 1) * L + l` form one bitstream,
least significant bit first in each word. Row `r` from 0 to `B - 1` occupies `w` bits at bit offset `r * w`
in this lane. It holds the logical group value at `16 * O[floor(r / 8)] + 128 * (r mod 8) + l`, where
`O = [0, 4, 2, 6, 1, 5, 3, 7]`. With `w = 0` a packed group takes zero bytes and yields zeros.

The `floor(m / 1024)` complete groups come first. If `t = m mod 1024` is nonzero, the writer pads the tail
with zero values to 1024 and packs it when `128 * w < t * (B / 8)`. Otherwise it stores the `t` full-width
little-endian words in logical order. The reader infers the tail form from the exact buffer length after
accounting for the complete groups. A remainder of `t * (B / 8)` bytes selects raw words, including ties.
Otherwise a remainder of `128 * w` bytes selects a packed group whose first `t` values are kept. Any other
length is invalid. With `t = 0` the buffer ends after the complete groups.

### Pcodec

Pcodec (pco) compresses numeric sequences losslessly in Lance 2.3 MiniBlock pages.
It accepts signed and unsigned integers of 8, 16, 32 or 64 bits, float16, float32, float64,
dates, times, timestamps, durations, Decimal128, Decimal256 and fixed-size lists of these types.
It is not transparent, so it cannot be used in the full zip context.

The `Pcodec` message describes the uncompressed layout with a plain `Flat` leaf of the item's
uncompressed bit width, optionally inside one or more `FixedSizeList` layers without item validity.
Each MiniBlock chunk contains one buffer. The writer converts each item to words as follows.

- Integers and floats retain their width and number type.
- Dates, times, timestamps and durations use their stored signed 32-bit or 64-bit counts.
- Decimal128 and Decimal256 use two and four signed 64-bit words respectively, in order from
  least to most significant. The split preserves each bit. Scale, precision, time unit and
  time zone remain in the field schema.

Let `d` be the number of words per item multiplied by all list dimensions. For a chunk of `n`
values, the writer transposes the words from position `i * d + j` to `j * n + i`. It compresses the
`n * d` words as one [pco standalone file](https://github.com/pcodec/pcodec/blob/v1.0.4/docs/format.md)
(standalone version 3, format version 4.1) with a uniform number type. For decimals, each sequence
of `n` words at a given position forms a separate pco chunk with its own bins and delta model.

The reader checks the uniform type against the leaf width, requiring signed 64-bit words for
128-bit and 256-bit leaves. It decodes exactly `n * d` words and reverses the transpose. This
preserves every bit, including NaN payloads and signed zeros.

By default, the writer chooses the largest power-of-two count of complete values that fits
32 KiB uncompressed, capped at the MiniBlock value limit (default 4,096) with a minimum of two
values per non-final chunk. An explicit `lance-encoding:minichunk-size` uses the
[MiniBlock chunk size](#miniblock-chunk-size) rules below. A random read decodes one chunk.

Pcodec is selected only when a field requests it with `lance-encoding:compression=pcodec`. Such a field is not
dictionary encoded, since pcodec stores repeated values cheaply. Values wider than the mini-block threshold and
mostly-null pages also use the dense mini-block layout, because full zip compresses each value on its own and
cannot exploit similarity between rows; a request that also sets `lance-encoding:structural-encoding=fullzip`
is rejected. Pages of fixed-size lists with null items are stored without pcodec.

```protobuf
%%% proto.message.Pcodec %%%
```

### Axis delta

`AxisDelta` wraps a fixed-size-list encoding, optionally nested, whose leaf is
plain 8-, 16-, 32-, or 64-bit data. Child validity and other transforms are not
allowed. The writer restricts input to signed and unsigned integer tensors.
Outer tensor validity remains in the structural plane.

The descriptor stores positive `axis_length` and `inner_stride`. Their product
must divide the positive number of elements per tensor. Partition each tensor
into spans of that product. Preserve the first `inner_stride` elements of each
span. For every later element, subtract the original element `inner_stride`
positions earlier, modulo two to the element bit width. Decode by adding the
reconstructed predecessor with the same modulus. Elements remain little endian
and retain their order and width. No state crosses tensor boundaries.

This descriptor is valid only in per-value positions, including inside General
compression. General compression retains one frame per tensor. Selecting and
reading a tensor does not require other tensors; selecting an individual element
still requires decoding that tensor's frame.

```protobuf
%%% proto.message.AxisDelta %%%
```

### General

General compression is a catch-all term for classical opaque compression techniques such as LZ4 and Zstandard.
These techniques are typically back-referencing compressors which replace values with a "back reference" to
a spot where we already saw the value.

In Lance 2.3, each compressed buffer or per-value payload uses the following canonical wire framing:

- **Zstd (`COMPRESSION_SCHEME_ZSTD`):** An 8-byte little-endian `u64` uncompressed byte length followed by a
  standard RFC 8878 Zstd frame. For backwards compatibility with older files, readers also accept raw Zstd frames
  without the 8-byte length prefix (detected via the Zstd magic `0xFD2FB528` and RFC 8878 frame header descriptor).
- **LZ4 (`COMPRESSION_SCHEME_LZ4`):** A 4-byte little-endian `u32` uncompressed byte length followed by a raw LZ4
  block.

In Lance 2.3, when `General` wraps the whole mini-block codec, `General.values` must describe a valid mini-block
codec. After that inner codec encodes a chunk, `General` compresses only its first buffer, independently for each
chunk. The buffer count and order are preserved; remaining buffers are unchanged. Decoding decompresses the first
buffer before passing all buffers to the inner codec. For a single-buffer codec this compresses the entire chunk;
for a multi-buffer codec it does not. Within mini-block `Rle`, `values` and `run_lengths` can each independently
use `General(Flat)` to compress their respective child buffers.

In generic unsigned block positions, `General` is permitted only as the root wrapping plain `Flat` of the sequence
width, as specified in the [generic unsigned block contract](#generic-unsigned-blocks).

When applied in a full zip context we run general compression on each value.

The only time general compression is automatically applied is in a full-zip context when we have values that are at
least 32KiB large. This is because general compression can be CPU intensive.

However, general compression is highly effective and we allow it to be opted into in other contexts via configuration.

## Compression Configuration

The following section lists the available configuration options. These can be set programmatically through writer
options. However, they can also be set in the field metadata in the schema.

| Key                                  | Values                               | Default          | Description                                                                             |
| ------------------------------------ | ------------------------------------ | ---------------- | --------------------------------------------------------------------------------------- |
| `lance-encoding:compression`         | `lz4`, `zstd`, `none`, ...           | `none`           | Opt-in to general compression. The value indicates the scheme.                          |
| `lance-encoding:compression-level`   | Integers (range is scheme dependent) | Varies by scheme | Higher indicates more work should be done to compress the data.                         |
| `lance-encoding:minichunk-size`      | Positive integer byte count          | Codec default    | Target uncompressed value bytes per MiniBlock chunk. See below.                         |
| `lance-encoding:rle-threshold`       | `0.0-1.0`                            | `0.5`            | See below                                                                               |
| `lance-encoding:bss`                 | `off`, `on`, `auto`                  | `auto`           | See below                                                                               |
| `lance-encoding:dict-divisor`        | Integers greater than 1              | `2`              | See below                                                                               |
| `lance-encoding:dict-size-ratio`     | `0.0-1.0`                            | `0.8`            | See below                                                                               |
| `lance-encoding:dict-values-compression` | `lz4`, `zstd`, `none`, `fsst` | `lz4` | Select dictionary item compression (`fsst` for variable-width blocks in 2.3) |
| `lance-encoding:dict-values-compression-level` | Integers (scheme dependent) | Varies by scheme | Compression level for dictionary values general compression                             |
| `lance-encoding:general`             | `off`, `on`                          | `off`            | Whether to apply general compression.                                                   |
| `lance-encoding:alp`                 | `off`, `on`, `auto`                  | `auto`           | Whether to apply ALP for floating point data (Lance 2.3 format and later).              |
| `lance-encoding:axis-delta`          | `off`, `auto`, `auto:<axis>`, `on:<axis>` | `auto`      | Configures [AxisDelta](#axis-delta) for integer tensors. See [AxisDelta mode](#axisdelta-mode). |
| `lance-encoding:packed`              | Any string                           | Not set          | Whether to apply packed struct encoding (see above).                                    |
| `lance-encoding:structural-encoding` | `miniblock`, `fullzip`, `sparse`     | Not set          | Select a structural policy; `sparse` requires Lance 2.3 and retains canonical dense all-valid pages.                                |

### Configuration Details

#### Compression Scheme

The `lance-encoding:compression` setting enables general-purpose compression algorithms to be applied. Available schemes:

- **`lz4`**: Fast compression with good compression ratios. Default compression level is fast mode.
- **`zstd`**: High compression ratios with configurable levels (0-22). Better compression than LZ4 but slower.
- **`none`**: No general compression applied (default).
- **`fsst`**: Fast Static Symbol Table compression for string data.
- **`pcodec`**: Pcodec for numeric and temporal values and fixed-size lists of them (Lance 2.3 format and later). See
  the Pcodec section above. It accepts `lance-encoding:compression-level` from 0 to 12 (default 8).

General compression is applied on top of other encoding techniques (RLE, BSS, bitpacking, etc.) to further reduce
data size. For Lance 2.3 mini-block layouts, `General` compresses each chunk's first buffer as described above.
For full-zip layouts with large values (≥32KiB), compression is automatically applied per-value.

#### Compression Level

The compression level is scheme dependent. Currently the following schemes support the following levels:

| Scheme | Crate Used                              | Levels | Default                                                                                                                                                                                                                           |
| ------ | --------------------------------------- | ------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `zstd` | [`zstd`](https://crates.io/crates/zstd) | `0-22` | `crate dependent` (3 as of this writing)                                                                                                                                                                                          |
| `lz4`  | [`lz4`](https://crates.io/crates/lz4)   | N/A    | The LZ4 crate has two modes (fast and high compression) and currently this is not exposed to configuration. The LZ4 crate wraps a C library and the default is dependent on the C library. The default as of this writing is fast |

Higher compression levels generally provide better compression at the cost of slower encoding speed. Decoding speed
is typically less affected by the compression level.

#### MiniBlock Chunk Size

For binary and string fields, the MiniBlock encoder targets 4 KiB per chunk by default. For plain values,
the target includes the value bytes and their offsets. In Lance 2.2, set the field metadata
`lance-encoding:minichunk-size` to `65536` to request a 64 KiB target, or use a larger byte count.

Lance 2.2 and later apply `lance-encoding:minichunk-size` to flat fixed-width,
plain fixed-size-list, and byte-stream-split MiniBlock values. Lance 2.3 also
applies it to Pcodec. Set it on the field that owns the value buffers.
For a variable-length list, this is the
leaf item field, such as the `int64` item of `struct<value: list<int64>>`.
A fixed-size list stored as one value takes the option on the fixed-size-list
field.

Non-final chunks contain the largest power-of-two count that fits the target,
up to 32,768 values. `LANCE_MINIBLOCK_MAX_VALUES` can set a lower count limit.
Targets that cannot fit a full chunk for the input are rejected.
A fixed-size-list value counts as one complete list, including its item
validity buffers in the byte budget. Dense nested chunks may use fewer values
to fit repetition and definition levels. The 32,768-value cap limits flat
`int64` and `float64` chunks to 256 KiB of uncompressed values, `int32` and
`float32` to 128 KiB, and `int16` to 64 KiB.

For an explicit `zstd` or `lz4` request, the writer gives an incompatible
automatic inline bitpacking or ALP chunk size lower priority. Explicit ALP
requests retain their codec-specific chunk sizing. Automatic RLE
with only singleton runs also yields when its chunk size conflicts with the
target. RLE with repeated values, dictionaries, and FullZip keep their own
sizing policies. An unset target uses the selected codec's default.

Lance 2.1 uses its default fixed-width chunking for targets up to 8,186 bytes.
Reusing a schema with a larger fixed-width target, such as 32 KiB on an
`int64` list item, now returns an error in 2.1 where earlier writers used
default chunking. For binary and string values, Lance 2.1 continues to ignore
field metadata hints of 32 KiB or more. An effective programmatic target for
those values must be smaller than 32 KiB in 2.1.

#### Run Length Encoding (RLE) Threshold

The RLE threshold is used to determine whether or not to apply run-length encoding. The threshold is a ratio
calculated by dividing the number of runs by the number of values. If the ratio is less than the threshold then
we apply run-length encoding. The default is 0.5 which means we apply run-length encoding if the number of runs
is less than half the number of values.

**Key points:**
- RLE is automatically selected when data has sufficient repetition (run_count / num_values < threshold)
- Supported types: All fixed-width primitives (u8, i8, u16, i16, u32, i32, f32, u64, i64, f64)
- Maximum chunk size: 2048 values per mini-block
- Setting threshold to `0.0` effectively disables RLE
- Setting threshold to `1.0` makes RLE very aggressive (used whenever any runs exist)

RLE is particularly effective for:
- Sorted or partially sorted data
- Columns with many repeated values (status codes, categories, etc.)
- Low-cardinality columns

#### Byte Stream Split (BSS)

The configuration variable for BSS is a simple enum. A value of `off` means to never apply BSS, a value of `on`
means to always apply BSS, and a value of `auto` means to apply BSS based on an entropy calculation (see code for
details).

**Important:** BSS is only applied when the `lance-encoding:compression` variable is also set (to a non-`none` value).
BSS is a data transformation that makes floating-point data more compressible; it does not reduce size on its own.

**Key points:**
- Supported types: The current Rust writer selects BSS for 32- and 64-bit data (f32, f64, timestamps); see [Byte Stream Split (BSS)](#byte-stream-split-bss) for the format widths supported by Lance 2.3.
- Default chunk sizes: 1024 values (f32), 512 values (f64). Lance 2.2 and later support an explicit MiniBlock byte target.
- `auto` mode: Uses entropy analysis with 0.5 sensitivity threshold
- `on` mode: Always applies BSS for supported types
- `off` mode: Never applies BSS

BSS works by splitting multi-byte values by byte position, creating separate byte streams. This clusters similar
bits together (especially mantissa bits in floating-point numbers), which general compression algorithms can then
compress more effectively.

BSS is particularly effective for:
- Floating-point measurements with similar ranges

#### ALP

The `lance-encoding:alp` variable controls the ALP codec for floating point data. A value of `off` never applies
ALP, `on` always runs the ALP candidate scan on supported data, and `auto` (the default) gates the candidate scan
behind a byte-position entropy check with a threshold of 4.6 bits per byte position. The mode is only honored by
Lance 2.3 and later.

**Key points:**
- Supported types: `f32` and `f64`
- Maximum chunk size: 1024 values
- `auto` mode: Uses the `BytePositionEntropy` statistic; pages whose average entropy is below the threshold enter
  the ALP candidate scan, the rest skip it
- For `f64`, the writer tries [ALP-RD](#alp-rd) for the entire page when decimal ALP fails or its value buffers
  total at least as many bytes as the raw values.
- The writer falls back to flat encoding if ALP cannot encode a page within the chunk budget with fewer
  value-buffer bytes than the raw values.

ALP is particularly effective for:
- Finite-decimal values such as prices and rounded sensor readings
- Columns where the raw floating point bytes are high-entropy but the values have few significant digits
- Time-series data with consistent precision
- Scientific data with correlated mantissa patterns

#### AxisDelta Mode

The Lance 2.3 per-value writer checks `lance-encoding:axis-delta` field metadata first, then the
per-column `axis_delta` setting, then the per-type setting.

- `auto` (default) samples eligible tensors when LZ4 or Zstandard is configured. It tries the longest physical
  dimension (innermost on ties) and chooses between raw storage, direct compression, and compression with prediction.
- `auto:<axis>` makes the same selection using the specified axis.
- `on:<axis>` requires prediction along the specified axis, with or without general compression.
- `off` disables prediction and sampling while keeping the configured codec.

Axis numbers are zero-based logical axes within the tensor. The writer rejects invalid metadata values.

#### Dictionary Encoding Controls

Dictionary encoding is gated by a few heuristics.
The decision is made on the leaf value page, so nested types can still benefit.
For example, `List<u32>` can use dictionary encoding for its `u32` values.

Two field-level metadata keys control when dictionary encoding is attempted:

- `lance-encoding:dict-divisor` (default `2`): the encoder computes a unique-value budget as `num_values / divisor`
- `lance-encoding:dict-size-ratio` (default `0.8`): the estimated dictionary-encoded representation must stay below this ratio of the raw page size

There are additional global guards available as environment variables:

- `LANCE_ENCODING_DICT_TOO_SMALL` (minimum page size before trying dictionary encoding, default `100` values)
- `LANCE_ENCODING_DICT_DIVISOR` (fallback divisor when field metadata is not set, default `2`)
- `LANCE_ENCODING_DICT_MAX_CARDINALITY` (upper cap for dictionary entries, default `100000`)
- `LANCE_ENCODING_DICT_SIZE_RATIO` (fallback ratio when field metadata is not set, default `0.8`)

Dictionary encoding is effective when values repeat frequently and the number of distinct values stays low.

#### Dictionary Values Compression

Dictionary values are compressed through the block-compression path and have their own configuration:

- `lance-encoding:dict-values-compression`: `lz4`, `zstd`, `none`, or `fsst` for variable-width dictionary blocks in 2.3
- `lance-encoding:dict-values-compression-level`: optional scheme-specific level

Environment-variable fallbacks:

- `LANCE_ENCODING_DICT_VALUES_COMPRESSION`
- `LANCE_ENCODING_DICT_VALUES_COMPRESSION_LEVEL`

Priority order is:

1. Field metadata (`dict-values-*`)
2. Environment variables (`LANCE_ENCODING_DICT_VALUES_*`)
3. Default (`lz4`)

`fsst` selects the [FSST block](#fsst) when a chunked page uses a variable-width dictionary. It has no
compression level and does not force dictionary encoding.

`none` disables general (opaque) compression for dictionary values. For fixed-width dictionary values, structural
encodings such as RLE or bitpacking may still be selected when beneficial.

#### Packed Struct Encoding

Packed struct encoding is a semi-structural transformation described above. When enabled, struct values are stored
in row-major format rather than the default columnar format. This reduces the number of I/O operations needed for
random access but prevents reading individual fields independently.

This is always opt-in and should only be used when all struct fields are typically accessed together.

#### Mini-Block Size Tuning

Each mini-block contains at most 4096 values by default. Because an entire mini-block must be fetched to
read any value within it, workloads that read only a small contiguous slice of each mini-block may experience
read amplification.

The default is appropriate for the vast majority of deployments. Local disks and typical cloud object storage
(where the client and bucket are in the same region) have more than enough bandwidth that the overhead from
the default mini-block size is negligible. You should only consider changing this setting if you have
confirmed — through profiling — that mini-block read amplification is saturating your available bandwidth
(for example, accessing a remote object store over a constrained network link).

The maximum number of values per mini-block can be tuned via an environment variable:

- `LANCE_MINIBLOCK_MAX_VALUES` (default `4096`, maximum `32768`): upper bound on the number of values in a single mini-block chunk.

Reducing this value produces smaller mini-blocks, which reduces the amount of data fetched per read at the
cost of more mini-blocks and slightly more metadata overhead. Increasing it can reduce metadata overhead and
improve throughput for highly compressible data, but it may increase random-read amplification.
