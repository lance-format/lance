# Vector Indices

Lance provides a powerful and extensible secondary index system for efficient vector similarity search.
All vector indices are stored as regular Lance files, making them portable and easy to manage.
It is designed for efficient similarity search across large-scale vector datasets.

## Concepts

Lance splits each vector index into 3 parts - clustering, sub-index and quantization.

### Clustering

Clustering divides all the vectors into different disjoint clusters (a.k.a. partitions).
Lance currently supports using Inverted File (IVF) as the primary clustering mechanism.
IVF partitions the vectors into clusters using the k-means clustering algorithm.
Each cluster contains vectors that are similar to the cluster centroid.
During search, only the most relevant clusters are examined, dramatically reducing search time.
IVF can be combined with any sub-index type and quantization method.

### Sub-Index

The sub-index determines how vectors are organized for search. Lance currently supports:

- **FLAT**: Exact search with no approximation - scans all vectors
- **HNSW**: Hierarchical Navigable Small World graphs for fast approximate search

### Quantization

The quantization method determines how vectors are stored and compressed. Lance currently supports:

- **Product Quantization (PQ)**: Compresses vectors by splitting them into smaller sub-vectors and quantizing each independently
- **Scalar Quantization (SQ)**: Applies scalar quantization to each dimension of the vector independently
- **RabitQ (RQ)**: Uses random rotation and binary quantization for extreme compression
- **FLAT**: No quantization, keeps original vectors for exact search

### Common Combinations

When we refer to an index type, it is typically `{clustering}_{sub_index}_{quantization}`.
If sub-index is just `FLAT`, we usually omit it and just refer to it by `{clustering}_{quantization}`.
Here are the commonly used combinations:

| Index Type      | Name                                            | Description                                                                              |
| --------------- | ----------------------------------------------- | ---------------------------------------------------------------------------------------- |
| **IVF_PQ**      | Inverted File with Product Quantization         | Combines IVF clustering with PQ compression for efficient storage and search             |
| **IVF_HNSW_SQ** | Inverted File with HNSW and Scalar Quantization | Uses IVF for coarse clustering and HNSW for fine-grained search with scalar quantization |
| **IVF_SQ**      | Inverted File with Scalar Quantization          | Combines IVF clustering with scalar quantization for balanced compression                |
| **IVF_RQ**      | Inverted File with RabitQ                       | Combines IVF clustering with RabitQ for extreme compression using binary quantization    |
| **IVF_FLAT**    | Inverted File without quantization              | Uses IVF clustering with exact vector storage for precise search within clusters         |

### Versioning

The Lance vector index format has gone through 3 versions so far.
This document currently only records version 3 which is the latest version.
The specific version of the vector index is recorded in the `index_version` field of the generic [index metadata](../index.md#loading-an-index).

`index_version` also tracks the row domain of the auxiliary file's `_rowid`
or `_rowaddr` column. From version 4 onward, a segment stores the physical row
address (`fragment_id << 32 | offset`) of each vector in `_rowaddr` instead of the
dataset's logical row id in `_rowid`. A segment persisted below version 4 stores
row ids throughout, and merging never combines segments of differing domain.

## IVF Coarse Quantizer Fingerprint

### Overview

A logical vector index can contain multiple IVF segments. In each segment,
the coarse quantizer uses the distances from the query vector to the
partition centroids to select candidate partitions. This step is called
**partition selection**.

Segments can share this step when they use the same distance metric and
each partition ID maps to the same centroid across segments. An optional
fingerprint in the manifest lets the reader identify these groups before
opening any index files.

Consider four segments with valid fingerprints.

| Segment | Fingerprint | Coarse quantizer |
| --- | --- | --- |
| A | `f1` | M1 |
| B | `f1` | M1 |
| C | `f2` | M2 |
| D | `f1` | M1 |

The reader can perform partition selection just twice per query, once for
each coarse quantizer. Segments A, B, and D share the selected partition IDs
and corresponding query-to-centroid distances for M1. Segment C uses the
results for M2. The reader still searches each segment's own partitions.

### Metadata

The optional `VectorIndexDetails.coarse_routing_identity` field (field 10)
in the manifest binds the fingerprint to a physical segment.

```protobuf
message VectorIndexDetails {
  // ...
  CoarseRoutingIdentity coarse_routing_identity = 10;
}

message CoarseRoutingIdentity {
  bytes segment_uuid = 1;
  bytes fingerprint = 2;
}
```

| Field | Type | Size | Meaning |
| --- | --- | --- | --- |
| `segment_uuid` | `bytes` | 16 bytes | Raw UUID of the physical segment at write time |
| `fingerprint` | `bytes` | 32 bytes | Raw BLAKE3 digest of the coarse quantizer |

At write time, `segment_uuid` holds a copy of the enclosing
`IndexMetadata.uuid.uuid`. If an older writer copies the index details to
a new physical segment, the UUID mismatch alerts readers to the stale binding.

Readers check each `segment_uuid` against its own segment's UUID, then
compare only `fingerprint` across segments. The segment UUID is excluded
from the hash.

A populated identity adds 54 bytes to the serialized `VectorIndexDetails`
per segment, excluding any growth in the length prefixes of enclosing
messages. Omitting the field costs zero bytes.

### Fingerprint Encoding

The v1 fingerprint is the raw 32-byte output of unkeyed BLAKE3. Hash the
concatenation of the following inputs in order, with no padding, extra
length prefixes, or trailing terminator.

| Order | Input | Encoding | Size |
| --- | --- | --- | --- |
| 1 | Hash domain | ASCII `lance.coarse_quantizer.v1` | 25 bytes |
| 2 | Distance metric | `uint8` | 1 byte |
| 3 | Number of centroids | Little-endian `uint64` | 8 bytes |
| 4 | Centroid dimension | Little-endian `uint64` | 8 bytes |
| 5 | Centroid scalar type | `uint8` | 1 byte |
| 6 | Centroid data | Raw scalar values in partition ID order | Variable |

#### Distance Metric

| Metric | Tag |
| --- | --- |
| L2 | 1 |
| Cosine | 2 |
| Dot product | 3 |
| Hamming | 4 |

These tags are independent of the protobuf enum values. Use the metric
declared by the index. Cosine retains tag 2 even when the implementation
computes L2 distances on normalized vectors.

#### Centroid Scalar Type

| Scalar type | Tag | Representation |
| --- | --- | --- |
| Float16 | 1 | IEEE-754 binary16 |
| Float32 | 2 | IEEE-754 binary32 |
| Float64 | 3 | IEEE-754 binary64 |
| UInt8 | 4 | Unsigned byte |
| Int8 | 5 | Two's complement byte |

#### Centroid Data

Write the centroids in ascending partition ID order. Within each centroid,
keep the coordinates in their stored order. An IVF segment with `N` partitions
and dimension `D` contributes exactly `N × D` scalar values.

```text
Centroid 0       x[0], x[1], ..., x[D-1]
Centroid 1       x[0], x[1], ..., x[D-1]
...
Centroid N-1     x[0], x[1], ..., x[D-1]
```

All multibyte scalars use little-endian byte order. Preserve the raw bits
of floating-point values, including the sign of zero and distinct NaN
payloads. Do not round, cast, reorder, or normalize values when hashing.

Only the inputs listed above contribute to the fingerprint. The hash excludes
the following information.

- Segment UUID
- Arrow metadata and storage layout
- Vector counts and vector data in each partition
- Training loss and training parameters
- State and codebooks of quantizers such as PQ, SQ, and RQ

### Writer Requirements

Writers may omit `coarse_routing_identity` for any operation. When present,
its fingerprint must describe the output segment's final persisted coarse
quantizer.

1. When rewriting the state used for partition selection, assign a new
   physical segment UUID. If that state changes, recompute the fingerprint
   or omit the identity.
2. If the writer verifies that this state is unchanged, it may reuse a
   valid input fingerprint.
3. When writing an identity, set `segment_uuid` to the output segment's UUID.
4. If the writer cannot establish a valid identity for the output segment,
   it must omit the field.

| Operation | Fingerprint when present |
| --- | --- |
| Create | Compute it from the final trained coarse quantizer. |
| Append | Reuse a valid fingerprint if the new segment uses the same coarse quantizer. |
| Remap row addresses | Keep the valid fingerprint and bind it to the new segment UUID. |
| Merge segments | Reuse a common valid fingerprint if the output coarse quantizer is unchanged. |
| Retrain | Compute it from the newly trained coarse quantizer. |
| Rebalance partitions | Recompute it using the final centroids in their new partition ID order. |

Writers must omit the v1 identity if any of the following conditions apply.

- Centroids are missing.
- A centroid row or an individual coordinate is null.
- The centroid scalar type has no tag in the v1 encoding.
- Partition selection depends on additional state outside the encoding,
  such as a query pre-transform or a coarse search graph.

### Reader Requirements

Before using a fingerprint, readers must validate each segment independently.

1. Decode `VectorIndexDetails` and check that `coarse_routing_identity` is present.
2. Verify that `segment_uuid` is exactly 16 bytes and matches the segment's
   UUID in the manifest.
3. Verify that `fingerprint` is exactly 32 bytes.

For a given query, readers may reuse the selected partition IDs and
corresponding query-to-centroid distances only across segments that pass
all three checks and have the same fingerprint. If any check fails, the
reader must select partitions independently for that segment. Other
segments can still share partition selection.

In the following example, the reader can perform partition selection four
times for seven segments. It selects partitions once for segments 1–3,
once for segments 4–5, and separately for segments 6 and 7.

```text
Vector index
|-- Fingerprint A
|   |-- Segment 1
|   |-- Segment 2
|   `-- Segment 3
|-- Fingerprint B
|   |-- Segment 4
|   `-- Segment 5
|-- Segment 6 (missing fingerprint)
`-- Segment 7 (UUID mismatch)
```

**A validated fingerprint applies only to partition selection.** Readers
must still search each segment's own partitions. Matching fingerprints
cannot establish index integrity, quantization codebook compatibility, or
eligibility for a physical merge.

### Compatibility

- Older readers may ignore the optional field and continue to select
  partitions independently for each segment.
- Newer readers can read existing indices without a rewrite or rebuild.
  They select partitions independently for segments that lack the field.
- Older writers may copy the entire identity when replacing a segment.
  If the stored UUID differs from the new segment's UUID, readers select
  partitions independently for that segment. The UUID check cannot detect
  an in-place change to the coarse quantizer under the same UUID.

Field 10 is reserved for v1 and must never be repurposed. Future fingerprint
schemes must use a different optional field and a separately specified hash
domain. Writers that also populate field 10 must meet all v1 requirements.
A v1 reader ignores unknown fields and selects partitions independently
when field 10 is absent.

The digest contains no version byte or readable domain identifier. Changing
the hash domain alone cannot tell an older reader that the encoding has changed.

## PCA Pre-transform

!!! warning "Experimental"

    PCA as a vector pre-transform is an experimental format feature. The
    stored model may change incompatibly without a separate vote; after
    such a change the index must be rebuilt, and the data itself is never
    rewritten. The feature is removed if its stabilization vote does not pass.
    Indices that do not use a pre-transform are unaffected.

An `IVF_RQ` index may store one PCA pre-transform. The index metric must be
L2. Cosine and dot are not defined for this pre-transform. Both indexed vectors
and query vectors are projected by the stored model before IVF and quantization.
An index that uses the pre-transform records index metadata version 5 so readers
that do not support PCA skip it. Version 5 retains the row-address domain
introduced by version 4. IVF_RQ indices without PCA keep their existing index
metadata version and index vectors in their original dimension. The IVF_RQ
quantization format itself is unchanged. The source dataset is not rewritten;
dropping the feature only requires rebuilding the index.

### Model file

The trained model is one global buffer in the index file `index.idx`, not in
`auxiliary.idx`. The Arrow schema metadata key is `lance:pca`. Its value is
the decimal text of the one-based global buffer index returned when that
buffer was written, the same numbering as `lance:ivf`. The index is not fixed.
The file container must be legacy container `(0, 3)` or file version 2.x,
because those containers can store schema metadata and global buffers.

The buffer is a protobuf `PcaModel`:

```protobuf
%%% proto.message.PcaModel %%%
```

`model_version` must be 1. Both tensors are required, `data_type` must be
`FLOAT32`, and `data` is little-endian IEEE-754. `transform_matrix` has rank 2
and shape `[output_dimension, input_dimension]`, stored row-major.
`mean` has rank 1 and shape `[input_dimension]`. No dimension may be zero.
`data` length must equal the product of the shape times 4. Every value must
be finite. `mean` length must equal the matrix column count.
`input_dimension` must equal the indexed vector column's dimension.
`output_dimension` must be strictly less than `input_dimension` and must equal
the IVF centroid dimension and the input dimension of the RQ quantizer.

### Projection

For an input vector `x` and the stored mean, both of length `input_dimension`,
the projected vector `y` has length `output_dimension`:

```text
y = A (x - mean)
```

`A` is `transform_matrix`. Element `r` of `y` is the dot product of matrix row
`r` with `(x - mean)`. The same formula is used for vectors written into the
index and for query vectors. The file stores that matrix directly and does not
store a separate rotation matrix. Rows of `A` are not rescaled, so this
version does not whiten the projection.

Index metadata version 5 requires the `lance:pca` metadata key and the model
buffer, and the physical index type must be `IVF_RQ`. Any other index metadata
version must not contain `lance:pca` or the model buffer. A mismatch is a corrupt
index.

## Storage Layout (V3)

Each vector index is stored as 2 regular Lance files - index file and auxiliary file.

### Index File

The index structure file containing the search graph/structure with index-specific schema.
It is stored as a Lance file with name `index.idx` within the index directory.

#### Arrow Schema

The index file stores the search structure with graph or flat organization.
The Arrow schema of the Lance file varies depending on the sub-index type used.

!!! note
    All partitions are stored in the same file, and partitions must be written in order.

##### FLAT

FLAT indices perform exact search with no approximation. This is essentially an empty file with a minimal schema:

| Column          | Type   | Nullable | Description                                  |
| --------------- | ------ | -------- | -------------------------------------------- |
| `__flat_marker` | uint64 | false    | Marker field for FLAT index (no actual data) |

##### HNSW

HNSW (Hierarchical Navigable Small World) indices provide fast approximate search through a multi-level graph structure. This stores the HNSW graph with the following schema:

| Column        | Type          | Nullable | Description            |
| ------------- | ------------- | -------- | ---------------------- |
| `__vector_id` | uint32        | true     | Vector identifier      |
| `__neighbors` | list<uint32>  | true     | Neighbor node IDs      |
| `_distance`   | list<float32> | true     | Distances to neighbors |

!!! note
    HNSW consists of multiple levels, and all levels must be written in order starting from level 0.

#### Arrow Schema Metadata

The index file contains metadata in its Arrow schema metadata to describe the index configuration and structure.
Here are the metadata keys and their corresponding values:

##### "lance:index"

Contains basic index configuration information in JSON:

| JSON Key        | Type   | Expected Values                                           |
| --------------- | ------ | --------------------------------------------------------- |
| `type`          | String | Index type (e.g., "IVF_PQ", "IVF_RQ", "IVF_HNSW", "FLAT") |
| `distance_type` | String | Distance metric (e.g., "l2", "cosine", "dot")             |

##### "lance:ivf"

References the IVF metadata stored in the Lance file global buffer.
This value records the global buffer index, currently this is always "1".

!!! note
    Global buffer indices in Lance files are 1-based,
    so you need to subtract 1 when accessing them through code.

##### "lance:flat"

Contains partition-specific metadata for the `FLAT` sub-index structure.
This is an empty string since FLAT indices don't require additional metadata at this moment.

##### "lance:hnsw"

Contains the HNSW-specific JSON metadata for each partition, including graph structure information:

| JSON Key        | Type         | Expected Values                          |
| --------------- | ------------ | ---------------------------------------- |
| `entry_point`   | u32          | Starting node for graph traversal        |
| `params`        | Object       | HNSW construction parameters (see below) |
| `level_offsets` | Array<usize> | Offset for each level in the graph       |

The `params` object contains the following HNSW construction parameters:

| JSON Key            | Type          | Description                                                    | Default |
| ------------------- | ------------- | -------------------------------------------------------------- | ------- |
| `max_level`         | u16           | Maximum level of the HNSW graph                                | 7       |
| `m`                 | usize         | Number of connections to establish while inserting new element | 20      |
| `ef_construction`   | usize         | Size of the dynamic list for candidates                        | 150     |
| `prefetch_distance` | Option<usize> | Number of vectors ahead to prefetch while building             | Some(2) |

#### Lance File Global Buffer

##### IVF Metadata

For efficiency, Lance serializes IVF metadata to protobuf format and stores it in the Lance file global buffer:

```protobuf
%%% proto.message.IVF %%%
```

### Auxiliary File

The auxiliary file is a vector storage for quantized vectors.
It is stored as a Lance file named `auxiliary.idx` within the index directory.

#### Arrow Schema

Since the auxiliary file stores the actual (quantized) vectors,
the Arrow schema of the Lance file varies depending on the quantization method used.

!!! note
    All partitions are stored in the same file, and partitions must be written in order.

Every quantization format below lists only its internal columns. When a V3 IVF
writer materializes carried values, it appends one trailing column per carried
field after them, named and typed exactly as in the dataset schema. This physical
payload may be a subset of the manifest's `covering_fields` declaration (see
[Index Metadata](../index.md)). A reader returns only columns whose physical
schema and dataset field ids it verifies across every selected segment; all other
projected columns come from a base-table take.

A reader discovers carried columns by exclusion, not by position: any column in the
auxiliary file's schema that is not one of the quantizer's internal columns is a
carried column. Writers append them in trailing order, but a reader must not depend
on that ordering to identify them.

##### FLAT

No quantization applied - stores original vectors in their full precision:

| Column     | Type                     | Nullable | Description                                           |
| ---------- | ------------------------ | -------- | ----------------------------------------------------- |
| `_rowid`   | uint64                   | true     | Row identifier (present when version <= 3) |
| `_rowaddr` | uint64                   | true     | Row address (present when version >= 4) |
| `flat`     | list<float32>[dimension] | true     | Original vector values (list_size = vector dimension) |

##### PQ

Compresses vectors using product quantization for significant memory savings:

| Column      | Type                                            | Nullable | Description                                   |
| ----------- | ----------------------------------------------- | -------- | --------------------------------------------- |
| `_rowid`   | uint64                   | true     | Row identifier (present when version <= 3) |
| `_rowaddr` | uint64                   | true     | Row address (present when version >= 4) |
| `__pq_code` | list<uint8>[num_sub_vectors * num_bits / 8]     | true     | PQ codes, packed to `num_bits` per subvector  |

##### SQ

Compresses vectors using scalar quantization for moderate memory savings:

| Column      | Type                   | Nullable | Description                             |
| ----------- | ---------------------- | -------- | --------------------------------------- |
| `_rowid`    | uint64                 | true     | Row identifier (present when version <= 3) |
| `_rowaddr`  | uint64                 | true     | Row address (present when version >= 4) |
| `__sq_code` | list<uint8>[dimension] | true     | SQ codes (list_size = vector dimension) |

##### RQ

Compresses vectors using RabitQ with random rotation and binary quantization for extreme compression:

| Column               | Type                                             | Nullable | Present when                | Description                                                     |
| -------------------- | ------------------------------------------------ | -------- | --------------------------- | --------------------------------------------------------------- |
| `_rowid`             | uint64                                           | true     | version <= 3                | Row identifier                                                  |
| `_rowaddr`           | uint64                                           | true     | version >= 4                | Row address                                                     |
| `_rabit_codes`       | list<uint8>[ceil(code_dim / 8)]                  | true     | always                      | Binary quantized codes (1 bit per dimension, packed into bytes) |
| `__add_factors`      | float32                                          | true     | always                      | Additive correction factors for distance computation            |
| `__scale_factors`    | float32                                          | true     | always                      | Scale correction factors for distance computation               |
| `__error_factors`    | float32                                          | true     | `raw_query` estimator       | Error factors for raw-query lower-bound pruning                 |
| `__blocked_ex_codes` | list<uint8>[next_multiple_of(code_dim, 64) * (num_bits - 1) / 8] | true | `num_bits > 1` | Extra RabitQ code bits for multi-bit RQ, in the blocked layout  |
| `__add_factors_ex`   | float32                                          | true     | `num_bits > 1`              | Additive correction factors for ex-code distance computation    |
| `__scale_factors_ex` | float32                                          | true     | `num_bits > 1`              | Scale correction factors for ex-code distance computation       |

!!! note
    Indexes written before the blocked ex-code layout store the same bits in
    `__ex_codes`, sized `ceil(dimension * (num_bits - 1) / 8)`. Readers still
    accept that column and repack it at load time; writers no longer emit it.

#### Arrow Schema Metadata

The auxiliary file also contains metadata in its Arrow schema metadata for vector storage configuration.
Here are the metadata keys and their corresponding values:

##### "distance_type"

The distance metric used to compute similarity between vectors (e.g., "l2", "cosine", "dot").

##### "lance:ivf"

Similar to the index file's "lance:ivf" but focused on vector storage layout.
This doesn't contain the partitions' centroids.
It's only used for tracking each partition's offset and length in the auxiliary file.

##### "lance:rabit"

Contains RabitQ-specific metadata in JSON format (only present for RQ quantization).
This includes the rotation matrix position, number of bits, and packing information.
See the RQ metadata specification in the "storage_metadata" section below.

##### "covering_field_ids"

The dataset field ids of the storage file's physical carried columns,
comma separated in physical schema order (only present when the storage carries
values). Arrow fields carry no Lance field id, so names and types alone cannot
prove which logical column a payload came from. Readers use these ids to bind
physical values to the segment's `covering_fields` declaration, and treat missing,
malformed, ambiguous, or mismatched metadata as no servable carried capability.
A merge must not combine shards whose carried columns disagree on these ids, even
when those columns match by name and type.

##### "storage_metadata"

Contains quantizer-specific metadata as a list of JSON strings.
Currently, the list always contains exactly 1 element with the quantizer metadata.

For **Product Quantization (PQ)**:

| JSON Key            | Type  | Description                                                      |
| ------------------- | ----- | ---------------------------------------------------------------- |
| `codebook_position` | usize | Position of the codebook in the global buffer                    |
| `nbits`             | u32   | Number of bits per subvector code (e.g., 8 bits = 256 codewords) |
| `num_sub_vectors`   | usize | Number of subvectors (m)                                         |
| `dimension`         | usize | Original vector dimension                                        |
| `transposed`        | bool  | Whether the codebook is stored in transposed layout              |

For **Scalar Quantization (SQ)**:

| JSON Key   | Type       | Description                            |
| ---------- | ---------- | -------------------------------------- |
| `dim`      | usize      | Vector dimension                       |
| `num_bits` | u16        | Number of bits for quantization        |
| `bounds`   | Range<f64> | Min/max bounds for scalar quantization |

For **RabitQ (RQ)**:

| JSON Key              | Type | Description                                          |
| --------------------- | ---- | ---------------------------------------------------- |
| `rotate_mat_position` | u32  | Position of the rotation matrix in the global buffer |
| `num_bits`            | u8   | Number of bits per dimension, in the range 1..=9     |
| `code_dim`            | u32  | Rotated vector dimension for the 1-bit binary code   |
| `packed`              | bool | Whether codes are packed for optimized computation   |
| `query_estimator`     | string | Distance estimator layout: `residual_query` or `raw_query`. Missing values are read as `residual_query` for compatibility with released 1-bit IVF_RQ indexes. |

#### Lance File Global Buffer

##### Quantization Codebook

For product quantization, the codebook is stored in `Tensor` format
in the auxiliary file's global buffer for efficient access:

```protobuf
%%% proto.message.Tensor %%%
```

##### Rotation Matrix

For RabitQ, the rotation matrix is stored in `Tensor` format
in the auxiliary file's global buffer. The rotation matrix is an orthogonal matrix used
to rotate vectors before binary quantization:

```protobuf
%%% proto.message.Tensor %%%
```

The rotation matrix has shape `[code_dim, code_dim]` where `code_dim` is the rotated vector
dimension. IVF_RQ always stores the 1-bit binary sign code in `_rabit_codes`; for `num_bits > 1`,
the remaining `num_bits - 1` ex-code bits are stored in `__blocked_ex_codes` instead of widening the
binary code path. New IVF_RQ indexes store raw-query estimator factors. `num_bits=1` indexes only
store the binary-code factor columns; multi-bit indexes also store separate ex-code additive and
scale factors.

## Appendices

### Appendix 1: Example IVF_PQ Format

This example shows how an `IVF_PQ` index is physically laid out. Assume vectors have dimension 128,
PQ uses 16 num_sub_vectors (m=16) with 8 num_bits per subvector, and distance type is "l2".

#### Index File

- Arrow Schema Metadata:
  - `"lance:index"` → `{ "type": "IVF_PQ", "distance_type": "l2" }`
  - `"lance:ivf"` → "1" (references IVF metadata in the global buffer)
  - `"lance:flat"` → `["", "", ...]` (one empty string per partition; IVF_PQ uses a FLAT sub-index inside each partition)

- Lance File Global buffer (Protobuf):
  - `Ivf` message containing:
    - `centroids_tensor`: shape `[num_partitions, 128]` (float32)
    - `offsets`: start offset (row) of each partition in `auxiliary.idx`
    - `lengths`: number of vectors in each partition
    - `loss`: k-means loss (optional)

#### Auxiliary File

- Arrow Schema Metadata:
  - `"distance_type"` → `"l2"`
  - `"lance:ivf"` → tracks per-partition `offsets` and `lengths` (no centroids here)
  - `"storage_metadata"` → `[ "{"pq":{"num_sub_vectors":16,"nbits":8,"dimension":128,"transposed":true}}" ]`
- Lance File Global buffer:
  - `Tensor` codebook with shape `[256, num_sub_vectors, dim/num_sub_vectors]` = `[256, 16, 8]` (float32)
- Rows with Arrow schema:

```python
pa.schema([
    pa.field("_rowid", pa.uint64()),
    pa.field("__pq_code", pa.list_(pa.uint8(), list_size=16)), # num_sub_vectors * num_bits / 8 = 16 * 8 / 8
])
```

### Appendix 2: Example IVF_RQ Format

This example shows how an `IVF_RQ` index is physically laid out. Assume vectors have dimension 128,
RQ uses 1 bit per dimension (`num_bits=1`), and distance type is "l2". For `num_bits > 1`, the
auxiliary schema also includes `__blocked_ex_codes`, `__add_factors_ex`, and `__scale_factors_ex`.

#### Index File

- Arrow Schema Metadata:
  - `"lance:index"` → `{ "type": "IVF_RQ", "distance_type": "l2" }`
  - `"lance:ivf"` → "1" (references IVF metadata in the global buffer)
  - `"lance:flat"` → `["", "", ...]` (one empty string per partition; IVF_RQ uses a FLAT sub-index inside each partition)

- Lance File Global buffer (Protobuf):
  - `Ivf` message containing:
    - `centroids_tensor`: shape `[num_partitions, 128]` (float32)
    - `offsets`: start offset (row) of each partition in `auxiliary.idx`
    - `lengths`: number of vectors in each partition
    - `loss`: k-means loss (optional)

#### Auxiliary File

- Arrow Schema Metadata:
  - `"distance_type"` → `"l2"`
  - `"lance:ivf"` → tracks per-partition `offsets` and `lengths` (no centroids here)
  - `"lance:rabit"` → `"{"rotate_mat_position":1,"num_bits":1,"packed":true,"query_estimator":"raw_query"}"`
- Lance File Global buffer:
  - `Tensor` rotation matrix with shape `[code_dim, code_dim]` = `[128, 128]` (float32)
- Rows with Arrow schema:

```python
pa.schema([
    pa.field("_rowid", pa.uint64()),
    pa.field("_rabit_codes", pa.list_(pa.uint8(), list_size=16)), # ceil(code_dim / 8) = ceil(128 / 8)
    pa.field("__add_factors", pa.float32()),
    pa.field("__scale_factors", pa.float32()),
    pa.field("__error_factors", pa.float32()),
])
```

### Appendix 3: Accessing Index File with Python

The following example demonstrates how to read and parse different components in the Lance index files using Python:

```python
import pyarrow as pa
import lance

# Open the index file
index_reader = lance.LanceFileReader.read_file("path/to/index.idx")

# Access schema metadata
schema_metadata = index_reader.metadata().schema.metadata

# Get the IVF metadata reference from schema
ivf_ref = schema_metadata.get(b"lance:ivf")  # Returns b"1" for global buffer index

# Read the global buffer containing IVF metadata
if ivf_ref:
    buffer_index = int(ivf_ref) - 1  # Global buffer indices are 1-based
    ivf_buffer = index_reader.global_buffer(buffer_index)

    # Parse the protobuf message (requires lance protobuf definitions)
    # ivf_metadata = parse_ivf_protobuf(ivf_buffer)

# For auxiliary file with PQ codebook
aux_reader = lance.LanceFileReader.read_file("path/to/auxiliary.idx")

# Get storage metadata
storage_metadata = aux_reader.metadata().schema.metadata.get(b"storage_metadata")
if storage_metadata:
    import json
    pq_metadata = json.loads(storage_metadata.decode())[0]  # First element of the list
    pq_params = json.loads(pq_metadata)

    # Access the codebook from global buffer
    codebook_position = pq_params.get("codebook_position", 1)
    if codebook_position > 0:
        codebook_buffer = aux_reader.global_buffer(codebook_position - 1)
        # Parse the tensor protobuf
        # codebook_tensor = parse_tensor_protobuf(codebook_buffer)
```
