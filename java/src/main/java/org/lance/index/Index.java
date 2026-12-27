/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.lance.index;

import com.google.common.base.MoreObjects;

import java.time.Instant;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.UUID;

/**
 * Metadata for an index in the dataset. This class corresponds to the Rust Index struct in
 * lance/rust/lance-table/src/format/index.rs.
 */
public class Index {
  private final UUID uuid;
  private final List<Integer> fields;
  private final List<Integer> coveringFields;
  private final String name;
  private final long datasetVersion;
  private final List<Integer> fragments;
  private final byte[] indexDetails;
  private final int indexVersion;
  private final Instant createdAt;
  private final Integer baseId;
  private final Long sizeBytes;
  private final List<IndexFile> files;
  private final IndexType indexType;
  private final Long clusteringId;
  private final Map<String, String> metadata;
  private final Map<Long, Long> localFragmentAliases;
  private final int minorVersion;
  private final Integer columnGroupId;
  private final byte[] contentDigest;

  private Index(
      UUID uuid,
      List<Integer> fields,
      List<Integer> coveringFields,
      String name,
      long datasetVersion,
      List<Integer> fragments,
      byte[] indexDetails,
      int indexVersion,
      Instant createdAt,
      Integer baseId,
      Long sizeBytes,
      List<IndexFile> files,
      IndexType indexType,
      Long clusteringId,
      Map<String, String> metadata,
      Map<Long, Long> localFragmentAliases,
      int minorVersion,
      Integer columnGroupId,
      byte[] contentDigest) {
    this.minorVersion = minorVersion;
    this.columnGroupId = columnGroupId;
    this.contentDigest = contentDigest == null ? null : contentDigest.clone();
    this.clusteringId = clusteringId;
    this.metadata =
        metadata == null
            ? Collections.emptyMap()
            : Collections.unmodifiableMap(new HashMap<>(metadata));
    this.localFragmentAliases =
        localFragmentAliases == null
            ? Collections.emptyMap()
            : Collections.unmodifiableMap(new HashMap<>(localFragmentAliases));
    this.uuid = uuid;
    this.fields = fields;
    this.coveringFields = coveringFields;
    this.name = name;
    this.datasetVersion = datasetVersion;
    this.fragments = fragments;
    this.indexDetails = indexDetails;
    this.indexVersion = indexVersion;
    this.createdAt = createdAt;
    this.baseId = baseId;
    boolean hasFiles = files != null && !files.isEmpty();
    if (hasFiles && sizeBytes == null) {
      long derivedSizeBytes = 0;
      try {
        for (IndexFile file : files) {
          derivedSizeBytes = Math.addExact(derivedSizeBytes, file.getSizeBytes());
        }
      } catch (ArithmeticException e) {
        throw new IllegalArgumentException(
            "index file sizes cannot be represented by Java long", e);
      }
      this.sizeBytes = derivedSizeBytes;
    } else {
      this.sizeBytes = !hasFiles && Long.valueOf(0).equals(sizeBytes) ? null : sizeBytes;
    }
    this.files = hasFiles ? files : null;
    this.indexType = indexType;
  }

  public UUID uuid() {
    return uuid;
  }

  /**
   * Get the field id list included in the index.
   *
   * @return the field IDs
   */
  public List<Integer> fields() {
    return fields;
  }

  /**
   * Fields whose values this index carries. Empty for an index that carries no extra columns.
   *
   * <p>When these ids are a shorter trailing slice of {@link #fields()}, those trailing entries of
   * {@code fields()} are carried, not keyed on, and the first entry of {@code fields()} is a column
   * the index is keyed on. Otherwise every entry of {@code fields()} is a key, and this list may
   * repeat entries of {@code fields()}. A consumer reading the index's dependency set reads both
   * lists.
   *
   * @return the covering field IDs
   */
  public List<Integer> coveringFields() {
    return coveringFields;
  }

  /**
   * Human readable index name
   *
   * @return the index name
   */
  public String name() {
    return name;
  }

  /**
   * The latest version of the dataset this index covers
   *
   * @return the dataset version
   */
  public long datasetVersion() {
    return datasetVersion;
  }

  /**
   * Fragment IDs recorded in this index segment's manifest bitmap.
   *
   * <p>This reflects the raw fragment bitmap stored for the segment and may still include fragment
   * IDs that have since been removed by deletes or compactions until index maintenance rewrites the
   * segment.
   *
   * @return the recorded fragment IDs, or empty if no fragment bitmap is present
   */
  public Optional<List<Integer>> fragments() {
    return Optional.ofNullable(fragments);
  }

  /**
   * Raw protobuf-encoded {@code google.protobuf.Any} index details stored in the manifest, or empty
   * when the segment was committed without index details.
   *
   * @return the encoded index details bytes, or empty if absent
   */
  public Optional<byte[]> indexDetails() {
    return Optional.ofNullable(indexDetails);
  }

  /**
   * Registered base holding this index segment as unsigned int bits, or empty when the segment
   * lives on primary storage.
   */
  public Optional<Integer> baseId() {
    return Optional.ofNullable(baseId);
  }

  /**
   * Owning column group of this segment as unsigned int bits, or empty for a root/global segment.
   *
   * <p>Ownership is explicit and independent of {@link #baseId()}: a group-owned segment may live
   * on its group's data base (co-located) or on another registered {@code is_dataset_root=false}
   * base (an explicit fast base).
   */
  public Optional<Integer> columnGroupId() {
    return Optional.ofNullable(columnGroupId);
  }

  /**
   * Content digest of this segment's file entries (BLAKE3-256, 32 bytes), when recorded.
   *
   * <p>Empty marks a legacy or imported segment that carries no content identity. Column-group
   * layout writers record a digest for every segment they write or rebuild; a same-UUID relocation
   * requires an identical digest.
   */
  public Optional<byte[]> contentDigest() {
    return Optional.ofNullable(contentDigest).map(byte[]::clone);
  }

  /**
   * Get the total size of all files in this physical index segment.
   *
   * <p>The size is unavailable for indices created before index file sizes were tracked.
   *
   * @return the segment size in bytes, or empty if unavailable
   */
  public Optional<Long> getSizeBytes() {
    return Optional.ofNullable(sizeBytes);
  }

  /** Files and sizes for this index segment, or empty when older writers did not record them. */
  public Optional<List<IndexFile>> getFiles() {
    return Optional.ofNullable(files);
  }

  /**
   * Get the index version.
   *
   * @return the index version
   */
  public int indexVersion() {
    return indexVersion;
  }

  /**
   * Get the creation time of the index.
   *
   * @return the creation time
   */
  public Optional<Instant> createdAt() {
    return Optional.ofNullable(createdAt);
  }

  /**
   * Get the type of the index (e.g., BTREE, BITMAP, VECTOR).
   *
   * <p>Resolved from {@link #indexDetails()} when present, or inferred from the index metadata and
   * dataset files when {@code index_details} was not persisted in the manifest.
   *
   * @return the index type, or null if unknown
   */
  public IndexType indexType() {
    return indexType;
  }

  /**
   * The clustering definition this segment was built under, by its id in the manifest. Changes to
   * the same segment keep it; a segment built from this one does not inherit it. The value is
   * within the unsigned 32-bit range.
   *
   * @return the clustering definition id, or empty when the segment has none
   */
  public Optional<Long> clusteringId() {
    return Optional.ofNullable(clusteringId);
  }

  /**
   * Generic metadata attached to this segment, like the dataset's table metadata. Changes to the
   * same segment preserve every entry, including keys this library does not understand; new
   * segments carry only what their creator sets.
   *
   * @return the metadata, never null; empty when there is none
   */
  public Map<String, String> metadata() {
    return metadata;
  }

  /** Local fragment aliases mapping stored fragment ids to committed fragment ids. */
  public Map<Long, Long> localFragmentAliases() {
    return localFragmentAliases;
  }

  /**
   * The minor version of this segment's layout within its index version. Recorded only on datasets
   * that track index minor versions.
   *
   * @return the minor version, 0 when unrecorded
   */
  public int minorVersion() {
    return minorVersion;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    Index index = (Index) o;
    return datasetVersion == index.datasetVersion
        && indexVersion == index.indexVersion
        && Objects.equals(uuid, index.uuid)
        && Objects.equals(fields, index.fields)
        && Objects.equals(coveringFields, index.coveringFields)
        && Objects.equals(name, index.name)
        && Objects.equals(fragments, index.fragments)
        && Arrays.equals(indexDetails, index.indexDetails)
        && Objects.equals(createdAt, index.createdAt)
        && Objects.equals(baseId, index.baseId)
        && Objects.equals(sizeBytes, index.sizeBytes)
        && Objects.equals(files, index.files)
        && indexType == index.indexType
        && Objects.equals(clusteringId, index.clusteringId)
        && Objects.equals(metadata, index.metadata)
        && Objects.equals(localFragmentAliases, index.localFragmentAliases)
        && minorVersion == index.minorVersion
        && Objects.equals(columnGroupId, index.columnGroupId)
        && Arrays.equals(contentDigest, index.contentDigest);
  }

  @Override
  public int hashCode() {
    int result =
        Objects.hash(
            uuid,
            fields,
            coveringFields,
            name,
            datasetVersion,
            indexVersion,
            createdAt,
            baseId,
            sizeBytes,
            files,
            fragments,
            indexType,
            clusteringId,
            metadata,
            localFragmentAliases,
            minorVersion);
    result = 31 * result + Arrays.hashCode(indexDetails);
    result = 31 * result + Arrays.hashCode(contentDigest);
    return result;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("uuid", uuid)
        .add("fields", fields)
        .add("coveringFields", coveringFields)
        .add("name", name)
        .add("datasetVersion", datasetVersion)
        .add("indexVersion", indexVersion)
        .add("indexType", indexType)
        .add("createdAt", createdAt)
        .add("baseId", baseId)
        .add("sizeBytes", sizeBytes)
        .add("files", files)
        .add("clusteringId", clusteringId)
        .add("metadata", metadata)
        .add("localFragmentAliases", localFragmentAliases)
        .add("minorVersion", minorVersion)
        .add("columnGroupId", columnGroupId)
        .add("contentDigest", contentDigest == null ? null : contentDigest.length + " bytes")
        .toString();
  }

  /**
   * Create a new builder for Index.
   *
   * @return a new builder
   */
  public static Builder builder() {
    return new Builder();
  }

  public static class Builder {

    private UUID uuid;
    private List<Integer> fields;
    private List<Integer> coveringFields = Collections.emptyList();
    private String name;
    private long datasetVersion;
    private List<Integer> fragments;
    private byte[] indexDetails;
    private int indexVersion;
    private Instant createdAt;
    private Integer baseId;
    private Long sizeBytes;
    private List<IndexFile> files;
    private IndexType indexType;
    private Long clusteringId;
    private Map<String, String> metadata = Collections.emptyMap();
    private Map<Long, Long> localFragmentAliases = Collections.emptyMap();
    private int minorVersion;
    private Integer columnGroupId;
    private byte[] contentDigest;

    private Builder() {}

    public Builder uuid(UUID uuid) {
      this.uuid = uuid;
      return this;
    }

    public Builder fields(List<Integer> fields) {
      this.fields = fields;
      return this;
    }

    public Builder coveringFields(List<Integer> coveringFields) {
      this.coveringFields = coveringFields;
      return this;
    }

    public Builder name(String name) {
      this.name = name;
      return this;
    }

    public Builder datasetVersion(long datasetVersion) {
      this.datasetVersion = datasetVersion;
      return this;
    }

    public Builder fragments(List<Integer> fragments) {
      this.fragments = fragments;
      return this;
    }

    public Builder indexDetails(byte[] indexDetails) {
      this.indexDetails = indexDetails;
      return this;
    }

    public Builder indexVersion(int indexVersion) {
      this.indexVersion = indexVersion;
      return this;
    }

    public Builder createdAt(Instant createdAt) {
      this.createdAt = createdAt;
      return this;
    }

    public Builder baseId(Integer baseId) {
      this.baseId = baseId;
      return this;
    }

    public Builder sizeBytes(Long sizeBytes) {
      this.sizeBytes = sizeBytes;
      return this;
    }

    public Builder files(List<IndexFile> files) {
      this.files = files;
      return this;
    }

    public Builder indexType(IndexType indexType) {
      this.indexType = indexType;
      return this;
    }

    /**
     * The clustering definition id this segment was built under, or null for none. Must be within
     * the unsigned 32-bit range.
     */
    public Builder clusteringId(Long clusteringId) {
      this.clusteringId = clusteringId;
      return this;
    }

    /** Generic metadata attached to this segment; null is treated as empty. */
    public Builder metadata(Map<String, String> metadata) {
      this.metadata = metadata;
      return this;
    }

    /** Local fragment aliases attached to this segment. Null is treated as empty. */
    public Builder localFragmentAliases(Map<Long, Long> localFragmentAliases) {
      this.localFragmentAliases = localFragmentAliases;
      return this;
    }

    /** The minor version of this segment's layout; must not be negative. */
    public Builder minorVersion(int minorVersion) {
      this.minorVersion = minorVersion;
      return this;
    }

    /** Owning column group id as unsigned int bits, or null for a root/global segment. */
    public Builder columnGroupId(Integer columnGroupId) {
      this.columnGroupId = columnGroupId;
      return this;
    }

    /** Content digest of the segment's file entries (BLAKE3-256, 32 bytes), or null when absent. */
    public Builder contentDigest(byte[] contentDigest) {
      this.contentDigest = contentDigest;
      return this;
    }

    public Index build() {
      return new Index(
          uuid,
          fields,
          coveringFields,
          name,
          datasetVersion,
          fragments,
          indexDetails,
          indexVersion,
          createdAt,
          baseId,
          sizeBytes,
          files,
          indexType,
          clusteringId,
          metadata,
          localFragmentAliases,
          minorVersion,
          columnGroupId,
          contentDigest);
    }
  }
}
