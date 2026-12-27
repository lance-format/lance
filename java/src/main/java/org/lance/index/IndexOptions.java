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

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.util.Preconditions;

import java.util.List;
import java.util.Optional;

/** Options of building indexes. */
public class IndexOptions {
  private final boolean replace;
  private final boolean train;
  private final List<Integer> fragmentIds;
  private final String indexUUID;
  private final String indexName;
  private final List<String> columns;
  private final IndexType indexType;
  private final IndexParams indexParams;
  private final ArrowArrayStream preprocessedData;
  private final Integer baseId;
  private final Integer columnGroupId;
  private final boolean globalOwnership;

  private IndexOptions(
      String indexName,
      List<String> columns,
      IndexType indexType,
      IndexParams indexParams,
      boolean replace,
      boolean train,
      List<Integer> fragmentIds,
      String indexUUID,
      ArrowArrayStream preprocessedData,
      Integer baseId,
      Integer columnGroupId,
      boolean globalOwnership) {
    this.replace = replace;
    this.train = train;
    this.fragmentIds = fragmentIds;
    this.indexUUID = indexUUID;
    this.indexName = indexName;
    this.columns = columns;
    this.indexType = indexType;
    this.indexParams = indexParams;
    this.preprocessedData = preprocessedData;
    this.baseId = baseId;
    this.columnGroupId = columnGroupId;
    this.globalOwnership = globalOwnership;
  }

  public Optional<String> getIndexUUID() {
    return Optional.ofNullable(indexUUID);
  }

  public Optional<List<Integer>> getFragmentIds() {
    return Optional.ofNullable(fragmentIds);
  }

  public boolean isReplace() {
    return replace;
  }

  public boolean isTrain() {
    return train;
  }

  public Optional<String> getIndexName() {
    return Optional.ofNullable(indexName);
  }

  public IndexParams getIndexParams() {
    return indexParams;
  }

  public IndexType getIndexType() {
    return indexType;
  }

  public List<String> getColumns() {
    return columns;
  }

  public Optional<ArrowArrayStream> getPreprocessedData() {
    return Optional.ofNullable(preprocessedData);
  }

  /**
   * Registered base on which to write index files and record {@code IndexMetadata.base_id}.
   *
   * <p>Empty keeps the default root placement. On a column-group dataset this is explicit
   * placement, independent of ownership: a build pinned to a base is owned by the single group
   * covering its complete dependency set (key, covering and plugin dependencies), and the base may
   * be the group's data base (co-located) or another registered {@code is_dataset_root=false} base
   * (an explicit fast base). A build spanning groups or containing an ungrouped dependency stays
   * root/global. A {@code true} ({@code is_dataset_root=true}) base is rejected as an index target.
   */
  public Optional<Integer> getBaseId() {
    return Optional.ofNullable(baseId);
  }

  /**
   * Column group that must own the built index, as unsigned int bits; empty means automatic
   * ownership (or root/global when {@link #isGlobalOwnership()} is set).
   *
   * <p>When set, the complete dependency set of the index must belong to that group and the
   * placement must be legal for it: a non-root group's index needs a registered {@code
   * is_dataset_root=false} base (its group's base or an explicit fast base), while a root group may
   * stay at the dataset root.
   */
  public Optional<Integer> getColumnGroupId() {
    return Optional.ofNullable(columnGroupId);
  }

  /**
   * Whether root/global ownership is forced for this build.
   *
   * <p>This is the explicit {@code column_group_id=None} override: even when a single column group
   * covers the indexed dependencies and the build is pinned to a base, the index is recorded in the
   * root index section as root/global.
   */
  public boolean isGlobalOwnership() {
    return globalOwnership;
  }

  public static Builder builder(
      List<String> columns, IndexType indexType, IndexParams indexParams) {
    return new Builder(columns, indexType, indexParams);
  }

  /** Builder class. */
  public static class Builder {
    private boolean replace = false;
    private boolean train = true;
    private List<Integer> fragmentIds = null;
    private String indexUUID = null;
    private String indexName = null;
    private ArrowArrayStream preprocessedData = null;
    private Integer baseId = null;
    private Integer columnGroupId = null;
    private boolean globalOwnership = false;
    private final List<String> columns;
    private final IndexType indexType;
    private final IndexParams indexParams;

    private Builder(List<String> columns, IndexType indexType, IndexParams indexParams) {
      this.columns = Preconditions.checkNotNull(columns);
      this.indexType = Preconditions.checkNotNull(indexType);
      this.indexParams = Preconditions.checkNotNull(indexParams);
    }

    /**
     * Replace the existing index if it exists.
     *
     * @param replace replace option
     */
    public Builder replace(boolean replace) {
      this.replace = replace;
      return this;
    }

    /**
     * If True, the index will be trained on the data to determine optimal structure. If False, an
     * empty index will be created that can be populated later.
     *
     * @param train train option
     */
    public Builder train(boolean train) {
      this.train = train;
      return this;
    }

    /**
     * If provided, the index will be created only on the specified fragments. This enables
     * distributed/fragment-level indexing. When provided, the method returns an IndexMetadata
     * object but does not commit the index to the dataset. The index can be committed later using
     * the commit API.
     *
     * @param fragmentIds fragmentIds option
     */
    public Builder withFragmentIds(List<Integer> fragmentIds) {
      this.fragmentIds = fragmentIds;
      return this;
    }

    /**
     * Set the output UUID for builds that accept a caller-supplied UUID. For independent segments,
     * let Lance generate the UUID and use the returned index metadata.
     *
     * @param indexUUID indexUUID option
     */
    public Builder withIndexUUID(String indexUUID) {
      this.indexUUID = indexUUID;
      return this;
    }

    /**
     * Optional index name. If not provided, a name with format like 'column' + '_idx' will be
     * generated.
     *
     * @param indexName index name
     */
    public Builder withIndexName(String indexName) {
      this.indexName = indexName;
      return this;
    }

    /**
     * Optional preprocessed data. Some index types can consume it to avoid heavy computation e.g.
     * For ranged btree index, data can be ranged and sorted by distributed computing engines.
     *
     * @param preprocessedData preprocessed data.
     */
    public Builder withPreprocessedData(ArrowArrayStream preprocessedData) {
      this.preprocessedData = preprocessedData;
      return this;
    }

    /**
     * Store the index files on a registered base and record {@code base_id} in the index metadata.
     *
     * <p>This is the Java equivalent of Rust {@code create_index_on_base}. On a column-group
     * dataset, ownership is independent of placement: the complete dependency set decides the owner
     * (a single covering group, including a root group), and the base may be the group's data base
     * or any other registered {@code is_dataset_root=false} base (an explicit fast base). A {@code
     * true} ({@code is_dataset_root=true}) base is rejected.
     *
     * @param baseId base ID as unsigned int bits
     */
    public Builder withBaseId(int baseId) {
      this.baseId = baseId;
      return this;
    }

    /**
     * Require a column group to own the built index.
     *
     * <p>The complete dependency set of the index (key, covering and plugin dependencies, nested
     * fields through their top-level ancestor) must belong to the group, or the build is rejected.
     * With no {@link #withBaseId(int)} the index is placed on the group's data base (the dataset
     * root for a root group); an explicit data-only base places it as an explicit fast index.
     *
     * @param groupId group ID as unsigned int bits
     */
    public Builder withColumnGroupId(int groupId) {
      this.columnGroupId = groupId;
      return this;
    }

    /**
     * Force root/global ownership for a base-pinned build.
     *
     * <p>This is the explicit {@code column_group_id=None} override: the index is recorded in the
     * root index section even when a single group covers the indexed dependencies. Mutually
     * exclusive with {@link #withColumnGroupId(int)}.
     */
    public Builder withGlobalOwnership() {
      this.globalOwnership = true;
      return this;
    }

    public IndexOptions build() {
      if (columnGroupId != null && globalOwnership) {
        throw new IllegalArgumentException(
            "withColumnGroupId and withGlobalOwnership are mutually exclusive");
      }
      return new IndexOptions(
          indexName,
          columns,
          indexType,
          indexParams,
          replace,
          train,
          fragmentIds,
          indexUUID,
          preprocessedData,
          baseId,
          columnGroupId,
          globalOwnership);
    }
  }
}
