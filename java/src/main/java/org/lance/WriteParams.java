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
package org.lance;

import org.lance.file.FileWriteOptions;

import com.google.common.base.MoreObjects;
import org.apache.arrow.util.Preconditions;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Write Params for Write Operations of Lance. */
public class WriteParams {

  /** Write Mode. */
  public enum WriteMode {
    CREATE,
    APPEND,
    OVERWRITE
  }

  private final Optional<Integer> maxRowsPerFile;
  private final Optional<Integer> maxRowsPerGroup;
  private final Optional<Long> maxBytesPerFile;
  private final FileWriteOptions fileWriteOptions;
  private final Optional<WriteMode> mode;
  private final Optional<Boolean> enableStableRowIds;
  private final boolean enableTableUUID;
  private final Optional<String> dataStorageVersion;
  private final Optional<Boolean> enableV2ManifestPaths;
  private Map<String, String> storageOptions = new HashMap<>();
  private Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
  private final Optional<List<BasePath>> initialBases;
  private final Optional<List<String>> targetBases;
  private final Optional<Boolean> allowExternalBlobOutsideBases;
  private final Optional<Long> blobPackFileSizeThreshold;
  private final Optional<ColumnGroupMode> columnGroups;
  private final Optional<Boolean> regroupColumnGroups;
  private final Optional<List<CreateColumnGroupSpec>> columnGroupSpecs;

  private WriteParams(
      Optional<Integer> maxRowsPerFile,
      Optional<Integer> maxRowsPerGroup,
      Optional<Long> maxBytesPerFile,
      FileWriteOptions fileWriteOptions,
      Optional<WriteMode> mode,
      Optional<Boolean> enableStableRowIds,
      boolean enableTableUUID,
      Optional<String> dataStorageVersion,
      Optional<Boolean> enableV2ManifestPaths,
      Map<String, String> storageOptions,
      Map<String, Map<String, String>> baseStoreParams,
      Optional<List<BasePath>> initialBases,
      Optional<List<String>> targetBases,
      Optional<Boolean> allowExternalBlobOutsideBases,
      Optional<Long> blobPackFileSizeThreshold,
      Optional<ColumnGroupMode> columnGroups,
      Optional<Boolean> regroupColumnGroups,
      Optional<List<CreateColumnGroupSpec>> columnGroupSpecs) {
    this.maxRowsPerFile = maxRowsPerFile;
    this.maxRowsPerGroup = maxRowsPerGroup;
    this.maxBytesPerFile = maxBytesPerFile;
    this.fileWriteOptions = fileWriteOptions;
    this.mode = mode;
    this.enableStableRowIds = enableStableRowIds;
    this.enableTableUUID = enableTableUUID;
    this.dataStorageVersion = dataStorageVersion;
    this.enableV2ManifestPaths = enableV2ManifestPaths;
    this.storageOptions = storageOptions;
    this.baseStoreParams = baseStoreParams;
    this.initialBases = initialBases;
    this.targetBases = targetBases;
    this.allowExternalBlobOutsideBases = allowExternalBlobOutsideBases;
    this.blobPackFileSizeThreshold = blobPackFileSizeThreshold;
    this.columnGroups = columnGroups;
    this.regroupColumnGroups = regroupColumnGroups;
    this.columnGroupSpecs = columnGroupSpecs;
  }

  public Optional<Integer> getMaxRowsPerFile() {
    return maxRowsPerFile;
  }

  public Optional<Integer> getMaxRowsPerGroup() {
    return maxRowsPerGroup;
  }

  public Optional<Long> getMaxBytesPerFile() {
    return maxBytesPerFile;
  }

  public FileWriteOptions getFileWriteOptions() {
    return fileWriteOptions;
  }

  /**
   * Get Mode with name.
   *
   * @return mode
   */
  public Optional<String> getMode() {
    return mode.map(Enum::name);
  }

  public Optional<Boolean> getEnableStableRowIds() {
    return enableStableRowIds;
  }

  /** Whether to assign a UUID when creating a table. Defaults to false. */
  public boolean getEnableTableUUID() {
    return enableTableUUID;
  }

  public Optional<String> getDataStorageVersion() {
    return dataStorageVersion;
  }

  public Optional<Boolean> getEnableV2ManifestPaths() {
    return enableV2ManifestPaths;
  }

  public Map<String, String> getStorageOptions() {
    return storageOptions;
  }

  public Map<String, Map<String, String>> getBaseStoreParams() {
    return baseStoreParams;
  }

  public Optional<List<BasePath>> getInitialBases() {
    return initialBases;
  }

  public Optional<List<String>> getTargetBases() {
    return targetBases;
  }

  /**
   * Get whether external blob URIs outside registered bases are allowed.
   *
   * <p>When true, blob v2 columns can reference external URIs that are not under any registered
   * base path. The URI is stored as an absolute external reference with base_id=0.
   *
   * @return Optional containing the setting, or empty if not set
   */
  public Optional<Boolean> getAllowExternalBlobOutsideBases() {
    return allowExternalBlobOutsideBases;
  }

  /**
   * Get the maximum size in bytes for blob v2 pack (.blob) sidecar files.
   *
   * <p>When a pack file reaches this size, a new one is started. If not set, defaults to 1 GiB.
   *
   * @return Optional containing the max pack file size in bytes, or empty if not set
   */
  public Optional<Long> getBlobPackFileSizeThreshold() {
    return blobPackFileSizeThreshold;
  }

  /**
   * Column-group layout to apply when creating a dataset.
   *
   * @return configured mode, or empty to keep the legacy ungrouped layout
   */
  public Optional<ColumnGroupMode> getColumnGroups() {
    return columnGroups;
  }

  /**
   * Legacy automatic-regroup flag.
   *
   * <p>Automatic regrouping was removed: a column-group table only changes its layout through an
   * explicit {@link RegroupColumnGroupsRequest}. On a grouped table this flag is rejected for
   * appends and overwrites, with an error pointing to the explicit request or {@link
   * #getColumnGroupSpecs()}; on a plain (un-grouped) table it is ignored and never activates
   * grouping implicitly. Default is false.
   *
   * @return configured flag, or empty for the Rust default
   */
  public Optional<Boolean> getRegroupColumnGroups() {
    return regroupColumnGroups;
  }

  /**
   * Explicit column-group layout for a grouped create or grouped overwrite.
   *
   * <p>On a {@code CREATE}, a non-empty list defines the initial layout: every groupable top-level
   * column belongs to exactly one spec, and {@link #getColumnGroups()} only decides whether a pack
   * size is persisted for later add-columns routing. On an {@code OVERWRITE} of a dataset that
   * carries column-group state (including an empty layout), the list is required and is the
   * complete new layout: the commit resets the table, clears the old groups and indices, and
   * rebuilds definitions and per-group data files from the specs. A plain (un-grouped) table
   * overwrites without groups and rejects specs.
   *
   * @return configured layout specs, or empty when none were given
   */
  public Optional<List<CreateColumnGroupSpec>> getColumnGroupSpecs() {
    return columnGroupSpecs;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("maxRowsPerFile", maxRowsPerFile.orElse(null))
        .add("maxRowsPerGroup", maxRowsPerGroup.orElse(null))
        .add("maxBytesPerFile", maxBytesPerFile.orElse(null))
        .add("dataCacheBytes", fileWriteOptions.getDataCacheBytes().orElse(null))
        .add("maxPageBytes", fileWriteOptions.getMaxPageBytes().orElse(null))
        .add("mode", mode.orElse(null))
        .add("dataStorageVersion", dataStorageVersion.orElse(null))
        .add("columnGroups", columnGroups.orElse(null))
        .add("regroupColumnGroups", regroupColumnGroups.orElse(null))
        .add("columnGroupSpecs", columnGroupSpecs.orElse(null))
        .toString();
  }

  /** A builder of WriteParams. */
  public static class Builder {
    private Optional<Integer> maxRowsPerFile = Optional.empty();
    private Optional<Integer> maxRowsPerGroup = Optional.empty();
    private Optional<Long> maxBytesPerFile = Optional.empty();
    private FileWriteOptions fileWriteOptions = FileWriteOptions.builder().build();
    private Optional<WriteMode> mode = Optional.empty();
    private Optional<Boolean> enableStableRowIds = Optional.empty();
    private boolean enableTableUUID;
    private Optional<String> dataStorageVersion = Optional.empty();
    private Optional<Boolean> enableV2ManifestPaths;
    private Map<String, String> storageOptions = new HashMap<>();
    private Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
    private Optional<List<BasePath>> initialBases = Optional.empty();
    private Optional<List<String>> targetBases = Optional.empty();
    private Optional<Boolean> allowExternalBlobOutsideBases = Optional.empty();
    private Optional<Long> blobPackFileSizeThreshold = Optional.empty();
    private Optional<ColumnGroupMode> columnGroups = Optional.empty();
    private Optional<Boolean> regroupColumnGroups = Optional.empty();
    private Optional<List<CreateColumnGroupSpec>> columnGroupSpecs = Optional.empty();

    public Builder withMaxRowsPerFile(int maxRowsPerFile) {
      this.maxRowsPerFile = Optional.of(maxRowsPerFile);
      return this;
    }

    public Builder withMaxRowsPerGroup(int maxRowsPerGroup) {
      this.maxRowsPerGroup = Optional.of(maxRowsPerGroup);
      return this;
    }

    public Builder withMaxBytesPerFile(long maxBytesPerFile) {
      this.maxBytesPerFile = Optional.of(maxBytesPerFile);
      return this;
    }

    /**
     * Set options for configuring the current-format file writer.
     *
     * @param fileWriteOptions file writer options
     * @return this builder
     */
    public Builder withFileWriteOptions(FileWriteOptions fileWriteOptions) {
      this.fileWriteOptions =
          Preconditions.checkNotNull(fileWriteOptions, "fileWriteOptions must not be null");
      return this;
    }

    public Builder withMode(WriteMode mode) {
      this.mode = Optional.of(mode);
      return this;
    }

    public Builder withDataStorageVersion(String dataStorageVersion) {
      this.dataStorageVersion = Optional.of(dataStorageVersion);
      return this;
    }

    /**
     * Set storage options for the write.
     *
     * <p>For writes involving additional registered base paths, a key of the form {@code
     * base_<id>.<key>} applies {@code <key>} only to the base path with that id, overriding the
     * unscoped options that every base inherits. Exact per-base bindings set via {@link
     * #withBaseStoreParams(Map)} take precedence over base-scoped keys.
     *
     * @param storageOptions the storage options
     * @return this builder
     */
    public Builder withStorageOptions(Map<String, String> storageOptions) {
      this.storageOptions = storageOptions;
      return this;
    }

    /**
     * Set runtime-only object store parameters for registered base paths.
     *
     * <p>Entries are keyed by the exact {@link BasePath#getPath()} value persisted in the manifest.
     * Each value is the storage options map used as-is for that base. These params are not
     * persisted in the manifest. If a base has no explicit entry, {@link #withStorageOptions(Map)}
     * remains the fallback.
     *
     * @param baseStoreParams object store parameters keyed by base path URI
     * @return this builder
     */
    public Builder withBaseStoreParams(Map<String, Map<String, String>> baseStoreParams) {
      this.baseStoreParams = baseStoreParams;
      return this;
    }

    /**
     * Enable stable row ids (experimental).
     *
     * <p>A row then keeps the same {@code _rowid} for its lifetime: compaction, update and merge
     * insert relocate or rewrite the row without changing its id.
     *
     * <p>This only applies to new datasets. An append or overwrite to an existing dataset does not
     * change that dataset's setting, so this value can neither enable nor disable the feature after
     * creation. Default is false.
     *
     * @param enableStableRowIds whether to enable stable row ids
     * @return this builder
     */
    public Builder withEnableStableRowIds(boolean enableStableRowIds) {
      this.enableStableRowIds = Optional.of(enableStableRowIds);
      return this;
    }

    /**
     * Assign a persistent UUID on creation. Existing tables keep their setting. Defaults to false.
     * Upgrade all writers before enabling this feature.
     *
     * <p>Example: {@code new WriteParams.Builder().withEnableTableUUID(true).build()}
     */
    public Builder withEnableTableUUID(boolean enabled) {
      this.enableTableUUID = enabled;
      return this;
    }

    public Builder withEnableV2ManifestPaths(boolean enableV2ManifestPaths) {
      this.enableV2ManifestPaths = Optional.of(enableV2ManifestPaths);
      return this;
    }

    public Builder withInitialBases(List<BasePath> initialBases) {
      this.initialBases = Optional.of(initialBases);
      return this;
    }

    public Builder withTargetBases(List<String> targetBases) {
      this.targetBases = Optional.of(targetBases);
      return this;
    }

    /**
     * Allow external blob URIs outside registered bases.
     *
     * <p>When true, blob v2 columns can reference external URIs (e.g. pointing to blob files in
     * another Lance dataset) that are not under any registered base path. The URI is stored as an
     * absolute external reference with base_id=0.
     *
     * @param allow true to allow external blob URIs outside bases
     * @return this builder
     */
    public Builder withAllowExternalBlobOutsideBases(boolean allow) {
      this.allowExternalBlobOutsideBases = Optional.of(allow);
      return this;
    }

    /**
     * Set the maximum size in bytes for blob v2 pack (.blob) sidecar files.
     *
     * <p>When a pack file reaches this size, a new one is started. If not set, defaults to 1 GiB.
     *
     * @param maxBytes maximum pack file size in bytes
     * @return this builder
     */
    public Builder withBlobPackFileSizeThreshold(long maxBytes) {
      this.blobPackFileSizeThreshold = Optional.of(maxBytes);
      return this;
    }

    /**
     * Set the column-group layout for a CREATE write.
     *
     * <p>The mode is used only for CREATE. A grouped overwrite takes its layout from {@link
     * #withColumnGroupSpecs(List)} alone.
     *
     * @param columnGroups column-group mode
     * @return this builder
     */
    public Builder withColumnGroups(ColumnGroupMode columnGroups) {
      this.columnGroups =
          Optional.of(Preconditions.checkNotNull(columnGroups, "columnGroups must not be null"));
      return this;
    }

    /**
     * Set the explicit column-group layout for a grouped create or grouped overwrite.
     *
     * <p>A grouped create may use this instead of a pack-size mode; a grouped overwrite requires
     * it, because the overwrite resets the table and never clears or recreates groups implicitly.
     *
     * @param columnGroupSpecs complete group layout
     * @return this builder
     */
    public Builder withColumnGroupSpecs(List<CreateColumnGroupSpec> columnGroupSpecs) {
      this.columnGroupSpecs =
          Optional.of(
              Preconditions.checkNotNull(columnGroupSpecs, "columnGroupSpecs must not be null"));
      return this;
    }

    /**
     * Legacy automatic-regroup flag.
     *
     * <p>Automatic regrouping was removed. On a grouped table the flag is rejected for appends and
     * overwrites (use an explicit {@link RegroupColumnGroupsRequest} or {@link
     * #withColumnGroupSpecs(List)}); on a plain table it is ignored.
     *
     * @param regroupColumnGroups legacy flag value
     * @return this builder
     */
    public Builder withRegroupColumnGroups(boolean regroupColumnGroups) {
      this.regroupColumnGroups = Optional.of(regroupColumnGroups);
      return this;
    }

    public WriteParams build() {
      return new WriteParams(
          maxRowsPerFile,
          maxRowsPerGroup,
          maxBytesPerFile,
          fileWriteOptions,
          mode,
          enableStableRowIds,
          enableTableUUID,
          dataStorageVersion,
          enableV2ManifestPaths,
          storageOptions,
          baseStoreParams,
          initialBases,
          targetBases,
          allowExternalBlobOutsideBases,
          blobPackFileSizeThreshold,
          columnGroups,
          regroupColumnGroups,
          columnGroupSpecs);
    }
  }
}
