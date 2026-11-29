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

import com.google.common.base.MoreObjects;
import com.google.common.base.Preconditions;

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

/** Read options for reading from a dataset. */
public class ReadOptions {

  private final Optional<Long> version;
  private final Optional<Ref> ref;
  private final Optional<Integer> blockSize;
  private final Long indexCacheSizeBytes;
  private final Long metadataCacheSizeBytes;
  private final Optional<ByteBuffer> serializedManifest;
  private final Map<String, String> storageOptions;
  private final Map<String, Map<String, String>> baseStoreParams;
  private final Optional<Session> session;

  private ReadOptions(Builder builder) {
    this.version = builder.version;
    this.ref = builder.ref;
    this.blockSize = builder.blockSize;
    this.indexCacheSizeBytes = builder.indexCacheSizeBytes;
    this.metadataCacheSizeBytes = builder.metadataCacheSizeBytes;
    this.storageOptions = builder.storageOptions;
    this.baseStoreParams = builder.baseStoreParams;
    this.serializedManifest = builder.serializedManifest;
    this.session = builder.session;
  }

  public Optional<Long> getVersion() {
    return version;
  }

  /**
   * Get the reference (a version, a branch or a tag) the dataset is opened at.
   *
   * @return the reference, or empty if none was specified
   */
  public Optional<Ref> getRef() {
    return ref;
  }

  public Optional<Integer> getBlockSize() {
    return blockSize;
  }

  public long getIndexCacheSizeBytes() {
    return indexCacheSizeBytes != null ? indexCacheSizeBytes : Session.defaultIndexCacheSizeBytes();
  }

  public long getMetadataCacheSizeBytes() {
    return metadataCacheSizeBytes != null
        ? metadataCacheSizeBytes
        : Session.defaultMetadataCacheSizeBytes();
  }

  public Map<String, String> getStorageOptions() {
    return storageOptions;
  }

  public Map<String, Map<String, String>> getBaseStoreParams() {
    return baseStoreParams;
  }

  public Optional<ByteBuffer> getSerializedManifest() {
    return serializedManifest;
  }

  /**
   * Get the session to use for opening the dataset.
   *
   * @return the session, or empty if no session was specified
   */
  public Optional<Session> getSession() {
    return session;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("version", version.orElse(null))
        .add("ref", ref.orElse(null))
        .add("blockSize", blockSize.orElse(null))
        .add("indexCacheSizeBytes", getIndexCacheSizeBytes())
        .add("metadataCacheSizeBytes", getMetadataCacheSizeBytes())
        .add("storageOptions", storageOptions)
        .add(
            "serializedManifest",
            serializedManifest.map(buf -> "ByteBuffer[" + buf.remaining() + " bytes]").orElse(null))
        .toString();
  }

  public static class Builder {

    private Optional<Long> version = Optional.empty();
    private Optional<Ref> ref = Optional.empty();
    private Optional<Integer> blockSize = Optional.empty();
    private Long indexCacheSizeBytes;
    private Long metadataCacheSizeBytes;
    private Map<String, String> storageOptions = new HashMap<>();
    private Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
    private Optional<ByteBuffer> serializedManifest = Optional.empty();
    private Optional<Session> session = Optional.empty();

    /**
     * Set the version of the dataset to read. If neither a version nor a {@link #setRef(Ref) ref}
     * is set, read from latest version.
     *
     * <p>The version is looked up on the branch the dataset URI points at. Use {@link #setRef(Ref)}
     * to open a version on another branch. Cannot be combined with {@link #setRef(Ref)}.
     *
     * @param version the version of the dataset
     * @return this builder
     */
    public Builder setVersion(long version) {
      this.version = Optional.of(version);
      return this;
    }

    /**
     * Set the reference to open the dataset at. It accepts the same references as {@link
     * Dataset#checkout(Ref)}:
     *
     * <ul>
     *   <li>{@link Ref#ofMain(long)}: a version on the main branch, when the URI is the dataset
     *       root.
     *   <li>{@link Ref#ofBranch(String)}: the latest version of a branch.
     *   <li>{@link Ref#ofBranch(String, long)}: a version on a branch.
     *   <li>{@link Ref#ofTag(String)}: the version a tag points at, on the branch that version
     *       belongs to.
     * </ul>
     *
     * <p>Open the dataset root: references to the default branch ({@link Ref#ofMain()}, {@link
     * Ref#ofMain(long)}, and {@code "main"} in {@link Ref#ofBranch(String)}) are resolved on the
     * chain the URI points at, like {@link #setVersion(long)}. From a branch directory they read
     * that branch, while {@link Dataset#checkout(Ref)} reads the default branch.
     *
     * <pre>{@code
     * Dataset dev =
     *     Dataset.open()
     *         .allocator(allocator)
     *         .uri("s3://bucket/table.lance")
     *         .readOptions(new ReadOptions.Builder().setRef(Ref.ofBranch("dev", 2)).build())
     *         .build();
     * }</pre>
     *
     * <p>Cannot be combined with {@link #setVersion(long)} or {@link
     * #setSerializedManifest(ByteBuffer)}.
     *
     * @param ref the reference to open
     * @return this builder
     */
    public Builder setRef(Ref ref) {
      this.ref = Optional.of(Preconditions.checkNotNull(ref, "ref must not be null"));
      return this;
    }

    /**
     * Block size in bytes. Provide a hint for the size of the minimal I/O request. Recommended to
     * be set to value bigger than 4KB.
     *
     * @param blockSize the block size in bytes
     * @return this builder
     */
    public Builder setBlockSize(int blockSize) {
      this.blockSize = Optional.of(blockSize);
      return this;
    }

    /**
     * Index cache size in bytes. Index cache is a LRU cache with TTL. This number specifies the
     * size of the index cache in bytes. Defaults to at most 6 GiB, scaled to the cgroup memory
     * limit.
     *
     * @param indexCacheSizeBytes the index cache size in bytes
     * @return this builder
     */
    public Builder setIndexCacheSizeBytes(long indexCacheSizeBytes) {
      this.indexCacheSizeBytes = indexCacheSizeBytes;
      return this;
    }

    /**
     * Set the index cache size as a count of index entries, each assumed to be ~20 MB. The count is
     * converted to a byte budget ({@code indexCacheSize * 20 MB}) and stored the same way as {@link
     * #setIndexCacheSizeBytes(long)}. Index cache is an LRU cache with TTL.
     *
     * @param indexCacheSize the number of ~20 MB index entries to cache
     * @return this builder
     * @deprecated Use {@link #setIndexCacheSizeBytes(long)} to set the cache size in bytes
     *     directly. When neither is set, the default cache size is scaled to the cgroup memory
     *     limit up to 6 GiB.
     */
    @Deprecated
    public Builder setIndexCacheSize(int indexCacheSize) {
      long assumedEntrySize = 20 * 1024 * 1024; // 20MB per entry
      this.indexCacheSizeBytes = indexCacheSize * assumedEntrySize;
      return this;
    }

    /**
     * Size of the metadata cache in bytes. This cache stores metadata in memory for faster open
     * table and scans. If it is zero, metadata cache is disabled. Defaults to at most 1 GiB, scaled
     * to the cgroup memory limit.
     *
     * @param metadataCacheSizeBytes the metadata cache size in bytes
     * @return this builder
     */
    public Builder setMetadataCacheSizeBytes(long metadataCacheSizeBytes) {
      this.metadataCacheSizeBytes = metadataCacheSizeBytes;
      return this;
    }

    /**
     * Metadata cache size for the fragment metadata. If it is zero, metadata cache is disabled.
     * This method is deprecated. Use {@link #setMetadataCacheSizeBytes(long)} instead.
     *
     * @param metadataCacheSize the metadata cache size (entry count)
     * @return this builder
     * @deprecated Use {@link #setMetadataCacheSizeBytes(long)} instead
     */
    @Deprecated
    public Builder setMetadataCacheSize(int metadataCacheSize) {
      long assumedEntrySize = 4 * 1024 * 1024; // 4MB per entry
      this.metadataCacheSizeBytes = metadataCacheSize * assumedEntrySize;
      return this;
    }

    /**
     * Set storage options. Extra options that make sense for a particular storage connection. This
     * is used to store connection parameters like credentials, endpoint, etc.
     *
     * <p>For datasets with additional registered base paths, a key of the form {@code
     * base_<id>.<key>} applies {@code <key>} only to the base path with that manifest id,
     * overriding the unscoped options that every base inherits. For example {@code
     * base_1.account_key = abc} makes base 1 use {@code account_key = abc} while all other options
     * are shared. Exact per-base bindings set via {@link #setBaseStoreParams(Map)} take precedence
     * over base-scoped keys.
     *
     * @param storageOptions the storage options
     * @return this builder
     */
    public Builder setStorageOptions(Map<String, String> storageOptions) {
      this.storageOptions = storageOptions;
      return this;
    }

    /**
     * Set runtime-only object store parameters for registered base paths.
     *
     * <p>Entries are keyed by the exact {@link BasePath#getPath()} value persisted in the manifest.
     * Each value is the storage options map used as-is for that base. These params are not
     * persisted in the manifest. If a base has no explicit entry, {@link #setStorageOptions(Map)}
     * remains the fallback.
     *
     * @param baseStoreParams object store parameters keyed by base path URI
     * @return this builder
     */
    public Builder setBaseStoreParams(Map<String, Map<String, String>> baseStoreParams) {
      this.baseStoreParams = baseStoreParams;
      return this;
    }

    /**
     * Use a serialized manifest instead of loading it from the object store. This is common when
     * transferring a dataset across IPC boundaries. Cannot be combined with {@link #setRef(Ref)}.
     *
     * @param serializedManifest the serialized manifest as a ByteBuffer
     * @return this builder
     */
    public Builder setSerializedManifest(ByteBuffer serializedManifest) {
      this.serializedManifest = Optional.of(serializedManifest);
      return this;
    }

    /**
     * Set a session to share caches between multiple datasets.
     *
     * <p>When a session is provided, the index and metadata caches from the session will be used
     * instead of creating new caches. This can improve cache hit rates when opening multiple
     * related datasets.
     *
     * <p>Note: When a session is provided, the indexCacheSizeBytes and metadataCacheSizeBytes
     * settings are ignored because the session's caches are used instead.
     *
     * @param session the session to use
     * @return this builder
     */
    public Builder setSession(Session session) {
      this.session = Optional.of(session);
      return this;
    }

    public ReadOptions build() {
      if (version.isPresent() && ref.isPresent()) {
        throw new IllegalArgumentException(
            String.format(
                "Cannot set both version (%d) and ref (%s); use Ref.ofMain(version) or"
                    + " Ref.ofBranch(branch, version) to open a version by reference",
                version.get(), ref.get()));
      }
      if (serializedManifest.isPresent() && ref.isPresent()) {
        throw new IllegalArgumentException(
            String.format(
                "Cannot set both a serialized manifest and ref (%s); the manifest already"
                    + " determines the version to open",
                ref.get()));
      }
      return new ReadOptions(this);
    }
  }
}
