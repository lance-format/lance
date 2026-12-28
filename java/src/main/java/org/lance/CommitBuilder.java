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

import org.lance.merge.UncommittedMergeInsertResult;
import org.lance.namespace.LanceNamespace;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;

import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Builder for committing a {@link Transaction} to a Lance dataset.
 *
 * <p>Supports two modes:
 *
 * <ul>
 *   <li><strong>Dataset-based commit</strong>: commits against an existing dataset.
 *   <li><strong>URI-based commit</strong>: creates or updates a dataset at a URI.
 * </ul>
 *
 * <p>Example usage (dataset-based):
 *
 * <pre>{@code
 * try (Transaction txn = new Transaction.Builder()
 *     .readVersion(dataset.version())
 *     .operation(Append.builder().fragments(fragments).build())
 *     .build();
 *     Dataset committed = new CommitBuilder(dataset).execute(txn)) {
 *     // use committed dataset
 * }
 * }</pre>
 *
 * <p>Example usage (URI-based):
 *
 * <pre>{@code
 * try (Transaction txn = new Transaction.Builder()
 *     .operation(Overwrite.builder().fragments(fragments).schema(schema).build())
 *     .build();
 *     Dataset committed = new CommitBuilder(uri, allocator).execute(txn)) {
 *     // use committed dataset
 * }
 * }</pre>
 */
public class CommitBuilder {
  static {
    JniLoader.ensureLoaded();
  }

  private final Dataset dataset;
  private final String uri;
  private final BufferAllocator allocator;

  private Map<String, String> writeParams;
  private LanceNamespace namespaceClient;
  private List<String> tableId;
  private boolean namespaceClientManagedVersioning = false;
  private boolean enableV2ManifestPaths = true;
  private boolean detached = false;
  private Boolean useStableRowIds;
  private String storageFormat;
  // -1 uses the native default retry budget (20); 0 disables retries.
  private int maxRetries = -1;
  private boolean skipAutoCleanup = false;
  private List<ClusteringDefinition> clusteringDefinitions;
  // -1 disables the timeout; any positive value is the timeout in nanoseconds.
  private long commitTimeoutNanos = Duration.ofMinutes(30).toNanos();
  private Optional<String> appendIdempotencyProperty = Optional.empty();
  private Optional<ReadSnapshot> readSnapshot = Optional.empty();

  /**
   * Create a commit builder for committing against an existing dataset.
   *
   * @param dataset the existing dataset to commit against
   */
  public CommitBuilder(Dataset dataset) {
    Preconditions.checkNotNull(dataset, "Dataset must not be null");
    this.dataset = dataset;
    this.uri = null;
    this.allocator = null;
  }

  /**
   * Create a commit builder for creating or updating a dataset at the given URI.
   *
   * @param uri the target URI for the dataset
   * @param allocator the Arrow buffer allocator for schema export
   */
  public CommitBuilder(String uri, BufferAllocator allocator) {
    Preconditions.checkNotNull(uri, "URI must not be null");
    Preconditions.checkNotNull(allocator, "Allocator must not be null");
    this.dataset = null;
    this.uri = uri;
    this.allocator = allocator;
  }

  /**
   * Set write parameters (storage options) for the commit.
   *
   * @param writeParams the write parameters
   * @return this builder instance
   */
  public CommitBuilder writeParams(Map<String, String> writeParams) {
    this.writeParams = writeParams;
    return this;
  }

  /**
   * Set the namespace client for managed versioning. When set, commits are routed through the
   * namespace client's {@code createTableVersion} API instead of writing directly to the object
   * store. This is supported for both dataset-based and URI-based commits.
   *
   * @param namespaceClient the LanceNamespace client instance
   * @return this builder instance
   */
  public CommitBuilder namespaceClient(LanceNamespace namespaceClient) {
    this.namespaceClient = namespaceClient;
    return this;
  }

  /**
   * Set the table ID for namespace client-based commit handling.
   *
   * <p>Must be provided together with `namespaceClient`.
   *
   * @param tableId the table identifier (e.g., ["workspace", "table_name"])
   * @return this builder instance
   */
  public CommitBuilder tableId(List<String> tableId) {
    this.tableId = tableId;
    return this;
  }

  /**
   * Set whether namespace manages versioning.
   *
   * <p>When true and namespaceClient/tableId are set, commits are routed through the namespace
   * client's create_table_version API. This is typically set based on the managed_versioning field
   * from describe_table or declare_table responses.
   *
   * @param namespaceClientManagedVersioning whether namespace manages versioning
   * @return this builder instance
   */
  public CommitBuilder namespaceClientManagedVersioning(boolean namespaceClientManagedVersioning) {
    this.namespaceClientManagedVersioning = namespaceClientManagedVersioning;
    return this;
  }

  /**
   * Enable or disable v2 manifest paths for new datasets.
   *
   * <p>Defaults to true. V2 manifest paths allow constant-time lookups for the latest manifest on
   * object storage. Warning: enabling this makes the dataset unreadable for Lance versions prior to
   * 0.17.0.
   *
   * @param enable whether to enable v2 manifest paths
   * @return this builder instance
   */
  public CommitBuilder enableV2ManifestPaths(boolean enable) {
    this.enableV2ManifestPaths = enable;
    return this;
  }

  /**
   * Set whether the commit should be detached from the main dataset lineage.
   *
   * @param detached if true, the commit will not be part of the main dataset lineage
   * @return this builder instance
   */
  public CommitBuilder detached(boolean detached) {
    this.detached = detached;
    return this;
  }

  /**
   * Whether to use stable row ids. A row then keeps the same {@code _rowid} for its lifetime, even
   * when compaction, an update or a merge insert rewrites it.
   *
   * <p>This is only used for new datasets. Existing datasets will use their existing setting.
   * Default is false.
   *
   * @param useStableRowIds whether to use stable row ids
   * @return this builder instance
   */
  public CommitBuilder useStableRowIds(boolean useStableRowIds) {
    this.useStableRowIds = useStableRowIds;
    return this;
  }

  /**
   * Set the storage format to use for the dataset.
   *
   * <p>On creation, this sets the default storage version. If omitted, the version is inferred from
   * homogeneous data files, or uses the stable version for an empty table. Creating from mixed
   * prewritten files requires an explicit default. For an existing dataset, only overwrite changes
   * the default; other operations preserve it. Commit finalization validates the referenced file
   * versions and derives the required mixed-version capability.
   *
   * <p>Valid values are the numeric versions ("0.1", "2.0", "2.1", "2.2", "2.3") and the release
   * selectors ("legacy", "stable", "next"), matching {@link
   * WriteParams.Builder#withDataStorageVersion(String)}. Parsing is case-insensitive.
   *
   * <p>The {@code v}-prefixed spellings ("v2_0", "v2.0", "v2_1", "v2.1", "v2_2", "v2.2") are
   * deprecated. They were accepted only by this method, never by the rest of Lance, and will be
   * removed in a future release — use the numeric version instead ("v2_1" becomes "2.1").
   *
   * @param storageFormat the storage format name
   * @return this builder instance
   */
  public CommitBuilder storageFormat(String storageFormat) {
    this.storageFormat = storageFormat;
    return this;
  }

  /**
   * Set the maximum number of retries for commit operations.
   *
   * <p>If a commit operation fails due to a retryable conflict, it will be retried up to {@code
   * maxRetries} times. Pass {@code 0} to disable retries. If unset, uses the native default (20
   * retries).
   *
   * @param maxRetries the maximum number of retries (must be non-negative)
   * @return this builder instance
   * @throws IllegalArgumentException if {@code maxRetries} is negative
   */
  public CommitBuilder maxRetries(int maxRetries) {
    Preconditions.checkArgument(
        maxRetries >= 0, "maxRetries must be non-negative, got %s", maxRetries);
    this.maxRetries = maxRetries;
    return this;
  }

  /**
   * Set whether to skip automatic cleanup after commit.
   *
   * <p>Default is false.
   *
   * @param skipAutoCleanup if true, skip automatic cleanup
   * @return this builder instance
   */
  public CommitBuilder skipAutoCleanup(boolean skipAutoCleanup) {
    this.skipAutoCleanup = skipAutoCleanup;
    return this;
  }

  /**
   * Set the complete list of clustering definitions the table should hold after this commit.
   *
   * <p>Only an {@link org.lance.operation.UpdateConfig} commit may carry the list; any other
   * operation refuses it, and so does a detached commit. Plan the list against the version the
   * transaction reads: keep the definitions that should stay, leave out the ones to remove, and
   * append new ones with the next ids, {@link Dataset#getMaxClusteringId()} + 1, + 2 and so on, in
   * list order. A definition can be removed only while no fragment and no index segment references
   * it. An empty list removes every definition.
   *
   * <p>The list is applied to the version the commit lands on. A definition allocated, removed or
   * changed by a concurrent commit refuses this one, so the caller can reload the dataset and plan
   * again. Each new definition's key fields must still be the same typed fields by id when the
   * commit lands: a renamed field keeps its key, while a retyped or dropped field refuses the
   * commit. A refusal surfaces from {@link #execute(Transaction)} as an {@link
   * IllegalArgumentException}.
   *
   * <p>Allocating the first definition on a table with reusable field ids makes field ids
   * non-reusable in the same commit. This is permanent, even after the definitions are removed, and
   * the versions written before that commit can no longer be restored (they stay readable).
   *
   * @param clusteringDefinitions the complete list of definitions, or null (the default) to leave
   *     them unchanged
   * @return this builder instance
   */
  public CommitBuilder clusteringDefinitions(List<ClusteringDefinition> clusteringDefinitions) {
    this.clusteringDefinitions = clusteringDefinitions;
    return this;
  }

  /**
   * Set a timeout for the commit operation.
   *
   * <p>If the commit (including retries on conflict) does not complete within {@code timeout},
   * {@link #execute(Transaction)} will fail. Pass {@code null} to disable the timeout entirely. The
   * default is 30 minutes.
   *
   * @param timeout the commit timeout, or {@code null} to disable
   * @return this builder instance
   * @throws IllegalArgumentException if {@code timeout} is zero or negative
   */
  public CommitBuilder commitTimeout(Duration timeout) {
    if (timeout == null) {
      this.commitTimeoutNanos = -1L;
    } else {
      Preconditions.checkArgument(
          !timeout.isZero() && !timeout.isNegative(),
          "commit timeout must be a positive duration; pass null to disable");
      this.commitTimeoutNanos = timeout.toNanos();
    }
    return this;
  }

  /**
   * Deduplicate a non-detached append to an existing dataset by a transaction property. Use a
   * distinct nonempty value for each logical append. Retry on the same branch with the original
   * read version, property name and value. Retain the intervening transaction history. The first
   * matching append wins even if the submitted fragments differ. All writers of the same logical
   * append must use this option.
   *
   * <pre>{@code
   * // txn has transactionProperties(Map.of("job_id", "batch-42")).
   * CommitBuilder builder = new CommitBuilder(dataset).appendIdempotencyProperty("job_id");
   * try (Dataset result = builder.execute(txn)) {
   *   return result.version();
   * } catch (AppendAlreadyCommittedException e) {
   *   return e.getCommittedVersion();
   * }
   * }</pre>
   *
   * @param property name of the property in {@link Transaction#transactionProperties()}
   * @return this builder
   */
  public CommitBuilder appendIdempotencyProperty(String property) {
    this.appendIdempotencyProperty = Optional.of(property);
    return this;
  }

  /**
   * Commit only to the table and branch that {@code snapshot} was read from.
   *
   * <p>A transaction names the version it read by number. If the table or branch was deleted and
   * recreated since, that number can name a version the writer never saw. With a snapshot, the
   * commit then fails. Versions committed since the snapshot are handled as in any other commit.
   *
   * <pre>{@code
   * ReadSnapshot snapshot = dataset.readSnapshot();
   * try (Transaction txn = new Transaction.Builder()
   *     .readVersion(snapshot.getVersion())
   *     .operation(Append.builder().fragments(fragments).build())
   *     .build();
   *     Dataset committed = new CommitBuilder(dataset).readSnapshot(snapshot).execute(txn)) {
   *     // use committed dataset
   * }
   * }</pre>
   *
   * <p>With a snapshot, {@link #execute(Transaction)} throws:
   *
   * <ul>
   *   <li>{@link DatasetNotFoundException} if the table was deleted, or recreated with another
   *       table UUID.
   *   <li>{@link IllegalArgumentException} if the transaction read another version, or the
   *       destination is another branch.
   *   <li>{@link UnsupportedOperationException} if the commit is {@link #detached(boolean)}.
   *   <li>{@link RuntimeException} if the table or branch was otherwise recreated, the branch was
   *       deleted, or the version that was read was removed.
   * </ul>
   *
   * <p>Storage cannot check the history and write the manifest in one step. If the branch is
   * recreated between the two, the version can be written although the commit fails. If the table
   * is recreated between the two, a commit to the main branch can succeed.
   *
   * @param snapshot the result of {@link Dataset#readSnapshot()} on the dataset that was read
   * @return this builder instance
   */
  public CommitBuilder readSnapshot(ReadSnapshot snapshot) {
    Preconditions.checkNotNull(snapshot, "Read snapshot must not be null");
    this.readSnapshot = Optional.of(snapshot);
    return this;
  }

  /**
   * Execute the commit with the given transaction.
   *
   * <p>The caller is responsible for closing the transaction (via try-with-resources or {@link
   * Transaction#close()}) to release any native resources held by the operation.
   *
   * @param transaction the transaction to commit
   * @return a new Dataset at the committed version
   * @throws AppendAlreadyCommittedException if the keyed append already committed
   * @throws RuntimeException if a concurrent commit conflicts with the transaction; build it again
   *     on the latest version
   */
  public Dataset execute(Transaction transaction) {
    return execute(transaction, false);
  }

  /**
   * Commit the transaction from a prepared merge insert result.
   *
   * @param result the result of {@link Dataset#mergeInsertUncommitted}
   * @return a new dataset at the committed version
   */
  public Dataset execute(UncommittedMergeInsertResult result) {
    Preconditions.checkNotNull(result, "Merge insert result must not be null");
    return execute(result.transaction());
  }

  Dataset execute(Transaction transaction, boolean useDerivedAllocator) {
    Preconditions.checkNotNull(transaction, "Transaction must not be null");
    if (dataset != null) {
      try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
        Dataset result =
            nativeCommitToDataset(
                dataset,
                transaction,
                detached,
                enableV2ManifestPaths,
                writeParams,
                useStableRowIds,
                storageFormat,
                maxRetries,
                skipAutoCleanup,
                namespaceClient,
                tableId,
                namespaceClientManagedVersioning,
                commitTimeoutNanos,
                clusteringDefinitions,
                appendIdempotencyProperty,
                readSnapshot.map(ReadSnapshot::toJson));
        if (useDerivedAllocator) {
          result.initializeDerivedAllocator(dataset);
        } else {
          result.shareAllocator(dataset);
        }
        return result;
      }
    }
    if (uri != null) {
      Dataset result =
          nativeCommitToUri(
              uri,
              transaction,
              detached,
              enableV2ManifestPaths,
              namespaceClient,
              tableId,
              allocator,
              writeParams,
              useStableRowIds,
              storageFormat,
              maxRetries,
              skipAutoCleanup,
              namespaceClientManagedVersioning,
              commitTimeoutNanos,
              clusteringDefinitions,
              appendIdempotencyProperty,
              readSnapshot.map(ReadSnapshot::toJson));
      result.setAllocator(allocator);
      return result;
    }
    throw new IllegalStateException("CommitBuilder requires either a dataset or a URI");
  }

  private static native Dataset nativeCommitToDataset(
      Dataset dataset,
      Transaction transaction,
      boolean detached,
      boolean enableV2ManifestPaths,
      Map<String, String> writeParams,
      Boolean useStableRowIds,
      String storageFormat,
      int maxRetries,
      boolean skipAutoCleanup,
      Object namespace,
      Object tableId,
      boolean namespaceClientManagedVersioning,
      long commitTimeoutNanos,
      List<ClusteringDefinition> clusteringDefinitions,
      Optional<String> appendIdempotencyProperty,
      Optional<String> readSnapshotJson);

  private static native Dataset nativeCommitToUri(
      String uri,
      Transaction transaction,
      boolean detached,
      boolean enableV2ManifestPaths,
      Object namespace,
      Object tableId,
      Object allocator,
      Map<String, String> writeParams,
      Boolean useStableRowIds,
      String storageFormat,
      int maxRetries,
      boolean skipAutoCleanup,
      boolean namespaceClientManagedVersioning,
      long commitTimeoutNanos,
      List<ClusteringDefinition> clusteringDefinitions,
      Optional<String> appendIdempotencyProperty,
      Optional<String> readSnapshotJson);
}
