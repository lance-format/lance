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
package org.lance.merge;

import org.lance.Dataset;
import org.lance.Transaction;

import com.google.common.base.MoreObjects;
import org.apache.arrow.c.ArrowArrayStream;

/**
 * Prepared result of {@link Dataset#mergeInsertUncommitted(MergeInsertParams, ArrowArrayStream)}.
 *
 * <p>Closing this result releases the transaction's resources. The caller retains ownership of the
 * source dataset.
 */
public final class UncommittedMergeInsertResult implements AutoCloseable {
  private final Dataset dataset;
  private final Transaction transaction;
  private final MergeInsertStats stats;

  private UncommittedMergeInsertResult(
      Dataset dataset, Transaction transaction, MergeInsertStats stats) {
    this.dataset = dataset;
    this.transaction = transaction;
    this.stats = stats;
  }

  /** The dataset snapshot used to prepare the merge insert. */
  public Dataset dataset() {
    return dataset;
  }

  public Dataset getDataset() {
    return dataset;
  }

  /** The prepared transaction, with the row information needed for conflict resolution. */
  public Transaction transaction() {
    return transaction;
  }

  public Transaction getTransaction() {
    return transaction;
  }

  /** Statistics for merge insert preparation. */
  public MergeInsertStats stats() {
    return stats;
  }

  public MergeInsertStats getStats() {
    return stats;
  }

  @Override
  public void close() {
    transaction.close();
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("dataset", dataset)
        .add("transaction", transaction)
        .add("stats", stats)
        .toString();
  }
}
