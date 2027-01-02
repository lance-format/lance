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

import java.io.IOException;
import java.util.Objects;

/**
 * A native failure encountered while reading a scan batch.
 *
 * <p>The code preserves the Lance error category independently of Arrow C stream errno values.
 * Existing {@link IOException} handlers continue to catch these failures, and the cause retains
 * Arrow's original exception.
 *
 * <pre>{@code
 * try {
 *   reader.loadNextBatch();
 * } catch (LanceScanException e) {
 *   if (e.getErrorCode() == LanceScanException.ErrorCode.EXECUTION) {
 *     // Revise the query before retrying.
 *   }
 * }
 * }</pre>
 */
public class LanceScanException extends IOException {
  /** Native Lance error categories. Codes are independent of enum ordinals and platform errno. */
  public enum ErrorCode {
    /** The request contains invalid input. */
    INVALID_INPUT,
    /** The target dataset already exists. */
    DATASET_ALREADY_EXISTS,
    /** The supplied data does not match the dataset schema. */
    SCHEMA_MISMATCH,
    /** The requested dataset does not exist. */
    DATASET_NOT_FOUND,
    /** A stored file is corrupt. */
    CORRUPT_FILE,
    /** The requested operation is unsupported. */
    NOT_SUPPORTED,
    /** A commit conflicts with another transaction. */
    COMMIT_CONFLICT,
    /** The transaction is incompatible with the current dataset. */
    INCOMPATIBLE_TRANSACTION,
    /** A commit conflict may be retried. */
    RETRYABLE_COMMIT_CONFLICT,
    /** Concurrent writes exceeded the retry budget. */
    TOO_MUCH_WRITE_CONTENTION,
    /** An operation timed out. */
    TIMEOUT,
    /** Lance encountered an internal failure. */
    INTERNAL,
    /** A prerequisite task failed. */
    PREREQUISITE_FAILED,
    /** The operation could not be processed. */
    UNPROCESSABLE,
    /** An Arrow operation failed. */
    ARROW,
    /** A schema operation failed. */
    SCHEMA,
    /** A requested resource was not found. */
    NOT_FOUND,
    /** A storage or I/O operation failed. */
    IO,
    /** An index operation failed. */
    INDEX,
    /** The requested index does not exist. */
    INDEX_NOT_FOUND,
    /** The table location is invalid. */
    INVALID_TABLE_LOCATION,
    /** The stream stopped early. */
    STOP,
    /** An external operation failed through a Lance wrapper. */
    WRAPPED,
    /** A legacy error retained its message without its original category. */
    CLONED,
    /** Query execution failed. */
    EXECUTION,
    /** A dataset reference is invalid. */
    INVALID_REF,
    /** A dataset reference conflicts with another update. */
    REF_CONFLICT,
    /** A dataset reference does not exist. */
    REF_NOT_FOUND,
    /** Dataset cleanup failed. */
    CLEANUP,
    /** A requested version does not exist. */
    VERSION_NOT_FOUND,
    /** A format version is incompatible. */
    VERSION_CONFLICT,
    /** A namespace operation failed. */
    NAMESPACE,
    /** An external operation failed. */
    EXTERNAL,
    /** A requested field does not exist. */
    FIELD_NOT_FOUND,
    /** The spill disk usage limit was exceeded. */
    DISK_CAP_EXCEEDED,
    /** The writer has been fenced. */
    FENCED,
    /** The writer refused a write because of memory pressure. */
    BACKPRESSURE,
    /** The memory WAL is stale. */
    STALE_MEM_WAL
  }

  private final ErrorCode errorCode;

  /**
   * Creates a batch read failure with its native category and original Arrow exception.
   *
   * @param errorCode native Lance error category
   * @param cause original Arrow stream failure
   */
  public LanceScanException(ErrorCode errorCode, IOException cause) {
    super(cause.getMessage(), cause);
    this.errorCode = Objects.requireNonNull(errorCode, "errorCode");
  }

  /**
   * @return the native Lance error category, including through shared native error wrappers
   */
  public ErrorCode getErrorCode() {
    return errorCode;
  }
}
