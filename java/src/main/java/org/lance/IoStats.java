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

/**
 * I/O counted against the object stores a dataset reads and writes.
 *
 * <p>The counts cover the dataset's primary store and the base stores already opened through the
 * dataset handle. A store shared with other handles counts their activity too.
 */
public class IoStats {
  private final long readIops;
  private final long readBytes;
  private final long writeIops;
  private final long writtenBytes;

  /**
   * Constructs I/O statistics. Instances are created by the native layer.
   *
   * @param readIops number of read operations
   * @param readBytes number of bytes read
   * @param writeIops number of write operations
   * @param writtenBytes number of bytes written
   */
  public IoStats(long readIops, long readBytes, long writeIops, long writtenBytes) {
    this.readIops = readIops;
    this.readBytes = readBytes;
    this.writeIops = writeIops;
    this.writtenBytes = writtenBytes;
  }

  /** Returns the number of read operations. */
  public long getReadIops() {
    return readIops;
  }

  /** Returns the number of bytes read. */
  public long getReadBytes() {
    return readBytes;
  }

  /** Returns the number of write operations. */
  public long getWriteIops() {
    return writeIops;
  }

  /** Returns the number of bytes written. */
  public long getWrittenBytes() {
    return writtenBytes;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("readIops", readIops)
        .add("readBytes", readBytes)
        .add("writeIops", writeIops)
        .add("writtenBytes", writtenBytes)
        .toString();
  }
}
