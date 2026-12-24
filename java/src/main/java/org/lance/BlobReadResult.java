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

/** One request's materialized bytes from a {@link BlobReadStream}. */
public final class BlobReadResult {
  private final long requestIndex;
  private final byte[] data;

  BlobReadResult(long requestIndex, byte[] data) {
    this.requestIndex = requestIndex;
    this.data = data;
  }

  /** Original zero-based request index, including duplicate and null requests. */
  public long getRequestIndex() {
    return requestIndex;
  }

  /**
   * Return the consumer-owned byte array, or null for a SQL null blob. A non-null empty array is a
   * valid empty value or range. Java copies are outside the native I/O budget.
   */
  public byte[] getData() {
    return data;
  }
}
