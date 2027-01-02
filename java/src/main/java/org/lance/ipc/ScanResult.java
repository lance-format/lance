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
package org.lance.ipc;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.io.IOException;

/**
 * A single scan's Arrow reader and final count. Close this result before the dataset's allocator.
 * Each call to {@link LanceScanner#scanBatchesWithTotalHits()} opens an independent result.
 *
 * <pre>{@code
 * try (ScanResult result = scanner.scanBatchesWithTotalHits()) {
 *   ArrowReader reader = result.getReader();
 *   while (reader.loadNextBatch()) {
 *     consume(reader.getVectorSchemaRoot());
 *   }
 *   long count = result.getTotalHits().getValue();
 * }
 * }</pre>
 */
public final class ScanResult implements AutoCloseable {
  private final ArrowReader reader;
  private long nativeMetadataHandle;

  // LanceScanner holds its read lock until the execution owns the stream.
  ScanResult(LanceScanner scanner, long upTo) throws IOException {
    try (ArrowArrayStream stream = ArrowArrayStream.allocateNew(scanner.allocator)) {
      nativeOpen(scanner, stream.memoryAddress(), upTo);
      reader = LanceScanner.importStream(scanner.allocator, stream);
    } catch (IOException | RuntimeException | Error e) {
      if (nativeMetadataHandle != 0) {
        nativeClose();
      }
      throw e;
    }
  }

  /**
   * Returns the same reader on each call. This result owns the reader. Do not read from it
   * concurrently or while closing this result.
   */
  public synchronized ArrowReader getReader() {
    Preconditions.checkState(nativeMetadataHandle != 0, "Scan result is closed");
    return reader;
  }

  /**
   * Returns the count before offset and limit after {@link ArrowReader#loadNextBatch()} has
   * returned false. Read to the end even for an empty page or a zero limit. This method never
   * drains the reader.
   *
   * @throws IllegalStateException if the stream is incomplete, cancelled, failed, or closed
   */
  public synchronized TotalHits getTotalHits() {
    Preconditions.checkState(nativeMetadataHandle != 0, "Scan result is closed");
    return nativeGetTotalHits();
  }

  /** Releases the reader and metadata. Closing early cancels remaining work. */
  @Override
  public synchronized void close() throws IOException {
    if (nativeMetadataHandle != 0) {
      try {
        reader.close();
      } finally {
        nativeClose();
      }
    }
  }

  private native void nativeOpen(LanceScanner scanner, long streamAddress, long upTo)
      throws IOException;

  private native TotalHits nativeGetTotalHits();

  private native void nativeClose();
}
