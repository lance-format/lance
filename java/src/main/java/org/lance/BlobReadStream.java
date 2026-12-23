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
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Streaming results from Lance's native batch blob reader.
 *
 * <p>Opening a stream throws {@link IllegalArgumentException} before payload I/O if a non-null
 * result exceeds {@link Integer#MAX_VALUE} bytes. Read larger blobs in smaller ranges. Each result
 * must also fit in the JVM heap.
 *
 * <p>Consume from one thread and close on task completion. Another thread may cancel a blocked
 * consumer. Already submitted backend I/O can continue after cancellation.
 *
 * <pre>{@code
 * try (BlobReadStream stream = BlobReads.readFiles(handles)) {
 *   BlobReadResult result;
 *   while ((result = stream.next()) != null) {
 *     byte[] bytes = result.getData(); // null and empty remain distinct
 *   }
 * }
 * }</pre>
 */
public final class BlobReadStream implements AutoCloseable {
  static {
    JniLoader.ensureLoaded();
  }

  @SuppressWarnings("FieldCanBeLocal")
  private long nativeReadStreamHandle;

  private final AtomicBoolean closed = new AtomicBoolean();

  BlobReadStream() {}

  /** Return the next request result, or null at end of stream. */
  public BlobReadResult next() throws IOException {
    if (closed.get()) {
      throw new IllegalStateException("Blob read stream is closed");
    }
    return nextNative();
  }

  /** Cancel pending consumption, including a consumer currently waiting on backend I/O. */
  public void cancel() throws IOException {
    if (!closed.get()) {
      cancelNative();
    }
  }

  /** Cancel pending consumption and release this stream; repeated closes are harmless. */
  @Override
  public void close() throws IOException {
    if (closed.compareAndSet(false, true)) {
      closeNative();
    }
  }

  private native BlobReadResult nextNative() throws IOException;

  private native void cancelNative() throws IOException;

  private native void closeNative() throws IOException;
}
