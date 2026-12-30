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

import org.lance.LanceScanException;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.IOException;
import java.util.Map;
import java.util.Set;

/** Keeps the native category alongside the Arrow reader that owns the stream. */
final class ScanBatchReader extends ArrowReader {
  private final ArrowReader source;
  private final String[] errorCode;

  ScanBatchReader(BufferAllocator allocator, ArrowReader source, String[] errorCode) {
    super(allocator);
    this.source = source;
    this.errorCode = errorCode;
  }

  @Override
  public boolean loadNextBatch() throws IOException {
    errorCode[0] = null;
    try {
      return source.loadNextBatch();
    } catch (IOException error) {
      if (errorCode[0] != null) {
        throw new LanceScanException(LanceScanException.ErrorCode.valueOf(errorCode[0]), error);
      }
      throw error;
    }
  }

  @Override
  public VectorSchemaRoot getVectorSchemaRoot() throws IOException {
    return source.getVectorSchemaRoot();
  }

  @Override
  protected Schema readSchema() throws IOException {
    return source.getVectorSchemaRoot().getSchema();
  }

  @Override
  public Dictionary lookup(long id) {
    return source.lookup(id);
  }

  @Override
  public Map<Long, Dictionary> getDictionaryVectors() throws IOException {
    return source.getDictionaryVectors();
  }

  @Override
  public Set<Long> getDictionaryIds() {
    return source.getDictionaryIds();
  }

  @Override
  public long bytesRead() {
    return source.bytesRead();
  }

  @Override
  public void close(boolean closeReadSource) throws IOException {
    source.close(closeReadSource);
  }

  @Override
  protected void closeReadSource() throws IOException {
    source.close();
  }
}
