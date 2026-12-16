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
package org.lance.schema;

import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.CDataDictionaryProvider;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.util.VectorSchemaRootAppender;

/** Called from native code to run a {@link BatchUdf} over Arrow C Data batches. */
public final class BatchUdfBridge {
  private final BatchUdf udf;
  private final BufferAllocator allocator;

  public BatchUdfBridge(BatchUdf udf, BufferAllocator allocator) {
    this.udf = Preconditions.checkNotNull(udf, "udf cannot be null");
    this.allocator = allocator;
  }

  // Invoked by JNI: imports the input batch, runs the UDF, exports the result.
  @SuppressWarnings("unused")
  void apply(long inArray, long inSchema, long outArray, long outSchema) {
    try (CDataDictionaryProvider dictionaries = new CDataDictionaryProvider();
        VectorSchemaRoot input =
            Data.importVectorSchemaRoot(
                allocator, ArrowArray.wrap(inArray), ArrowSchema.wrap(inSchema), dictionaries)) {
      try (VectorSchemaRoot output = udf.apply(input)) {
        Preconditions.checkNotNull(output, "UDF returned null");
        Preconditions.checkArgument(
            output.getRowCount() == input.getRowCount(),
            "UDF returned %s rows for %s input rows",
            output.getRowCount(),
            input.getRowCount());
        VectorSchemaRoot exportable = inAllocatorTree(output);
        try {
          Data.exportVectorSchemaRoot(
              allocator, exportable, null, ArrowArray.wrap(outArray), ArrowSchema.wrap(outSchema));
        } finally {
          if (exportable != output) {
            exportable.close();
          }
        }
      }
    }
  }

  /**
   * Export retains buffers in this allocator, which fails for a UDF output built with an allocator
   * from another root, so such output is copied.
   *
   * @return {@code output} itself, or a copy that the caller must close
   */
  private VectorSchemaRoot inAllocatorTree(VectorSchemaRoot output) {
    for (FieldVector vector : output.getFieldVectors()) {
      if (vector.getAllocator().getRoot() != allocator.getRoot()) {
        VectorSchemaRoot copy = VectorSchemaRoot.create(output.getSchema(), allocator);
        try {
          VectorSchemaRootAppender.append(copy, output);
        } catch (RuntimeException e) {
          copy.close();
          throw e;
        }
        return copy;
      }
    }
    return output;
  }
}
