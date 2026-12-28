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
package org.lance.operation;

import org.lance.Utils;

import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.types.pojo.Schema;

import java.util.Objects;

/**
 * Schema related base operation.
 *
 * <p>For legacy datasets, each field is assigned a field id in the following order:
 *
 * <ol>
 *   <li>Parse from field metadata with key {@code lance:field_id}.
 *   <li>Otherwise, set field id from txn read version dataset's schema field (with the same name).
 *   <li>Otherwise, allocate based on the max field id of the dataset.
 * </ol>
 *
 * <p>Datasets use non-reusable field IDs only after explicit migration. On those datasets,
 * Overwrite assigns new IDs to every field, even if names and types are unchanged. Other operations
 * preserve existing field IDs unless they replace the field. New IDs are assigned by the dataset
 * allocator, and field mappings in newly written fragments are updated to match.
 */
public abstract class SchemaOperation implements Operation {
  private final Schema schema;
  private ArrowSchema cSchema;

  protected SchemaOperation(Schema schema) {
    this.schema = Objects.requireNonNull(schema, "schema must not be null");
  }

  public Schema schema() {
    return schema;
  }

  /**
   * Export the schema to rust jni.
   *
   * @param allocator the buffer allocator
   * @return the schema address
   */
  public synchronized long exportSchema(BufferAllocator allocator) {
    Objects.requireNonNull(allocator, "allocator must not be null");
    if (cSchema != null && cSchema.snapshot().release == 0) {
      cSchema.close();
      cSchema = null;
    }
    if (cSchema == null) {
      this.cSchema = Utils.toFfi(schema, allocator);
    }
    return cSchema.memoryAddress();
  }

  /** Free the exported schema. The next {@link #exportSchema} call exports it again. */
  public synchronized void release() {
    if (cSchema != null) {
      ArrowSchema exported = cSchema;
      cSchema = null;
      try {
        // Closing the struct does not free its content if no commit has taken it.
        if (exported.snapshot().release != 0) {
          exported.release();
        }
      } finally {
        exported.close();
      }
    }
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    SchemaOperation that = (SchemaOperation) o;
    return Objects.equals(schema, that.schema);
  }

  @Override
  public int hashCode() {
    return Objects.hash(schema);
  }
}
