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

import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.CDataDictionaryProvider;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.ArrowBuf;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.VectorLoader;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.VectorUnloader;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.ipc.message.ArrowRecordBatch;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.DictionaryUtility;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

/** Utility. */
public class Utils {

  /**
   * Import an Arrow C Data schema as a standalone schema in Arrow message format.
   *
   * <p>For dictionary columns, {@code field.getType()} describes the values and {@code
   * field.getDictionary().getIndexType()} describes the indices.
   *
   * <pre>{@code
   * Schema schema = Utils.fromFfi(ffiSchema, allocator);
   * }</pre>
   *
   * @param ffiSchema C Data schema consumed by this call
   * @param allocator buffer allocator used during import
   * @return the standalone schema
   */
  public static Schema fromFfi(ArrowSchema ffiSchema, BufferAllocator allocator) {
    try (CDataDictionaryProvider dictionaries = new CDataDictionaryProvider()) {
      Schema memorySchema = Data.importSchema(allocator, ffiSchema, dictionaries);
      return toMessageSchema(memorySchema, dictionaries);
    }
  }

  private static Schema toMessageSchema(Schema memorySchema, DictionaryProvider dictionaries) {
    if (dictionaries.getDictionaryIds().isEmpty()) {
      return memorySchema;
    }

    // In memory, dictionary fields expose indices. Keep the value types before the provider closes.
    Set<Long> dictionaryIds = new HashSet<>();
    List<Field> fields = new ArrayList<>(memorySchema.getFields().size());
    for (Field field : memorySchema.getFields()) {
      fields.add(DictionaryUtility.toMessageFormat(field, dictionaries, dictionaryIds));
    }
    return new Schema(fields, memorySchema.getCustomMetadata());
  }

  /**
   * Export a standalone schema for JNI. Dictionary fields must use Arrow message format, as
   * returned by {@link Dataset#getSchema()}. The C Data schema only needs the dictionary value
   * types, so no batch data is required.
   *
   * @param schema schema in Arrow message format
   * @param allocator buffer allocator
   * @return the C Data schema to pass to the native consumer
   */
  public static ArrowSchema toFfi(Schema schema, BufferAllocator allocator) {
    // Arrow checks for dictionary encodings recursively, which works in both directions.
    if (schema.getFields().stream().noneMatch(DictionaryUtility::needConvertToMessageFormat)) {
      return exportSchema(schema, allocator, null);
    }
    return exportSchemaWithDictionaries(schema, allocator);
  }

  private static ArrowSchema exportSchemaWithDictionaries(
      Schema schema, BufferAllocator allocator) {
    validateDictionaryTypes(schema.getFields(), new HashMap<>());

    // C Data uses the index type on each field and a separate schema for its dictionary.
    Map<Long, Dictionary> dictionaries = new HashMap<>();
    try {
      List<Field> fields = new ArrayList<>(schema.getFields().size());
      for (Field field : schema.getFields()) {
        fields.add(DictionaryUtility.toMemoryFormat(field, allocator, dictionaries));
      }
      DictionaryProvider provider =
          new DictionaryProvider.MapDictionaryProvider(
              dictionaries.values().toArray(new Dictionary[0]));
      return exportSchema(new Schema(fields, schema.getCustomMetadata()), allocator, provider);
    } finally {
      dictionaries.values().forEach(dictionary -> dictionary.getVector().close());
    }
  }

  // Arrow's toMemoryFormat reuses the first value vector for each ID without checking its type.
  private static void validateDictionaryTypes(List<Field> fields, Map<Long, Field> byId) {
    for (Field field : fields) {
      if (field.getDictionary() != null) {
        long id = field.getDictionary().getId();
        Field previous = byId.putIfAbsent(id, field);
        if (previous != null
            && (!previous.getType().equals(field.getType())
                || !previous.getChildren().equals(field.getChildren()))) {
          throw new IllegalArgumentException(
              "Conflicting value types for dictionary ID "
                  + id
                  + ": "
                  + previous
                  + " and "
                  + field);
        }
      }
      validateDictionaryTypes(field.getChildren(), byId);
    }
  }

  private static ArrowSchema exportSchema(
      Schema schema, BufferAllocator allocator, DictionaryProvider provider) {
    ArrowSchema arrowSchema = ArrowSchema.allocateNew(allocator);
    try {
      Data.exportSchema(allocator, schema, provider, arrowSchema);
      return arrowSchema;
    } catch (RuntimeException | Error e) {
      // A child can fail to export after Arrow installs the parent's release callback.
      try (ArrowSchema failed = arrowSchema) {
        if (failed.snapshot().release != 0) {
          failed.release();
        }
      }
      throw e;
    }
  }

  /**
   * Return the root allocator of {@code root}'s first allocated vector, or {@code fallback}. The
   * root allocator avoids charging the export to a child allocator with a tight limit.
   */
  public static BufferAllocator resolveExportAllocator(
      VectorSchemaRoot root, BufferAllocator fallback) {
    if (root != null) {
      for (FieldVector vector : root.getFieldVectors()) {
        if (vector.getAllocator() != null) {
          return vector.getAllocator().getRoot();
        }
      }
    }
    return fallback;
  }

  /**
   * Return {@code batch} if its allocated vectors share {@code allocator}'s root, or a copy on
   * {@code allocator} that the caller must close.
   */
  public static VectorSchemaRoot inAllocatorTree(
      VectorSchemaRoot batch, BufferAllocator allocator) {
    for (FieldVector vector : batch.getFieldVectors()) {
      BufferAllocator vectorAllocator = vector.getAllocator();
      if (vectorAllocator != null && vectorAllocator.getRoot() != allocator.getRoot()) {
        return copyToAllocator(batch, allocator);
      }
    }
    return batch;
  }

  // Copy via VectorUnloader/VectorLoader instead of VectorSchemaRootAppender because Arrow 18.3's
  // VectorAppender crashes on LargeListVector (ClassCastException) used by aggregate states.
  private static VectorSchemaRoot copyToAllocator(
      VectorSchemaRoot batch, BufferAllocator allocator) {
    VectorSchemaRoot copy = VectorSchemaRoot.create(batch.getSchema(), allocator);
    List<ArrowBuf> copied = new ArrayList<>();
    try (ArrowRecordBatch src = new VectorUnloader(batch).getRecordBatch()) {
      for (ArrowBuf buf : src.getBuffers()) {
        long size = buf.readableBytes();
        ArrowBuf dst = size == 0 ? allocator.getEmpty() : allocator.buffer(size);
        copied.add(dst);
        if (size > 0) {
          dst.setBytes(0, buf, buf.readerIndex(), size);
          dst.writerIndex(size);
        }
      }
      try (ArrowRecordBatch dst =
          new ArrowRecordBatch(
              src.getLength(),
              src.getNodes(),
              copied,
              src.getBodyCompression(),
              src.getVariadicBufferCounts(),
              true,
              false)) {
        copied = null;
        new VectorLoader(copy).load(dst);
        return copy;
      }
    } catch (Throwable t) {
      if (copied != null) {
        copied.forEach(ArrowBuf::close);
      }
      copy.close();
      throw t;
    }
  }

  /**
   * Convert optional array to optional list for JNI processing.
   *
   * @param optionalArray Optional array
   * @return Optional list
   */
  public static Optional<List<String>> convert(Optional<String[]> optionalArray) {
    return optionalArray.map(Arrays::asList);
  }
}
