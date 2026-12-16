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
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.dictionary.Dictionary;
import org.apache.arrow.vector.dictionary.DictionaryProvider;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.junit.jupiter.api.Test;

import java.nio.charset.StandardCharsets;
import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;

class BatchUdfBridgeTest {
  private static final ArrowType.Int INT32 = new ArrowType.Int(32, true);

  @Test
  void acceptsDictionaryEncodedInput() {
    try (RootAllocator allocator = new RootAllocator()) {
      DictionaryEncoding encoding = new DictionaryEncoding(1L, false, INT32);
      try (VarCharVector values = new VarCharVector("values", allocator);
          IntVector ids = new IntVector("id", allocator);
          IntVector codes = new IntVector("c", new FieldType(true, INT32, encoding), allocator)) {
        values.allocateNew();
        values.setSafe(0, "x".getBytes(StandardCharsets.UTF_8));
        values.setSafe(1, "y".getBytes(StandardCharsets.UTF_8));
        values.setValueCount(2);
        ids.allocateNew(3);
        codes.allocateNew(3);
        for (int i = 0; i < 3; i++) {
          ids.setSafe(i, i + 10);
          codes.setSafe(i, i % 2);
        }
        ids.setValueCount(3);
        codes.setValueCount(3);
        DictionaryProvider.MapDictionaryProvider provider =
            new DictionaryProvider.MapDictionaryProvider();
        provider.put(new Dictionary(values, encoding));

        try (VectorSchemaRoot input =
            new VectorSchemaRoot(Arrays.<FieldVector>asList(ids, codes))) {
          VectorSchemaRoot result =
              apply(allocator, allocator, input, provider, root -> copyIds(root, allocator));
          try (result) {
            IntVector copy = (IntVector) result.getVector("id");
            assertEquals(3, result.getRowCount());
            assertEquals(12, copy.get(2));
          }
        }
      }
    }
  }

  @Test
  void acceptsOutputFromAnotherAllocator() {
    try (RootAllocator bridgeAllocator = new RootAllocator();
        RootAllocator udfAllocator = new RootAllocator()) {
      try (IntVector ids = new IntVector("id", bridgeAllocator)) {
        ids.allocateNew(2);
        ids.setSafe(0, 5);
        ids.setSafe(1, 6);
        ids.setValueCount(2);
        try (VectorSchemaRoot input = new VectorSchemaRoot(Arrays.<FieldVector>asList(ids))) {
          VectorSchemaRoot result =
              apply(
                  bridgeAllocator,
                  bridgeAllocator,
                  input,
                  null,
                  root -> copyIds(root, udfAllocator));
          try (result) {
            assertEquals(6, ((IntVector) result.getVector("id")).get(1));
          }
        }
      }
    }
  }

  private static VectorSchemaRoot copyIds(VectorSchemaRoot input, RootAllocator allocator) {
    IntVector source = (IntVector) input.getVector("id");
    IntVector copy = new IntVector("id", allocator);
    copy.allocateNew(input.getRowCount());
    for (int i = 0; i < input.getRowCount(); i++) {
      copy.setSafe(i, source.get(i));
    }
    copy.setValueCount(input.getRowCount());
    VectorSchemaRoot output = new VectorSchemaRoot(Arrays.<FieldVector>asList(copy));
    output.setRowCount(input.getRowCount());
    return output;
  }

  /** Runs the bridge over a batch exported through the C data interface, as native code does. */
  private static VectorSchemaRoot apply(
      RootAllocator bridgeAllocator,
      RootAllocator importAllocator,
      VectorSchemaRoot input,
      DictionaryProvider provider,
      BatchUdf udf) {
    try (ArrowArray inArray = ArrowArray.allocateNew(bridgeAllocator);
        ArrowSchema inSchema = ArrowSchema.allocateNew(bridgeAllocator);
        ArrowArray outArray = ArrowArray.allocateNew(bridgeAllocator);
        ArrowSchema outSchema = ArrowSchema.allocateNew(bridgeAllocator)) {
      Data.exportVectorSchemaRoot(bridgeAllocator, input, provider, inArray, inSchema);
      new BatchUdfBridge(udf, bridgeAllocator)
          .apply(
              inArray.memoryAddress(),
              inSchema.memoryAddress(),
              outArray.memoryAddress(),
              outSchema.memoryAddress());
      return Data.importVectorSchemaRoot(importAllocator, outArray, outSchema, null);
    }
  }
}
