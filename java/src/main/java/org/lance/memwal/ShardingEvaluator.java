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
package org.lance.memwal;

import org.lance.JniLoader;
import org.lance.Utils;
import org.lance.schema.LanceField;
import org.lance.schema.LanceSchema;

import org.apache.arrow.c.ArrowArray;
import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Evaluates MemWAL sharding specs against Arrow record batches. */
public final class ShardingEvaluator {
  static {
    JniLoader.ensureLoaded();
  }

  private ShardingEvaluator() {}

  /**
   * Evaluate {@code spec} against {@code root}.
   *
   * @param allocator allocator used for Arrow C data interface structs
   * @param root input record batch
   * @param spec MemWAL sharding spec to evaluate
   * @param schema Lance table schema used to resolve spec source field IDs to input field paths
   * @return an Arrow reader containing one result batch with the derived sharding fields
   */
  public static ArrowReader evaluate(
      BufferAllocator allocator, VectorSchemaRoot root, ShardingSpec spec, LanceSchema schema) {
    Preconditions.checkNotNull(spec, "spec must not be null");
    Preconditions.checkNotNull(schema, "schema must not be null");
    return evaluate(allocator, root, spec, sourcePaths(spec, schema));
  }

  /** Evaluate {@code spec} against {@code root} when the spec embeds enough column information. */
  public static ArrowReader evaluate(
      BufferAllocator allocator, VectorSchemaRoot root, ShardingSpec spec) {
    Preconditions.checkNotNull(spec, "spec must not be null");
    return evaluate(allocator, root, spec, Collections.emptyMap());
  }

  private static ArrowReader evaluate(
      BufferAllocator allocator,
      VectorSchemaRoot root,
      ShardingSpec spec,
      Map<Integer, List<String>> sourcePaths) {
    Preconditions.checkNotNull(allocator, "allocator must not be null");
    Preconditions.checkNotNull(root, "root must not be null");

    VectorSchemaRoot input = Utils.inAllocatorTree(root, allocator);
    try (ArrowSchema arrowSchema = ArrowSchema.allocateNew(allocator);
        ArrowArray arrowArray = ArrowArray.allocateNew(allocator);
        ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
      try {
        Data.exportVectorSchemaRoot(allocator, input, null, arrowArray, arrowSchema);
        nativeEvaluate(
            arrowArray.memoryAddress(),
            arrowSchema.memoryAddress(),
            spec,
            sourcePaths,
            stream.memoryAddress());
      } finally {
        if (arrowArray.snapshot().release != 0) {
          arrowArray.release();
        }
        if (arrowSchema.snapshot().release != 0) {
          arrowSchema.release();
        }
      }
      return Data.importArrayStream(allocator, stream);
    } finally {
      if (input != root) {
        input.close();
      }
    }
  }

  private static Map<Integer, List<String>> sourcePaths(ShardingSpec spec, LanceSchema schema) {
    int[] ids = sortedSourceIds(spec);
    if (ids.length == 0) {
      return Collections.emptyMap();
    }
    Map<Integer, List<String>> paths = new HashMap<>();
    collectPaths(schema.fields(), ids, new ArrayList<>(), paths);
    return paths;
  }

  // Binary search avoids boxing every field ID while walking a wide schema.
  private static int[] sortedSourceIds(ShardingSpec spec) {
    int count = 0;
    for (ShardingField field : spec.fields()) {
      count += field.sourceIds().size();
    }
    int[] ids = new int[count];
    int index = 0;
    for (ShardingField field : spec.fields()) {
      for (int id : field.sourceIds()) {
        ids[index++] = id;
      }
    }
    Arrays.sort(ids);

    // Multiple transforms can share a source. Count it once for early termination.
    int unique = 0;
    for (int id : ids) {
      if (unique == 0 || ids[unique - 1] != id) {
        ids[unique++] = id;
      }
    }
    return unique == ids.length ? ids : Arrays.copyOf(ids, unique);
  }

  private static boolean collectPaths(
      List<LanceField> fields, int[] ids, List<String> parents, Map<Integer, List<String>> paths) {
    for (LanceField field : fields) {
      if (Arrays.binarySearch(ids, field.getId()) >= 0) {
        if (parents.isEmpty()) {
          paths.put(field.getId(), List.of(field.getName()));
        } else {
          parents.add(field.getName());
          paths.put(field.getId(), List.copyOf(parents));
          parents.remove(parents.size() - 1);
        }
        if (paths.size() == ids.length) {
          return true;
        }
      }
      if (!field.getChildren().isEmpty()) {
        parents.add(field.getName());
        if (collectPaths(field.getChildren(), ids, parents, paths)) {
          return true;
        }
        parents.remove(parents.size() - 1);
      }
    }
    return false;
  }

  private static native void nativeEvaluate(
      long arrowArrayAddress,
      long arrowSchemaAddress,
      ShardingSpec spec,
      Map<Integer, List<String>> sourcePaths,
      long streamAddress);
}
