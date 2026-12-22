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
package org.lance.namespace;

import org.lance.Dataset;
import org.lance.namespace.model.CreateTableRequest;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;

import java.io.ByteArrayOutputStream;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Opens and commits to a table whose versions are managed by a namespace implemented in Java.
 *
 * <p>Runs in the forked JVM of {@code org.lance.ClassloaderBugBootstrap}, where the system class
 * loader cannot see the Lance classes or Jackson.
 */
public class NamespaceClassloaderHelper {

  public static void run(String tempDir) throws Exception {
    Map<String, String> properties = new HashMap<>();
    properties.put("root", tempDir);
    properties.put("table_version_tracking_enabled", "true");
    properties.put("manifest_enabled", "true");
    List<String> tableId = Collections.singletonList("numbers");

    try (BufferAllocator allocator = new RootAllocator();
        DirectoryNamespace inner = new DirectoryNamespace()) {
      inner.initialize(properties, allocator);
      inner.createTable(new CreateTableRequest().id(tableId), threeRows(allocator));

      try (Dataset dataset =
          Dataset.open()
              .allocator(allocator)
              .namespaceClient(new CustomNamespace(inner))
              .tableId(tableId)
              .build()) {
        check(3L, dataset.countRows());
        dataset.updateConfig(Collections.singletonMap("owner", "java"));
      }

      // The native namespace does not call back into Java, so it checks the commit independently.
      try (Dataset dataset =
          Dataset.open().allocator(allocator).namespaceClient(inner).tableId(tableId).build()) {
        check(2L, dataset.version());
        check("java", dataset.getConfig().get("owner"));
      }
    }

    // Signal success to the parent process
    System.out.println("SUCCESS");
  }

  private static byte[] threeRows(BufferAllocator allocator) throws Exception {
    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    ByteArrayOutputStream out = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      IntVector ids = (IntVector) root.getVector("id");
      ids.allocateNew(3);
      for (int i = 0; i < 3; i++) {
        ids.set(i, i);
      }
      root.setRowCount(3);
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.writeBatch();
      }
    }
    return out.toByteArray();
  }

  private static void check(Object expected, Object actual) {
    if (!expected.equals(actual)) {
      throw new AssertionError("Expected " + expected + " but got " + actual);
    }
  }
}
