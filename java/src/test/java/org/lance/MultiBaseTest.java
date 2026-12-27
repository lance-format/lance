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

import org.lance.fragment.DataFile;
import org.lance.index.Index;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.namespace.DirectoryNamespace;
import org.lance.operation.Append;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class MultiBaseTest {
  private BufferAllocator allocator;
  @TempDir private Path tempDir;
  private String primary;
  private String base1;
  private String base2;

  @BeforeEach
  public void setup() throws Exception {
    allocator = new RootAllocator(Long.MAX_VALUE);
    Path primaryPath = tempDir.resolve("primary");
    Files.createDirectories(primaryPath);
    primary = primaryPath.toString();
    Path base1Path = tempDir.resolve("base1");
    Files.createDirectories(base1Path);
    base1 = base1Path.toString();
    Path base2Path = tempDir.resolve("base2");
    Files.createDirectories(base2Path);
    base2 = base2Path.toString();
  }

  @AfterEach
  public void teardown() throws Exception {
    if (allocator != null) {
      allocator.close();
    }
  }

  private ArrowStreamReader makeReader(int startId, int count) throws Exception {
    List<Field> fields =
        Arrays.asList(
            new Field("id", FieldType.notNullable(new ArrowType.Int(32, true)), null),
            new Field("value", FieldType.nullable(new ArrowType.Utf8()), null));

    Schema schema = new Schema(fields);

    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      IntVector idVec = (IntVector) root.getVector("id");
      idVec.allocateNew(count);
      VarCharVector valVec = (VarCharVector) root.getVector("value");
      valVec.allocateNew();
      for (int i = 0; i < count; i++) {
        int id = startId + i;
        idVec.setSafe(i, id);
        byte[] b = ("val_" + id).getBytes();
        valVec.setSafe(i, b, 0, b.length);
      }
      root.setRowCount(count);

      ByteArrayOutputStream out = new ByteArrayOutputStream();
      try (ArrowStreamWriter writer = new ArrowStreamWriter(root, null, out)) {
        writer.start();
        writer.writeBatch();
        writer.end();
      }
      return new ArrowStreamReader(new ByteArrayInputStream(out.toByteArray()), allocator);
    }
  }

  private VectorSchemaRoot makeRoot(int startId, int count) {
    List<Field> fields =
        Arrays.asList(
            new Field("id", FieldType.notNullable(new ArrowType.Int(32, true)), null),
            new Field("value", FieldType.nullable(new ArrowType.Utf8()), null));
    Schema schema = new Schema(fields);
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    IntVector idVec = (IntVector) root.getVector("id");
    idVec.allocateNew(count);
    VarCharVector valVec = (VarCharVector) root.getVector("value");
    valVec.allocateNew();
    for (int i = 0; i < count; i++) {
      int id = startId + i;
      idVec.setSafe(i, id);
      byte[] b = ("val_" + id).getBytes();
      valVec.setSafe(i, b, 0, b.length);
    }
    root.setRowCount(count);
    return root;
  }

  private boolean hasLanceFile(String basePath) throws Exception {
    try (Stream<Path> paths = Files.walk(Path.of(basePath))) {
      return paths.anyMatch(path -> path.toString().endsWith(".lance"));
    }
  }

  private Set<Integer> baseIds(Dataset dataset) {
    return dataset.getFragments().stream()
        .flatMap(f -> f.metadata().getFiles().stream())
        .map(DataFile::getBaseId)
        .filter(Optional::isPresent)
        .map(Optional::get)
        .collect(Collectors.toSet());
  }

  private Set<Integer> baseIds(List<FragmentMetadata> fragments) {
    return fragments.stream()
        .flatMap(fragment -> fragment.getFiles().stream())
        .map(DataFile::getBaseId)
        .filter(Optional::isPresent)
        .map(Optional::get)
        .collect(Collectors.toSet());
  }

  @Test
  public void testCreateMode() throws Exception {
    ArrowStreamReader reader = makeReader(0, 500);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, false),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(reader)
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .initialBases(bases)
            .targetBases(Arrays.asList("base2"))
            .maxRowsPerFile(100)
            .execute();

    assertNotNull(ds);
    assertEquals(primary, ds.uri());
    assertTrue(ds.uuid().isEmpty());
    assertEquals(500, ds.countRows());
    assertEquals(2, ds.getBasePaths().size());
    assertEquals(
        Arrays.asList("base1", "base2"),
        ds.getBasePaths().stream()
            .map(base -> base.getName().orElseThrow(AssertionError::new))
            .sorted()
            .collect(Collectors.toList()));
  }

  @Test
  public void testAppendMode() throws Exception {
    ArrowStreamReader initReader = makeReader(0, 300);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, false),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset base =
        Dataset.write()
            .allocator(allocator)
            .reader(initReader)
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .enableTableUUID(true)
            .initialBases(bases)
            .targetBases(Arrays.asList("base1"))
            .maxRowsPerFile(100)
            .execute();

    ArrowStreamReader appendReader = makeReader(300, 100);
    Dataset appended =
        Dataset.write()
            .allocator(allocator)
            .reader(appendReader)
            .uri(base.uri())
            .mode(WriteParams.WriteMode.APPEND)
            .targetBases(Arrays.asList("base2"))
            .maxRowsPerFile(50)
            .execute();

    assertEquals(400, appended.countRows());
    assertTrue(base.uuid().isPresent());
    assertEquals(base.uuid(), appended.uuid());
  }

  @Test
  public void testAddBases() throws Exception {
    try (Dataset created =
        Dataset.write()
            .allocator(allocator)
            .reader(makeReader(0, 100))
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .initialBases(Arrays.asList(new BasePath(0, Optional.of("base1"), base1, false)))
            .targetBases(Arrays.asList("base1"))
            .maxRowsPerFile(100)
            .execute()) {
      assertEquals(1, created.getBasePaths().size());
      long versionBefore = created.version();
      Map<String, String> properties = Map.of("source", "archive");
      created.addBases(
          Arrays.asList(new BasePath(0, Optional.of("base2"), base2, false)), properties);

      assertEquals(versionBefore + 1, created.version());
      try (Transaction written = created.readTransaction().orElseThrow()) {
        assertEquals(properties, written.transactionProperties().orElseThrow());
      }
      assertEquals(
          Arrays.asList("base1", "base2"),
          created.getBasePaths().stream()
              .map(base -> base.getName().orElseThrow(AssertionError::new))
              .sorted()
              .collect(Collectors.toList()));
    }

    // The added base is usable by later writes.
    try (Dataset appended =
        Dataset.write()
            .allocator(allocator)
            .reader(makeReader(100, 50))
            .uri(primary)
            .mode(WriteParams.WriteMode.APPEND)
            .targetBases(Arrays.asList("base2"))
            .maxRowsPerFile(50)
            .execute()) {
      assertEquals(150, appended.countRows());
      assertTrue(hasLanceFile(base2));
      assertThrows(
          IllegalArgumentException.class,
          () ->
              appended.addBases(
                  Arrays.asList(new BasePath(0, Optional.of("base1"), base2, false))));
    }
  }

  @Test
  public void testOverwriteInheritsBases() throws Exception {
    ArrowStreamReader initReader = makeReader(0, 200);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, false),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset.write()
        .allocator(allocator)
        .reader(initReader)
        .uri(primary)
        .mode(WriteParams.WriteMode.CREATE)
        .initialBases(bases)
        .targetBases(Arrays.asList("base1"))
        .maxRowsPerFile(100)
        .execute();

    ArrowStreamReader overwriteReader = makeReader(100, 150);
    Dataset updated =
        Dataset.write()
            .allocator(allocator)
            .reader(overwriteReader)
            .uri(primary)
            .mode(WriteParams.WriteMode.OVERWRITE)
            .targetBases(Arrays.asList("base2"))
            .maxRowsPerFile(75)
            .execute();

    assertEquals(150, updated.countRows());
  }

  @Test
  public void testTargetByPathUri() throws Exception {
    ArrowStreamReader reader = makeReader(0, 100);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, true),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(reader)
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .initialBases(bases)
            .targetBases(Arrays.asList("base1"))
            .maxRowsPerFile(50)
            .execute();

    Set<Integer> baseIds = baseIds(ds);
    assertEquals(1, baseIds.size());

    ArrowStreamReader append = makeReader(100, 50);
    Dataset updated =
        Dataset.write()
            .allocator(allocator)
            .reader(append)
            .uri(ds.uri())
            .mode(WriteParams.WriteMode.APPEND)
            .targetBases(Arrays.asList(base2))
            .maxRowsPerFile(25)
            .execute();

    assertEquals(150, updated.countRows());
    baseIds = baseIds(updated);
    assertEquals(2, baseIds.size());
  }

  @Test
  public void testFragmentCreateWithMultiBaseParams() throws Exception {
    ArrowStreamReader reader = makeReader(0, 100);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, false),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(reader)
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .initialBases(bases)
            .targetBases(Arrays.asList("base1"))
            .maxRowsPerFile(50)
            .execute();
    Set<Integer> initialBaseIds = baseIds(ds);
    assertEquals(1, initialBaseIds.size());
    assertTrue(hasLanceFile(base1));

    Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
    baseStoreParams.put(base2, new HashMap<>());
    WriteParams params =
        new WriteParams.Builder()
            .withTargetBases(Arrays.asList("base2"))
            .withBaseStoreParams(baseStoreParams)
            .withMaxRowsPerFile(25)
            .build();

    List<FragmentMetadata> fragments;
    try (VectorSchemaRoot root = makeRoot(100, 50)) {
      fragments = Fragment.create(primary, allocator, root, params);
    }

    assertEquals(2, fragments.size());
    Set<Integer> fragmentBaseIds = baseIds(fragments);
    assertEquals(1, fragmentBaseIds.size());
    assertTrue(Collections.disjoint(initialBaseIds, fragmentBaseIds));
    assertTrue(hasLanceFile(base2));

    FragmentOperation.Append append = new FragmentOperation.Append(fragments);
    Dataset updated = Dataset.commit(allocator, primary, append, Optional.of(ds.version()));
    assertEquals(150, updated.countRows());
    assertEquals(2, baseIds(updated).size());
  }

  @Test
  public void testFragmentWriteWithMultiBaseParams() throws Exception {
    ArrowStreamReader reader = makeReader(0, 50);
    List<BasePath> bases =
        Arrays.asList(
            new BasePath(0, Optional.of("base1"), base1, false),
            new BasePath(0, Optional.of("base2"), base2, false));

    Dataset ds =
        Dataset.write()
            .allocator(allocator)
            .reader(reader)
            .uri(primary)
            .mode(WriteParams.WriteMode.CREATE)
            .initialBases(bases)
            .targetBases(Arrays.asList("base1"))
            .maxRowsPerFile(50)
            .execute();
    Set<Integer> initialBaseIds = baseIds(ds);
    assertEquals(1, initialBaseIds.size());
    assertTrue(hasLanceFile(base1));

    Map<String, Map<String, String>> baseStoreParams = new HashMap<>();
    baseStoreParams.put(base2, new HashMap<>());

    List<FragmentMetadata> fragments;
    try (VectorSchemaRoot root = makeRoot(50, 25)) {
      fragments =
          Fragment.write()
              .datasetUri(primary)
              .allocator(allocator)
              .data(root)
              .targetBases(Arrays.asList("base2"))
              .baseStoreParams(baseStoreParams)
              .maxRowsPerFile(25)
              .execute();
    }

    Set<Integer> fragmentBaseIds = baseIds(fragments);
    assertEquals(1, fragmentBaseIds.size());
    assertTrue(Collections.disjoint(initialBaseIds, fragmentBaseIds));
    FragmentOperation.Append append = new FragmentOperation.Append(fragments);
    Dataset updated = Dataset.commit(allocator, primary, append, Optional.of(ds.version()));
    assertEquals(75, updated.countRows());
    assertEquals(2, baseIds(updated).size());
    assertTrue(hasLanceFile(base2));
  }

  @ParameterizedTest(name = "base ID {0}")
  @ValueSource(longs = {1L << 31, 0xFFFFFFFFL})
  public void testUnsignedBaseIdRoundTrip(long baseId) throws Exception {
    int baseIdBits = (int) baseId;
    String archivePath = Files.createDirectory(Path.of(primary).resolve("archive")).toString();
    try (ArrowStreamReader reader = makeReader(0, 2);
        Dataset dataset =
            Dataset.write()
                .allocator(allocator)
                .reader(reader)
                .uri(primary)
                .initialBases(
                    List.of(new BasePath(baseIdBits, Optional.of("archive"), archivePath, false)))
                .execute();
        VectorSchemaRoot root = makeRoot(2, 2)) {
      BasePath registeredBase = dataset.getBasePaths().get(0);
      assertEquals(baseId, Integer.toUnsignedLong(registeredBase.getId()));
      assertEquals(archivePath, registeredBase.getPath());

      List<FragmentMetadata> fragments =
          Fragment.write()
              .datasetUri(primary)
              .allocator(allocator)
              .data(root)
              .targetBases(List.of("archive"))
              .execute();
      assertEquals(Set.of(baseIdBits), baseIds(fragments));
      assertTrue(hasLanceFile(archivePath));

      try (SourcedTransaction transaction =
              dataset
                  .newTransactionBuilder()
                  .operation(Append.builder().fragments(fragments).build())
                  .build();
          Dataset committed = transaction.commit()) {
        assertEquals(Set.of(baseIdBits), baseIds(committed));
        assertEquals(4, committed.countRows());
        assertEquals(2, committed.countRows("id >= 2"));
      }
    }
  }

  @ParameterizedTest(name = "base ID {0}")
  @ValueSource(longs = {1L << 31, 0xFFFFFFFFL})
  public void testUnsignedBaseIdIndexRoundTrip(long baseId) throws Exception {
    int baseIdBits = (int) baseId;
    String archivePath = Files.createDirectory(Path.of(primary).resolve("archive")).toString();
    try (Dataset dataset =
        Dataset.write()
            .allocator(allocator)
            .reader(makeReader(0, 10))
            .uri(primary)
            .initialBases(
                List.of(new BasePath(baseIdBits, Optional.of("archive"), archivePath, false)))
            .targetBases(List.of("archive"))
            .execute()) {
      ScalarIndexParams btree = ScalarIndexParams.create("btree");
      IndexParams indexParams = IndexParams.builder().setScalarIndexParams(btree).build();
      Index index =
          dataset.createIndex(
              IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
                  .withIndexName("id_idx")
                  .withBaseId(baseIdBits)
                  .build());
      assertEquals(Optional.of(baseIdBits), index.baseId());
      assertEquals(
          baseId,
          Integer.toUnsignedLong(index.baseId().orElseThrow(AssertionError::new)),
          "createIndex() must return high-bit base ID bits unchanged");
      assertTrue(dataset.listIndexes().contains("id_idx"));
    }
  }

  @Test
  public void testBaseStoreParamsBeforeReadOptions() {
    String uri = tempDir.resolve("table.lance").toString();
    String base = "memory://ext-base";
    Map<String, Map<String, String>> params = Map.of(base, Map.of());
    WriteParams writeParams =
        new WriteParams.Builder()
            .withInitialBases(List.of(new BasePath(0, Optional.of("ext"), base, true)))
            .withBaseStoreParams(params)
            .build();
    try (VectorSchemaRoot root = makeRoot(0, 0)) {
      Dataset.create(allocator, uri, root.getSchema(), writeParams).close();
    }
    ReadOptions plain = new ReadOptions.Builder().setVersion(1).build();
    ReadOptions withParams = new ReadOptions.Builder().setBaseStoreParams(params).build();
    ReadOptions withOtherParams =
        new ReadOptions.Builder().setBaseStoreParams(Map.of("memory://other", Map.of())).build();
    DirectoryNamespace namespace = new DirectoryNamespace();
    namespace.initialize(Map.of("root", tempDir.toString()), allocator);

    open(uri).baseStoreParams(params).readOptions(plain).build().close();
    open(uri).readOptions(plain).baseStoreParams(params).build().close();
    open(uri).baseStoreParams(Map.of()).readOptions(withParams).build().close();
    Dataset.open()
        .allocator(allocator)
        .namespaceClient(namespace)
        .tableId(List.of("table"))
        .baseStoreParams(params)
        .readOptions(plain)
        .build()
        .close();

    // Parameters that are replaced, in either order, are not used.
    for (OpenDatasetBuilder builder :
        List.of(
            open(uri).baseStoreParams(params).readOptions(withOtherParams),
            open(uri).readOptions(withParams).baseStoreParams(Map.of()),
            open(uri).readOptions(withParams).readOptions(plain))) {
      assertThrows(IllegalArgumentException.class, builder::build);
    }
  }

  private OpenDatasetBuilder open(String uri) {
    return Dataset.open().allocator(allocator).uri(uri);
  }
}
