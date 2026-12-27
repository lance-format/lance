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

import org.lance.index.Index;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.operation.MergeDelta;
import org.lance.schema.SqlExpressions;

import org.apache.arrow.c.ArrowArrayStream;
import org.apache.arrow.c.Data;
import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class ColumnGroupTest {
  private BufferAllocator allocator;
  @TempDir private Path tempDir;
  private String primary;
  private String base1;
  private String base2;

  private static final List<String> ETL_BUCKET_A =
      Arrays.asList(
          "label_062",
          "label_047",
          "label_055",
          "label_069",
          "label_006",
          "label_083",
          "label_091",
          "label_033",
          "label_021",
          "label_000");
  private static final List<String> ETL_BUCKET_B =
      Arrays.asList(
          "label_054",
          "label_024",
          "label_067",
          "label_096",
          "label_053",
          "label_025",
          "label_034",
          "label_066",
          "label_020",
          "label_068");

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
  public void teardown() {
    if (allocator != null) {
      allocator.close();
    }
  }

  private void requireColumnGroups() {
    Assumptions.assumeTrue(
        "1".equals(System.getenv("LANCE_ENABLE_UNSTABLE_COLUMN_GROUP_MANIFEST")),
        "column-group manifests are an unstable feature");
  }

  private List<BasePath> bases() {
    return Arrays.asList(
        new BasePath(1, Optional.of("base1"), base1, false),
        new BasePath(2, Optional.of("base2"), base2, false));
  }

  private ArrowStreamReader makeIntReader(List<String> names, int start, int count)
      throws Exception {
    List<Field> fields =
        names.stream()
            .map(name -> new Field(name, FieldType.nullable(new ArrowType.Int(32, true)), null))
            .collect(Collectors.toList());
    Schema schema = new Schema(fields, null);
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      for (int column = 0; column < names.size(); column++) {
        IntVector vector = (IntVector) root.getVector(column);
        vector.allocateNew(count);
        for (int row = 0; row < count; row++) {
          vector.setSafe(row, start + row + column);
        }
        vector.setValueCount(count);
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

  private Dataset writeDataset(
      String uri,
      List<String> fields,
      int rows,
      ColumnGroupMode mode,
      List<BasePath> initialBases,
      int maxRowsPerFile)
      throws Exception {
    try (ArrowStreamReader reader = makeIntReader(fields, 0, rows)) {
      WriteDatasetBuilder builder =
          Dataset.write()
              .allocator(allocator)
              .reader(reader)
              .uri(uri)
              .mode(WriteParams.WriteMode.CREATE)
              .columnGroups(mode)
              .maxRowsPerFile(maxRowsPerFile);
      if (initialBases != null && !initialBases.isEmpty()) {
        builder = builder.initialBases(initialBases);
      }
      return builder.execute();
    }
  }

  private int[] readIntColumn(Dataset dataset, String column, int rows) throws Exception {
    List<Long> indices = new ArrayList<>();
    for (int row = 0; row < rows; row++) {
      indices.add((long) row);
    }
    List<Integer> values = new ArrayList<>();
    try (ArrowReader reader = dataset.take(indices, Collections.singletonList(column))) {
      while (reader.loadNextBatch()) {
        VectorSchemaRoot root = reader.getVectorSchemaRoot();
        IntVector vector = (IntVector) root.getVector(column);
        for (int row = 0; row < vector.getValueCount(); row++) {
          values.add(vector.get(row));
        }
      }
    }
    return values.stream().mapToInt(Integer::intValue).toArray();
  }

  private ColumnGroupInfo findGroup(List<ColumnGroupInfo> groups, String name) {
    return groups.stream()
        .filter(group -> group.getName().equals(Optional.of(name)))
        .findFirst()
        .orElseThrow(() -> new AssertionError("Missing column group " + name));
  }

  private void assertGroup(
      List<ColumnGroupInfo> groups, String name, Optional<Integer> baseId, List<String> fields) {
    ColumnGroupInfo group = findGroup(groups, name);
    assertEquals(baseId, group.getBaseId(), name + " base");
    assertEquals(
        new HashSet<>(fields), new HashSet<>(group.getFieldNames()), name + " field names");
  }

  private static List<String> rootReachable(List<String> bucketA, List<String> bucketB) {
    Set<String> assigned = new HashSet<>(bucketA);
    assigned.addAll(bucketB);
    return IntStream.range(0, 100)
        .mapToObj(index -> String.format("label_%03d", index))
        .filter(label -> !assigned.contains(label))
        .collect(Collectors.toList());
  }

  @Test
  public void testMultiGroupSqlAndBases() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("multi_group_sql").toString();
    try (Dataset dataset =
        writeDataset(uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), bases(), 4)) {
      SqlExpressions expressions =
          new SqlExpressions.Builder()
              .withExpression("a1", "id + 1")
              .withExpression("a2", "id + 2")
              .withExpression("b1", "id + 3")
              .withExpression("b2", "id + 4")
              .withExpression("rest", "id + 5")
              .build();
      dataset.addColumnsWithGroupSpecs(
          expressions,
          Arrays.asList(
              ColumnGroupSpec.builder("group_a", "v1", Arrays.asList("a1", "a2"))
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .baseId(1)
                  .build(),
              ColumnGroupSpec.builder("group_b", "v1", Arrays.asList("b1", "b2"))
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .baseId(2)
                  .build(),
              ColumnGroupSpec.builder("group_rest", "v1", Collections.singletonList("rest"))
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .build()),
          Optional.empty());

      List<ColumnGroupInfo> groups = dataset.listColumnGroups();
      assertEquals(4, groups.size(), "base group plus three named groups");
      assertGroup(groups, "group_a", Optional.of(1), Arrays.asList("a1", "a2"));
      assertGroup(groups, "group_b", Optional.of(2), Arrays.asList("b1", "b2"));
      assertGroup(groups, "group_rest", Optional.empty(), Collections.singletonList("rest"));

      List<String> names =
          dataset.getSchema().getFields().stream().map(Field::getName).collect(Collectors.toList());
      assertEquals(Arrays.asList("id", "time", "a1", "a2", "b1", "b2", "rest"), names);
      assertArrayEquals(IntStream.rangeClosed(1, 8).toArray(), readIntColumn(dataset, "a1", 8));
      assertArrayEquals(IntStream.rangeClosed(3, 10).toArray(), readIntColumn(dataset, "b1", 8));
      assertArrayEquals(IntStream.rangeClosed(5, 12).toArray(), readIntColumn(dataset, "rest", 8));
    }
  }

  @Test
  public void testMultiGroupReader() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("multi_group_reader").toString();
    try (Dataset dataset =
        writeDataset(uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), bases(), 4)) {
      try (ArrowStreamReader reader = makeIntReader(Arrays.asList("r_a", "r_b"), 100, 8);
          ArrowArrayStream stream = ArrowArrayStream.allocateNew(allocator)) {
        Data.exportArrayStream(allocator, reader, stream);
        dataset.addColumnsWithGroupSpecs(
            stream,
            Arrays.asList(
                ColumnGroupSpec.builder("reader_a", "v1", Collections.singletonList("r_a"))
                    .mode(ColumnGroupWriteMode.NEW_GENERATION)
                    .baseId(1)
                    .build(),
                ColumnGroupSpec.builder("reader_b", "v1", Collections.singletonList("r_b"))
                    .mode(ColumnGroupWriteMode.NEW_GENERATION)
                    .baseId(2)
                    .build()),
            Optional.empty());
      }

      List<ColumnGroupInfo> groups = dataset.listColumnGroups();
      assertGroup(groups, "reader_a", Optional.of(1), Collections.singletonList("r_a"));
      assertGroup(groups, "reader_b", Optional.of(2), Collections.singletonList("r_b"));
      List<String> names =
          dataset.getSchema().getFields().stream().map(Field::getName).collect(Collectors.toList());
      assertEquals(Arrays.asList("id", "time", "r_a", "r_b"), names);
      assertArrayEquals(
          IntStream.rangeClosed(100, 107).toArray(), readIntColumn(dataset, "r_a", 8));
      assertArrayEquals(
          IntStream.rangeClosed(101, 108).toArray(), readIntColumn(dataset, "r_b", 8));
    }

    try (Dataset reopened = Dataset.open().allocator(allocator).uri(uri).build()) {
      List<ColumnGroupInfo> groups = reopened.listColumnGroups();
      assertGroup(groups, "reader_a", Optional.of(1), Collections.singletonList("r_a"));
      assertGroup(groups, "reader_b", Optional.of(2), Collections.singletonList("r_b"));
      assertArrayEquals(
          IntStream.rangeClosed(100, 107).toArray(), readIntColumn(reopened, "r_a", 8));
    }
  }

  @Test
  public void testHundredLabelGroupsAndBaseIndices() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("mb_e15_java").toString();
    List<String> rootControls = rootReachable(ETL_BUCKET_A, ETL_BUCKET_B);
    Path trueBasePath = Files.createDirectories(tempDir.resolve("true_base_e15"));
    List<BasePath> basesWithTrue = new ArrayList<>(bases());
    basesWithTrue.add(new BasePath(3, Optional.of("true_base"), trueBasePath.toString(), true));
    try (Dataset dataset =
        writeDataset(
            uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), basesWithTrue, 4)) {
      SqlExpressions.Builder expressions = new SqlExpressions.Builder();
      for (int index = 0; index < 100; index++) {
        expressions.withExpression(String.format("label_%03d", index), "id + " + index);
      }
      dataset.addColumnsWithGroupSpecs(
          expressions.build(),
          Arrays.asList(
              ColumnGroupSpec.builder("etl_bucket_a", "v1", ETL_BUCKET_A)
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .baseId(1)
                  .build(),
              ColumnGroupSpec.builder("etl_bucket_b", "v1", ETL_BUCKET_B)
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .baseId(2)
                  .build(),
              ColumnGroupSpec.builder("etl_unmigrated", "v1", rootControls)
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .build()),
          Optional.empty());

      List<ColumnGroupInfo> groups = dataset.listColumnGroups();
      assertEquals(4, groups.size());
      assertGroup(groups, "etl_bucket_a", Optional.of(1), ETL_BUCKET_A);
      assertGroup(groups, "etl_bucket_b", Optional.of(2), ETL_BUCKET_B);
      assertGroup(groups, "etl_unmigrated", Optional.empty(), rootControls);
      assertEquals(1, groups.stream().filter(group -> group.getName().isEmpty()).count());
      int idA = findGroup(groups, "etl_bucket_a").getGroupId();
      int idB = findGroup(groups, "etl_bucket_b").getGroupId();

      List<Field> fields = dataset.getSchema().getFields();
      assertEquals(102, fields.size());
      assertEquals("id", fields.get(0).getName());
      assertEquals("time", fields.get(1).getName());
      for (int index = 0; index < 100; index++) {
        assertEquals(String.format("label_%03d", index), fields.get(index + 2).getName());
      }
      assertArrayEquals(
          IntStream.rangeClosed(62, 69).toArray(), readIntColumn(dataset, "label_062", 8));
      assertArrayEquals(
          IntStream.rangeClosed(54, 61).toArray(), readIntColumn(dataset, "label_054", 8));
      assertArrayEquals(
          IntStream.rangeClosed(99, 106).toArray(), readIntColumn(dataset, "label_099", 8));

      ScalarIndexParams btree = ScalarIndexParams.create("btree");
      IndexParams indexParams = IndexParams.builder().setScalarIndexParams(btree).build();
      Index indexA =
          dataset.createIndex(
              IndexOptions.builder(
                      Collections.singletonList(ETL_BUCKET_A.get(0)), IndexType.BTREE, indexParams)
                  .withIndexName("etl_a_idx")
                  .withBaseId(1)
                  .build());
      Index indexB =
          dataset.createIndex(
              IndexOptions.builder(
                      Collections.singletonList(ETL_BUCKET_B.get(0)), IndexType.BTREE, indexParams)
                  .withIndexName("etl_b_idx")
                  .withBaseId(2)
                  .build());
      assertEquals(Optional.of(1), indexA.baseId());
      assertEquals(Optional.of(2), indexB.baseId());
      // A base-pinned build is owned by the single group covering its complete
      // dependency set, and carries a content digest.
      assertEquals(Optional.of(idA), indexA.columnGroupId());
      assertEquals(Optional.of(idB), indexB.columnGroupId());
      assertTrue(indexA.contentDigest().isPresent());
      assertTrue(indexB.contentDigest().isPresent());

      // An explicit fast base is legal: ownership stays with the group while
      // the files live on another registered data-only base.
      Index indexFast =
          dataset.createIndex(
              IndexOptions.builder(
                      Collections.singletonList(ETL_BUCKET_A.get(0)), IndexType.BTREE, indexParams)
                  .withIndexName("etl_a_fast")
                  .withBaseId(2)
                  .build());
      assertEquals(Optional.of(2), indexFast.baseId());
      assertEquals(Optional.of(idA), indexFast.columnGroupId());
      assertTrue(indexFast.contentDigest().isPresent());

      // Explicit root/global ownership overrides the automatic single-group rule.
      Index indexGlobal =
          dataset.createIndex(
              IndexOptions.builder(
                      Collections.singletonList(ETL_BUCKET_A.get(0)), IndexType.BTREE, indexParams)
                  .withIndexName("etl_a_global")
                  .withBaseId(2)
                  .withGlobalOwnership()
                  .build());
      assertEquals(Optional.of(2), indexGlobal.baseId());
      assertTrue(indexGlobal.columnGroupId().isEmpty());

      // A true (is_dataset_root=true) base is never an index target.
      IllegalArgumentException trueBase =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  dataset.createIndex(
                      IndexOptions.builder(
                              Collections.singletonList(ETL_BUCKET_A.get(0)),
                              IndexType.BTREE,
                              indexParams)
                          .withIndexName("wrong_true_base")
                          .withBaseId(3)
                          .build()));
      assertTrue(trueBase.getMessage().contains("is_dataset_root=true"), trueBase.getMessage());
    }
  }

  @Test
  public void testGroupLifecycle() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("group_lifecycle").toString();
    try (Dataset dataset =
        writeDataset(uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), bases(), 4)) {
      SqlExpressions expressions =
          new SqlExpressions.Builder()
              .withExpression("tl_red", "id + 1")
              .withExpression("tl_green", "id + 2")
              .build();
      dataset.addColumnsWithGroups(
          expressions,
          ColumnGroupSpec.builder("traffic_light", "v1", Arrays.asList("tl_red", "tl_green"))
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .baseId(1)
              .build(),
          Optional.empty());

      List<ColumnGroupInfo> groups = dataset.listColumnGroups();
      ColumnGroupInfo anonymous =
          groups.stream()
              .filter(group -> group.getName().isEmpty())
              .findFirst()
              .orElseThrow(() -> new AssertionError("Missing anonymous base group"));
      dataset.nameColumnGroup(anonymous.getGroupId(), "base_labels", "v1");
      assertGroup(
          dataset.listColumnGroups(), "base_labels", Optional.empty(), Arrays.asList("id", "time"));
      assertGroup(
          dataset.listColumnGroups(),
          "traffic_light",
          Optional.of(1),
          Arrays.asList("tl_red", "tl_green"));

      dataset.moveColumnGroup("traffic_light", "v1", 2);
      assertGroup(
          dataset.listColumnGroups(),
          "traffic_light",
          Optional.of(2),
          Arrays.asList("tl_red", "tl_green"));

      // Dropping a whole group whose data lives on a non-root base is refused
      // conservatively until per-base group object removal lands: apply cannot
      // verify from the root manifest that the group's object holds no data.
      long versionBeforeDrop = dataset.version();
      UnsupportedOperationException refused =
          assertThrows(
              UnsupportedOperationException.class,
              () -> dataset.dropColumnGroup("traffic_light", "v1"));
      assertTrue(refused.getMessage().contains("stores its data on base"), refused.getMessage());
      assertEquals(versionBeforeDrop, dataset.version());
      assertGroup(
          dataset.listColumnGroups(),
          "traffic_light",
          Optional.of(2),
          Arrays.asList("tl_red", "tl_green"));

      // A root-based named group can still be dropped as a whole.
      dataset.addColumnsWithGroups(
          new SqlExpressions.Builder().withExpression("root_only", "id + 3").build(),
          ColumnGroupSpec.builder("root_labels", "v1", Collections.singletonList("root_only"))
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .build(),
          Optional.empty());
      assertGroup(
          dataset.listColumnGroups(),
          "root_labels",
          Optional.empty(),
          Collections.singletonList("root_only"));
      dataset.dropColumnGroup("root_labels", "v1");
      List<String> names =
          dataset.getSchema().getFields().stream().map(Field::getName).collect(Collectors.toList());
      assertEquals(Arrays.asList("id", "time", "tl_red", "tl_green"), names);
      // The non-root group stays in place: only the root group was dropped.
      assertGroup(
          dataset.listColumnGroups(),
          "traffic_light",
          Optional.of(2),
          Arrays.asList("tl_red", "tl_green"));
      assertFalse(
          dataset.listColumnGroups().stream()
              .anyMatch(group -> group.getName().equals(Optional.of("root_labels"))));
      assertArrayEquals(IntStream.rangeClosed(0, 7).toArray(), readIntColumn(dataset, "id", 8));
    }
  }

  @Test
  public void testRegroupExplicitRequest() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("regroup_plain").toString();
    try (Dataset dataset =
        writeDataset(
            uri,
            Arrays.asList("c0", "c1", "c2", "c3"),
            8,
            ColumnGroupMode.fixed(2),
            Collections.emptyList(),
            4)) {
      List<ColumnGroupInfo> initial = dataset.listColumnGroups();
      assertEquals(2, initial.size());
      int g0 =
          initial.stream()
              .filter(group -> group.getFieldNames().contains("c0"))
              .findFirst()
              .orElseThrow()
              .getGroupId();

      // Split one group: retain it for c0 and mint a new group for c1.
      RegroupColumnGroupsRequest split =
          RegroupColumnGroupsRequest.builder()
              .addSourceGroup(g0)
              .addGroup(RegroupGroup.retain(g0, Collections.singletonList("c0")))
              .addGroup(RegroupGroup.of(Collections.singletonList("c1")))
              .build();
      RegroupMetrics metrics = dataset.regroupColumnGroups(split).orElseThrow();
      assertEquals(2, metrics.getFragments());
      assertEquals(4, metrics.getFilesAdded());
      assertEquals(2, metrics.getFilesRemoved());
      assertEquals(3, dataset.listColumnGroups().size());

      // An identity plan commits nothing.
      assertTrue(
          dataset
              .regroupColumnGroups(
                  RegroupColumnGroupsRequest.builder()
                      .addSourceGroup(g0)
                      .addGroup(RegroupGroup.retain(g0, Collections.singletonList("c0")))
                      .build())
              .isEmpty());

      // A rejected plan publishes nothing.
      RegroupColumnGroupsRequest bad =
          RegroupColumnGroupsRequest.builder()
              .addSourceGroup(999)
              .addGroup(RegroupGroup.of(Collections.singletonList("c0")))
              .build();
      assertThrows(IllegalArgumentException.class, () -> dataset.regroupColumnGroups(bad));
      assertArrayEquals(IntStream.rangeClosed(0, 7).toArray(), readIntColumn(dataset, "c0", 8));
      assertArrayEquals(IntStream.rangeClosed(3, 10).toArray(), readIntColumn(dataset, "c3", 8));
    }

    // A plain (un-grouped) table has no groups to regroup.
    String plainUri = tempDir.resolve("regroup_plain_table").toString();
    try (Dataset plain =
        writeDataset(
            plainUri,
            Arrays.asList("c0", "c1", "c2", "c3"),
            8,
            ColumnGroupMode.disabled(),
            Collections.emptyList(),
            4)) {
      RegroupColumnGroupsRequest request =
          RegroupColumnGroupsRequest.builder()
              .addSourceGroup(0)
              .addGroup(RegroupGroup.of(Collections.singletonList("c0")))
              .build();
      IllegalArgumentException error =
          assertThrows(IllegalArgumentException.class, () -> plain.regroupColumnGroups(request));
      assertTrue(error.getMessage().contains("does not exist"), error.getMessage());
    }
  }

  @Test
  public void testColumnGroupWriteModesAndAutoMode() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("write_modes_auto").toString();
    try (Dataset dataset =
        writeDataset(
            uri,
            Arrays.asList("id", "time"),
            8,
            ColumnGroupMode.auto(),
            Collections.emptyList(),
            4)) {
      assertFalse(dataset.listColumnGroups().isEmpty());

      dataset.addColumnsWithGroupSpecs(
          new SqlExpressions.Builder().withExpression("m_new", "id + 1").build(),
          Collections.singletonList(
              ColumnGroupSpec.builder("modes", "v1", Collections.singletonList("m_new"))
                  .mode(ColumnGroupWriteMode.NEW_GENERATION)
                  .build()),
          Optional.empty());
      dataset.addColumnsWithGroupSpecs(
          new SqlExpressions.Builder().withExpression("m_append", "id + 2").build(),
          Collections.singletonList(
              ColumnGroupSpec.builder("modes", "v1", Collections.singletonList("m_append"))
                  .mode(ColumnGroupWriteMode.APPEND)
                  .build()),
          Optional.empty());
      dataset.addColumnsWithGroupSpecs(
          new SqlExpressions.Builder().withExpression("m_ensure", "id + 3").build(),
          Collections.singletonList(
              ColumnGroupSpec.builder("modes", "v1", Collections.singletonList("m_ensure"))
                  .mode(ColumnGroupWriteMode.ENSURE)
                  .build()),
          Optional.empty());
      dataset.addColumnsWithGroupSpecs(
          new SqlExpressions.Builder().withExpression("m_ensure_new", "id + 4").build(),
          Collections.singletonList(
              ColumnGroupSpec.builder("modes2", "v1", Collections.singletonList("m_ensure_new"))
                  .mode(ColumnGroupWriteMode.ENSURE)
                  .build()),
          Optional.empty());

      List<ColumnGroupInfo> groups = dataset.listColumnGroups();
      assertGroup(
          groups, "modes", Optional.empty(), Arrays.asList("m_new", "m_append", "m_ensure"));
      assertGroup(groups, "modes2", Optional.empty(), Collections.singletonList("m_ensure_new"));
      assertArrayEquals(IntStream.rangeClosed(1, 8).toArray(), readIntColumn(dataset, "m_new", 8));
      assertArrayEquals(
          IntStream.rangeClosed(3, 10).toArray(), readIntColumn(dataset, "m_ensure", 8));
    }
  }

  @Test
  public void testGroupedOverwriteRequiresExplicitSpecs() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("overwrite_regroup").toString();
    try (Dataset created =
        writeDataset(
            uri,
            Arrays.asList("c0", "c1", "c2", "c3"),
            8,
            ColumnGroupMode.fixed(2),
            Collections.emptyList(),
            4)) {
      assertEquals(2, created.listColumnGroups().size());
    }

    // A grouped overwrite never clears or re-creates the layout implicitly.
    try (ArrowStreamReader reader = makeIntReader(Arrays.asList("c0", "c1", "c2", "c3"), 100, 8)) {
      IllegalArgumentException missing =
          assertThrows(
              IllegalArgumentException.class,
              () ->
                  Dataset.write()
                      .allocator(allocator)
                      .reader(reader)
                      .uri(uri)
                      .mode(WriteParams.WriteMode.OVERWRITE)
                      .maxRowsPerFile(4)
                      .execute());
      assertTrue(missing.getMessage().contains("column_group_specs"), missing.getMessage());
    }

    // The legacy regroup flag is rejected on a grouped overwrite with specs.
    try (ArrowStreamReader reader = makeIntReader(Arrays.asList("c0", "c1", "c2", "c3"), 100, 8)) {
      UnsupportedOperationException flagged =
          assertThrows(
              UnsupportedOperationException.class,
              () ->
                  Dataset.write()
                      .allocator(allocator)
                      .reader(reader)
                      .uri(uri)
                      .mode(WriteParams.WriteMode.OVERWRITE)
                      .columnGroupSpecs(
                          Arrays.asList(
                              CreateColumnGroupSpec.builder(Arrays.asList("c0", "c1"))
                                  .name("a")
                                  .version("v1")
                                  .build(),
                              CreateColumnGroupSpec.builder(Arrays.asList("c2", "c3")).build()))
                      .regroupColumnGroups(true)
                      .maxRowsPerFile(4)
                      .execute());
      assertTrue(flagged.getMessage().contains("automatic regrouping"), flagged.getMessage());
    }

    // Explicit specs are the complete new layout; the old groups and indices
    // are reset in the same commit.
    try (ArrowStreamReader reader = makeIntReader(Arrays.asList("c0", "c1", "c2", "c3"), 100, 8)) {
      try (Dataset overwritten =
          Dataset.write()
              .allocator(allocator)
              .reader(reader)
              .uri(uri)
              .mode(WriteParams.WriteMode.OVERWRITE)
              .columnGroupSpecs(
                  Arrays.asList(
                      CreateColumnGroupSpec.builder(Arrays.asList("c0", "c1"))
                          .name("a")
                          .version("v1")
                          .build(),
                      CreateColumnGroupSpec.builder(Arrays.asList("c2", "c3")).build()))
              .maxRowsPerFile(4)
              .execute()) {
        assertEquals(2, overwritten.listColumnGroups().size());
        assertEquals(
            Optional.of("a"),
            overwritten.listColumnGroups().stream()
                .map(ColumnGroupInfo::getName)
                .filter(Optional::isPresent)
                .map(Optional::get)
                .findFirst());
        assertArrayEquals(
            IntStream.rangeClosed(100, 107).toArray(), readIntColumn(overwritten, "c0", 8));
      }
    }

    // A plain (un-grouped) overwrite keeps its upstream behavior.
    String plainUri = tempDir.resolve("overwrite_plain").toString();
    try (Dataset plain =
        writeDataset(
            plainUri,
            Arrays.asList("c0", "c1", "c2", "c3"),
            8,
            ColumnGroupMode.disabled(),
            Collections.emptyList(),
            4)) {
      assertTrue(plain.listColumnGroups().isEmpty());
      try (ArrowStreamReader reader =
          makeIntReader(Arrays.asList("c0", "c1", "c2", "c3"), 100, 8)) {
        try (Dataset overwritten =
            Dataset.write()
                .allocator(allocator)
                .reader(reader)
                .uri(plainUri)
                .mode(WriteParams.WriteMode.OVERWRITE)
                .maxRowsPerFile(4)
                .execute()) {
          assertTrue(overwritten.listColumnGroups().isEmpty());
          assertArrayEquals(
              IntStream.rangeClosed(100, 107).toArray(), readIntColumn(overwritten, "c0", 8));
        }
      }
    }
  }

  @ParameterizedTest(name = "high-bit base ID {0}")
  @ValueSource(longs = {1L << 31, 0xFFFFFFFFL})
  public void testHighBitBaseIdRoundTrip(long baseId) throws Exception {
    requireColumnGroups();
    int baseIdBits = (int) baseId;
    String baseName = Long.toUnsignedString(baseId);
    Path highBase = Files.createDirectory(tempDir.resolve("high_base_" + baseName));
    String uri = tempDir.resolve("high_base_group_" + baseName + ".lance").toString();
    try (Dataset dataset =
        writeDataset(
            uri,
            Arrays.asList("id", "time"),
            8,
            ColumnGroupMode.fixed(2),
            Collections.emptyList(),
            4)) {
      // A grouped create registers its initial bases through V2 `AddBase`,
      // which mints IDs from the base high-water mark (1, 2, ...), so caller
      // IDs passed in initial_bases are not preserved. Registering an explicit
      // high-bit ID on an existing grouped dataset uses `addBases` and must
      // keep the caller's unsigned 32-bit bits end to end.
      dataset.addBases(
          Arrays.asList(
              new BasePath(baseIdBits, Optional.of("archive"), highBase.toString(), false)));
      BasePath registered =
          dataset.getBasePaths().stream()
              .filter(base -> base.getId() == baseIdBits)
              .findFirst()
              .orElseThrow(() -> new AssertionError("high-bit base was not registered"));
      assertEquals(baseId, Integer.toUnsignedLong(registered.getId()));
      assertEquals(highBase.toString(), registered.getPath());
      assertFalse(registered.isDatasetRoot());

      dataset.addColumnsWithGroups(
          new SqlExpressions.Builder().withExpression("label", "id * 2").build(),
          ColumnGroupSpec.builder("labels", "v1", Collections.singletonList("label"))
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .baseId(baseIdBits)
              .build(),
          Optional.empty());

      ColumnGroupInfo labels = findGroup(dataset.listColumnGroups(), "labels");
      assertEquals(Optional.of(baseIdBits), labels.getBaseId());
      assertEquals(
          baseId,
          Integer.toUnsignedLong(labels.getBaseId().orElseThrow(AssertionError::new)),
          "listColumnGroups() must preserve high-bit baseId bits");
      assertTrue(
          dataset.getFragments().stream()
              .flatMap(fragment -> fragment.metadata().getFiles().stream())
              .anyMatch(file -> file.getBaseId().map(id -> id == baseIdBits).orElse(false)),
          "group data must land on the high-bit base");

      ScalarIndexParams btree = ScalarIndexParams.create("btree");
      IndexParams indexParams = IndexParams.builder().setScalarIndexParams(btree).build();
      Index index =
          dataset.createIndex(
              IndexOptions.builder(Collections.singletonList("label"), IndexType.BTREE, indexParams)
                  .withIndexName("label_idx")
                  .withBaseId(baseIdBits)
                  .build());
      assertEquals(Optional.of(baseIdBits), index.baseId());
      assertEquals(
          baseId,
          Integer.toUnsignedLong(index.baseId().orElseThrow(AssertionError::new)),
          "createIndex() must return the requested high-bit baseId bits");
    }
  }

  @Test
  public void testAddColumnsTransactionOperations() throws Exception {
    requireColumnGroups();
    // On a grouped table, add-columns commits one V2 composite operation (the
    // group state is explicit in the transaction). Transaction V2 has no Java
    // surface yet, so reading it back fails explicitly instead of being
    // mis-mapped onto a legacy operation.
    String uri = tempDir.resolve("merge_delta_txn").toString();
    try (Dataset dataset =
        writeDataset(uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), bases(), 4)) {
      dataset.addColumnsWithGroups(
          new SqlExpressions.Builder().withExpression("label", "id + 1").build(),
          ColumnGroupSpec.builder("labels", "v1", Collections.singletonList("label"))
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .build(),
          Optional.empty());
      assertEquals(2, dataset.version());
      assertEquals(
          Arrays.asList("id", "time", "label"),
          dataset.getSchema().getFields().stream()
              .map(Field::getName)
              .collect(Collectors.toList()));
      UnsupportedOperationException composite =
          assertThrows(UnsupportedOperationException.class, dataset::readTransaction);
      assertTrue(composite.getMessage().contains("CompositeOperation"), composite.getMessage());
    }

    // The legacy ungrouped add-columns path still commits a MergeDelta when
    // the table carries the legacy pack_size config; Java reads it as before.
    String plainUri = tempDir.resolve("merge_delta_plain").toString();
    try (Dataset dataset =
        writeDataset(
            plainUri,
            Arrays.asList("id", "time"),
            8,
            ColumnGroupMode.disabled(),
            Collections.emptyList(),
            4)) {
      Map<String, String> config = new HashMap<>();
      config.put("lance.column_groups.pack_size", "2");
      dataset.updateConfig(config);
      dataset.addColumns(
          new SqlExpressions.Builder().withExpression("label", "id + 1").build(), Optional.empty());
      try (Transaction transaction = dataset.readTransaction().orElseThrow()) {
        assertEquals(2L, transaction.readVersion());
        MergeDelta operation = assertInstanceOf(MergeDelta.class, transaction.operation());
        // Adding nullable SQL expression columns does not tighten nullability.
        assertTrue(operation.preservesNullability());
        assertEquals(
            Arrays.asList("id", "time", "label"),
            operation.schema().getFields().stream()
                .map(Field::getName)
                .collect(Collectors.toList()));
        assertEquals(dataset.getFragments().size(), operation.fragments().size());
        // The delta carries only the files this commit added to existing fragments.
        assertTrue(
            operation.fragments().stream().allMatch(fragment -> fragment.getFiles().size() == 1));
      }
    }
  }

  @Test
  public void testSingleGroupEmptyColumnsMeansAllNewColumns() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("single_group_all_columns").toString();
    try (Dataset dataset =
        writeDataset(
            uri,
            Arrays.asList("id", "time"),
            8,
            ColumnGroupMode.fixed(2),
            Collections.emptyList(),
            4)) {
      dataset.addColumnsWithGroups(
          new SqlExpressions.Builder()
              .withExpression("all_a", "id + 1")
              .withExpression("all_b", "id + 2")
              .build(),
          ColumnGroupSpec.builder("all_labels", "v1", Collections.emptyList())
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .build(),
          Optional.empty());

      assertGroup(
          dataset.listColumnGroups(),
          "all_labels",
          Optional.empty(),
          Arrays.asList("all_a", "all_b"));
    }
  }

  @Test
  public void testCreateGroupIndexAndMoveIndex() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("group_index_owner").toString();
    Path trueBasePath = Files.createDirectories(tempDir.resolve("true_base_index"));
    List<BasePath> createBases = new ArrayList<>(bases());
    createBases.add(new BasePath(3, Optional.of("true_base"), trueBasePath.toString(), true));

    try (ArrowStreamReader reader = makeIntReader(Arrays.asList("id", "label"), 8, 8)) {
      try (Dataset dataset =
          Dataset.write()
              .allocator(allocator)
              .reader(reader)
              .uri(uri)
              .mode(WriteParams.WriteMode.CREATE)
              .initialBases(createBases)
              .columnGroupSpecs(
                  Arrays.asList(
                      CreateColumnGroupSpec.builder(Collections.singletonList("id"))
                          .name("ids")
                          .version("v1")
                          .build(),
                      CreateColumnGroupSpec.builder(Collections.singletonList("label"))
                          .name("labels")
                          .version("v1")
                          .baseId(1)
                          .build()))
              .maxRowsPerFile(4)
              .execute()) {
        int labelsId = findGroup(dataset.listColumnGroups(), "labels").getGroupId();
        ScalarIndexParams btree = ScalarIndexParams.create("btree");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(btree).build();

        // Explicit group ownership resolves the group's data base by default.
        Index owned =
            dataset.createGroupIndex(
                labelsId,
                Collections.singletonList("label"),
                IndexType.BTREE,
                indexParams,
                Optional.of("label_idx"),
                false,
                Optional.empty());
        assertEquals(Optional.of(1), owned.baseId());
        assertEquals(Optional.of(labelsId), owned.columnGroupId());
        assertTrue(owned.contentDigest().isPresent());
        assertTrue(
            owned.getFiles().orElseThrow().stream().allMatch(file -> file.getDigest().isPresent()));
        byte[] digest = owned.contentDigest().orElseThrow();

        // Moving the index keeps owner, UUID and digest; base 2 is an explicit
        // fast placement.
        dataset.moveIndexToBase("label_idx", 2);
        Index moved = indexByName(dataset, "label_idx");
        assertEquals(Optional.of(2), moved.baseId());
        assertEquals(Optional.of(labelsId), moved.columnGroupId());
        assertEquals(owned.uuid(), moved.uuid());
        assertArrayEquals(digest, moved.contentDigest().orElseThrow());
        dataset.moveIndexToBase("label_idx", 1);
        // A non-root group's index has no root placement.
        assertThrows(IllegalArgumentException.class, () -> dataset.moveIndexToRoot("label_idx"));

        // A default create stays root/global and moves freely between the root
        // and data-only bases.
        Index global =
            dataset.createIndex(
                IndexOptions.builder(Collections.singletonList("id"), IndexType.BTREE, indexParams)
                    .withIndexName("id_idx")
                    .build());
        assertTrue(global.baseId().isEmpty());
        assertTrue(global.columnGroupId().isEmpty());
        dataset.moveIndexToBase("id_idx", 2);
        Index globalMoved = indexByName(dataset, "id_idx");
        assertEquals(Optional.of(2), globalMoved.baseId());
        assertTrue(globalMoved.columnGroupId().isEmpty());
        assertEquals(global.uuid(), globalMoved.uuid());
        dataset.moveIndexToRoot("id_idx");
        assertTrue(indexByName(dataset, "id_idx").baseId().isEmpty());

        // A true base is never a target; unknown names fail closed.
        assertThrows(IllegalArgumentException.class, () -> dataset.moveIndexToBase("id_idx", 3));
        assertThrows(IllegalArgumentException.class, () -> dataset.moveIndexToBase("missing", 1));
      }
    }
  }

  private Index indexByName(Dataset dataset, String name) {
    return dataset.describeIndices().stream()
        .filter(description -> description.getName().equals(name))
        .flatMap(description -> description.getSegments().stream())
        .findFirst()
        .orElseThrow(() -> new AssertionError("Missing index " + name));
  }

  @Test
  public void testIndexArtifactsJson() throws Exception {
    requireColumnGroups();
    String uri = tempDir.resolve("index_artifacts").toString();
    try (Dataset dataset =
        writeDataset(uri, Arrays.asList("id", "time"), 8, ColumnGroupMode.fixed(2), bases(), 4)) {
      long baseVersion = dataset.version();
      dataset.addColumnsWithGroups(
          new SqlExpressions.Builder().withExpression("label", "id * 2").build(),
          ColumnGroupSpec.builder("labels", "v1", Collections.singletonList("label"))
              .mode(ColumnGroupWriteMode.NEW_GENERATION)
              .baseId(1)
              .build(),
          Optional.empty());
      long beforeIndex = dataset.version();
      ScalarIndexParams btree = ScalarIndexParams.create("btree");
      IndexParams indexParams = IndexParams.builder().setScalarIndexParams(btree).build();
      Index created =
          dataset.createIndex(
              IndexOptions.builder(Collections.singletonList("label"), IndexType.BTREE, indexParams)
                  .withIndexName("label_idx")
                  .withBaseId(1)
                  .build());
      long afterIndex = dataset.version();
      assertTrue(afterIndex > beforeIndex);

      String artifactsJson = dataset.indexArtifactsJson(Optional.empty());
      assertTrue(artifactsJson.contains("\"schema_version\":1"), artifactsJson);
      assertTrue(artifactsJson.contains("\"layout\":\"LB\""), artifactsJson);
      assertTrue(artifactsJson.contains("\"name\":\"labels\""), artifactsJson);
      assertTrue(artifactsJson.contains("\"name\":\"label_idx\""), artifactsJson);
      assertTrue(artifactsJson.contains("\"content_digest\":\""), artifactsJson);
      // Read-only: listing does not advance the version.
      assertEquals(afterIndex, dataset.version());
      String historicalJson = dataset.indexArtifactsJson(Optional.of(baseVersion));
      assertTrue(historicalJson.contains("\"version\":" + baseVersion), historicalJson);
      assertFalse(historicalJson.contains("\"name\":\"label_idx\""), historicalJson);

      // Diff: the new index is added; equal versions produce an empty diff.
      String addedJson = dataset.indexArtifactDiffJson(beforeIndex, afterIndex);
      assertTrue(addedJson.contains("\"schema_version\":1"), addedJson);
      assertTrue(addedJson.contains("\"name\":\"label_idx\""), addedJson);
      assertTrue(addedJson.contains("\"from_available\":true"), addedJson);
      String emptyJson = dataset.indexArtifactDiffJson(afterIndex, afterIndex);
      assertTrue(emptyJson.contains("\"added\":[]"), emptyJson);

      // Relocation is classified as such, with the same UUID and digest.
      dataset.moveIndexToBase("label_idx", 2);
      long afterMove = dataset.version();
      String movedJson = dataset.indexArtifactDiffJson(afterIndex, afterMove);
      assertTrue(movedJson.contains("\"change_kind\":\"relocation\""), movedJson);
      assertTrue(movedJson.contains("\"suggested_action\":\"prewarm\""), movedJson);
      assertTrue(movedJson.contains(created.uuid().toString()), movedJson);
    }
  }
}
