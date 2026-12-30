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

import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.FragmentMetadata;
import org.lance.FragmentOperation;
import org.lance.LanceConstants;
import org.lance.LanceException;
import org.lance.ReadOptions;
import org.lance.TestUtils;
import org.lance.WriteParams;
import org.lance.index.IndexOptions;
import org.lance.index.IndexParams;
import org.lance.index.IndexType;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.schema.SqlExpressions;
import org.lance.util.JsonFields;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorLoader;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.VectorUnloader;
import org.apache.arrow.vector.complex.StructVector;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.ipc.ArrowStreamReader;
import org.apache.arrow.vector.ipc.ArrowStreamWriter;
import org.apache.arrow.vector.ipc.message.ArrowRecordBatch;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.Text;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.AbstractList;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.lance.TestUtils.aggregateScan;

class AggregateSplitPlanTest {
  @TempDir Path path;

  private Dataset createDataset(BufferAllocator allocator) throws Exception {
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("k", ArrowType.Utf8.INSTANCE),
                Field.nullable("x", new ArrowType.Int(32, true)),
                Field.nullable("keep", ArrowType.Bool.INSTANCE)));
    String[] keys = {"A", "A", "A", "B", "A", "A", "B", null, "A", "A", null, "A"};
    Integer[] values = {2, 4, 2, null, 4, 12, null, 5, null, 100, 5, 200};
    Integer[] flags = {1, 0, 1, 1, 1, 1, null, 1, 1, 1, 0, 1};
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      for (int i = 0; i < keys.length; i++) {
        ((IntVector) root.getVector("id")).setSafe(i, i);
        if (keys[i] != null) {
          ((VarCharVector) root.getVector("k"))
              .setSafe(i, keys[i].getBytes(StandardCharsets.UTF_8));
        }
        if (values[i] != null) {
          ((IntVector) root.getVector("x")).setSafe(i, values[i]);
        }
        if (flags[i] != null) {
          ((BitVector) root.getVector("keep")).setSafe(i, flags[i]);
        }
      }
      root.setRowCount(keys.length);
      write(allocator, root, 4);
    }
    Dataset dataset = Dataset.open(path.toString(), allocator);
    dataset.delete("id = 9");
    return dataset;
  }

  private void write(BufferAllocator allocator, VectorSchemaRoot root, int cap) throws Exception {
    write(allocator, root, cap, false);
  }

  private void write(BufferAllocator allocator, VectorSchemaRoot root, int cap, boolean stableIds)
      throws Exception {
    Dataset.write()
        .allocator(allocator)
        .uri(path.toString())
        .schema(root.getSchema())
        .enableStableRowIds(stableIds)
        .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
        .execute()
        .close();
    append(allocator, root, cap, 1L).close();
  }

  private Dataset append(BufferAllocator allocator, VectorSchemaRoot root, int cap, long version)
      throws Exception {
    List<FragmentMetadata> fragments =
        Fragment.write()
            .datasetUri(path.toString())
            .allocator(allocator)
            .data(root)
            .mode(WriteParams.WriteMode.APPEND)
            .dataStorageVersion(LanceConstants.FILE_FORMAT_VERSION_NEXT)
            .maxRowsPerFile(cap)
            .execute();
    return Dataset.commit(
        allocator, path.toString(), new FragmentOperation.Append(fragments), Optional.of(version));
  }

  // Exchange every batch through IPC, with the last worker arriving first.
  private static ArrowReader exchange(
      BufferAllocator allocator, LanceScanner worker, AggregateSplitPlan plan) throws IOException {
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (VectorSchemaRoot root = VectorSchemaRoot.create(plan.getPartialSchema(), allocator);
        ArrowStreamWriter writer = new ArrowStreamWriter(root, null, bytes)) {
      writer.start();
      VectorLoader loader = new VectorLoader(root);
      List<List<FragmentSlice>> splits = plan.getSplits();
      for (int i = splits.size() - 1; i >= 0; i--) {
        try (ArrowReader reader = worker.executeAggregateSplit(splits.get(i))) {
          VectorSchemaRoot partial = reader.getVectorSchemaRoot();
          assertEquals(plan.getPartialSchema(), partial.getSchema());
          VectorUnloader unloader = new VectorUnloader(partial);
          while (reader.loadNextBatch()) {
            try (ArrowRecordBatch batch = unloader.getRecordBatch()) {
              loader.load(batch);
              writer.writeBatch();
            }
          }
        }
      }
      writer.end();
    }
    return new ArrowStreamReader(new ByteArrayInputStream(bytes.toByteArray()), allocator);
  }

  private static List<List<Object>> rows(ArrowReader reader) throws IOException {
    List<List<Object>> rows = new ArrayList<>();
    VectorSchemaRoot root = reader.getVectorSchemaRoot();
    while (reader.loadNextBatch()) {
      for (int i = 0; i < root.getRowCount(); i++) {
        List<Object> row = new ArrayList<>();
        for (int j = 0; j < root.getFieldVectors().size(); j++) {
          Object value = root.getVector(j).getObject(i);
          if (value != null && root.getVector(j) instanceof StructVector) {
            // StructVector.getObject() omits null fields. Keep a valid {v: null}
            // distinct from a null struct in the extrema assertions.
            StructVector struct = (StructVector) root.getVector(j);
            value = Collections.singletonMap("v", struct.getChild("v").getObject(i));
          }
          row.add(value instanceof Text ? value.toString() : value);
        }
        rows.add(row);
      }
    }
    rows.sort(Comparator.comparing(row -> String.valueOf(row.get(0))));
    return rows;
  }

  private void checkGrouped(String query, int cap, List<List<Object>> expected) throws Exception {
    ScanOptions scan = aggregateScan(query).filter("id < 11").build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator);
        LanceScanner scanner = dataset.newScan(scan);
        AggregateSplitPlan plan =
            scanner.planAggregateSplits(SplitOptions.builder().maxRows(cap).build());
        ArrowReader ordinary = scanner.scanBatches()) {
      // A four-row fragment split at three leaves a one-row tail before the next file.
      assertEquals(cap == 3 ? 6 : (12 + cap - 1) / cap, plan.getSplits().size());
      assertEquals(expected, rows(ordinary));
      ReadOptions version = new ReadOptions.Builder().setVersion(dataset.version()).build();
      // A worker opening the latest version would silently lose a row from group A.
      dataset.delete("id = 0");
      try (Dataset snapshot = Dataset.open(allocator, path.toString(), version);
          LanceScanner worker = snapshot.newScan(new ScanOptions.Builder(scan).build());
          ArrowReader result = plan.merge(exchange(allocator, worker, plan))) {
        assertEquals(
            ordinary.getVectorSchemaRoot().getSchema(), result.getVectorSchemaRoot().getSchema());
        assertEquals(expected, rows(result));
      }
    }
  }

  // Use the same six fragments as the Rust and Python prefix scans.
  private Dataset partiallyIndexedDataset(BufferAllocator allocator, boolean stableIds)
      throws Exception {
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("seq", new ArrowType.Int(32, true)),
                Field.nullable("id", ArrowType.Utf8.INSTANCE)));
    String[] ids = {
      "abc0", "x", null, "abc1", "x", "abc2", "abc3", null, "abc4", "abc4", "x", "y", null, "z",
      "abc5", "abc6", "x", "abc7", null, "abc8", "abc9", "y", "abc10", null
    };
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector seq = (IntVector) root.getVector("seq");
      VarCharVector id = (VarCharVector) root.getVector("id");
      for (int i = 0; i < ids.length; i++) {
        seq.setSafe(i, i);
        if (ids[i] != null) {
          id.setSafe(i, ids[i].getBytes(StandardCharsets.UTF_8));
        }
      }
      root.setRowCount(ids.length);
      try (VectorSchemaRoot indexed = root.slice(0, 16);
          VectorSchemaRoot tail = root.slice(16, 8)) {
        write(allocator, indexed, 4, stableIds);
        try (Dataset dataset = Dataset.open(path.toString(), allocator)) {
          IndexParams params =
              IndexParams.builder()
                  .setScalarIndexParams(ScalarIndexParams.create("btree", "{}"))
                  .build();
          dataset.createIndex(IndexOptions.builder(List.of("id"), IndexType.BTREE, params).build());
          return append(allocator, tail, 4, dataset.version());
        }
      }
    }
  }

  private static byte[] rowIds(Dataset dataset, String filter) throws Exception {
    ScanOptions options =
        new ScanOptions.Builder().filter(filter).columns(List.of("seq")).withRowId(true).build();
    try (LanceScanner scanner = dataset.newScan(options);
        ArrowReader reader = scanner.scanBatches()) {
      List<Long> ids = new ArrayList<>();
      VectorSchemaRoot root = reader.getVectorSchemaRoot();
      while (reader.loadNextBatch()) {
        for (int i = 0; i < root.getRowCount(); i++) {
          ids.add((Long) root.getVector("_rowid").getObject(i));
        }
      }
      return LanceScanner.serializeRowIds(ids.stream().mapToLong(Long::longValue).toArray());
    }
  }

  private static List<Integer> splitSequences(
      Dataset dataset, ScanOptions scan, List<List<FragmentSlice>> splits) throws Exception {
    List<Integer> seq = new ArrayList<>();
    for (List<FragmentSlice> split : splits) {
      ScanOptions task = new ScanOptions.Builder(scan).fragmentSlices(split).build();
      try (LanceScanner reader = dataset.newScan(task);
          ArrowReader batches = reader.scanBatches()) {
        for (List<Object> row : rows(batches)) {
          seq.add((Integer) row.get(0));
        }
      }
    }
    Collections.sort(seq);
    return seq;
  }

  private static Stream<Arguments> rowIdMasks() {
    String allow = "seq IN (0, 1, 3, 5, 8, 9, 17, 20, 22)";
    String block = "seq IN (3, 8, 17)";
    return Stream.of(
        Arguments.of(
            false, allow, null, List.of(0, 3, 8, 9, 17, 22), List.of(6L, 5L, 59L, 59.0 / 6)),
        Arguments.of(
            true, null, block, List.of(0, 6, 9, 14, 15, 19, 22), List.of(7L, 7L, 85L, 85.0 / 7)),
        Arguments.of(true, allow, block, List.of(0, 9, 22), List.of(3L, 3L, 31L, 31.0 / 3)),
        Arguments.of(false, "seq < 0", null, List.of(), Arrays.asList(0L, 0L, null, null)));
  }

  @ParameterizedTest
  @MethodSource("rowIdMasks")
  void maskedRowsAndAggregatesAcrossSplits(
      boolean stableIds, String allow, String block, List<Integer> expected, List<Object> totals)
      throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = partiallyIndexedDataset(allocator, stableIds)) {
      String filter = "id LIKE 'abc%'";
      ScanOptions.Builder read = new ScanOptions.Builder().columns(List.of("seq")).filter(filter);
      ScanOptions.Builder aggregate = aggregateScan("index_splits").filter(filter);
      if (allow != null) {
        byte[] ids = rowIds(dataset, allow);
        read.rowIdAllowlist(ids);
        aggregate.rowIdAllowlist(ids);
      }
      if (block != null) {
        byte[] ids = rowIds(dataset, block);
        read.rowIdBlocklist(ids);
        aggregate.rowIdBlocklist(ids);
      }
      dataset.delete("seq IN (5, 20)");
      ScanOptions scan = read.build();
      ScanOptions agg = aggregate.build();
      SplitOptions caps = SplitOptions.builder().indexedMaxFragments(3).unindexedMaxRows(2).build();
      try (LanceScanner planner = dataset.newScan(scan);
          LanceScanner aggregatePlanner = dataset.newScan(agg);
          AggregateSplitPlan plan = aggregatePlanner.planAggregateSplits(caps);
          ArrowReader ordinary = planner.scanBatches();
          ArrowReader unsplit = aggregatePlanner.scanBatches();
          LanceScanner worker = dataset.newScan(new ScanOptions.Builder(agg).build());
          ArrowReader merged = plan.merge(exchange(allocator, worker, plan))) {
        List<List<FragmentSlice>> splits = planner.planSplits(caps);
        // All six four-row fragments use the unindexed cap, including the indexed prefix.
        assertEquals(12, splits.size());
        assertEquals(splits, plan.getSplits());
        assertEquals(List.of(totals), rows(unsplit));
        assertEquals(List.of(totals), rows(merged));
        assertEquals(expected, splitSequences(dataset, scan, splits));
        assertEquals(
            expected,
            rows(ordinary).stream()
                .map(row -> (Integer) row.get(0))
                .sorted()
                .collect(Collectors.toList()));
      }
    }
  }

  private static Stream<Arguments> indexLimits() {
    return Stream.of(
        Arguments.of(
            SplitOptions.builder()
                .maxRows(24)
                .indexedMaxFragments(3)
                .unindexedMaxFragments(1)
                .build(),
            4),
        Arguments.of(
            SplitOptions.builder().maxRows(24).indexedMaxFragments(3).unindexedMaxRows(2).build(),
            2),
        Arguments.of(
            SplitOptions.builder().maxRows(24).indexedMaxFragments(3).unindexedMaxBytes(1).build(),
            1));
  }

  @ParameterizedTest
  @MethodSource("indexLimits")
  void planSplitsByIndex(SplitOptions caps, int tailRows) throws Exception {
    String filter = "id LIKE 'abc%'";
    ScanOptions read = new ScanOptions.Builder().filter(filter).columns(List.of("seq")).build();
    ScanOptions aggregate = aggregateScan("index_splits").filter(filter).build();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = partiallyIndexedDataset(allocator, false)) {
      dataset.delete("seq IN (5, 20)");
      ReadOptions version = new ReadOptions.Builder().setVersion(dataset.version()).build();
      List<Fragment> fragments = dataset.getFragments();
      assertEquals(6, fragments.size());
      List<FragmentSlice> whole = new ArrayList<>();
      for (Fragment fragment : fragments) {
        whole.add(new FragmentSlice(fragment.getId(), 0, 4));
      }
      List<List<FragmentSlice>> expected = new ArrayList<>();
      expected.add(whole.subList(0, 3));
      expected.add(List.of(whole.get(3)));
      for (Fragment fragment : fragments.subList(4, 6)) {
        for (int offset = 0; offset < 4; offset += tailRows) {
          expected.add(List.of(new FragmentSlice(fragment.getId(), offset, tailRows)));
        }
      }
      try (LanceScanner scan = dataset.newScan(read);
          LanceScanner planner = dataset.newScan(aggregate);
          AggregateSplitPlan plan = planner.planAggregateSplits(caps);
          ArrowReader ordinary = planner.scanBatches()) {
        List<List<FragmentSlice>> splits = scan.planSplits(caps);
        assertEquals(expected, splits);
        assertEquals(expected, plan.getSplits());
        SplitOptions general = SplitOptions.builder().maxRows(24).build();
        assertEquals(List.of(whole), scan.planSplits(general));
        try (AggregateSplitPlan original = planner.planAggregateSplits(general)) {
          assertEquals(List.of(whole), original.getSplits());
        }
        List<List<Object>> totals = List.of(List.of(10L, 9L, 113L, 11.3));
        assertEquals(totals, rows(ordinary));

        dataset.delete("seq = 0");
        try (Dataset snapshot = Dataset.open(allocator, path.toString(), version);
            LanceScanner worker = snapshot.newScan(aggregate);
            ArrowReader result = plan.merge(exchange(allocator, worker, plan))) {
          assertEquals(totals, rows(result));
          assertEquals(
              List.of(0, 3, 6, 8, 9, 14, 15, 17, 19, 22), splitSequences(snapshot, read, splits));
        }
      }
    }
  }

  @ParameterizedTest
  @ValueSource(ints = {3, 4, 8})
  void groupedAggregates(int cap) throws Exception {
    checkGrouped(
        "grouped",
        cap,
        List.of(
            List.of("A", 6L, 5L, 24L, 4.8, 2, 12, 20L),
            Arrays.asList("B", 2L, 0L, null, null, null, null, null),
            Arrays.asList(null, 2L, 2L, 10L, 5.0, 5, 5, 5L)));
  }

  @Test
  void rejectEmbeddedWhereInsteadOfCountingAllLiveRows() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator)) {
      // SELECT count(*) FROM source WHERE id < 1 has a FilterRel below the aggregate.
      // Ignoring it would return all 11 live rows for both execution modes.
      ScanOptions embedded = aggregateScan("where").build();
      UnsupportedOperationException error =
          assertThrows(UnsupportedOperationException.class, () -> dataset.newScan(embedded));
      assertTrue(error.getMessage().contains("scanner filter"), error.getMessage());
      try (LanceScanner scanner = dataset.newScan(aggregateScan("count").filter("id < 1").build());
          AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
          ArrowReader ordinary = scanner.scanBatches();
          ArrowReader result = plan.merge(exchange(allocator, scanner, plan))) {
        assertEquals(1L, rows(ordinary).get(0).get(0));
        assertEquals(1L, rows(result).get(0).get(0));
      }
    }
  }

  @Test
  void distinctTuplesFiltersAndOrdering() throws Exception {
    checkGrouped(
        "ordered",
        3,
        List.of(
            Arrays.asList("A", 4L, 3L, 18L, 6.0, 18L, 6L, 2, null, 12),
            Arrays.asList("B", 0L, 0L, null, null, null, 2L, null, null, null),
            Arrays.asList(null, 2L, 0L, 5L, 5.0, 5L, 2L, 5, 5, 5)));
  }

  @ParameterizedTest
  @ValueSource(strings = {"count", "grouped"})
  void emptyWorkerAndEmptyPlan(String query) throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator);
        LanceScanner scanner =
            dataset.newScan(aggregateScan(query).fragmentIds(List.of()).build());
        LanceScanner worker = dataset.newScan(aggregateScan(query).filter("id < 0").build());
        AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
        ArrowReader result = plan.merge(exchange(allocator, scanner, plan));
        ArrowReader empty =
            plan.merge(worker.executeAggregateSplit(List.of(new FragmentSlice(0, 0, 4))))) {
      assertTrue(plan.getSplits().isEmpty());
      try (AggregateSplitPlan limited =
          scanner.planAggregateSplits(SplitOptions.builder().unindexedMaxRows(2).build())) {
        assertTrue(limited.getSplits().isEmpty());
      }
      List<List<Object>> expected =
          query.equals("count") ? List.of(Arrays.asList(0L, null)) : List.of();
      assertEquals(expected, rows(result));
      assertEquals(expected, rows(empty));
    }
  }

  private static class EmptyReader extends ArrowReader {
    private final Schema schema;
    final AtomicInteger closes = new AtomicInteger();

    EmptyReader(BufferAllocator allocator, Schema schema) {
      super(allocator);
      this.schema = schema;
    }

    @Override
    protected Schema readSchema() throws IOException {
      return schema;
    }

    @Override
    public boolean loadNextBatch() throws IOException {
      return false;
    }

    @Override
    public long bytesRead() {
      return 0;
    }

    @Override
    protected void closeReadSource() throws IOException {
      closes.incrementAndGet();
    }
  }

  @Test
  void planAndReadersHaveIndependentLifetimes() throws Exception {
    ScanOptions scan = aggregateScan("count").filter("id < 11").build();
    try (BufferAllocator root = new RootAllocator();
        BufferAllocator allocator = root.newChildAllocator("merge", 0, Long.MAX_VALUE);
        Dataset dataset = createDataset(allocator)) {
      long baseline = allocator.getAllocatedMemory();
      AggregateSplitPlan planned;
      try (LanceScanner planner = dataset.newScan(scan)) {
        planned = planner.planAggregateSplits(SplitOptions.builder().maxRows(12).build());
      }
      try (AggregateSplitPlan plan = planned) {
        ArrowReader partials;
        try (LanceScanner worker = dataset.newScan(scan)) {
          assertEquals(1, plan.getSplits().size());
          partials = worker.executeAggregateSplit(plan.getSplits().get(0));
        }
        Schema schema = plan.getPartialSchema();
        try (ArrowReader result = plan.merge(partials)) {
          plan.close();
          plan.close();
          assertThrows(IllegalStateException.class, plan::getSplits);
          assertThrows(IllegalStateException.class, plan::getPartialSchema);
          try (EmptyReader callerOwned = new EmptyReader(allocator, schema)) {
            assertThrows(IllegalStateException.class, () -> plan.merge(callerOwned));
            assertEquals(0, callerOwned.closes.get());
          }
          assertEquals(List.of(List.of(10L, 4.6)), rows(result));
        }
      }
      assertEquals(baseline, allocator.getAllocatedMemory());
    }
  }

  @Test
  void mergeOwnsTheInputOnFailureAndCancellation() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator);
        LanceScanner scanner = dataset.newScan(aggregateScan("count").build());
        AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build())) {
      Schema schema = plan.getPartialSchema();
      List<Field> fields = new ArrayList<>(schema.getFields());
      Collections.reverse(fields);
      EmptyReader wrong = new EmptyReader(allocator, new Schema(fields));
      assertTrue(
          assertThrows(IllegalArgumentException.class, () -> plan.merge(wrong))
              .getMessage()
              .contains("schema mismatch"));
      assertEquals(1, wrong.closes.get());

      try (VectorSchemaRoot changed = VectorSchemaRoot.create(new Schema(fields), allocator)) {
        EmptyReader switchesWorker =
            new EmptyReader(allocator, schema) {
              private int batches;

              @Override
              public boolean loadNextBatch() {
                return ++batches <= 2;
              }

              @Override
              public VectorSchemaRoot getVectorSchemaRoot() throws IOException {
                return batches < 2 ? super.getVectorSchemaRoot() : changed;
              }
            };
        try (ArrowReader result = plan.merge(switchesWorker)) {
          IOException error = assertThrows(IOException.class, () -> rows(result));
          assertTrue(error.getMessage().contains("schema changed"), error.getMessage());
        }
        assertEquals(1, switchesWorker.closes.get());
      }

      EmptyReader broken =
          new EmptyReader(allocator, schema) {
            @Override
            protected Schema readSchema() throws IOException {
              throw new IOException("schema unavailable");
            }
          };
      assertEquals(
          "schema unavailable",
          assertThrows(LanceException.class, () -> plan.merge(broken)).getCause().getMessage());
      assertEquals(1, broken.closes.get());

      EmptyReader cancelled = new EmptyReader(allocator, schema);
      plan.merge(cancelled).close();
      assertEquals(1, cancelled.closes.get());

      EmptyReader failing =
          new EmptyReader(allocator, schema) {
            private boolean first = true;

            @Override
            public boolean loadNextBatch() throws IOException {
              if (!first) {
                throw new IOException("second worker failed");
              }
              first = false;
              try (ArrowReader worker = scanner.executeAggregateSplit(plan.getSplits().get(0))) {
                assertTrue(worker.loadNextBatch());
                loadRecordBatch(new VectorUnloader(worker.getVectorSchemaRoot()).getRecordBatch());
              }
              return true;
            }
          };
      try (ArrowReader result = plan.merge(failing)) {
        IOException error = assertThrows(IOException.class, () -> rows(result));
        assertTrue(error.getMessage().contains("second worker failed"), error.getMessage());
      }
      assertEquals(1, failing.closes.get());
    }
  }

  @Test
  void inputCanCloseThePlanWhileMergeOpens() throws Exception {
    ExecutorService closer = Executors.newSingleThreadExecutor();
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator);
        LanceScanner scanner = dataset.newScan(aggregateScan("count").build());
        AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build())) {
      EmptyReader input =
          new EmptyReader(allocator, plan.getPartialSchema()) {
            @Override
            protected Schema readSchema() throws IOException {
              try {
                closer.submit(plan::close).get(5, TimeUnit.SECONDS);
              } catch (Exception e) {
                throw new IOException(e);
              }
              return super.readSchema();
            }
          };
      try (ArrowReader result = plan.merge(input)) {
        assertThrows(IllegalStateException.class, plan::getSplits);
        assertEquals(List.of(Arrays.asList(0L, null)), rows(result));
      }
      assertEquals(1, input.closes.get());

      List<FragmentSlice> lazy =
          new AbstractList<>() {
            @Override
            public int size() {
              return 1;
            }

            @Override
            public FragmentSlice get(int i) {
              try {
                closer
                    .submit(
                        () -> {
                          scanner.close();
                          return null;
                        })
                    .get(5, TimeUnit.SECONDS);
              } catch (Exception e) {
                throw new AssertionError(e);
              }
              return new FragmentSlice(0, 0, 1);
            }
          };
      assertThrows(IllegalArgumentException.class, () -> scanner.executeAggregateSplit(lazy));
    } finally {
      closer.shutdownNow();
    }
  }

  @ParameterizedTest
  @CsvSource({"count,-1", "distinct_avg,-1", "count,0", "distinct_avg,0"})
  void decimalAverageScaleAtOpen(String query, int scale) throws Exception {
    Schema schema =
        new Schema(List.of(Field.nullable("id", new ArrowType.Decimal(10, scale, 128))));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      ((DecimalVector) root.getVector(0)).setSafe(0, BigDecimal.valueOf(1, scale));
      root.setRowCount(1);
      write(allocator, root, 1);
      try (Dataset dataset = Dataset.open(path.toString(), allocator);
          LanceScanner rows = dataset.newScan(new ScanOptions.Builder().build());
          LanceScanner scanner = dataset.newScan(aggregateScan(query).build())) {
        SplitOptions caps = SplitOptions.builder().build();
        List<FragmentSlice> split = rows.planSplits(caps).get(0);
        if (scale == 0) {
          try (AggregateSplitPlan plan = scanner.planAggregateSplits(caps);
              ArrowReader ordinary = scanner.scanBatches();
              ArrowReader result = plan.merge(scanner.executeAggregateSplit(split))) {
            List<List<Object>> actual = rows(result);
            assertEquals(rows(ordinary), actual);
            assertEquals(
                0,
                BigDecimal.ONE.compareTo((BigDecimal) actual.get(0).get(actual.get(0).size() - 1)));
          }
          return;
        }
        assertTrue(
            assertThrows(UnsupportedOperationException.class, scanner::scanBatches)
                .getMessage()
                .contains("negative scale"));
        assertTrue(
            assertThrows(
                    UnsupportedOperationException.class, () -> scanner.planAggregateSplits(caps))
                .getMessage()
                .contains("negative scale"));
        assertTrue(
            assertThrows(
                    UnsupportedOperationException.class, () -> scanner.executeAggregateSplit(split))
                .getMessage()
                .contains("negative scale"));
      }
    }
  }

  @ParameterizedTest
  @ValueSource(
      strings = {"Decimal32(9, 2)", "Decimal64(18, 2)", "Decimal128(25, 2)", "Decimal256(40, 2)"})
  void decimalStates(String type) throws Exception {
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("id", new ArrowType.Int(32, true)),
                Field.nullable("k", ArrowType.Utf8.INSTANCE)));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector ids = (IntVector) root.getVector("id");
      ids.setSafe(0, 1);
      ids.setSafe(1, 2);
      ids.setSafe(2, 1);
      root.setRowCount(3);
      write(allocator, root, 2);
      try (Dataset dataset = Dataset.open(path.toString(), allocator)) {
        TestUtils.enableFeatures(dataset, "decimal32_and_decimal64");
        dataset.addColumns(
            new SqlExpressions.Builder()
                .withExpression("x", "arrow_cast(id, '" + type + "')")
                .build(),
            Optional.empty());
        try (LanceScanner scanner = dataset.newScan(aggregateScan("decimal").build());
            AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
            ArrowReader result = plan.merge(exchange(allocator, scanner, plan));
            ArrowReader ordinary = scanner.scanBatches()) {
          List<List<Object>> expected =
              List.of(List.of(new BigDecimal("1.00"), new BigDecimal("2.00"), 2L));
          assertEquals(expected, rows(ordinary));
          assertEquals(expected, rows(result));
          assertEquals(
              ordinary.getVectorSchemaRoot().getSchema(), result.getVectorSchemaRoot().getSchema());
        }
      }
    }
  }

  @Test
  void onlyWorkersUpdateScanStatistics() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        Dataset dataset = createDataset(allocator);
        LanceScanner scanner = dataset.newScan(aggregateScan("count").collectStats(true).build());
        AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build())) {
      assertTrue(scanner.getStats().isEmpty());
      ArrowReader input = exchange(allocator, scanner, plan);
      ScanStats stats = scanner.getStats().orElseThrow();
      try (ArrowReader result = plan.merge(input)) {
        assertEquals(11L, rows(result).get(0).get(0));
      }
      assertEquals(stats, scanner.getStats().orElseThrow());
      try (ArrowReader result = plan.merge(scanner.executeAggregateSplit(List.of()))) {
        assertEquals(List.of(Arrays.asList(0L, null)), rows(result));
      }
    }
  }

  @Test
  void jsonGroupKeysUsePhysicalStatesAndLogicalResults() throws Exception {
    Schema schema =
        new Schema(
            List.of(
                Field.nullable("id", new ArrowType.Int(32, true)), JsonFields.jsonUtf8("k", true)));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      VarCharVector json = (VarCharVector) root.getVector("k");
      json.setSafe(0, new byte[] {'1'});
      json.setSafe(1, new byte[] {'1'});
      root.setRowCount(2);
      write(allocator, root, 1);
      try (Dataset dataset = Dataset.open(path.toString(), allocator);
          LanceScanner scanner = dataset.newScan(aggregateScan("keys").build());
          AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
          ArrowReader ordinary = scanner.scanBatches();
          ArrowReader result = plan.merge(exchange(allocator, scanner, plan))) {
        Field key = plan.getPartialSchema().getFields().get(0);
        assertEquals(ArrowType.LargeBinary.INSTANCE, key.getType());
        assertEquals("lance.json", key.getMetadata().get("ARROW:extension:name"));
        assertEquals(
            ordinary.getVectorSchemaRoot().getSchema(), result.getVectorSchemaRoot().getSchema());
        assertEquals(List.of(List.of("1", 2L)), rows(result));
      }
    }
  }

  @Test
  void groupedExtremaUseTotalOrdering() throws Exception {
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root =
            VectorSchemaRoot.of(new Float8Vector("id", allocator), new IntVector("k", allocator))) {
      double[] values = {-0., Double.NaN, 0., Double.POSITIVE_INFINITY};
      for (int i = 0; i < values.length; i++) {
        ((Float8Vector) root.getVector("id")).setSafe(i, values[i]);
        ((IntVector) root.getVector("k")).setSafe(i, i % 2);
      }
      root.setRowCount(values.length);
      write(allocator, root, 2);
      // Double.equals distinguishes the sign bits of the two zeros.
      double inf = Double.POSITIVE_INFINITY;
      checkExtrema(
          allocator,
          List.of(List.of(0, -0., 0., -0., 0.), List.of(1, inf, Double.NaN, inf, Double.NaN)));
    }
  }

  @Test
  void groupedExtremaIgnoreNullStructsButKeepNullChildren() throws Exception {
    Field struct =
        new Field(
            "id",
            FieldType.nullable(ArrowType.Struct.INSTANCE),
            List.of(Field.nullable("v", new ArrowType.Int(32, true))));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root =
            VectorSchemaRoot.create(
                new Schema(List.of(struct, Field.nullable("k", new ArrowType.Int(32, true)))),
                allocator)) {
      root.allocateNew();
      StructVector values = (StructVector) root.getVector("id");
      values.setIndexDefined(1);
      values.setIndexDefined(2);
      ((IntVector) values.getChild("v")).setSafe(2, 5);
      root.setRowCount(3);
      write(allocator, root, 2);
      Object lo = Collections.singletonMap("v", null);
      Object hi = Collections.singletonMap("v", 5);
      checkExtrema(allocator, List.of(Arrays.asList(null, lo, hi, lo, hi)));
    }
  }

  private void checkExtrema(BufferAllocator allocator, List<List<Object>> expected)
      throws Exception {
    try (Dataset dataset = Dataset.open(path.toString(), allocator);
        LanceScanner scanner = dataset.newScan(aggregateScan("extrema").build());
        AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
        ArrowReader ordinary = scanner.scanBatches();
        ArrowReader result = plan.merge(exchange(allocator, scanner, plan))) {
      assertEquals(expected, rows(ordinary));
      assertEquals(expected, rows(result));
    }
  }

  @Test
  void orderedCandidatesWithStructKeys() throws Exception {
    Field key =
        new Field(
            "id",
            FieldType.nullable(ArrowType.Struct.INSTANCE),
            List.of(Field.nullable("v", new ArrowType.Int(32, true))));
    Schema schema =
        new Schema(
            List.of(
                key,
                Field.nullable("k", ArrowType.Utf8.INSTANCE),
                Field.nullable("x", new ArrowType.Int(32, true)),
                Field.nullable("keep", ArrowType.Bool.INSTANCE)));
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      StructVector keys = (StructVector) root.getVector("id");
      keys.setIndexDefined(0);
      keys.setIndexDefined(1);
      ((IntVector) keys.getChild("v")).setSafe(0, 5);
      IntVector values = (IntVector) root.getVector("x");
      values.setSafe(0, 11);
      values.setSafe(1, 22);
      root.setRowCount(2);
      write(allocator, root, 1);
      try (Dataset dataset = Dataset.open(path.toString(), allocator);
          LanceScanner scanner = dataset.newScan(aggregateScan("ordered").build());
          AggregateSplitPlan plan = scanner.planAggregateSplits(SplitOptions.builder().build());
          ArrowReader ordinary = scanner.scanBatches();
          ArrowReader result = plan.merge(exchange(allocator, scanner, plan))) {
        List<List<Object>> actual = rows(result);
        assertEquals(rows(ordinary), actual);
        // ORDER BY id places the null child after 5. The worker with 22 arrives first.
        assertEquals(List.of(11, 22, 22), actual.get(0).subList(7, 10));
      }
    }
  }

  @Test
  void mergeAcceptsWorkersOnDifferentRoots() throws Exception {
    try (BufferAllocator setup = new RootAllocator();
        Dataset ignored = createDataset(setup)) {}
    String uri = path.toString();
    // The states of this scan include VarChar and LargeList vectors.
    ScanOptions scan = aggregateScan("ordered").filter("id < 11").build();
    // Each dataset has its own root allocator.
    try (Dataset coordinator = Dataset.open().uri(uri).build();
        Dataset dataset1 = Dataset.open().uri(uri).build();
        Dataset dataset2 = Dataset.open().uri(uri).build();
        LanceScanner scanner = coordinator.newScan(scan);
        LanceScanner scanner1 = dataset1.newScan(new ScanOptions.Builder(scan).build());
        LanceScanner scanner2 = dataset2.newScan(new ScanOptions.Builder(scan).build());
        AggregateSplitPlan plan =
            scanner.planAggregateSplits(SplitOptions.builder().maxRows(8).build());
        ArrowReader ordinary = scanner.scanBatches()) {
      assertEquals(2, plan.getSplits().size());
      ArrowReader worker1 = scanner1.executeAggregateSplit(plan.getSplits().get(0));
      ArrowReader worker2 = scanner2.executeAggregateSplit(plan.getSplits().get(1));
      ArrowReader partials =
          new EmptyReader(dataset1.allocator(), null) {
            private ArrowReader current = worker1;

            @Override
            public VectorSchemaRoot getVectorSchemaRoot() throws IOException {
              return current.getVectorSchemaRoot();
            }

            @Override
            public boolean loadNextBatch() throws IOException {
              if (current.loadNextBatch()) {
                return true;
              }
              current = worker2;
              return current.loadNextBatch();
            }

            @Override
            protected void closeReadSource() throws IOException {
              worker1.close();
              worker2.close();
            }
          };
      try (ArrowReader merged = plan.merge(partials)) {
        assertEquals(rows(ordinary), rows(merged));
      }
    }
  }
}
