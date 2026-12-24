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
package org.lance.index;

import org.lance.Dataset;
import org.lance.Fragment;
import org.lance.FragmentMetadata;
import org.lance.FragmentOperation;
import org.lance.MetadataColumns;
import org.lance.SourcedTransaction;
import org.lance.WriteParams;
import org.lance.fragment.OverlayWriter;
import org.lance.index.scalar.ScalarIndexParams;
import org.lance.index.scalar.ZoneStats;
import org.lance.operation.DataOverlay;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BitVector;
import org.apache.arrow.vector.DateDayVector;
import org.apache.arrow.vector.DecimalVector;
import org.apache.arrow.vector.Float4Vector;
import org.apache.arrow.vector.Float8Vector;
import org.apache.arrow.vector.IntVector;
import org.apache.arrow.vector.TimeStampMicroTZVector;
import org.apache.arrow.vector.UInt8Vector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.Text;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.math.BigDecimal;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

/** Tests for {@link Dataset#getZonemapStats(String)} and the {@link ZoneStats} data class. */
public class ZonemapStatsTest {

  private static Schema intSchema() {
    return new Schema(
        Arrays.asList(
            Field.nullable("id", new ArrowType.Int(32, true)),
            Field.nullable("value", new ArrowType.Int(32, true))),
        null);
  }

  /** Write a single fragment with sequential integer values. */
  private Dataset writeIntFragment(
      BufferAllocator allocator, String path, long version, int startValue, int rowCount) {
    Schema schema = intSchema();
    List<FragmentMetadata> metas;
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      IntVector idVec = (IntVector) root.getVector("id");
      IntVector valVec = (IntVector) root.getVector("value");
      for (int i = 0; i < rowCount; i++) {
        idVec.setSafe(i, startValue + i);
        valVec.setSafe(i, (startValue + i) * 10);
      }
      root.setRowCount(rowCount);
      metas = Fragment.create(path, allocator, root, new WriteParams.Builder().build());
    }
    FragmentOperation.Append appendOp = new FragmentOperation.Append(metas);
    return Dataset.commit(allocator, path, appendOp, Optional.of(version));
  }

  private static Schema uint64Schema() {
    return new Schema(
        Collections.singletonList(Field.nullable("u", new ArrowType.Int(64, false))), null);
  }

  /**
   * Write one fragment with a single UInt64 column. Values are raw 64-bit patterns, so a negative
   * Java long stands for an unsigned value at or above 2^63.
   */
  private static void writeUInt64ZonemapFixture(
      BufferAllocator allocator, String path, long[] values, int rowsPerZone) {
    Schema schema = uint64Schema();
    try (Dataset ds = Dataset.create(allocator, path, schema, new WriteParams.Builder().build())) {
      // empty
    }
    List<FragmentMetadata> metas;
    try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
      root.allocateNew();
      UInt8Vector u = (UInt8Vector) root.getVector("u");
      for (int i = 0; i < values.length; i++) {
        u.setSafe(i, values[i]);
      }
      root.setRowCount(values.length);
      metas = Fragment.create(path, allocator, root, new WriteParams.Builder().build());
    }
    Dataset.commit(allocator, path, new FragmentOperation.Append(metas), Optional.of(1L)).close();

    try (Dataset dataset = Dataset.open(path, allocator)) {
      ScalarIndexParams params =
          ScalarIndexParams.create("zonemap", "{\"rows_per_zone\": " + rowsPerZone + "}");
      IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
      dataset.createIndex(
          Collections.singletonList("u"),
          IndexType.ZONEMAP,
          Optional.of("u_zm"),
          indexParams,
          true);
    }
  }

  // -------------------------------------------------------
  // ZoneStats data class tests
  // -------------------------------------------------------

  @Test
  public void testZoneStatsGetters() {
    ZoneStats stats = new ZoneStats(3, 100, 50, 10L, 99L, 5);
    assertEquals(3, stats.getFragmentId());
    assertEquals(100, stats.getZoneStart());
    assertEquals(50, stats.getZoneLength());
    assertEquals(10L, stats.getMin());
    assertEquals(99L, stats.getMax());
    assertEquals(5, stats.getNullCount());
  }

  @Test
  public void testZoneStatsNullMinMax() {
    ZoneStats stats = new ZoneStats(0, 0, 10, null, null, 10);
    assertNull(stats.getMin());
    assertNull(stats.getMax());
    assertEquals(10, stats.getNullCount());
  }

  @Test
  public void testZoneStatsToString() {
    ZoneStats stats = new ZoneStats(1, 0, 100, 0L, 99L, 0);
    String str = stats.toString();
    assertTrue(str.contains("fragmentId=1"));
    assertTrue(str.contains("min=0"));
    assertTrue(str.contains("max=99"));
  }

  // -------------------------------------------------------
  // getZonemapStats integration tests
  // -------------------------------------------------------

  @Test
  public void testGetZonemapStatsNoIndex(@TempDir Path tempDir) {
    String path = tempDir.resolve("no_index").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset dataset =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        List<ZoneStats> stats = dataset.getZonemapStats("id");
        assertNotNull(stats);
        assertTrue(stats.isEmpty());
      }
    }
  }

  @Test
  public void testGetZonemapStatsNonexistentColumn(@TempDir Path tempDir) {
    String path = tempDir.resolve("bad_col").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset dataset =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        assertThrows(IllegalArgumentException.class, () -> dataset.getZonemapStats("nonexistent"));
      }
    }
  }

  @Test
  public void testGetZonemapStatsWithData(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("with_data").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        // empty
      }
      Dataset ds2 = writeIntFragment(allocator, path, 1, 0, 100);
      ds2.close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        dataset.createIndex(
            Collections.singletonList("value"),
            IndexType.ZONEMAP,
            Optional.of("value_zm"),
            indexParams,
            true);

        List<ZoneStats> stats = dataset.getZonemapStats("value");
        assertNotNull(stats);
        assertFalse(stats.isEmpty());

        for (ZoneStats z : stats) {
          assertEquals(0, z.getFragmentId());
          assertNotNull(z.getMin());
          assertNotNull(z.getMax());
          assertTrue(z.getZoneLength() > 0);
        }

        ZoneStats first = stats.get(0);
        assertTrue(
            ((Number) first.getMin()).longValue() <= 0,
            "First zone min should be <= 0, got: " + first.getMin());

        ZoneStats last = stats.get(stats.size() - 1);
        assertTrue(
            ((Number) last.getMax()).longValue() >= 990,
            "Last zone max should be >= 990, got: " + last.getMax());
      }
    }
  }

  @Test
  public void testGetZonemapStatsMultiFragment(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("multi_frag").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        // empty
      }
      Dataset ds2 = writeIntFragment(allocator, path, 1, 0, 50);
      ds2.close();
      Dataset ds3 = writeIntFragment(allocator, path, 2, 50, 50);
      ds3.close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        assertEquals(2, dataset.getFragments().size());

        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        dataset.createIndex(
            Collections.singletonList("value"),
            IndexType.ZONEMAP,
            Optional.of("value_zm"),
            indexParams,
            true);

        List<ZoneStats> stats = dataset.getZonemapStats("value");
        assertNotNull(stats);
        assertFalse(stats.isEmpty());

        Set<Integer> fragmentIds = new HashSet<>();
        for (ZoneStats z : stats) {
          fragmentIds.add(z.getFragmentId());
        }
        assertEquals(2, fragmentIds.size(), "Expected zones from 2 fragments, got: " + fragmentIds);
      }
    }
  }

  @Test
  public void testGetZonemapStatsCommittedSegments(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("segmented_zonemap_stats").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        // empty
      }
      Dataset ds2 = writeIntFragment(allocator, path, 1, 0, 50);
      ds2.close();
      Dataset ds3 = writeIntFragment(allocator, path, 2, 50, 50);
      ds3.close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        List<Fragment> fragments = dataset.getFragments();
        assertEquals(2, fragments.size());

        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();

        Index firstSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList("value"), IndexType.ZONEMAP, indexParams)
                    .withIndexName("value_zm")
                    .withFragmentIds(Collections.singletonList(fragments.get(0).getId()))
                    .build());
        Index secondSegment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList("value"), IndexType.ZONEMAP, indexParams)
                    .withIndexName("value_zm")
                    .withFragmentIds(Collections.singletonList(fragments.get(1).getId()))
                    .build());

        dataset.commitExistingIndexSegments(
            "value_zm", "value", List.of(firstSegment, secondSegment));

        List<ZoneStats> stats = dataset.getZonemapStats("value");
        assertNotNull(stats);
        assertFalse(stats.isEmpty());

        Set<Integer> fragmentIds = new HashSet<>();
        for (ZoneStats z : stats) {
          fragmentIds.add(z.getFragmentId());
        }
        assertEquals(2, fragmentIds.size(), "Expected zones from 2 committed segments");
      }
    }
  }

  @Test
  public void testGetAllZonemapStatsReadsEveryZonemap(@TempDir Path tempDir) {
    String path = tempDir.resolve("all_zonemaps").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build()).close();
      writeIntFragment(allocator, path, 1, 0, 50).close();
      writeIntFragment(allocator, path, 2, 50, 50).close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        IndexParams indexParams =
            IndexParams.builder()
                .setScalarIndexParams(ScalarIndexParams.create("zonemap", "{}"))
                .build();
        Map<String, UUID> segments = new HashMap<>();
        for (String name : Arrays.asList("zm_a", "zm_b")) {
          Index index =
              dataset.createIndex(
                  IndexOptions.builder(
                          Collections.singletonList("value"), IndexType.ZONEMAP, indexParams)
                      .withIndexName(name)
                      .build());
          segments.put(name, index.uuid());
        }

        // The original method still reads one zonemap, and names it too.
        List<ZoneStats> first = dataset.getZonemapStats("value");
        assertEquals(2, first.size());
        for (ZoneStats zone : first) {
          assertEquals(segments.get(zone.getIndexName()), zone.getSegmentUuid());
        }
        List<ZoneStats> stats = dataset.getAllZonemapStats("value");
        assertEquals(4, stats.size());
        for (ZoneStats zone : stats) {
          assertEquals(segments.get(zone.getIndexName()), zone.getSegmentUuid());
        }
        // A quoted column name finds the same zonemaps.
        assertEquals(4, dataset.getAllZonemapStats("`value`").size());
        assertTrue(dataset.getAllZonemapStats("id").isEmpty());
      }
    }
  }

  @Test
  public void testZoneBoundsPredateNewerOverlay(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("overlay_after_zonemap").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build()).close();
      writeIntFragment(allocator, path, 1, 0, 50).close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        IndexParams indexParams =
            IndexParams.builder()
                .setScalarIndexParams(ScalarIndexParams.create("zonemap", "{}"))
                .build();
        Index segment =
            dataset.createIndex(
                IndexOptions.builder(
                        Collections.singletonList("value"), IndexType.ZONEMAP, indexParams)
                    .withIndexName("zm")
                    .build());

        // The zone's max is 490. An overlay then moves the first row's value above it.
        Fragment fragment = dataset.getFragments().get(0);
        DataOverlay.DataOverlayGroup group;
        try (OverlayWriter writer = fragment.writeOverlay(Collections.singletonList("value"));
            VectorSchemaRoot batch =
                VectorSchemaRoot.of(
                    new UInt8Vector(MetadataColumns.ROWADDR, allocator),
                    new IntVector("value", allocator))) {
          batch.allocateNew();
          ((UInt8Vector) batch.getVector(0)).setSafe(0, (long) fragment.getId() << 32);
          ((IntVector) batch.getVector(1)).setSafe(0, 1000);
          batch.setRowCount(1);
          writer.writeBatch(batch);
          group = writer.finish().orElseThrow();
        }

        try (SourcedTransaction staged =
                dataset
                    .newTransactionBuilder()
                    .operation(
                        DataOverlay.builder().groups(Collections.singletonList(group)).build())
                    .build();
            Dataset committed = staged.commit()) {
          // The fragment is still in the dataset and in the segment's fragment set, yet the
          // zone keeps the bounds from before the overlay.
          List<ZoneStats> zones = committed.getAllZonemapStats("value");
          assertEquals(1, zones.size());
          ZoneStats zone = zones.get(0);
          assertEquals(fragment.getId(), zone.getFragmentId());
          Index listed =
              committed.getIndexes().stream()
                  .filter(index -> index.uuid().equals(segment.uuid()))
                  .findFirst()
                  .orElseThrow();
          assertTrue(listed.fragments().orElseThrow().contains(zone.getFragmentId()));
          assertEquals(490L, ((Number) zone.getMax()).longValue());

          // The overlay file is what tells a caller not to prune this fragment by that zone.
          assertEquals(1, committed.getColumnLayoutStatistics().getOverlayCounts()[0]);
          assertEquals(1, committed.countRows("value = 1000"));
        }
      }
    }
  }

  @Test
  public void testGetZonemapStatsWrongColumnReturnsEmpty(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("wrong_col").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        // empty
      }
      Dataset ds2 = writeIntFragment(allocator, path, 1, 0, 100);
      ds2.close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        dataset.createIndex(
            Collections.singletonList("value"),
            IndexType.ZONEMAP,
            Optional.of("value_zm"),
            indexParams,
            true);

        List<ZoneStats> stats = dataset.getZonemapStats("id");
        assertNotNull(stats);
        assertTrue(stats.isEmpty(), "Expected empty for non-indexed column");
      }
    }
  }

  @Test
  public void testGetZonemapStatsReportsNanCount(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("nan_col").toString();
    Schema schema =
        new Schema(
            Collections.singletonList(
                Field.nullable(
                    "score", new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE))),
            null);
    int rowCount = 100;
    int nanCount = 3;
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, schema, new WriteParams.Builder().build())) {
        // empty
      }
      List<FragmentMetadata> metas;
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        root.allocateNew();
        Float8Vector scores = (Float8Vector) root.getVector("score");
        for (int i = 0; i < rowCount; i++) {
          scores.setSafe(i, i < nanCount ? Double.NaN : (double) i);
        }
        root.setRowCount(rowCount);
        metas = Fragment.create(path, allocator, root, new WriteParams.Builder().build());
      }
      Dataset.commit(allocator, path, new FragmentOperation.Append(metas), Optional.of(1L)).close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        dataset.createIndex(
            Collections.singletonList("score"),
            IndexType.ZONEMAP,
            Optional.of("score_zm"),
            indexParams,
            true);

        // 100 rows fit in one zone. The bounds exclude NaN; the count is the
        // only trace of it.
        List<ZoneStats> stats = dataset.getZonemapStats("score");
        assertEquals(1, stats.size());
        ZoneStats zone = stats.get(0);
        assertEquals(nanCount, zone.getNanCount());
        assertEquals((double) nanCount, zone.getMin());
        assertEquals((double) (rowCount - 1), zone.getMax());
      }
    }
  }

  @Test
  public void testGetZonemapStatsUnsupportedTypeReturnsEmpty(@TempDir Path tempDir)
      throws Exception {
    String path = tempDir.resolve("decimal_col").toString();
    Schema schema =
        new Schema(
            Collections.singletonList(Field.nullable("amount", new ArrowType.Decimal(10, 2, 128))),
            null);
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset ds =
          Dataset.create(allocator, path, schema, new WriteParams.Builder().build())) {
        // empty
      }
      List<FragmentMetadata> metas;
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        root.allocateNew();
        DecimalVector amounts = (DecimalVector) root.getVector("amount");
        for (int i = 0; i < 100; i++) {
          amounts.setSafe(i, new BigDecimal(i).movePointLeft(2));
        }
        root.setRowCount(100);
        metas = Fragment.create(path, allocator, root, new WriteParams.Builder().build());
      }
      Dataset.commit(allocator, path, new FragmentOperation.Append(metas), Optional.of(1L)).close();

      try (Dataset dataset = Dataset.open(path, allocator)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        dataset.createIndex(
            Collections.singletonList("amount"),
            IndexType.ZONEMAP,
            Optional.of("amount_zm"),
            indexParams,
            true);

        // Decimal bounds have no Comparable representation: no stats, rather
        // than null bounds that would read as "all null".
        assertTrue(dataset.listIndexes().contains("amount_zm"));
        assertTrue(dataset.getZonemapStats("amount").isEmpty());
      }
    }
  }

  @Test
  public void testGetZonemapStatsUInt64LongMaxValue(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("uint64_long_max").toString();
    long[] values = new long[100];
    for (int i = 0; i < values.length; i++) {
      values[i] = i;
    }
    values[99] = Long.MAX_VALUE;

    try (BufferAllocator allocator = new RootAllocator()) {
      writeUInt64ZonemapFixture(allocator, path, values, 50);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        assertTrue(dataset.listIndexes().contains("u_zm"));
        List<ZoneStats> stats = dataset.getZonemapStats("u");
        assertEquals(2, stats.size());

        assertEquals(Long.valueOf(0L), stats.get(0).getMin());
        assertEquals(Long.valueOf(49L), stats.get(0).getMax());
        assertEquals(Long.valueOf(50L), stats.get(1).getMin());
        assertEquals(
            Long.valueOf(Long.MAX_VALUE),
            stats.get(1).getMax(),
            "UInt64 max at Long.MAX_VALUE must be returned exactly");
      }
    }
  }

  @Test
  public void testGetZonemapStatsUInt64AboveLongMaxValue(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("uint64_above_long_max").toString();
    // 2^63 is the first unsigned value a Java long cannot hold; its raw 64-bit
    // pattern 0x8000000000000000 reads as Long.MIN_VALUE.
    long firstUnrepresentable = Long.MIN_VALUE;
    long[] values = new long[100];
    for (int i = 0; i < values.length; i++) {
      values[i] = i < 50 ? i : firstUnrepresentable + (i - 50);
    }

    try (BufferAllocator allocator = new RootAllocator()) {
      writeUInt64ZonemapFixture(allocator, path, values, 50);
      try (Dataset dataset = Dataset.open(path, allocator)) {
        assertTrue(dataset.listIndexes().contains("u_zm"));
        // The first zone is entirely representable, so a per-zone fallback
        // would return it instead of emptying the whole column.
        assertTrue(
            dataset.getZonemapStats("u").isEmpty(),
            "A UInt64 bound above Long.MAX_VALUE must empty the whole column");
      }
    }
  }

  @Test
  public void testGetZonemapStatsBoundTypes(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("bound_types").toString();
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("s", new ArrowType.Utf8()),
                Field.nullable("b", new ArrowType.Bool()),
                Field.nullable("d", new ArrowType.Date(DateUnit.DAY)),
                Field.nullable("ts", new ArrowType.Timestamp(TimeUnit.MICROSECOND, "UTC")),
                Field.nullable("f", new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE))),
            null);
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset.create(allocator, path, schema, new WriteParams.Builder().build()).close();
      List<FragmentMetadata> metas;
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        root.allocateNew();
        // Rows 0 and 1 hold values and make the first zone; rows 2 and 3 are null.
        VarCharVector s = (VarCharVector) root.getVector("s");
        s.setSafe(0, new Text("\u00e9\u4e2d"));
        s.setSafe(1, new Text("b"));
        BitVector b = (BitVector) root.getVector("b");
        b.setSafe(0, 1);
        b.setSafe(1, 0);
        DateDayVector d = (DateDayVector) root.getVector("d");
        d.setSafe(0, 19000);
        d.setSafe(1, -1);
        TimeStampMicroTZVector ts = (TimeStampMicroTZVector) root.getVector("ts");
        ts.setSafe(0, 1_700_000_000_000_001L);
        ts.setSafe(1, -5L);
        Float4Vector f = (Float4Vector) root.getVector("f");
        f.setSafe(0, 1.5f);
        f.setSafe(1, -0.25f);
        root.setRowCount(4);
        metas = Fragment.create(path, allocator, root, new WriteParams.Builder().build());
      }
      Dataset.commit(allocator, path, new FragmentOperation.Append(metas), Optional.of(1L)).close();

      Map<String, Comparable<?>[]> expected = new HashMap<>();
      expected.put("s", new Comparable<?>[] {"b", "\u00e9\u4e2d"});
      expected.put("b", new Comparable<?>[] {false, true});
      expected.put("d", new Comparable<?>[] {-1L, 19000L});
      expected.put("ts", new Comparable<?>[] {-5L, 1_700_000_000_000_001L});
      expected.put("f", new Comparable<?>[] {-0.25, 1.5});
      try (Dataset dataset = Dataset.open(path, allocator)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{\"rows_per_zone\": 2}");
        IndexParams indexParams = IndexParams.builder().setScalarIndexParams(params).build();
        for (String column : expected.keySet()) {
          dataset.createIndex(
              Collections.singletonList(column),
              IndexType.ZONEMAP,
              Optional.of(column + "_zm"),
              indexParams,
              true);
          List<ZoneStats> stats = dataset.getZonemapStats(column);
          assertEquals(2, stats.size(), column);
          assertEquals(expected.get(column)[0], stats.get(0).getMin(), column);
          assertEquals(expected.get(column)[1], stats.get(0).getMax(), column);
          assertEquals(0, stats.get(0).getNullCount(), column);
          assertNull(stats.get(1).getMin(), column);
          assertNull(stats.get(1).getMax(), column);
          assertEquals(2, stats.get(1).getNullCount(), column);
          assertEquals(2, stats.get(1).getZoneStart(), column);
          List<ZoneStats> all = dataset.getAllZonemapStats(column);
          assertEquals(stats.toString(), all.toString(), column);
        }
      }
    }
  }

  @Test
  public void testGetZonemapStatsIgnoresAllocatorLimit(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("allocator_limit").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build()).close();
      try (Dataset dataset = writeIntFragment(allocator, path, 1, 0, 50)) {
        ScalarIndexParams params = ScalarIndexParams.create("zonemap", "{}");
        dataset.createIndex(
            Collections.singletonList("value"),
            IndexType.ZONEMAP,
            Optional.of("value_zm"),
            IndexParams.builder().setScalarIndexParams(params).build(),
            true);
      }
    }
    try (BufferAllocator limited = new RootAllocator(64);
        Dataset dataset = Dataset.open(path, limited)) {
      assertEquals(1, dataset.getZonemapStats("value").size());
      assertEquals(1, dataset.getAllZonemapStats("value").size());
    }
  }

  @Test
  public void testGetZonemapStatsNullArgument(@TempDir Path tempDir) {
    String path = tempDir.resolve("null_arg").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset dataset =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        assertThrows(IllegalArgumentException.class, () -> dataset.getZonemapStats(null));
      }
    }
  }

  @Test
  public void testGetZonemapStatsEmptyArgument(@TempDir Path tempDir) {
    String path = tempDir.resolve("empty_arg").toString();
    try (BufferAllocator allocator = new RootAllocator()) {
      try (Dataset dataset =
          Dataset.create(allocator, path, intSchema(), new WriteParams.Builder().build())) {
        assertThrows(IllegalArgumentException.class, () -> dataset.getZonemapStats(""));
      }
    }
  }
}
