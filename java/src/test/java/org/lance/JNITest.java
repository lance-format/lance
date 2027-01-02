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

import org.lance.compaction.Compaction;
import org.lance.compaction.CompactionOptions;
import org.lance.index.DistanceType;
import org.lance.index.IndexParams;
import org.lance.index.vector.HnswBuildParams;
import org.lance.index.vector.IvfBuildParams;
import org.lance.index.vector.PQBuildParams;
import org.lance.index.vector.RQBuildParams;
import org.lance.index.vector.RQModel;
import org.lance.index.vector.RQRotationType;
import org.lance.index.vector.SQBuildParams;
import org.lance.index.vector.VectorIndexParams;
import org.lance.ipc.ApproxMode;
import org.lance.ipc.Query;
import org.lance.ipc.ScanOptions;
import org.lance.test.JniTestHelper;

import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.ConcurrentModificationException;
import java.util.Iterator;
import java.util.LinkedList;
import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class JNITest {
  @BeforeAll
  public static void loadNativeLibrary() {
    JniLoader.ensureLoaded();
  }

  @ParameterizedTest
  @CsvSource({
    "usize, 0", "usize, 2147483647",
    "u32, 0", "u32, 2147483647",
    "u8, 0", "u8, 127"
  })
  public void testUnsignedIntegerFromMethod(String targetType, int value) {
    String getter = targetType.equals("u8") ? "byteValue" : "intValue";
    assertEquals(
        Long.valueOf(value), JniTestHelper.getIntegerFromMethod(value, getter, targetType));
  }

  @ParameterizedTest
  @CsvSource({
    "usize, -1", "usize, -2147483648",
    "u32, -1", "u32, -2147483648",
    "u8, -1", "u8, -128"
  })
  public void testUnsignedIntegerFromMethodRejectsNegativeValues(String targetType, int value) {
    String getter = targetType.equals("u8") ? "byteValue" : "intValue";
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> JniTestHelper.getIntegerFromMethod(value, getter, targetType));
    assertTrue(error.getMessage().contains(getter + " returned " + value), error.getMessage());
    assertTrue(error.getMessage().contains("as " + targetType), error.getMessage());
  }

  @ParameterizedTest
  @ValueSource(longs = {0L, Long.MAX_VALUE})
  public void testU64FromMethod(long value) {
    assertEquals(
        Long.valueOf(value), JniTestHelper.getIntegerFromMethod(value, "longValue", "u64"));
  }

  @ParameterizedTest
  @ValueSource(longs = {-1L, Long.MIN_VALUE})
  public void testU64FromMethodRejectsNegativeValues(long value) {
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> JniTestHelper.getIntegerFromMethod(value, "longValue", "u64"));
    assertTrue(error.getMessage().contains("longValue returned " + value), error.getMessage());
    assertTrue(error.getMessage().contains("as u64"), error.getMessage());
  }

  @ParameterizedTest
  @CsvSource({"-2147483648, 2147483648", "-1, 4294967295", "0, 0", "2147483647, 2147483647"})
  public void testU32BitsFromMethod(int value, long expected) {
    assertEquals(
        Long.valueOf(expected), JniTestHelper.getIntegerFromMethod(value, "intValue", "u32_bits"));
  }

  @ParameterizedTest
  @ValueSource(longs = {Long.MIN_VALUE, -1L, 0L, Long.MAX_VALUE})
  public void testU64BitsFromMethod(long value) {
    assertEquals(
        Long.valueOf(value), JniTestHelper.getIntegerFromMethod(value, "longValue", "u64_bits"));
  }

  @ParameterizedTest
  @ValueSource(longs = {Long.MIN_VALUE, -1L, 0L, Long.MAX_VALUE})
  public void testU64BitsOpt(long value) {
    assertEquals(
        Long.valueOf(value),
        JniTestHelper.getIntegerFromMethod(
            new OptionalValue(Optional.of(value)), "getValue", "u64_bits_opt"));
  }

  @ParameterizedTest
  @CsvSource({
    "optional_usize, 0",
    "optional_usize, 2147483647",
    "optional_u32, 0",
    "optional_u32, 2147483647",
    "optional_u8, 0",
    "optional_u8, 255",
    "optional_i32, -2147483648",
    "optional_i32, -1",
    "optional_i32, 2147483647"
  })
  public void testOptionalIntegerFromMethod(String targetType, int value) {
    OptionalValue object = new OptionalValue(Optional.of(value));
    assertEquals(
        Long.valueOf(value), JniTestHelper.getIntegerFromMethod(object, "getValue", targetType));
  }

  @ParameterizedTest
  @CsvSource({
    "optional_usize, -1", "optional_usize, -2147483648",
    "optional_u32, -1", "optional_u32, -2147483648",
    "optional_u8, -1", "optional_u8, 256"
  })
  public void testOptionalIntegerFromMethodRejectsOutOfRangeValues(String targetType, int value) {
    OptionalValue object = new OptionalValue(Optional.of(value));
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> JniTestHelper.getIntegerFromMethod(object, "getValue", targetType));
    assertTrue(error.getMessage().contains("getValue returned " + value), error.getMessage());
    assertTrue(
        error.getMessage().contains("as " + targetType.substring("optional_".length())),
        error.getMessage());
  }

  @ParameterizedTest
  @CsvSource({
    "optional_u64, 0",
    "optional_u64, 9223372036854775807",
    "u64_opt, 0",
    "u64_opt, 9223372036854775807",
    "optional_i64, -9223372036854775808",
    "optional_i64, -1",
    "optional_i64, 9223372036854775807"
  })
  public void testOptionalLongFromMethod(String targetType, long value) {
    OptionalValue object = new OptionalValue(Optional.of(value));
    assertEquals(
        Long.valueOf(value), JniTestHelper.getIntegerFromMethod(object, "getValue", targetType));
  }

  @ParameterizedTest
  @CsvSource({
    "optional_u64, -1, getValue",
    "optional_u64, -9223372036854775808, getValue",
    "u64_opt, -1, longValue",
    "u64_opt, -9223372036854775808, longValue"
  })
  public void testOptionalU64RejectsNegativeValues(
      String targetType, long value, String errorGetter) {
    OptionalValue object = new OptionalValue(Optional.of(value));
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> JniTestHelper.getIntegerFromMethod(object, "getValue", targetType));
    assertTrue(error.getMessage().contains(errorGetter + " returned " + value), error.getMessage());
    assertTrue(error.getMessage().contains("as u64"), error.getMessage());
  }

  @ParameterizedTest
  @ValueSource(
      strings = {
        "optional_usize",
        "optional_u8",
        "optional_u32",
        "optional_u64",
        "u64_opt",
        "u64_bits_opt",
        "optional_i32",
        "optional_i64"
      })
  public void testOptionalIntegerFromMethodAbsentValues(String targetType) {
    assertNull(
        JniTestHelper.getIntegerFromMethod(
            new OptionalValue(Optional.empty()), "getValue", targetType));
    assertNull(JniTestHelper.getIntegerFromMethod(new OptionalValue(null), "getValue", targetType));
  }

  public static class OptionalValue {
    private final Optional<? extends Number> value;

    public OptionalValue(Optional<? extends Number> value) {
      this.value = value;
    }

    public Optional<? extends Number> getValue() {
      return value;
    }
  }

  @Test
  public void testInts() {
    List<Integer> ints =
        new LinkedList<>(Arrays.asList(Integer.MIN_VALUE, 0, 42, 42, Integer.MAX_VALUE));
    JniTestHelper.parseInts(ints);
    int[] buffer = new int[ints.size()];
    assertTrue(JniCollections.unboxInts(ints.iterator(), buffer, ints.size(), false));
    List<Integer> result = new ArrayList<>();
    JniCollections.boxInts(result, buffer, buffer.length);
    assertEquals(ints, result);
    RuntimeException error =
        assertThrows(
            RuntimeException.class, () -> JniTestHelper.parseInts(Arrays.asList(1, null, 2)));
    assertEquals(RuntimeException.class, error.getClass());
  }

  @Test
  public void testLongs() {
    List<Long> longs = Arrays.asList(Long.MIN_VALUE, 0L, 1L << 40, Long.MAX_VALUE);
    JniTestHelper.parseLongs(longs);
    long[] buffer = new long[longs.size()];
    assertTrue(JniCollections.unboxLongs(longs.iterator(), buffer, longs.size(), false));
    List<Long> result = new ArrayList<>();
    JniCollections.boxLongs(result, buffer, buffer.length);
    assertEquals(longs, result);
    JniTestHelper.parseLongs(List.of());
  }

  @Test
  public void testNumericConversionsUseNumberMethods() {
    List<Number> values = List.of(7L, 42);
    int[] ints = new int[2];
    long[] longs = new long[2];
    assertTrue(JniCollections.unboxInts(values.iterator(), ints, 2, true));
    assertTrue(JniCollections.unboxLongs(values.iterator(), longs, 2, true));
    assertArrayEquals(new int[] {7, 42}, ints);
    assertArrayEquals(new long[] {7, 42}, longs);
    assertThrows(
        ClassCastException.class,
        () -> JniCollections.unboxInts(values.iterator(), ints, 2, false));
    assertThrows(
        ClassCastException.class,
        () -> JniCollections.unboxLongs(values.iterator(), longs, 2, false));
  }

  @ParameterizedTest
  @ValueSource(ints = {2, 16_385})
  public void testUnboxingRejectsShrinkingLists(int size) {
    class ShrinkingList<T> extends LinkedList<T> {
      ShrinkingList(List<T> values) {
        super(values);
      }

      @Override
      public Iterator<T> iterator() {
        // Simulate a removal between sizing the array and starting iteration.
        removeLast();
        return super.iterator();
      }
    }

    assertThrows(
        ConcurrentModificationException.class,
        () -> JniTestHelper.parseInts(new ShrinkingList<>(Collections.nCopies(size, 7))));
    assertThrows(
        ConcurrentModificationException.class,
        () -> JniTestHelper.parseLongs(new ShrinkingList<>(Collections.nCopies(size, 7L))));
  }

  @Test
  public void testUnboxingRejectsExtraElementsAndLateNulls() {
    List<Integer> growing =
        new LinkedList<>(Collections.nCopies(16_384, 1)) {
          @Override
          public Iterator<Integer> iterator() {
            addLast(2);
            return super.iterator();
          }
        };
    assertThrows(ConcurrentModificationException.class, () -> JniTestHelper.parseInts(growing));
    List<Long> values = new LinkedList<>(Collections.nCopies(16_384, 1L));
    values.add(null);
    RuntimeException error =
        assertThrows(RuntimeException.class, () -> JniTestHelper.parseLongs(values));
    assertEquals(RuntimeException.class, error.getClass());
  }

  @Test
  public void testIntsOpt() {
    JniTestHelper.parseIntsOpt(Optional.of(Arrays.asList(1, 2, 3)));
  }

  @Test
  public void testQuery() {
    Query defaultQuery =
        new Query.Builder().setColumn("column").setKey(new float[] {1.0f, 2.0f, 3.0f}).build();
    assertEquals(ApproxMode.NORMAL, defaultQuery.getApproxMode());
    assertEquals(Optional.empty(), defaultQuery.getLowerBound());
    assertEquals(Optional.empty(), defaultQuery.getUpperBound());
    assertEquals(0.5, defaultQuery.getSearchEffort());
    assertEquals(Optional.empty(), defaultQuery.getSearchEffortOption());
    assertFalse(defaultQuery.getQuantizedRefineFactor().isPresent());

    Query nprobesQuery =
        new Query.Builder()
            .setColumn("column")
            .setKey(new float[] {1.0f, 2.0f, 3.0f})
            .setNprobes(20)
            .build();
    assertEquals(20, nprobesQuery.getMinimumNprobes());
    assertEquals(Optional.of(20), nprobesQuery.getMaximumNprobes());

    Query query =
        new Query.Builder()
            .setColumn("column")
            .setKey(new float[] {1.0f, 2.0f, 3.0f})
            .setK(10)
            .setLowerBound(1.5f)
            .setUpperBound(2.5f)
            .setNprobes(20)
            .setEf(30)
            .setRefineFactor(40)
            .setQuantizedRefineFactor(4)
            .setDistanceType(DistanceType.L2)
            .setUseIndex(true)
            .setQueryParallelism(-1)
            .setApproxMode(ApproxMode.ACCURATE)
            .build();
    assertEquals(Optional.of(1.5f), query.getLowerBound());
    assertEquals(Optional.of(2.5f), query.getUpperBound());
    JniTestHelper.parseQuery(Optional.of(query));
    assertEquals(Optional.of(4), query.getQuantizedRefineFactor());

    assertThrows(
        IllegalArgumentException.class,
        () ->
            new Query.Builder()
                .setColumn("column")
                .setKey(new float[] {1.0f})
                .setQuantizedRefineFactor(0)
                .build());
  }

  @ParameterizedTest
  @ValueSource(doubles = {0.0, 0.25, 0.5, 0.75, 1.0})
  public void testSearchEffort(double effort) {
    Query query =
        new Query.Builder()
            .setColumn("vector")
            .setKey(new float[] {1, 2})
            .setSearchEffort(effort)
            .build();
    assertEquals(effort, query.getSearchEffort());
    assertEquals(Optional.of(effort), query.getSearchEffortOption());
    JniTestHelper.parseQuery(Optional.of(query));
  }

  @ParameterizedTest
  @ValueSource(
      doubles = {-0.1, 1.1, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY})
  public void testInvalidSearchEffort(double effort) {
    Query query =
        new Query.Builder()
            .setColumn("vector")
            .setKey(new float[] {1, 2})
            .setSearchEffort(effort)
            .build();
    assertThrows(
        IllegalArgumentException.class, () -> JniTestHelper.parseQuery(Optional.of(query)));
  }

  @ParameterizedTest
  @ValueSource(doubles = {0.0, 0.25, 0.5, 0.75, 1.0})
  public void testSearchEffortNprobesPriority(double effort) {
    Query.Builder builder =
        new Query.Builder()
            .setColumn("vector")
            .setKey(new float[] {1, 2})
            .setNprobes(2)
            .setSearchEffort(effort);
    Query query = builder.build();
    assertEquals(1, query.getMinimumNprobes());
    assertEquals(Optional.empty(), query.getMaximumNprobes());
    JniTestHelper.parseQuery(Optional.of(query));
    query = builder.setNprobes(0).build();
    assertEquals(1, query.getMinimumNprobes());
    assertEquals(Optional.empty(), query.getMaximumNprobes());
    JniTestHelper.parseQuery(Optional.of(query));
    query = builder.setMinimumNprobes(3).setMaximumNprobes(3).build();
    assertEquals(3, query.getMinimumNprobes());
    assertEquals(Optional.of(3), query.getMaximumNprobes());
    JniTestHelper.parseQuery(Optional.of(query));
  }

  @Test
  public void testIvfFlatIndexParams() {
    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(VectorIndexParams.ivfFlat(10, DistanceType.L2))
            .build());
  }

  @Test
  public void testParseOrderedIndexMode() {
    for (ScanOptions.OrderedIndexMode mode : ScanOptions.OrderedIndexMode.values()) {
      JniTestHelper.parseOrderedIndexMode(mode.toRustString());
    }
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class, () -> JniTestHelper.parseOrderedIndexMode("sorted"));
    String expected = "unknown ordered_index mode 'sorted', expected one of: off, auto, required";
    assertTrue(error.getMessage().contains(expected), error.getMessage());
  }

  @Test
  public void testRqBuildParamsDefaultNumBits() {
    assertEquals((byte) 5, new RQBuildParams.Builder().build().getNumBits());
  }

  @Test
  public void testRqModelSerializationAndValidation() {
    RQModel model = RQModel.build(32, (byte) 3);
    RQModel restored = RQModel.fromBytes(model.toBytes());
    assertArrayEquals(model.toBytes(), restored.toBytes());
    assertEquals(32, restored.getDimension());
    assertEquals((byte) 3, restored.getNumBits());
    assertEquals(RQRotationType.FAST, restored.getRotationType());

    assertThrows(IllegalArgumentException.class, () -> RQModel.build(31, (byte) 3));
    assertThrows(IllegalArgumentException.class, () -> RQModel.build(32, (byte) 0));
    assertThrows(IllegalArgumentException.class, () -> RQModel.fromBytes(new byte[] {1, 2, 3}));
  }

  @Test
  public void testIvfPqIndexParams() {
    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(VectorIndexParams.ivfPq(10, 8, 4, DistanceType.L2, 50))
            .build());
  }

  @Test
  public void testIvfPqWithCustomParamsIndexParams() {
    IvfBuildParams ivf =
        new IvfBuildParams.Builder()
            .setNumPartitions(20)
            .setMaxIters(100)
            .setSampleRate(512)
            .build();
    PQBuildParams pq =
        new PQBuildParams.Builder()
            .setNumSubVectors(8)
            .setNumBits(8)
            .setMaxIters(100)
            .setKmeansRedos(3)
            .setSampleRate(1024)
            .build();

    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(VectorIndexParams.withIvfPqParams(DistanceType.Cosine, ivf, pq))
            .build());
  }

  @Test
  public void testIvfHnswPqIndexParams() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(15).build();
    HnswBuildParams hnsw =
        new HnswBuildParams.Builder()
            .setMaxLevel((short) 10)
            .setM(30)
            .setEfConstruction(200)
            .setPrefetchDistance(3)
            .build();
    PQBuildParams pq = new PQBuildParams.Builder().setNumSubVectors(16).setNumBits(8).build();

    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(
                VectorIndexParams.withIvfHnswPqParams(DistanceType.L2, ivf, hnsw, pq))
            .build());
  }

  @Test
  public void testIvfHnswSqIndexParams() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(25).build();
    HnswBuildParams hnsw =
        new HnswBuildParams.Builder()
            .setMaxLevel((short) 8)
            .setM(25)
            .setEfConstruction(175)
            .build();
    SQBuildParams sq =
        new SQBuildParams.Builder().setNumBits((short) 16).setSampleRate(512).build();

    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(
                VectorIndexParams.withIvfHnswSqParams(DistanceType.Dot, ivf, hnsw, sq))
            .build());
  }

  @Test
  public void testIvfHnswRqIndexParams() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(15).build();
    HnswBuildParams hnsw =
        new HnswBuildParams.Builder()
            .setMaxLevel((short) 10)
            .setM(30)
            .setEfConstruction(200)
            .setPrefetchDistance(3)
            .build();
    RQBuildParams rq = new RQBuildParams.Builder().setNumBits((byte) 2).build();

    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(
                VectorIndexParams.withIvfHnswRqParams(DistanceType.L2, ivf, hnsw, rq))
            .build());
  }

  @Test
  public void testInvalidCombinationPqAndSq() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(10).build();
    PQBuildParams pq = new PQBuildParams.Builder().build();
    SQBuildParams sq = new SQBuildParams.Builder().build();

    assertThrows(
        IllegalArgumentException.class,
        () -> {
          new VectorIndexParams.Builder(ivf)
              .setDistanceType(DistanceType.L2)
              .setPqParams(pq)
              .setSqParams(sq)
              .build();
        });
  }

  @Test
  public void testInvalidCombinationHnswWithoutPqOrSq() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(10).build();
    HnswBuildParams hnsw = new HnswBuildParams.Builder().build();

    assertThrows(
        IllegalArgumentException.class,
        () -> {
          new VectorIndexParams.Builder(ivf)
              .setDistanceType(DistanceType.L2)
              .setHnswParams(hnsw)
              .build();
        });
  }

  @Test
  public void testValidCombinationIvfSqWithoutHnsw() {
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(10).build();
    SQBuildParams sq = new SQBuildParams.Builder().build();

    JniTestHelper.parseIndexParams(
        IndexParams.builder()
            .setVectorIndexParams(
                new VectorIndexParams.Builder(ivf)
                    .setDistanceType(DistanceType.L2)
                    .setSqParams(sq)
                    .build())
            .build());
  }

  @Test
  public void testNegativeUnsignedParamsRejectedAcrossJni(@TempDir Path tempDir) {
    // 1. Negative HnswBuildParams.maxLevel must not wrap short -1 to u16 65535.
    IvfBuildParams ivf = new IvfBuildParams.Builder().setNumPartitions(4).build();
    HnswBuildParams negativeLevelHnsw =
        new HnswBuildParams.Builder().setMaxLevel((short) -1).build();
    SQBuildParams sq = new SQBuildParams.Builder().build();
    IndexParams badHnswIndexParams =
        IndexParams.builder()
            .setVectorIndexParams(
                VectorIndexParams.withIvfHnswSqParams(DistanceType.L2, ivf, negativeLevelHnsw, sq))
            .build();
    IllegalArgumentException hnswErr =
        assertThrows(
            IllegalArgumentException.class,
            () -> JniTestHelper.parseIndexParams(badHnswIndexParams));
    assertTrue(hnswErr.getMessage().contains("getMaxLevel returned -1"), hnswErr.getMessage());

    Schema schema =
        new Schema(Collections.singletonList(Field.nullable("id", new ArrowType.Int(32, true))));
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      // 2. Negative WriteParams sizes must not wrap to usize::MAX.
      for (WriteParams badWriteParams :
          Arrays.asList(
              new WriteParams.Builder().withMaxRowsPerFile(-1).build(),
              new WriteParams.Builder().withMaxRowsPerGroup(-1).build(),
              new WriteParams.Builder().withMaxBytesPerFile(-1L).build(),
              new WriteParams.Builder().withBlobPackFileSizeThreshold(-1L).build())) {
        assertThrows(
            IllegalArgumentException.class,
            () ->
                Dataset.create(
                    allocator, tempDir.resolve("bad_write").toString(), schema, badWriteParams));
      }

      // 3. Negative CompactionOptions sizes must not wrap to usize::MAX.
      try (Dataset ds =
          Dataset.write()
              .allocator(allocator)
              .uri(tempDir.resolve("valid_ds").toString())
              .schema(schema)
              .execute()) {
        for (CompactionOptions badCompaction :
            Arrays.asList(
                CompactionOptions.builder().withTargetRowsPerFragment(-1L).build(),
                CompactionOptions.builder().withMaxRowsPerGroup(-1L).build(),
                CompactionOptions.builder().withMaxBytesPerFile(-1L).build(),
                CompactionOptions.builder().withNumThreads(-1L).build(),
                CompactionOptions.builder().withBatchSize(-1L).build(),
                CompactionOptions.builder().withBinaryCopyReadBatchBytes(-1L).build())) {
          assertThrows(
              IllegalArgumentException.class, () -> Compaction.planCompaction(ds, badCompaction));
        }

        // 4. Negative ScanOptions.batchSize / batchReadahead must not wrap to usize::MAX.
        assertThrows(
            IllegalArgumentException.class,
            () -> ds.newScan(new ScanOptions.Builder().batchSize(-1L).build()).close());
        assertThrows(
            IllegalArgumentException.class,
            () -> ds.newScan(new ScanOptions.Builder().batchReadahead(-1).build()).close());
      }
    }
  }
}
