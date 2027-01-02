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

import org.lance.file.BlobReadMode;
import org.lance.file.FileReadOptions;
import org.lance.file.FileWriteOptions;
import org.lance.file.LanceFileReader;
import org.lance.file.LanceFileWriter;
import org.lance.util.Range;

import org.apache.arrow.memory.BufferAllocator;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.BigIntVector;
import org.apache.arrow.vector.FieldVector;
import org.apache.arrow.vector.LargeVarBinaryVector;
import org.apache.arrow.vector.VarCharVector;
import org.apache.arrow.vector.VectorSchemaRoot;
import org.apache.arrow.vector.ipc.ArrowReader;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.apache.arrow.vector.util.Text;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.fail;

public class FileReaderWriterTest {

  private VectorSchemaRoot createBatch(BufferAllocator allocator) throws IOException {
    Schema schema =
        new Schema(
            Arrays.asList(
                Field.nullable("x", new ArrowType.Int(64, true)),
                Field.nullable("y", new ArrowType.Utf8())),
            null);
    VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator);
    root.allocateNew();
    BigIntVector iVector = (BigIntVector) root.getVector("x");
    VarCharVector sVector = (VarCharVector) root.getVector("y");

    for (int i = 0; i < 100; i++) {
      iVector.setSafe(i, i);
      sVector.setSafe(i, new Text("s-" + i));
    }
    root.setRowCount(100);

    return root;
  }

  void createSimpleFile(String filePath) throws Exception {
    BufferAllocator allocator = new RootAllocator();
    try (LanceFileWriter writer = LanceFileWriter.open(filePath, allocator, null)) {
      try (VectorSchemaRoot batch = createBatch(allocator)) {
        writer.write(batch);
      }
    }
  }

  @Test
  void testBasicRead(@TempDir Path tempDir) throws Exception {
    BufferAllocator allocator = new RootAllocator();
    String filePath = tempDir.resolve("basic_read.lance").toString();
    createSimpleFile(filePath);
    LanceFileReader reader = LanceFileReader.open(filePath, allocator);

    Schema expectedSchema =
        new Schema(
            Arrays.asList(
                Field.nullable("x", new ArrowType.Int(64, true)),
                Field.nullable("y", new ArrowType.Utf8())),
            null);

    assertEquals(100, reader.numRows());
    assertEquals(expectedSchema, reader.schema());

    try (ArrowReader batches = reader.readAll(null, null, 100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(100, batch.getRowCount());
      assertEquals(2, batch.getSchema().getFields().size());
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader batches = reader.readAll(null, null, 15)) {
      for (int i = 0; i < 100; i += 15) {
        int expected = Math.min(15, 100 - i);
        assertTrue(batches.loadNextBatch());
        VectorSchemaRoot batch = batches.getVectorSchemaRoot();
        assertEquals(expected, batch.getRowCount());
        assertEquals(2, batch.getSchema().getFields().size());
      }
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader outlivesReader = reader.readAll(null, null, 100)) {
      reader.close();
      assertTrue(outlivesReader.loadNextBatch());
      assertEquals(100, outlivesReader.getVectorSchemaRoot().getRowCount());
      assertFalse(outlivesReader.loadNextBatch());
    }
    try {
      reader.numRows();
      fail("Expected LanceException to be thrown");
    } catch (IOException e) {
      assertEquals("FileReader has already been closed", e.getMessage());
    }
    assertEquals(
        "FileReader has already been closed",
        assertThrows(IOException.class, () -> reader.readAll(null, null, 100)).getMessage());

    // Ok to call schema after close
    assertEquals(expectedSchema, reader.schema());

    // close should be idempotent
    reader.close();
  }

  @Test
  void testReadWithProjection(@TempDir Path tempDir) throws Exception {
    BufferAllocator allocator = new RootAllocator();
    String filePath = tempDir.resolve("basic_read.lance").toString();
    createSimpleFile(filePath);
    LanceFileReader reader = LanceFileReader.open(filePath, allocator);

    Schema expectedSchema =
        new Schema(
            Arrays.asList(
                Field.nullable("x", new ArrowType.Int(64, true)),
                Field.nullable("y", new ArrowType.Utf8())),
            null);

    assertEquals(100, reader.numRows());
    assertEquals(expectedSchema, reader.schema());

    try (ArrowReader batches = reader.readAll(Collections.singletonList("x"), null, 100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(100, batch.getRowCount());
      assertEquals(1, batch.getSchema().getFields().size());
      assertEquals("x", batch.getSchema().getFields().get(0).getName());
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader batches = reader.readAll(Collections.singletonList("y"), null, 100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(100, batch.getRowCount());
      assertEquals(1, batch.getSchema().getFields().size());
      assertEquals("y", batch.getSchema().getFields().get(0).getName());
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader batches =
        reader.readAll(
            null, Arrays.asList(Range.of(1, 11), Range.of(14, 19), Range.of(20, 21)), 100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(16, batch.getRowCount());
      assertEquals(2, batch.getSchema().getFields().size());
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader batches =
        reader.readAll(
            Collections.singletonList("x"),
            Arrays.asList(Range.of(23, 25), Range.of(27, 29)),
            100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(4, batch.getRowCount());
      assertEquals(1, batch.getSchema().getFields().size());
      assertFalse(batches.loadNextBatch());
    }

    try (ArrowReader batches =
        reader.readAll(
            Collections.singletonList("y"),
            Arrays.asList(Range.of(23, 25), Range.of(27, 29)),
            100)) {
      assertTrue(batches.loadNextBatch());
      VectorSchemaRoot batch = batches.getVectorSchemaRoot();
      assertEquals(4, batch.getRowCount());
      assertEquals(1, batch.getSchema().getFields().size());
      assertFalse(batches.loadNextBatch());
    }

    reader.close();
  }

  @Test
  void testBasicWrite(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("basic_write.lance").toString();
    createSimpleFile(filePath);
  }

  @Test
  void testWriteRejectsZeroMaxPageBytes(@TempDir Path tempDir) {
    String filePath = tempDir.resolve("page_options.lance").toString();
    FileWriteOptions options = FileWriteOptions.builder().maxPageBytes(0).build();

    IllegalArgumentException error =
        Assertions.assertThrows(
            IllegalArgumentException.class,
            () -> {
              try (BufferAllocator allocator = new RootAllocator();
                  LanceFileWriter writer =
                      LanceFileWriter.open(
                          filePath,
                          allocator,
                          null,
                          Optional.empty(),
                          Collections.emptyMap(),
                          options);
                  VectorSchemaRoot batch = createBatch(allocator)) {
                writer.write(batch);
              }
            });
    assertTrue(error.getMessage().contains("max_page_bytes must be greater than 0, got 0"));
  }

  @Test
  void testWriteNoData(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("no_data.lance").toString();
    BufferAllocator allocator = new RootAllocator();

    LanceFileWriter writer = LanceFileWriter.open(filePath, allocator, null);

    try {
      writer.close();
      fail("Expected IllegalArgumentException to be thrown");
    } catch (IllegalArgumentException e) {
      assertTrue(e.getMessage().contains("no data provided"));
    }
    writer.close();
  }

  @Test
  void testWriteWithStorage(@TempDir Path tempDir) {
    String filePath = "az://fail_bucket" + tempDir.resolve("test_write_with_storage");
    try (BufferAllocator allocator = new RootAllocator()) {
      // The Azure provider also resolves the account from case-insensitive environment keys.
      if (System.getenv().keySet().stream()
          .noneMatch(
              key ->
                  key.equalsIgnoreCase("azure_storage_account_name")
                      || key.equalsIgnoreCase("account_name"))) {
        IllegalArgumentException missingAccount =
            assertThrows(
                IllegalArgumentException.class,
                () -> LanceFileWriter.open(filePath, allocator, null, Collections.emptyMap()));
        assertTrue(
            missingAccount
                .getMessage()
                .contains(
                    "Unable to find object store prefix: no Azure account "
                        + "name in URI, and no storage account configured."));
      }

      Map<String, String> storageOptions =
          Map.of("account_name", "some_account", "account_key", "some_key");
      IOException invalidKey =
          assertThrows(
              IOException.class,
              () -> LanceFileWriter.open(filePath, allocator, null, storageOptions));
      assertTrue(invalidKey.getMessage().contains("Invalid Access Key"));
    }
  }

  @Test
  void testInvalidPath() {
    BufferAllocator allocator = new RootAllocator();
    try {
      LanceFileReader.open("/tmp/does_not_exist.lance", allocator);
      fail("Expected LanceException to be thrown");
    } catch (IOException e) {
      String message = e.getMessage();
      assertTrue(message.contains("/tmp/does_not_exist.lance"));
      assertTrue(message.toLowerCase().contains("not found"));
    }
    try {
      LanceFileReader.open("", allocator);
      fail("Expected LanceException to be thrown");
    } catch (IOException e) {
    }
  }

  @Test
  void testWriteSchemaMetadata(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("write_schema_metadata.lance").toString();
    BufferAllocator allocator = new RootAllocator();
    try (LanceFileWriter writer = LanceFileWriter.open(filePath, allocator, null)) {
      try (VectorSchemaRoot batch = createBatch(allocator)) {
        writer.write(batch);
        writer.addSchemaMetadata(Collections.singletonMap("testKey", "testValue"));
        writer.write(batch);
        // repeatedly write
        writer.addSchemaMetadata(Collections.singletonMap("testKey1", "testValue1"));
        // test override
        writer.addSchemaMetadata(Collections.singletonMap("testKey", "newTestValue"));
      }
    }

    try (LanceFileReader reader = LanceFileReader.open(filePath, allocator)) {
      Schema fileSchema = reader.schema();
      Map<String, String> metadata = fileSchema.getCustomMetadata();

      Assertions.assertTrue(metadata.containsKey("testKey"));
      Assertions.assertEquals("newTestValue", metadata.get("testKey"));

      Assertions.assertTrue(metadata.containsKey("testKey1"));
      Assertions.assertEquals("testValue1", metadata.get("testKey1"));
    }
  }

  @Test
  void testWriteNullSchemaMetadata(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("write_null_schema_metadata.lance").toString();
    BufferAllocator allocator = new RootAllocator();
    try (LanceFileWriter writer = LanceFileWriter.open(filePath, allocator, null)) {
      try (VectorSchemaRoot batch = createBatch(allocator)) {
        writer.write(batch);
        Assertions.assertThrows(
            Exception.class,
            () -> writer.addSchemaMetadata(Collections.singletonMap("someKey", null)));
        Assertions.assertThrows(
            Exception.class,
            () -> writer.addSchemaMetadata(Collections.singletonMap(null, "someValue")));
      }
    }
  }

  private void writeBlobFile(String filePath, BufferAllocator allocator) throws Exception {
    Map<String, String> blobMetadata = new HashMap<>();
    blobMetadata.put("lance-encoding:blob", "true");

    Field blobField =
        new Field(
            "blob_data",
            new FieldType(true, ArrowType.LargeBinary.INSTANCE, null, blobMetadata),
            Collections.emptyList());

    Schema schema = new Schema(Collections.singletonList(blobField), null);

    try (LanceFileWriter writer =
        LanceFileWriter.open(filePath, allocator, null, Collections.emptyMap())) {
      try (VectorSchemaRoot root = VectorSchemaRoot.create(schema, allocator)) {
        root.allocateNew();

        LargeVarBinaryVector blobVector = (LargeVarBinaryVector) root.getVector("blob_data");

        for (int i = 0; i < 5; i++) {
          byte[] data = new byte[100 * (i + 1)];
          Arrays.fill(data, (byte) i);
          blobVector.setSafe(i, data);
        }

        root.setRowCount(5);
        writer.write(root);
      }
    }
  }

  @Test
  void testBlobDescriptorMode(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("test_blob.lance").toString();
    BufferAllocator allocator = new RootAllocator();
    writeBlobFile(filePath, allocator);

    try (LanceFileReader reader = LanceFileReader.open(filePath, allocator)) {
      assertTrue(
          reader.schema().getFields().get(0).getMetadata().containsKey("lance-encoding:blob"),
          "Blob metadata should be preserved in schema");

      FileReadOptions options =
          FileReadOptions.builder().blobReadMode(BlobReadMode.DESCRIPTOR).build();
      try (ArrowReader batch =
          reader.readAll(Collections.singletonList("blob_data"), null, 10, options)) {
        assertTrue(batch.loadNextBatch());
        VectorSchemaRoot root = batch.getVectorSchemaRoot();
        assertEquals(5, root.getRowCount());

        FieldVector column = root.getVector("blob_data");
        assertTrue(
            column.getField().getType() instanceof ArrowType.Struct,
            "DESCRIPTOR mode should return Struct but got " + column.getField().getType());
        assertEquals(
            2,
            column.getField().getChildren().size(),
            "Struct should have 2 fields (position and size)");
      }
    }
    allocator.close();
  }

  @Test
  void testBlobContentMode(@TempDir Path tempDir) throws Exception {
    String filePath = tempDir.resolve("test_blob.lance").toString();
    BufferAllocator allocator = new RootAllocator();
    writeBlobFile(filePath, allocator);

    try (LanceFileReader reader = LanceFileReader.open(filePath, allocator)) {
      // Default readAll (no BlobReadMode) should return materialized binary
      try (ArrowReader batch = reader.readAll(Collections.singletonList("blob_data"), null, 10)) {
        assertTrue(batch.loadNextBatch());
        VectorSchemaRoot root = batch.getVectorSchemaRoot();
        assertEquals(5, root.getRowCount());

        FieldVector column = root.getVector("blob_data");
        assertTrue(
            column.getField().getType() instanceof ArrowType.LargeBinary,
            "CONTENT mode should return LargeBinary but got " + column.getField().getType());

        LargeVarBinaryVector binaryVector = (LargeVarBinaryVector) column;
        for (int i = 0; i < 5; i++) {
          assertEquals(100 * (i + 1), binaryVector.get(i).length);
        }
      }
    }
    allocator.close();
  }

  @Test
  void testWriteReleasesFfiOnFailure(@TempDir Path tempDir) throws Exception {
    String path = tempDir.resolve("write_ffi_failure.lance").toString();
    ArrowType.Int i16 = new ArrowType.Int(16, true);
    Field cat =
        new Field("cat", new FieldType(true, i16, new DictionaryEncoding(7L, false, i16)), null);
    Schema dictSchema = new Schema(Arrays.asList(Field.nullable("plain", i16), cat));
    Schema otherSchema = new Schema(Collections.singletonList(Field.nullable("z", i16)));
    try (RootAllocator allocator = new RootAllocator();
        RootAllocator other = new RootAllocator();
        LanceFileWriter writer = LanceFileWriter.open(path, allocator, null);
        VectorSchemaRoot valid = createBatch(allocator);
        VectorSchemaRoot dict = VectorSchemaRoot.create(dictSchema, allocator);
        VectorSchemaRoot foreign = createBatch(other);
        VectorSchemaRoot mismatch = VectorSchemaRoot.create(otherSchema, allocator)) {
      writer.write(valid);
      mismatch.allocateNew();
      mismatch.setRowCount(1);
      long base = allocator.getAllocatedMemory();
      assertThrows(NullPointerException.class, () -> writer.write(dict));
      assertThrows(IllegalArgumentException.class, () -> writer.write(foreign));
      assertThrows(IllegalArgumentException.class, () -> writer.write(mismatch));
      assertEquals(base, allocator.getAllocatedMemory());
    }
  }

  @Test
  void testWriterAfterCloseAndConcurrentClose(@TempDir Path tempDir) throws Exception {
    String readPath = tempDir.resolve("race_read.lance").toString();
    String writePath = tempDir.resolve("race_write.lance").toString();
    createSimpleFile(readPath);
    try (BufferAllocator allocator = new RootAllocator();
        VectorSchemaRoot batch = createBatch(allocator)) {
      LanceFileWriter closed = LanceFileWriter.open(writePath, allocator, null);
      closed.write(batch);
      closed.close();
      closed.close();
      assertThrows(IOException.class, () -> closed.write(batch));
      assertThrows(IOException.class, () -> closed.write(null));
      assertEquals(
          "FileWriter has already been closed",
          assertThrows(IOException.class, () -> closed.addSchemaMetadata(Map.of("k", "v")))
              .getMessage());
      DatasetTest.raceClose(
          () -> LanceFileReader.open(readPath, allocator),
          r -> assertEquals(100, r.numRows()),
          IOException.class,
          "FileReader has already been closed");
      DatasetTest.raceClose(
          () -> {
            LanceFileWriter w = LanceFileWriter.open(writePath, allocator, null);
            w.write(batch);
            return w;
          },
          w -> w.addSchemaMetadata(Map.of("k", "v")),
          IOException.class,
          "FileWriter has already been closed");
    }
  }

  @Test
  void testOpenAndReadAllValidationAndFailureCleanup(@TempDir Path tempDir) throws Exception {
    Path badWritePath = tempDir.resolve("should_not_exist.lance");
    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      assertThrows(
          NullPointerException.class,
          () -> LanceFileWriter.open(badWritePath.toString(), null, null));
      assertFalse(Files.exists(badWritePath));
      assertThrows(NullPointerException.class, () -> LanceFileWriter.open(null, allocator, null));

      String filePath = tempDir.resolve("valid_null_opts.lance").toString();
      try (LanceFileWriter writer =
              LanceFileWriter.open(filePath, allocator, null, (Map<String, String>) null);
          VectorSchemaRoot batch = createBatch(allocator)) {
        writer.write(batch);
      }

      assertThrows(NullPointerException.class, () -> LanceFileReader.open(filePath, null));
      assertThrows(NullPointerException.class, () -> LanceFileReader.open(null, allocator));

      // Failing during load_schema() (0-byte allocator limit) must close the native reader handle.
      try (BufferAllocator zeroLimit = allocator.newChildAllocator("zero", 0, 0)) {
        assertThrows(RuntimeException.class, () -> LanceFileReader.open(filePath, zeroLimit));
      }

      // Optional null storageOptions must be accepted, and invalid readAll args rejected.
      try (LanceFileReader reader = LanceFileReader.open(filePath, null, allocator)) {
        assertEquals(100, reader.numRows());
        assertThrows(IllegalArgumentException.class, () -> reader.readAll(null, null, 0));
        assertThrows(IllegalArgumentException.class, () -> reader.readAll(null, null, -5));
        assertThrows(NullPointerException.class, () -> reader.readAll(null, null, 10, null));
      }
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }
}
