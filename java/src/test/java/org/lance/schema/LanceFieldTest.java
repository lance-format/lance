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

import org.lance.Utils;

import org.apache.arrow.c.ArrowSchema;
import org.apache.arrow.memory.RootAllocator;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;
import org.apache.arrow.vector.types.pojo.Schema;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.MethodSource;

import java.nio.ByteBuffer;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class LanceFieldTest {
  @ParameterizedTest
  @CsvSource({
    "decimal:32:9:2, 9, 2, 32",
    "decimal:64:18:3, 18, 3, 64",
    "decimal:128:10:2, 10, 2, 128",
    "decimal:256:40:5, 40, 5, 256"
  })
  void fixedSizeListOfDecimalHasADecimalItem(
      String itemLogicalType, int precision, int scale, int bitWidth) {
    LanceField field =
        new LanceField(
            0,
            -1,
            "v",
            true,
            "fixed_size_list:" + itemLogicalType + ":4",
            new ArrowType.FixedSizeList(4),
            null,
            Collections.emptyMap(),
            Collections.emptyList(),
            false,
            0,
            false,
            0);

    Field item = field.asArrowField().getChildren().get(0);

    assertEquals(new ArrowType.Decimal(precision, scale, bitWidth), item.getType());
  }

  @ParameterizedTest
  @CsvSource({"decimal:32:9:2, 9, 2, 32", "decimal:64:18:3, 18, 3, 64"})
  void nestedFixedSizeListOfDecimalHasADecimalLeaf(
      String leafLogicalType, int precision, int scale, int bitWidth) {
    LanceField field =
        new LanceField(
            0,
            -1,
            "v",
            true,
            "fixed_size_list:fixed_size_list:" + leafLogicalType + ":4:2",
            new ArrowType.FixedSizeList(2),
            null,
            Collections.emptyMap(),
            Collections.emptyList(),
            false,
            0,
            false,
            0);

    List<Field> outer = field.asArrowField().getChildren();

    assertEquals(1, outer.size());
    assertEquals(new ArrowType.FixedSizeList(4), outer.get(0).getType());
    Field leaf = outer.get(0).getChildren().get(0);
    assertEquals(new ArrowType.Decimal(precision, scale, bitWidth), leaf.getType());
  }

  private static Stream<Arguments> fixedSizeListItems() {
    return Stream.of(
        Arguments.of("timestamp:s:-", new ArrowType.Timestamp(TimeUnit.SECOND, null)),
        Arguments.of("timestamp:ms:UTC", new ArrowType.Timestamp(TimeUnit.MILLISECOND, "UTC")),
        Arguments.of(
            "timestamp:us:+05:30", new ArrowType.Timestamp(TimeUnit.MICROSECOND, "+05:30")),
        Arguments.of("timestamp:ns:-", new ArrowType.Timestamp(TimeUnit.NANOSECOND, null)),
        Arguments.of("fixed_size_binary:4", new ArrowType.FixedSizeBinary(4)));
  }

  @ParameterizedTest
  @MethodSource("fixedSizeListItems")
  void fixedSizeListItemTypeSurvivesTheConversion(String itemLogicalType, ArrowType itemType)
      throws Exception {
    LanceField field =
        lanceField(
            0,
            "v",
            "fixed_size_list:" + itemLogicalType + ":4",
            new ArrowType.FixedSizeList(4),
            Collections.emptyList());

    assertEquals(
        new Field(
            "v",
            FieldType.nullable(new ArrowType.FixedSizeList(4)),
            Collections.singletonList(Field.nullable("item", itemType))),
        field.asArrowField());
    assertFieldIdRoundTrip(field);
  }

  @Test
  void fixedSizeListOfStructKeepsItsChildren() throws Exception {
    ArrowType int32 = new ArrowType.Int(32, true);
    LanceField item =
        lanceField(
            1,
            "item",
            "struct",
            ArrowType.Struct.INSTANCE,
            Arrays.asList(
                lanceField(2, "x", "int32", int32, Collections.emptyList()),
                lanceField(3, "y", "string", ArrowType.Utf8.INSTANCE, Collections.emptyList())));
    LanceField field =
        lanceField(
            0,
            "v",
            "fixed_size_list:struct:4",
            new ArrowType.FixedSizeList(4),
            Collections.singletonList(item));

    assertEquals(
        new Field(
            "v",
            FieldType.nullable(new ArrowType.FixedSizeList(4)),
            Collections.singletonList(
                new Field(
                    "item",
                    FieldType.nullable(ArrowType.Struct.INSTANCE),
                    Arrays.asList(
                        Field.nullable("x", int32),
                        Field.nullable("y", ArrowType.Utf8.INSTANCE))))),
        field.asArrowField());
    Field withIds = assertFieldIdRoundTrip(field);
    Field structItem = withIds.getChildren().get(0);
    assertEquals("1", structItem.getMetadata().get("lance:field_id"));
    assertEquals("2", structItem.getChildren().get(0).getMetadata().get("lance:field_id"));
    assertEquals("3", structItem.getChildren().get(1).getMetadata().get("lance:field_id"));
  }

  @Test
  void fixedSizeListOfDictionarySurvivesConversionAndFfiExport() throws Exception {
    LanceField singleDictList =
        lanceField(
            0,
            "tags",
            "fixed_size_list:dict:string:int8:false:4",
            new ArrowType.FixedSizeList(4),
            Collections.emptyList());
    Field expectedArrow =
        new Field(
            "tags",
            FieldType.nullable(new ArrowType.FixedSizeList(4)),
            Collections.singletonList(
                new Field(
                    "item",
                    new FieldType(
                        true,
                        ArrowType.Utf8.INSTANCE,
                        new DictionaryEncoding(0L, false, new ArrowType.Int(8, true)),
                        Collections.emptyMap()),
                    Collections.emptyList())));
    assertEquals(expectedArrow, singleDictList.asArrowField());
    assertFieldIdRoundTrip(singleDictList);

    LanceField nestedDictList =
        lanceField(
            1,
            "matrix_codes",
            "fixed_size_list:fixed_size_list:dict:binary:uint16:true:3:2",
            new ArrowType.FixedSizeList(2),
            Collections.emptyList());
    assertFieldIdRoundTrip(nestedDictList);

    // Multi-column schema combining a top-level dictionary column with multiple FixedSizeList
    // dictionary columns of different value types must assign distinct dictionary IDs for FFI.
    LanceField topLevelDict =
        new LanceField(
            2,
            -1,
            "category",
            true,
            "dict:int64:int16:false",
            new ArrowType.Int(64, true),
            new DictionaryEncoding(0L, false, new ArrowType.Int(16, true)),
            Map.of(),
            Collections.emptyList(),
            false,
            0,
            false,
            0);
    LanceSchema multiDictSchema =
        new LanceSchema(
            Arrays.asList(topLevelDict, singleDictList, nestedDictList), Collections.emptyMap());
    Schema arrowWithIds = multiDictSchema.asArrowSchemaWithFieldIds();
    Schema roundTripped =
        LanceSchema.fromArrowSchemaWithFieldIds(arrowWithIds).asArrowSchemaWithFieldIds();
    assertEquals(arrowWithIds, roundTripped);

    try (RootAllocator allocator = new RootAllocator(Long.MAX_VALUE)) {
      try (ArrowSchema ffiSchema = Utils.toFfi(roundTripped, allocator)) {
        Schema imported = Utils.fromFfi(ffiSchema, allocator);
        assertEquals(3, imported.getFields().size());
      }
      assertEquals(0, allocator.getAllocatedMemory());
    }
  }

  @Test
  void rejectsInvalidFixedSizeListDictionaryAndNestedStruct() {
    Field innerStruct =
        new Field(
            "item",
            new FieldType(true, ArrowType.Struct.INSTANCE, null, Map.of("lance:field_id", "2")),
            Collections.singletonList(
                new Field(
                    "x",
                    new FieldType(
                        true, new ArrowType.Int(32, true), null, Map.of("lance:field_id", "3")),
                    Collections.emptyList())));
    Field innerList =
        new Field(
            "item",
            FieldType.nullable(new ArrowType.FixedSizeList(3)),
            Collections.singletonList(innerStruct));
    Field outerList =
        new Field(
            "nested_structs",
            new FieldType(
                true, new ArrowType.FixedSizeList(2), null, Map.of("lance:field_id", "1")),
            Collections.singletonList(innerList));
    IllegalArgumentException nestedErr =
        assertThrows(
            IllegalArgumentException.class,
            () -> LanceSchema.fromArrowSchemaWithFieldIds(new Schema(List.of(outerList))));
    assertTrue(nestedErr.getMessage().contains("nested FixedSizeList of Struct"));

    Field unsupportedDictValueItem =
        new Field(
            "item",
            new FieldType(
                true,
                new ArrowType.Date(DateUnit.DAY),
                new DictionaryEncoding(0L, false, new ArrowType.Int(8, true)),
                Collections.emptyMap()),
            Collections.emptyList());
    Field unsupportedDictList =
        new Field(
            "dates",
            new FieldType(
                true, new ArrowType.FixedSizeList(2), null, Map.of("lance:field_id", "1")),
            Collections.singletonList(unsupportedDictValueItem));
    assertThrows(
        IllegalArgumentException.class,
        () -> LanceSchema.fromArrowSchemaWithFieldIds(new Schema(List.of(unsupportedDictList))));

    LanceField badIndexType =
        lanceField(
            0,
            "bad_idx",
            "fixed_size_list:dict:string:float:false:2",
            new ArrowType.FixedSizeList(2),
            Collections.emptyList());
    assertThrows(IllegalArgumentException.class, badIndexType::asArrowField);

    LanceField badOrderedFlag =
        lanceField(
            0,
            "bad_ord",
            "fixed_size_list:dict:string:int8:maybe:2",
            new ArrowType.FixedSizeList(2),
            Collections.emptyList());
    assertThrows(IllegalArgumentException.class, badOrderedFlag::asArrowField);
  }

  /** Send the schema through Arrow IPC bytes and back, as a distributed writer does. */
  private static Field assertFieldIdRoundTrip(LanceField field) throws Exception {
    Schema expected =
        new LanceSchema(Collections.singletonList(field), Collections.emptyMap())
            .asArrowSchemaWithFieldIds();
    Schema overTheWire = Schema.deserializeMessage(ByteBuffer.wrap(expected.serializeAsMessage()));

    Schema actual =
        LanceSchema.fromArrowSchemaWithFieldIds(overTheWire).asArrowSchemaWithFieldIds();

    assertEquals(expected, actual);
    return actual.getFields().get(0);
  }

  private static LanceField lanceField(
      int id, String name, String logicalType, ArrowType type, List<LanceField> children) {
    return new LanceField(
        id, -1, name, true, logicalType, type, null, Map.of(), children, false, 0, false, 0);
  }
}
