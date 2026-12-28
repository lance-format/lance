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

import com.google.common.base.MoreObjects;
import org.apache.arrow.util.Preconditions;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.Schema;

import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.LongSupplier;
import java.util.stream.Collectors;
import java.util.stream.Stream;

public class LanceSchema {
  static final String LANCE_FIELD_ID_KEY = "lance:field_id";
  private static final String ARROW_EXTENSION_NAME_KEY = "ARROW:extension:name";
  private final List<LanceField> fields;
  private final Map<String, String> metadata;

  LanceSchema(List<LanceField> fields, Map<String, String> metadata) {
    this.fields = fields;
    this.metadata = metadata;
  }

  public List<LanceField> fields() {
    return fields;
  }

  /**
   * Get the unenforced primary key fields, including nested ones, ordered by position.
   *
   * <p>Fields marked as key without a position come last, ordered by field id.
   *
   * <p>{@link LanceField#getName()} is only the last part of a nested field's path. Use {@link
   * LanceField#getId()} to tell fields with the same name apart.
   *
   * @return primary key fields sorted by their position value
   */
  public List<LanceField> getUnenforcedPrimaryKey() {
    return preOrder(fields)
        .filter(LanceField::isUnenforcedPrimaryKey)
        .sorted(
            Comparator.comparing((LanceField f) -> !f.getUnenforcedPrimaryKeyPosition().isPresent())
                .thenComparingInt(f -> f.getUnenforcedPrimaryKeyPosition().orElse(0))
                .thenComparingInt(LanceField::getId))
        .collect(Collectors.toList());
  }

  /**
   * Get the unenforced clustering key fields, including nested ones, ordered by position.
   *
   * <p>{@link LanceField#getName()} is only the last part of a nested field's path. Use {@link
   * LanceField#getId()} to tell fields with the same name apart.
   *
   * @return clustering key fields sorted by their position value
   */
  public List<LanceField> getUnenforcedClusteringKey() {
    return preOrder(fields)
        .filter(LanceField::isUnenforcedClusteringKey)
        .sorted(Comparator.comparingInt(f -> f.getUnenforcedClusteringKeyPosition().orElse(0)))
        .collect(Collectors.toList());
  }

  private static Stream<LanceField> preOrder(List<LanceField> fields) {
    return fields.stream().flatMap(f -> Stream.concat(Stream.of(f), preOrder(f.getChildren())));
  }

  public Map<String, String> metadata() {
    return Collections.unmodifiableMap(metadata);
  }

  public Schema asArrowSchema() {
    LongSupplier nextDictionaryId = LanceField.unusedDictionaryIdSupplier(fields);
    return new Schema(
        fields.stream()
            .map(field -> field.asArrowField(nextDictionaryId))
            .collect(Collectors.toList()),
        metadata);
  }

  public Schema asArrowSchemaWithFieldIds() {
    LongSupplier nextDictionaryId = LanceField.unusedDictionaryIdSupplier(fields);
    return new Schema(
        fields.stream()
            .map(field -> field.asArrowFieldWithFieldIds(nextDictionaryId))
            .collect(Collectors.toList()),
        metadata);
  }

  /**
   * Build a schema from an Arrow schema whose fields carry Lance field IDs in their {@code
   * lance:field_id} metadata, the inverse of {@link #asArrowSchemaWithFieldIds()}.
   *
   * <p>An Arrow {@link Schema} is not {@link java.io.Serializable} either, but it serializes to
   * Arrow IPC bytes with {@link Schema#toByteArray()} and {@link Schema#serializeAsMessage()}, and
   * {@link Schema#deserialize(java.nio.ByteBuffer)} and {@link
   * Schema#deserializeMessage(java.nio.ByteBuffer)} read it back, which is how a distributed writer
   * can resolve the schema of a pinned version on the driver and ship it to its tasks instead of
   * reopening the dataset at each one.
   *
   * @param schema the Arrow schema, with a Lance field ID in the metadata of every field
   * @return the equivalent Lance schema
   * @throws IllegalArgumentException if a field carries no Lance field ID, or one that is not an
   *     integer
   */
  public static LanceSchema fromArrowSchemaWithFieldIds(Schema schema) {
    Preconditions.checkNotNull(schema, "schema is required");
    return new LanceSchema(
        schema.getFields().stream()
            .map(field -> fromArrowField(field, field.getName()))
            .collect(Collectors.toList()),
        schema.getCustomMetadata() == null ? Collections.emptyMap() : schema.getCustomMetadata());
  }

  private static LanceField fromArrowField(Field field, String path) {
    Map<String, String> metadata =
        field.getMetadata() == null ? new HashMap<>() : new HashMap<>(field.getMetadata());
    String id = metadata.remove(LANCE_FIELD_ID_KEY);
    if (id == null) {
      throw new IllegalArgumentException(
          "Field '" + path + "' has no Lance field ID in its " + LANCE_FIELD_ID_KEY + " metadata");
    }
    int fieldId;
    try {
      fieldId = Integer.parseInt(id);
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException(
          "Field '" + path + "' has a non-integer Lance field ID: " + id, e);
    }

    // The item of a FixedSizeList is not a field of its own: LanceField#asArrowFieldWithFieldIds()
    // synthesizes it from the parent's logical type, and #asArrowSchemaWithFieldIds() writes no ID
    // for it. Rebuild the logical type instead of descending, or the item would need an ID that
    // never exists and would be added twice on the way out.
    if (field.getType() instanceof ArrowType.FixedSizeList) {
      return fixedSizeListField(field, metadata, fieldId, path);
    }

    List<LanceField> children =
        field.getChildren().stream()
            .map(child -> fromArrowField(child, path + "." + child.getName()))
            .collect(Collectors.toList());
    // No logical type is needed: it is only consulted to synthesize the item field of a
    // FixedSizeList, which is handled above. The primary and clustering key markers do not survive
    // an Arrow schema, so they stay unset.
    return new LanceField(
        fieldId,
        -1,
        field.getName(),
        field.isNullable(),
        null,
        field.getType(),
        field.getDictionary(),
        metadata,
        children,
        false,
        0,
        false,
        0);
  }

  private static LanceField fixedSizeListField(
      Field field, Map<String, String> metadata, int fieldId, String path) {
    if (field.getChildren().size() != 1) {
      throw new IllegalArgumentException(
          "FixedSizeList field '"
              + path
              + "' must have exactly 1 child field, got "
              + field.getChildren().size());
    }
    Field item = field.getChildren().get(0);
    String itemPath = path + "." + item.getName();
    // Mirrors LogicalType::try_from in lance-core: "fixed_size_list:{item}:{dimension}". The item
    // is carried by this string alone, so its own field is not a child of the Lance field.
    String logicalType =
        "fixed_size_list:"
            + itemLogicalType(item, itemPath, false)
            + ":"
            + ((ArrowType.FixedSizeList) field.getType()).getListSize();
    // A struct item is stored as a child field with its own ID. Other items are not.
    List<LanceField> children =
        item.getDictionary() == null && item.getType() instanceof ArrowType.Struct
            ? Collections.singletonList(fromArrowField(item, itemPath))
            : Collections.emptyList();
    return new LanceField(
        fieldId,
        -1,
        field.getName(),
        field.isNullable(),
        logicalType,
        field.getType(),
        field.getDictionary(),
        metadata,
        children,
        false,
        0,
        false,
        0);
  }

  /** The logical type of a FixedSizeList item, as named by LogicalType::try_from in lance-core. */
  private static String itemLogicalType(Field item, String path, boolean nested) {
    if (item.getDictionary() != null) {
      DictionaryEncoding dictionary = item.getDictionary();
      ArrowType.Int indexType = dictionary.getIndexType();
      if (indexType == null) {
        throw new IllegalArgumentException(
            "Field '" + path + "' has a DictionaryEncoding without an index type");
      }
      String indexLogical = intLogicalType(indexType, path);
      String valueLogical = nonDictionaryItemLogicalType(item, path, nested);
      if ("struct".equals(valueLogical)
          || "lance.bfloat16".equals(valueLogical)
          || valueLogical.contains(":")) {
        throw new IllegalArgumentException(
            "Field '"
                + path
                + "' has unsupported FixedSizeList dictionary value logical type '"
                + valueLogical
                + "'");
      }
      return "dict:" + valueLogical + ":" + indexLogical + ":" + dictionary.isOrdered();
    }
    return nonDictionaryItemLogicalType(item, path, nested);
  }

  private static String nonDictionaryItemLogicalType(Field item, String path, boolean nested) {
    ArrowType type = item.getType();
    if (type instanceof ArrowType.Struct) {
      if (nested) {
        throw new IllegalArgumentException(
            "Field '" + path + "' is a nested FixedSizeList of Struct, which is unsupported");
      }
      return "struct";
    }
    if (type instanceof ArrowType.FixedSizeList) {
      if (item.getChildren().size() != 1) {
        throw new IllegalArgumentException(
            "FixedSizeList field '"
                + path
                + "' must have exactly 1 child field, got "
                + item.getChildren().size());
      }
      Field child = item.getChildren().get(0);
      // Mirrors LogicalType::try_from in lance-core, where a fixed-size list item may itself be a
      // fixed-size list: "fixed_size_list:fixed_size_list:float:3:4".
      return "fixed_size_list:"
          + itemLogicalType(child, path + "." + child.getName(), true)
          + ":"
          + ((ArrowType.FixedSizeList) type).getListSize();
    }
    if (type instanceof ArrowType.FixedSizeBinary) {
      Map<String, String> extension =
          item.getMetadata() == null ? Collections.emptyMap() : item.getMetadata();
      if ("lance.bfloat16".equals(extension.get(ARROW_EXTENSION_NAME_KEY))) {
        return "lance.bfloat16";
      }
      return "fixed_size_binary:" + ((ArrowType.FixedSizeBinary) type).getByteWidth();
    }
    if (type instanceof ArrowType.Null) {
      return "null";
    }
    if (type instanceof ArrowType.Bool) {
      return "bool";
    }
    if (type instanceof ArrowType.Int) {
      return intLogicalType((ArrowType.Int) type, path);
    }
    if (type instanceof ArrowType.FloatingPoint) {
      switch (((ArrowType.FloatingPoint) type).getPrecision()) {
        case HALF:
          return "halffloat";
        case SINGLE:
          return "float";
        default:
          return "double";
      }
    }
    if (type instanceof ArrowType.Utf8) {
      return "string";
    }
    if (type instanceof ArrowType.LargeUtf8) {
      return "large_string";
    }
    if (type instanceof ArrowType.Binary) {
      return "binary";
    }
    if (type instanceof ArrowType.LargeBinary) {
      return "large_binary";
    }
    if (type instanceof ArrowType.Date) {
      return "date" + (((ArrowType.Date) type).getUnit() == DateUnit.DAY ? "32:day" : "64:ms");
    }
    if (type instanceof ArrowType.Time) {
      ArrowType.Time time = (ArrowType.Time) type;
      return "time" + time.getBitWidth() + ":" + timeUnitSuffix(time.getUnit());
    }
    if (type instanceof ArrowType.Timestamp) {
      ArrowType.Timestamp timestamp = (ArrowType.Timestamp) type;
      String timezone = timestamp.getTimezone();
      return "timestamp:"
          + timeUnitSuffix(timestamp.getUnit())
          + ":"
          + (timezone == null || timezone.isEmpty() ? "-" : timezone);
    }
    if (type instanceof ArrowType.Duration) {
      return "duration:" + timeUnitSuffix(((ArrowType.Duration) type).getUnit());
    }
    if (type instanceof ArrowType.Decimal) {
      ArrowType.Decimal decimal = (ArrowType.Decimal) type;
      return "decimal:"
          + decimal.getBitWidth()
          + ":"
          + decimal.getPrecision()
          + ":"
          + decimal.getScale();
    }
    throw new IllegalArgumentException(
        "Field '"
            + path
            + "' is a FixedSizeList item of unsupported type "
            + type
            + "; only primitives and structs are supported");
  }

  private static String intLogicalType(ArrowType.Int integer, String path) {
    int bitWidth = integer.getBitWidth();
    if (bitWidth != 8 && bitWidth != 16 && bitWidth != 32 && bitWidth != 64) {
      throw new IllegalArgumentException(
          "Field '" + path + "' has unsupported integer bit width " + bitWidth);
    }
    return (integer.getIsSigned() ? "int" : "uint") + bitWidth;
  }

  private static String timeUnitSuffix(TimeUnit unit) {
    switch (unit) {
      case SECOND:
        return "s";
      case MILLISECOND:
        return "ms";
      case MICROSECOND:
        return "us";
      default:
        return "ns";
    }
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("fields", fields)
        .add("metadata", metadata)
        .toString();
  }

  // Builder class for LanceSchema
  private static class Builder {
    private List<LanceField> fields;
    private Map<String, String> metadata;

    Builder() {}

    public Builder withFields(List<LanceField> fields) {
      this.fields = fields;
      return this;
    }

    public Builder withMetadata(Map<String, String> metadata) {
      this.metadata = metadata;
      return this;
    }

    public LanceSchema build() {
      return new LanceSchema(fields, metadata);
    }
  }
}
