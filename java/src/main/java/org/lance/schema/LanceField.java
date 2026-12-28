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
import com.google.common.collect.ImmutableMap;
import org.apache.arrow.vector.types.DateUnit;
import org.apache.arrow.vector.types.FloatingPointPrecision;
import org.apache.arrow.vector.types.TimeUnit;
import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.DictionaryEncoding;
import org.apache.arrow.vector.types.pojo.Field;
import org.apache.arrow.vector.types.pojo.FieldType;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.function.LongSupplier;
import java.util.stream.Collectors;

public class LanceField {
  private final int id;
  private final int parentId;
  private final String name;
  private final boolean nullable;
  private final String logicalType;
  private final ArrowType type;
  private final DictionaryEncoding dictionaryEncoding;
  private final Map<String, String> metadata;
  private final List<LanceField> children;
  private final boolean isUnenforcedPrimaryKey;
  private final int unenforcedPrimaryKeyPosition;
  private final boolean isUnenforcedClusteringKey;
  private final int unenforcedClusteringKeyPosition;

  LanceField(
      int id,
      int parentId,
      String name,
      boolean nullable,
      String logicalType,
      ArrowType type,
      DictionaryEncoding dictionaryEncoding,
      Map<String, String> metadata,
      List<LanceField> children,
      boolean isUnenforcedPrimaryKey,
      int unenforcedPrimaryKeyPosition,
      boolean isUnenforcedClusteringKey,
      int unenforcedClusteringKeyPosition) {
    this.id = id;
    this.parentId = parentId;
    this.name = name;
    this.nullable = nullable;
    this.logicalType = logicalType;
    this.type = type;
    this.dictionaryEncoding = dictionaryEncoding;
    this.metadata = metadata;
    this.children = children;
    this.isUnenforcedPrimaryKey = isUnenforcedPrimaryKey;
    this.unenforcedPrimaryKeyPosition = unenforcedPrimaryKeyPosition;
    this.isUnenforcedClusteringKey = isUnenforcedClusteringKey;
    this.unenforcedClusteringKeyPosition = unenforcedClusteringKeyPosition;
  }

  public int getId() {
    return id;
  }

  public int getParentId() {
    return parentId;
  }

  public String getName() {
    return name;
  }

  public boolean isNullable() {
    return nullable;
  }

  public String getLogicalType() {
    return logicalType;
  }

  public ArrowType getType() {
    return type;
  }

  public Optional<DictionaryEncoding> getDictionaryEncoding() {
    return Optional.ofNullable(dictionaryEncoding);
  }

  public Map<String, String> getMetadata() {
    return metadata;
  }

  public List<LanceField> getChildren() {
    return children;
  }

  public boolean isUnenforcedPrimaryKey() {
    return isUnenforcedPrimaryKey;
  }

  /**
   * Get the position of this field within a composite primary key.
   *
   * @return the 1-based position if explicitly set, or empty if using schema field id ordering
   */
  public OptionalInt getUnenforcedPrimaryKeyPosition() {
    if (unenforcedPrimaryKeyPosition > 0) {
      return OptionalInt.of(unenforcedPrimaryKeyPosition);
    }
    return OptionalInt.empty();
  }

  /** Whether this field is part of the clustering key. */
  public boolean isUnenforcedClusteringKey() {
    return isUnenforcedClusteringKey;
  }

  /**
   * Get the position of this field within a composite clustering key.
   *
   * @return the 1-based position if explicitly set, or empty if using schema field id ordering
   */
  public OptionalInt getUnenforcedClusteringKeyPosition() {
    if (unenforcedClusteringKeyPosition > 0) {
      return OptionalInt.of(unenforcedClusteringKeyPosition);
    }
    return OptionalInt.empty();
  }

  static LongSupplier unusedDictionaryIdSupplier(List<LanceField> rootFields) {
    Set<Long> usedIds = new HashSet<>();
    collectDictionaryIds(rootFields, usedIds);
    long[] candidate = {0L};
    return () -> {
      while (usedIds.contains(candidate[0])) {
        candidate[0]++;
      }
      long assigned = candidate[0]++;
      usedIds.add(assigned);
      return assigned;
    };
  }

  private static void collectDictionaryIds(List<LanceField> fields, Set<Long> usedIds) {
    for (LanceField field : fields) {
      if (field.dictionaryEncoding != null) {
        usedIds.add(field.dictionaryEncoding.getId());
      }
      collectDictionaryIds(field.children, usedIds);
    }
  }

  public Field asArrowField() {
    return asArrowField(unusedDictionaryIdSupplier(Collections.singletonList(this)));
  }

  Field asArrowField(LongSupplier nextDictionaryId) {
    List<Field> arrowChildren =
        children.stream()
            .map(child -> child.asArrowField(nextDictionaryId))
            .collect(Collectors.toList());

    if (type instanceof ArrowType.FixedSizeList && children.isEmpty()) {
      arrowChildren.addAll(childrenForFixedSizeList(nextDictionaryId));
    }

    return new Field(
        name, new FieldType(nullable, type, dictionaryEncoding, metadata), arrowChildren);
  }

  Field asArrowFieldWithFieldIds() {
    return asArrowFieldWithFieldIds(unusedDictionaryIdSupplier(Collections.singletonList(this)));
  }

  Field asArrowFieldWithFieldIds(LongSupplier nextDictionaryId) {
    List<Field> arrowChildren =
        children.stream()
            .map(child -> child.asArrowFieldWithFieldIds(nextDictionaryId))
            .collect(Collectors.toList());

    if (type instanceof ArrowType.FixedSizeList && children.isEmpty()) {
      arrowChildren.addAll(childrenForFixedSizeList(nextDictionaryId));
    }

    if (id < 0) {
      throw new IllegalStateException("Lance field id is required for schema override: " + name);
    }
    Map<String, String> metadataWithFieldId = new HashMap<>(metadata);
    metadataWithFieldId.put(LanceSchema.LANCE_FIELD_ID_KEY, Integer.toString(id));
    return new Field(
        name,
        new FieldType(nullable, type, dictionaryEncoding, metadataWithFieldId),
        arrowChildren);
  }

  private List<Field> childrenForFixedSizeList(LongSupplier nextDictionaryId) {
    if (logicalType == null || logicalType.isEmpty()) {
      return Collections.emptyList();
    }

    if (!(type instanceof ArrowType.FixedSizeList)) {
      return Collections.emptyList();
    }

    if (!logicalType.startsWith("fixed_size_list:")) {
      return Collections.emptyList();
    }

    return Collections.singletonList(fixedSizeListItemField(logicalType, nextDictionaryId));
  }

  /**
   * The Arrow item field for a {@code fixed_size_list:<inner>:<size>} logical type, recursing when
   * the inner type is another fixed-size list.
   */
  private Field fixedSizeListItemField(
      String fixedSizeListLogicalType, LongSupplier nextDictionaryId) {
    String[] parts = fixedSizeListLogicalType.split(":", -1);
    if (parts.length < 3) {
      throw new IllegalArgumentException("Unsupported logical type: " + fixedSizeListLogicalType);
    }
    try {
      Integer.parseInt(parts[parts.length - 1]);
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException(
          "Unsupported logical type: " + fixedSizeListLogicalType, e);
    }

    String innerLogicalType =
        Arrays.stream(parts, 1, parts.length - 1).collect(Collectors.joining(":"));

    ArrowType elementType;
    DictionaryEncoding elementDictionary = null;
    List<Field> elementChildren;
    Map<String, String> elementMetadata;
    if (innerLogicalType.startsWith("fixed_size_list:")) {
      String[] innerParts = innerLogicalType.split(":", -1);
      int size;
      try {
        size = Integer.parseInt(innerParts[innerParts.length - 1]);
      } catch (NumberFormatException e) {
        throw new IllegalArgumentException(
            "Unsupported logical type: " + fixedSizeListLogicalType, e);
      }
      elementType = new ArrowType.FixedSizeList(size);
      elementChildren =
          Collections.singletonList(fixedSizeListItemField(innerLogicalType, nextDictionaryId));
      elementMetadata = Collections.emptyMap();
    } else if ("lance.bfloat16".equals(innerLogicalType)) {
      elementType = new ArrowType.FixedSizeBinary(2);
      elementChildren = Collections.emptyList();
      elementMetadata =
          ImmutableMap.of("ARROW:extension:name", "lance.bfloat16", "ARROW:extension:metadata", "");
    } else if (innerLogicalType.startsWith("dict:")) {
      String[] dictParts = innerLogicalType.split(":", -1);
      if (dictParts.length != 4) {
        throw new IllegalArgumentException("Unsupported logical type: " + fixedSizeListLogicalType);
      }
      elementType = arrowTypeFromLogicalType(dictParts[1]);
      ArrowType indexType = arrowTypeFromLogicalType(dictParts[2]);
      if (!(indexType instanceof ArrowType.Int)) {
        throw new IllegalArgumentException("Unsupported logical type: " + fixedSizeListLogicalType);
      }
      boolean ordered;
      if ("false".equals(dictParts[3])) {
        ordered = false;
      } else if ("true".equals(dictParts[3])) {
        ordered = true;
      } else {
        throw new IllegalArgumentException("Unsupported logical type: " + fixedSizeListLogicalType);
      }
      elementDictionary =
          new DictionaryEncoding(nextDictionaryId.getAsLong(), ordered, (ArrowType.Int) indexType);
      elementChildren = Collections.emptyList();
      elementMetadata = Collections.emptyMap();
    } else {
      elementType = arrowTypeFromLogicalType(innerLogicalType);
      elementChildren = Collections.emptyList();
      elementMetadata = Collections.emptyMap();
    }
    return new Field(
        "item",
        new FieldType(true, elementType, elementDictionary, elementMetadata),
        elementChildren);
  }

  private ArrowType arrowTypeFromLogicalType(String logicalType) {
    switch (logicalType) {
      case "null":
        return ArrowType.Null.INSTANCE;
      case "bool":
        return ArrowType.Bool.INSTANCE;
      case "int8":
        return new ArrowType.Int(8, true);
      case "uint8":
        return new ArrowType.Int(8, false);
      case "int16":
        return new ArrowType.Int(16, true);
      case "uint16":
        return new ArrowType.Int(16, false);
      case "int32":
        return new ArrowType.Int(32, true);
      case "uint32":
        return new ArrowType.Int(32, false);
      case "int64":
        return new ArrowType.Int(64, true);
      case "uint64":
        return new ArrowType.Int(64, false);
      case "halffloat":
        return new ArrowType.FloatingPoint(FloatingPointPrecision.HALF);
      case "float":
        return new ArrowType.FloatingPoint(FloatingPointPrecision.SINGLE);
      case "double":
        return new ArrowType.FloatingPoint(FloatingPointPrecision.DOUBLE);
      case "string":
        return ArrowType.Utf8.INSTANCE;
      case "binary":
        return ArrowType.Binary.INSTANCE;
      case "large_string":
        return ArrowType.LargeUtf8.INSTANCE;
      case "large_binary":
      case "blob":
      case "json":
        return ArrowType.LargeBinary.INSTANCE;
      case "date32:day":
        return new ArrowType.Date(DateUnit.DAY);
      case "date64:ms":
        return new ArrowType.Date(DateUnit.MILLISECOND);
      case "time32:s":
        return new ArrowType.Time(TimeUnit.SECOND, 32);
      case "time32:ms":
        return new ArrowType.Time(TimeUnit.MILLISECOND, 32);
      case "time64:us":
        return new ArrowType.Time(TimeUnit.MICROSECOND, 64);
      case "time64:ns":
        return new ArrowType.Time(TimeUnit.NANOSECOND, 64);
      case "duration:s":
        return new ArrowType.Duration(TimeUnit.SECOND);
      case "duration:ms":
        return new ArrowType.Duration(TimeUnit.MILLISECOND);
      case "duration:us":
        return new ArrowType.Duration(TimeUnit.MICROSECOND);
      case "duration:ns":
        return new ArrowType.Duration(TimeUnit.NANOSECOND);
      default:
        if (logicalType.startsWith("decimal:")) {
          return decimalTypeFromLogicalType(logicalType);
        }
        if (logicalType.startsWith("timestamp:")) {
          return timestampTypeFromLogicalType(logicalType);
        }
        if (logicalType.startsWith("fixed_size_binary:")) {
          return fixedSizeBinaryTypeFromLogicalType(logicalType);
        }
        throw new IllegalArgumentException("Unsupported logical type: " + logicalType);
    }
  }

  /** Parses {@code timestamp:<unit>:<timezone>}, where {@code -} means no timezone. */
  private static ArrowType timestampTypeFromLogicalType(String logicalType) {
    // An offset such as "+05:30" contains a colon, so the timezone is the rest of the string.
    String[] parts = logicalType.split(":", 3);
    if (parts.length != 3) {
      throw new IllegalArgumentException("Unsupported logical type: " + logicalType);
    }
    String timezone = "-".equals(parts[2]) ? null : parts[2];
    switch (parts[1]) {
      case "s":
        return new ArrowType.Timestamp(TimeUnit.SECOND, timezone);
      case "ms":
        return new ArrowType.Timestamp(TimeUnit.MILLISECOND, timezone);
      case "us":
        return new ArrowType.Timestamp(TimeUnit.MICROSECOND, timezone);
      case "ns":
        return new ArrowType.Timestamp(TimeUnit.NANOSECOND, timezone);
      default:
        throw new IllegalArgumentException("Unsupported logical type: " + logicalType);
    }
  }

  /** Parses {@code fixed_size_binary:<byte width>}. */
  private static ArrowType fixedSizeBinaryTypeFromLogicalType(String logicalType) {
    try {
      return new ArrowType.FixedSizeBinary(
          Integer.parseInt(logicalType.substring("fixed_size_binary:".length())));
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException("Unsupported logical type: " + logicalType, e);
    }
  }

  /** Parses {@code decimal:<bit width>:<precision>:<scale>}. */
  private static ArrowType decimalTypeFromLogicalType(String logicalType) {
    String[] parts = logicalType.split(":");
    if (parts.length != 4) {
      throw new IllegalArgumentException("Unsupported logical type: " + logicalType);
    }
    try {
      return new ArrowType.Decimal(
          Integer.parseInt(parts[2]), Integer.parseInt(parts[3]), Integer.parseInt(parts[1]));
    } catch (NumberFormatException e) {
      throw new IllegalArgumentException("Unsupported logical type: " + logicalType, e);
    }
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("id", id)
        .add("parentId", parentId)
        .add("name", name)
        .add("nullable", nullable)
        .add("logicalType", logicalType)
        .add("type", type)
        .add("dictionaryEncoding", dictionaryEncoding)
        .add("children", children)
        .add("isUnenforcedPrimaryKey", isUnenforcedPrimaryKey)
        .add("unenforcedPrimaryKeyPosition", unenforcedPrimaryKeyPosition)
        .add("unenforcedClusteringKeyPosition", unenforcedClusteringKeyPosition)
        .add("metadata", metadata)
        .toString();
  }
}
