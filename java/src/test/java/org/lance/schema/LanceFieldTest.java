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

import org.apache.arrow.vector.types.pojo.ArrowType;
import org.apache.arrow.vector.types.pojo.Field;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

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
}
