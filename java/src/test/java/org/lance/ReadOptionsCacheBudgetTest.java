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

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class ReadOptionsCacheBudgetTest {

  @ParameterizedTest
  @ValueSource(longs = {-1L, Long.MIN_VALUE})
  void rejectsNegativeIndexCacheBytes(long bytes) {
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> new ReadOptions.Builder().setIndexCacheSizeBytes(bytes));
    assertTrue(error.getMessage().contains("indexCacheSizeBytes"));
  }

  @ParameterizedTest
  @ValueSource(longs = {-1L, Long.MIN_VALUE})
  void rejectsNegativeMetadataCacheBytes(long bytes) {
    IllegalArgumentException error =
        assertThrows(
            IllegalArgumentException.class,
            () -> new ReadOptions.Builder().setMetadataCacheSizeBytes(bytes));
    assertTrue(error.getMessage().contains("metadataCacheSizeBytes"));
  }

  @SuppressWarnings("deprecation")
  @ParameterizedTest
  @ValueSource(ints = {-1, Integer.MIN_VALUE})
  void rejectsNegativeIndexCacheEntries(int entries) {
    assertThrows(
        IllegalArgumentException.class, () -> new ReadOptions.Builder().setIndexCacheSize(entries));
  }

  @SuppressWarnings("deprecation")
  @ParameterizedTest
  @ValueSource(ints = {-1, Integer.MIN_VALUE})
  void rejectsNegativeMetadataCacheEntries(int entries) {
    assertThrows(
        IllegalArgumentException.class,
        () -> new ReadOptions.Builder().setMetadataCacheSize(entries));
  }

  @ParameterizedTest
  @ValueSource(longs = {0L, 1024L})
  void preservesNonNegativeByteBudgets(long bytes) {
    ReadOptions options =
        new ReadOptions.Builder()
            .setIndexCacheSizeBytes(bytes)
            .setMetadataCacheSizeBytes(bytes)
            .build();
    assertEquals(bytes, options.getIndexCacheSizeBytes());
    assertEquals(bytes, options.getMetadataCacheSizeBytes());
  }

  @SuppressWarnings("deprecation")
  @ParameterizedTest
  @ValueSource(ints = {0, 2})
  void preservesNonNegativeEntryBudgets(int entries) {
    ReadOptions options =
        new ReadOptions.Builder().setIndexCacheSize(entries).setMetadataCacheSize(entries).build();
    assertEquals(entries * 20L * 1024 * 1024, options.getIndexCacheSizeBytes());
    assertEquals(entries * 4L * 1024 * 1024, options.getMetadataCacheSizeBytes());
  }
}
