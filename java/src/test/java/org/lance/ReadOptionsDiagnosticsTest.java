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

import org.junit.jupiter.api.Test;

import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ReadOptionsDiagnosticsTest {

  @Test
  void testToStringOmitsStorageOptions() {
    Map<String, String> storageOptions =
        Map.of("test.option.one", "test-value-one", "test.option.two", "test-value-two");
    ReadOptions options =
        new ReadOptions.Builder().setVersion(7).setStorageOptions(storageOptions).build();

    String diagnostics = options.toString();
    storageOptions.forEach(
        (key, value) -> {
          assertFalse(diagnostics.contains(key));
          assertFalse(diagnostics.contains(value));
        });
    assertTrue(diagnostics.contains("storageOptionCount=2"));
    assertTrue(diagnostics.contains("version=7"));
    assertEquals(storageOptions, options.getStorageOptions());
  }

  @Test
  void testToStringWithoutStorageOptions() {
    assertTrue(new ReadOptions.Builder().build().toString().contains("storageOptionCount=0"));
    assertTrue(
        new ReadOptions.Builder()
            .setStorageOptions(null)
            .build()
            .toString()
            .contains("storageOptionCount=null"));
  }
}
