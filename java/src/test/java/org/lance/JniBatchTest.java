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

import org.lance.index.IndexFile;

import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class JniBatchTest {
  private static final class Unregistered {
    private Unregistered(int value) {}
  }

  @Test
  void testUnregisteredConstructorIsNotInferred() {
    assertThrows(
        IllegalArgumentException.class, () -> JniBatch.read(Unregistered.class, new byte[4]));
  }

  @Test
  void testOverloadedConstructorInBatch() throws Throwable {
    String path = "目录\0🚀";
    byte[] name = path.getBytes(StandardCharsets.UTF_8);
    ByteBuffer bytes = ByteBuffer.allocate(34 + name.length).order(ByteOrder.LITTLE_ENDIAN);
    bytes.putInt(name.length).put(name).putLong(Long.MAX_VALUE).put((byte) 1).putLong(42);
    bytes.putInt(0).putLong(0).put((byte) 0);
    List<Object> results = new ArrayList<>();
    JniBatch.append(IndexFile.class, bytes.array(), 2, results);
    assertEquals(List.of(new IndexFile(path, Long.MAX_VALUE, 42L), new IndexFile("", 0)), results);
  }

  @Test
  void testInvalidBatch() {
    assertThrows(
        IllegalArgumentException.class, () -> JniBatch.read(IndexFile.class, new byte[14]));
    byte[] oversized = {127, 0, 0, 0};
    assertThrows(IllegalArgumentException.class, () -> JniBatch.read(IndexFile.class, oversized));
  }
}
