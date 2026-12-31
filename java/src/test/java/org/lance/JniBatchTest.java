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

import com.google.common.primitives.Bytes;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.InputStream;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class JniBatchTest {
  private static final class Unregistered {
    private Unregistered(int value) {}
  }

  @Test
  @SuppressWarnings("unchecked")
  void testRegisteredConstructorsMatchDeclarations() throws Throwable {
    // Only tests inspect generics. Production must work without Signature attributes.
    Field registry = JniBatch.class.getDeclaredField("SIGNATURES");
    registry.setAccessible(true);
    Map<Class<?>, JniBatch.Field[]> signatures =
        (Map<Class<?>, JniBatch.Field[]>) registry.get(null);
    for (Map.Entry<Class<?>, JniBatch.Field[]> entry : signatures.entrySet()) {
      Class<?> type = entry.getKey();
      JniBatch.Field[] fields = entry.getValue();
      Class<?>[] parameters = new Class<?>[fields.length];
      for (int i = 0; i < fields.length; i++) {
        parameters[i] = fields[i].type;
      }
      Type[] declared = type.getDeclaredConstructor(parameters).getGenericParameterTypes();
      for (int i = 0; i < fields.length; i++) {
        Type[] arguments =
            declared[i] instanceof ParameterizedType
                ? ((ParameterizedType) declared[i]).getActualTypeArguments()
                : new Type[0];
        assertArrayEquals(arguments, fields[i].arguments, type.getName() + " parameter " + i);
      }
      // Bind every reader, including records only used inside other records.
      JniBatch.decode(type, new byte[0], 0, new ArrayList<>(), null);
    }
  }

  @Test
  void testUnregisteredConstructorIsNotInferred() {
    assertThrows(
        IllegalArgumentException.class,
        () -> JniBatch.decode(Unregistered.class, new byte[4], 1, null, null));
  }

  @Test
  void testOverloadedConstructorInBatch() throws Throwable {
    String path = "目录\0🚀";
    byte[] name = path.getBytes(StandardCharsets.UTF_8);
    ByteBuffer bytes = ByteBuffer.allocate(34 + name.length).order(ByteOrder.LITTLE_ENDIAN);
    bytes.putInt(name.length).put(name).putLong(Long.MAX_VALUE).put((byte) 1).putLong(42);
    bytes.putInt(0).putLong(0).put((byte) 0);
    List<Object> results = new ArrayList<>();
    JniBatch.decode(IndexFile.class, bytes.array(), 2, results, null);
    assertEquals(List.of(new IndexFile(path, Long.MAX_VALUE, 42L), new IndexFile("", 0)), results);
  }

  @Test
  void testCollectionsWithoutGenericSignatures(@TempDir Path dir) throws Exception {
    // Simulate a packager stripping Signature by renaming the class file attribute.
    String resource = "org/lance/FragmentMetadata.class";
    byte[] bytes;
    try (InputStream in = FragmentMetadata.class.getResourceAsStream("/" + resource)) {
      bytes = in.readAllBytes();
    }
    int offset = Bytes.indexOf(bytes, "Signature".getBytes(StandardCharsets.US_ASCII));
    assertTrue(offset >= 0);
    bytes[offset] = 'X';
    Path file = dir.resolve(resource);
    Files.createDirectories(file.getParent());
    Files.write(file, bytes);

    URL classes = JniBatch.class.getProtectionDomain().getCodeSource().getLocation();
    try (URLClassLoader loader =
        new URLClassLoader(new URL[] {dir.toUri().toURL(), classes}, null)) {
      Class<?> fragment = loader.loadClass(FragmentMetadata.class.getName());
      assertEquals(List.class, fragment.getMethod("getFiles").getGenericReturnType());
      Method read =
          loader
              .loadClass(JniBatch.class.getName())
              .getDeclaredMethod(
                  "decode", Class.class, byte[].class, int.class, Object.class, Object[].class);
      read.setAccessible(true);
      ByteBuffer data = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
      data.putInt(42).putInt(0).put((byte) 1).putLong(32); // id, files, physical rows
      data.putInt(0)
          .putInt(0)
          .put((byte) 0); // four absent records, referenced files, clustering id
      data.putInt(1).putInt(1).put((byte) 'k').putInt(1).put((byte) 'v');
      data.putInt(0); // overlays
      Object result = read.invoke(null, fragment, data.array(), 1, null, null);
      assertEquals(Map.of("k", "v"), fragment.getMethod("getMetadata").invoke(result));
      assertEquals(List.of(), fragment.getMethod("getFiles").invoke(result));
    }
  }

  @Test
  void testExternalFieldReference() throws Throwable {
    ByteBuffer bytes = ByteBuffer.allocate(17).order(ByteOrder.LITTLE_ENDIAN);
    bytes.putInt(-2).putInt(0).putLong(25).put((byte) 0);
    assertEquals(
        new IndexFile("file", 25),
        JniBatch.decode(IndexFile.class, bytes.array(), 1, null, new Object[] {"file"}));
    for (Object[] invalid : List.of(new Object[0], new Object[] {1}, new Object[] {null})) {
      assertThrows(
          IllegalArgumentException.class,
          () -> JniBatch.decode(IndexFile.class, bytes.array(), 1, null, invalid));
    }
  }

  @Test
  void testInvalidBatch() {
    assertThrows(
        IllegalArgumentException.class,
        () -> JniBatch.decode(IndexFile.class, new byte[14], 1, null, null));
    byte[] oversized = {127, 0, 0, 0};
    assertThrows(
        IllegalArgumentException.class,
        () -> JniBatch.decode(IndexFile.class, oversized, 1, null, null));
  }
}
