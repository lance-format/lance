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

import org.lance.fragment.DataFile;
import org.lance.fragment.DeletionFile;
import org.lance.fragment.DeletionFileType;
import org.lance.fragment.RowIdMeta;
import org.lance.fragment.VersionMeta;
import org.lance.index.IndexFile;
import org.lance.operation.DataOverlay.DataOverlayFile;
import org.lance.operation.DataOverlay.OverlayCoverage;
import org.lance.operation.DataReplacement.DataReplacementGroup;
import org.lance.operation.RewriteGroup;

import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static java.util.Map.entry;

/**
 * Decoder for the private, in-process JavaRecord format in lance-jni/src/batch.rs. Only the JNI
 * binding supplies classes. The bytes carry values, never class names. Constructor order is the
 * wire order. Record graphs must be acyclic.
 */
final class JniBatch {
  // The constructor uses the erased type. The decoder also needs the element
  // types, even when a packager has stripped the class file's Signature attributes.
  private static final class Field {
    final Class<?> type;
    final Class<?>[] arguments;

    Field(Class<?> type, Class<?>... arguments) {
      this.type = type;
      this.arguments = arguments;
    }
  }

  // Keep each signature in the field order written by its Rust JavaRecord.
  // Root and nested records share the same binding.
  private static final Map<Class<?>, Field[]> SIGNATURES =
      Map.ofEntries(
          entry(
              DataFile.class,
              new Field[] {
                new Field(String.class),
                new Field(int[].class),
                new Field(int[].class),
                new Field(int.class),
                new Field(int.class),
                new Field(Long.class),
                new Field(Integer.class),
                new Field(Long.class)
              }),
          entry(
              DeletionFile.class,
              new Field[] {
                new Field(long.class),
                new Field(long.class),
                new Field(Long.class),
                new Field(DeletionFileType.class),
                new Field(Integer.class),
                new Field(byte[].class),
                new Field(String.class)
              }),
          entry(RowIdMeta.class, new Field[] {new Field(String.class)}),
          entry(VersionMeta.class, new Field[] {new Field(String.class)}),
          entry(
              FragmentMetadata.class,
              new Field[] {
                new Field(int.class),
                new Field(List.class, DataFile.class),
                new Field(Long.class),
                new Field(DeletionFile.class),
                new Field(RowIdMeta.class),
                new Field(VersionMeta.class),
                new Field(VersionMeta.class),
                new Field(List.class, DataFile.class),
                new Field(Long.class),
                new Field(Map.class, String.class, String.class),
                new Field(List.class, DataOverlayFile.class)
              }),
          entry(
              IndexFile.class,
              new Field[] {new Field(String.class), new Field(long.class), new Field(Long.class)}),
          entry(
              RewriteGroup.class,
              new Field[] {
                new Field(List.class, FragmentMetadata.class),
                new Field(List.class, FragmentMetadata.class)
              }),
          entry(
              DataReplacementGroup.class,
              new Field[] {new Field(long.class), new Field(DataFile.class)}),
          entry(
              DataOverlayFile.class,
              new Field[] {
                new Field(DataFile.class), new Field(OverlayCoverage.class), new Field(long.class)
              }),
          entry(
              OverlayCoverage.class,
              new Field[] {new Field(boolean.class), new Field(List.class, byte[].class)}));

  private static final MethodHandles.Lookup LOOKUP = MethodHandles.lookup();
  private static final MethodType READER = MethodType.methodType(Object.class, JniBatch.class);
  private static final ClassValue<MethodHandle> READERS =
      new ClassValue<MethodHandle>() {
        @Override
        protected MethodHandle computeValue(Class<?> type) {
          try {
            return compile(type);
          } catch (ReflectiveOperationException e) {
            throw new IllegalStateException("Cannot bind JNI constructor for " + type, e);
          }
        }
      };

  private static final int REFERENCE = -2;
  private final ByteBuffer input;
  private final Object[] references;

  private JniBatch(byte[] bytes, Object[] references) {
    input = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
    this.references = references;
  }

  // A null target requests one object. Nested collections append directly to
  // their final destination, just like the outer list.
  @SuppressWarnings("unchecked")
  static Object decode(Class<?> type, byte[] bytes, int count, Object target, Object[] references)
      throws Throwable {
    JniBatch batch = new JniBatch(bytes, references);
    Object result = null;
    if (target == null) {
      if (count != 1) {
        throw new IllegalArgumentException("Expected one JNI record");
      }
      result = READERS.get(type).invokeExact(batch);
    } else if (type == Map.class) {
      batch.readEntries((Map<String, String>) target, count);
    } else {
      MethodHandle reader =
          type == byte[].class ? reader("bytes", byte[].class).asType(READER) : READERS.get(type);
      batch.readItems(reader, batch.checkedLength(count, 1), (List<Object>) target);
    }
    batch.checkEnd();
    return result;
  }

  private <T> T reference(Class<T> type) {
    int index = integer();
    if (references == null
        || index < 0
        || index >= references.length
        || !type.isInstance(references[index])) {
      throw new IllegalArgumentException("Invalid JNI field reference " + index);
    }
    return type.cast(references[index]);
  }

  private void checkEnd() {
    if (input.hasRemaining()) {
      throw new IllegalArgumentException("Trailing bytes in JNI record batch");
    }
  }

  // Build (cursor) -> new T(readA(cursor), readB(cursor), ...) once per class.
  // Wrap the last parameter first so the outermost reader consumes field zero.
  private static MethodHandle compile(Class<?> type) throws ReflectiveOperationException {
    Field[] fields = SIGNATURES.get(type);
    if (fields == null) {
      throw new IllegalArgumentException("No JNI constructor registered for " + type.getName());
    }
    Class<?>[] params = new Class<?>[fields.length];
    for (int i = 0; i < fields.length; i++) {
      params[i] = fields[i].type;
    }
    MethodHandle target =
        MethodHandles.privateLookupIn(type, LOOKUP)
            .findConstructor(type, MethodType.methodType(void.class, params));
    for (int i = fields.length - 1; i >= 0; --i) {
      MethodHandle field = fieldReader(fields[i]);
      target =
          MethodHandles.collectArguments(
              target, i, field.asType(READER.changeReturnType(params[i])));
    }
    // All field readers share the same cursor. No per-row reflection or Object[].
    return MethodHandles.permuteArguments(
            target, READER.changeReturnType(type), new int[fields.length])
        .asType(READER);
  }

  private static MethodHandle fieldReader(Field field) throws ReflectiveOperationException {
    Class<?> cls = field.type;
    if (cls == List.class && field.arguments.length == 1) {
      Class<?> element = field.arguments[0];
      MethodHandle item =
          element == byte[].class
              ? reader("bytes", byte[].class).asType(READER)
              : READERS.get(element);
      return bind("list", List.class, MethodHandle.class, item);
    }
    if (cls == Map.class
        && field.arguments.length == 2
        && field.arguments[0] == String.class
        && field.arguments[1] == String.class) {
      return reader("metadata", Map.class);
    }
    if (cls == List.class || cls == Map.class || field.arguments.length != 0) {
      throw new IllegalArgumentException("Unsupported JNI field " + cls.getName());
    }
    if (cls == int.class) return reader("integer", int.class);
    if (cls == long.class) return reader("number", long.class);
    if (cls == Integer.class) return reader("boxedInt", Integer.class);
    if (cls == Long.class) return reader("boxedLong", Long.class);
    if (cls == int[].class) return reader("integers", int[].class);
    if (cls == String.class) return reader("string", String.class);
    if (cls == boolean.class) return reader("present", boolean.class);
    if (cls == byte[].class) return reader("bytes", byte[].class);
    if (cls.isEnum()) return bind("enumValue", Enum.class, Class.class, cls);
    return bind("nested", Object.class, MethodHandle.class, READERS.get(cls));
  }

  private static MethodHandle reader(String name, Class<?> result)
      throws ReflectiveOperationException {
    return LOOKUP.findVirtual(JniBatch.class, name, MethodType.methodType(result));
  }

  private static MethodHandle bind(String name, Class<?> result, Class<?> arg, Object value)
      throws ReflectiveOperationException {
    MethodHandle method =
        LOOKUP.findVirtual(JniBatch.class, name, MethodType.methodType(result, arg));
    return MethodHandles.insertArguments(method, 1, value);
  }

  private int integer() {
    return input.getInt();
  }

  private long number() {
    return input.getLong();
  }

  private boolean present() {
    byte flag = input.get();
    if (flag != 0 && flag != 1) {
      throw new IllegalArgumentException("Invalid JNI presence flag");
    }
    return flag == 1;
  }

  private Integer boxedInt() {
    return present() ? integer() : null;
  }

  private Long boxedLong() {
    return present() ? number() : null;
  }

  private Object nested(MethodHandle reader) throws Throwable {
    if (!present()) return null;
    return reader.invokeExact(this);
  }

  private void readItems(MethodHandle reader, int count, List<Object> target) throws Throwable {
    for (int i = 0; i < count; i++) {
      target.add(reader.invokeExact(this));
    }
  }

  @SuppressWarnings("unchecked")
  private List<Object> list(MethodHandle reader) throws Throwable {
    int count = integer();
    if (count == REFERENCE) return reference(List.class);
    checkedLength(count, 1);
    List<Object> result = new ArrayList<>(count);
    readItems(reader, count, result);
    return result;
  }

  private int checkedLength(int n, int width) {
    if (n < 0 || n > input.remaining() / width) {
      throw new IllegalArgumentException("Invalid JNI field length " + n);
    }
    return n;
  }

  private int[] integers() {
    int n = integer();
    if (n == REFERENCE) return reference(int[].class);
    int[] values = new int[checkedLength(n, Integer.BYTES)];
    for (int i = 0; i < values.length; i++) {
      values[i] = integer();
    }
    return values;
  }

  private String string() {
    int n = integer();
    if (n == REFERENCE) return reference(String.class);
    if (n == -1) return null;
    checkedLength(n, 1);
    int start = input.position();
    input.position(start + n);
    return new String(input.array(), start, n, StandardCharsets.UTF_8);
  }

  private <T extends Enum<T>> T enumValue(Class<T> type) {
    return Enum.valueOf(type, string());
  }

  private byte[] bytes() {
    int n = integer();
    if (n == REFERENCE) return reference(byte[].class);
    if (n == -1) return null;
    byte[] bytes = new byte[checkedLength(n, 1)];
    input.get(bytes);
    return bytes;
  }

  @SuppressWarnings("unchecked")
  private Map<String, String> metadata() {
    int count = integer();
    if (count == REFERENCE) return reference(Map.class);
    Map<String, String> values = new HashMap<>();
    readEntries(values, count);
    return values;
  }

  private void readEntries(Map<String, String> values, int count) {
    checkedLength(count, 8);
    for (int i = 0; i < count; i++) {
      values.put(string(), string());
    }
  }
}
