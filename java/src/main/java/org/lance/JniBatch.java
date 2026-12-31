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
import java.lang.reflect.Constructor;
import java.lang.reflect.ParameterizedType;
import java.lang.reflect.Type;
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
  // Keep each signature in the field order written by its Rust JavaRecord. The
  // same entry binds a type at the root and inside other records. New Java
  // overloads must never change how existing bytes are interpreted.
  private static final Map<Class<?>, Class<?>[]> SIGNATURES =
      Map.ofEntries(
          entry(
              DataFile.class,
              new Class<?>[] {
                String.class,
                int[].class,
                int[].class,
                int.class,
                int.class,
                Long.class,
                Integer.class,
                Long.class
              }),
          entry(
              DeletionFile.class,
              new Class<?>[] {
                long.class,
                long.class,
                Long.class,
                DeletionFileType.class,
                Integer.class,
                byte[].class,
                String.class
              }),
          entry(RowIdMeta.class, new Class<?>[] {String.class}),
          entry(VersionMeta.class, new Class<?>[] {String.class}),
          entry(
              FragmentMetadata.class,
              new Class<?>[] {
                int.class,
                List.class,
                Long.class,
                DeletionFile.class,
                RowIdMeta.class,
                VersionMeta.class,
                VersionMeta.class,
                List.class,
                Long.class,
                Map.class,
                List.class
              }),
          entry(IndexFile.class, new Class<?>[] {String.class, long.class, Long.class}),
          entry(RewriteGroup.class, new Class<?>[] {List.class, List.class}),
          entry(DataReplacementGroup.class, new Class<?>[] {long.class, DataFile.class}),
          entry(
              DataOverlayFile.class,
              new Class<?>[] {DataFile.class, OverlayCoverage.class, long.class}),
          entry(OverlayCoverage.class, new Class<?>[] {boolean.class, List.class}));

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

  private final ByteBuffer input;

  private JniBatch(byte[] bytes) {
    input = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
  }

  static Object read(Class<?> type, byte[] bytes) throws Throwable {
    JniBatch batch = new JniBatch(bytes);
    Object result = READERS.get(type).invokeExact(batch);
    batch.checkEnd();
    return result;
  }

  static void append(Class<?> type, byte[] bytes, int count, List<Object> result) throws Throwable {
    JniBatch batch = new JniBatch(bytes);
    batch.readItems(READERS.get(type), batch.checkedLength(count, 1), result);
    batch.checkEnd();
  }

  private void checkEnd() {
    if (input.hasRemaining()) {
      throw new IllegalArgumentException("Trailing bytes in JNI record batch");
    }
  }

  // Build (cursor) -> new T(readA(cursor), readB(cursor), ...) once per class.
  // Wrap the last parameter first so the outermost reader consumes field zero.
  private static MethodHandle compile(Class<?> type) throws ReflectiveOperationException {
    Class<?>[] signature = SIGNATURES.get(type);
    if (signature == null) {
      throw new IllegalArgumentException("No JNI constructor registered for " + type.getName());
    }
    Constructor<?> ctor = type.getDeclaredConstructor(signature);
    MethodHandle target = MethodHandles.privateLookupIn(type, LOOKUP).unreflectConstructor(ctor);
    Type[] params = ctor.getGenericParameterTypes();
    for (int i = params.length - 1; i >= 0; --i) {
      MethodHandle field = fieldReader(params[i]);
      Class<?> result = target.type().parameterType(i);
      target =
          MethodHandles.collectArguments(target, i, field.asType(READER.changeReturnType(result)));
    }
    // All field readers share the same cursor. No per-row reflection or Object[].
    return MethodHandles.permuteArguments(
            target, READER.changeReturnType(type), new int[params.length])
        .asType(READER);
  }

  private static MethodHandle fieldReader(Type type) throws ReflectiveOperationException {
    if (type instanceof ParameterizedType) {
      ParameterizedType param = (ParameterizedType) type;
      if (param.getRawType() == List.class) {
        Class<?> element = (Class<?>) param.getActualTypeArguments()[0];
        MethodHandle item =
            element == byte[].class
                ? reader("bytes", byte[].class).asType(READER)
                : READERS.get(element);
        return bind("list", List.class, MethodHandle.class, item);
      }
      if (param.getRawType() == Map.class
          && param.getActualTypeArguments()[0] == String.class
          && param.getActualTypeArguments()[1] == String.class) {
        return reader("metadata", Map.class);
      }
      throw new IllegalArgumentException("Unsupported JNI field " + type);
    }
    Class<?> cls = (Class<?>) type;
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

  private List<Object> list(MethodHandle reader) throws Throwable {
    int count = checkedLength(integer(), 1);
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
    int[] values = new int[checkedLength(integer(), Integer.BYTES)];
    for (int i = 0; i < values.length; i++) {
      values[i] = integer();
    }
    return values;
  }

  private String string() {
    int n = integer();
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
    if (n == -1) return null;
    byte[] bytes = new byte[checkedLength(n, 1)];
    input.get(bytes);
    return bytes;
  }

  private Map<String, String> metadata() {
    int count = checkedLength(integer(), 8);
    Map<String, String> values = new HashMap<>();
    for (int i = 0; i < count; i++) {
      values.put(string(), string());
    }
    return values;
  }
}
