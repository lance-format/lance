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

import java.util.ConcurrentModificationException;
import java.util.Iterator;
import java.util.List;

/** Converts numeric lists on the Java side so JNI crosses the boundary once per array. */
final class JniCollections {
  private JniCollections() {}

  // Only transaction and index fields historically accepted other Number implementations.
  static boolean unboxInts(
      Iterator<? extends Number> values, int[] buffer, int remaining, boolean allowNumber) {
    int count = Math.min(remaining, buffer.length);
    int i = 0;
    while (i < count && values.hasNext()) {
      Number value = values.next();
      if (value == null) {
        // Signal the same null-element error as the per-element JNI conversion.
        return false;
      }
      buffer[i++] = allowNumber ? value.intValue() : (Integer) value;
    }
    checkLength(values, i, count, remaining);
    return true;
  }

  static boolean unboxLongs(
      Iterator<? extends Number> values, long[] buffer, int remaining, boolean allowNumber) {
    int count = Math.min(remaining, buffer.length);
    int i = 0;
    while (i < count && values.hasNext()) {
      Number value = values.next();
      if (value == null) {
        // Signal the same null-element error as the per-element JNI conversion.
        return false;
      }
      buffer[i++] = allowNumber ? value.longValue() : (Long) value;
    }
    checkLength(values, i, count, remaining);
    return true;
  }

  private static void checkLength(Iterator<?> values, int read, int count, int remaining) {
    // Reject short reads on any batch and extra elements after the last one.
    if (read != count || (remaining == count && values.hasNext())) {
      throw new ConcurrentModificationException("List size changed during numeric conversion");
    }
  }

  static void boxInts(List<Integer> result, int[] buffer, int count) {
    for (int i = 0; i < count; i++) {
      result.add(buffer[i]);
    }
  }

  static void boxLongs(List<Long> result, long[] buffer, int count) {
    for (int i = 0; i < count; i++) {
      result.add(buffer[i]);
    }
  }
}
