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

import java.util.ArrayList;
import java.util.ConcurrentModificationException;
import java.util.List;

/** Converts numeric lists on the Java side so JNI crosses the boundary once per array. */
final class JniCollections {
  private JniCollections() {}

  static int[] unboxInts(List<Integer> values) {
    int[] result = new int[values.size()];
    int i = 0;
    for (Integer value : values) {
      if (value == null) {
        // Signal the same null-element error as the per-element JNI conversion.
        return null;
      }
      result[i++] = value;
    }
    if (i != result.length) {
      throw new ConcurrentModificationException(
          "Expected " + result.length + " integers but read " + i);
    }
    return result;
  }

  static long[] unboxLongs(List<Long> values) {
    long[] result = new long[values.size()];
    int i = 0;
    for (Long value : values) {
      if (value == null) {
        // Signal the same null-element error as the per-element JNI conversion.
        return null;
      }
      result[i++] = value;
    }
    if (i != result.length) {
      throw new ConcurrentModificationException(
          "Expected " + result.length + " longs but read " + i);
    }
    return result;
  }

  static List<Integer> boxInts(int[] values) {
    List<Integer> result = new ArrayList<>(values.length);
    for (int value : values) {
      result.add(value);
    }
    return result;
  }

  static List<Long> boxLongs(long[] values) {
    List<Long> result = new ArrayList<>(values.length);
    for (long value : values) {
      result.add(value);
    }
    return result;
  }
}
