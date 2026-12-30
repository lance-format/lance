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
package org.lance.index.scalar;

import org.lance.JniLoader;
import org.lance.util.JsonUtils;

import java.util.List;
import java.util.Objects;

/**
 * Preview full-text query tokens without opening a dataset or building an index.
 *
 * <pre>{@code
 * List<FtsToken> terms = FtsTokenizer.tokenize(
 *     "the Cats and Dogs", InvertedIndexParams.builder().lowerCase(true));
 * // "cat" at position 0, "dog" at position 2
 * }</pre>
 */
public final class FtsTokenizer {
  static {
    JniLoader.ensureLoaded();
  }

  private FtsTokenizer() {}

  /** Tokenizes a query using the default inverted index analyzer. */
  public static List<FtsToken> tokenize(String text) {
    return tokenize(text, InvertedIndexParams.builder());
  }

  /**
   * Tokenizes a query in analysis order, retaining relative positions even when stop words drop
   * out. Only the tokenizer settings are read. Index storage and build options have no effect.
   *
   * @param text query text
   * @param params analyzer and filter settings, as for an inverted index
   * @return the query tokens, or an empty list if no terms remain
   */
  public static List<FtsToken> tokenize(String text, InvertedIndexParams.Builder params) {
    Objects.requireNonNull(text, "text must not be null");
    Objects.requireNonNull(params, "params must not be null");
    return nativeTokenize(text, JsonUtils.toJson(params.tokenizerParams()));
  }

  private static native List<FtsToken> nativeTokenize(String text, String params);
}
