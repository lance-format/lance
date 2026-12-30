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
package org.lance.index;

import org.lance.Dataset;

import java.util.Optional;

/**
 * Stored statistics for one full-text dictionary term.
 *
 * <p>See {@link Dataset#getIndexTermStatistics} and {@link Dataset#getIndexTopTerms}.
 *
 * <pre>{@code
 * IndexTermStatistics stat = dataset.getIndexTermStatistics("text_idx", List.of("lance")).get(0);
 * Optional<Long> frequency = stat.getDocumentFrequency();
 * }</pre>
 */
public final class IndexTermStatistics {
  private final String term;
  private final Long documentFrequency;
  private final Long postingBytes;

  private IndexTermStatistics(String term, Long documentFrequency, Long postingBytes) {
    this.term = term;
    this.documentFrequency = documentFrequency;
    this.postingBytes = postingBytes;
  }

  /** Returns the exact dictionary term. */
  public String getTerm() {
    return term;
  }

  /** Returns the number of stored documents containing this term, or empty if unknown. */
  public Optional<Long> getDocumentFrequency() {
    return Optional.ofNullable(documentFrequency);
  }

  /** Returns the encoded posting size in bytes. Current readers leave this unknown. */
  public Optional<Long> getPostingBytes() {
    return Optional.ofNullable(postingBytes);
  }
}
