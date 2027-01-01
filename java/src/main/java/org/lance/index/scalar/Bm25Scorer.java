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

import org.lance.Dataset;
import org.lance.ipc.FullTextQuery;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Counts used by Lance's in-memory BM25 scorer for an exact query. Each analyzed term maps to the
 * number of documents containing it, including zero for a term absent from the index.
 *
 * <p>A trusted planner can collect these counts with {@link Dataset#getBm25Scorer(String,
 * FullTextQuery)}, combine disjoint corpora and send the totals to each worker. Keep the same
 * query, compatible tokenizers and pinned snapshots throughout. Counts alone cannot establish
 * snapshot or query identity. The opaque single-index FtsGlobalStatistics contract is unchanged.
 */
public final class Bm25Scorer {
  private final long totalTokens;
  private final long numDocs;
  private final Map<String, Long> tokenDocs;

  /** Reconstructs the counts supplied by a trusted planner. All counts must be nonnegative. */
  public Bm25Scorer(long totalTokens, long numDocs, Map<String, Long> tokenDocs) {
    if (totalTokens < 0 || numDocs < 0 || (numDocs == 0 && totalTokens != 0)) {
      throw new IllegalArgumentException("Invalid BM25 token or document count");
    }
    this.totalTokens = totalTokens;
    this.numDocs = numDocs;
    this.tokenDocs = Map.copyOf(tokenDocs);
    for (long count : this.tokenDocs.values()) {
      if (count < 0 || count > numDocs || count > totalTokens) {
        throw new IllegalArgumentException("Invalid BM25 document frequency");
      }
    }
  }

  /**
   * Sums statistics for the same analyzed vocabulary. Supply each disjoint source exactly once.
   * Throws ArithmeticException if a count exceeds the Java long range.
   */
  public static Bm25Scorer combine(List<Bm25Scorer> sources) {
    if (sources.isEmpty()) {
      throw new IllegalArgumentException("At least one BM25 scorer is required");
    }
    long tokens = 0;
    long docs = 0;
    Map<String, Long> frequencies = new HashMap<>();
    for (Bm25Scorer source : sources) {
      if (!source.tokenDocs.keySet().equals(sources.get(0).tokenDocs.keySet())) {
        throw new IllegalArgumentException("BM25 scorers must have the same analyzed terms");
      }
      docs = Math.addExact(docs, source.numDocs);
      tokens = Math.addExact(tokens, source.totalTokens);
      source.tokenDocs.forEach((term, count) -> frequencies.merge(term, count, Math::addExact));
    }
    return new Bm25Scorer(tokens, docs, frequencies);
  }

  public long getTotalTokens() {
    return totalTokens;
  }

  public long getNumDocs() {
    return numDocs;
  }

  /** Document frequencies keyed by analyzed term. */
  public Map<String, Long> getTokenDocs() {
    return tokenDocs;
  }
}
