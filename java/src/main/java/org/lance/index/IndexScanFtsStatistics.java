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

import org.lance.DocumentGranularity;

import java.util.Optional;

/**
 * Stored full-text corpus statistics from {@code segment.getFts()}. Entries can include documents
 * pending maintenance. List-element indices may store several documents per row.
 */
public final class IndexScanFtsStatistics {
  private final DocumentGranularity documentGranularity;
  private final Long numDocuments;
  private final Long vocabSize;
  private final Long totalPostings;
  private final Double avgDocumentLength;

  private IndexScanFtsStatistics(
      DocumentGranularity documentGranularity,
      Long numDocuments,
      Long vocabSize,
      Long totalPostings,
      Double avgDocumentLength) {
    this.documentGranularity = documentGranularity;
    this.numDocuments = numDocuments;
    this.vocabSize = vocabSize;
    this.totalPostings = totalPostings;
    this.avgDocumentLength = avgDocumentLength;
  }

  /** Unit treated as a document. */
  public Optional<DocumentGranularity> getDocumentGranularity() {
    return Optional.ofNullable(documentGranularity);
  }

  /** Stored document records. */
  public Optional<Long> getNumDocuments() {
    return Optional.ofNullable(numDocuments);
  }

  /** Distinct dictionary tokens across partitions. */
  public Optional<Long> getVocabSize() {
    return Optional.ofNullable(vocabSize);
  }

  /** Stored document-token pairs. */
  public Optional<Long> getTotalPostings() {
    return Optional.ofNullable(totalPostings);
  }

  /**
   * Mean token occurrences per document, absent for an empty corpus or unknown partition token
   * counts.
   */
  public Optional<Double> getAvgDocumentLength() {
    return Optional.ofNullable(avgDocumentLength);
  }
}
