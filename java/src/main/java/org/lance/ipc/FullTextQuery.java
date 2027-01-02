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
package org.lance.ipc;

import org.lance.DocumentGranularity;

import com.google.common.base.MoreObjects;
import org.apache.arrow.util.Preconditions;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Collectors;

/**
 * Base type for full text search queries used by Lance scanner.
 *
 * <p>Match and phrase overloads without a {@link DocumentGranularity} infer the unique indexed
 * granularity for the field. They use row documents when no index exists and fail as ambiguous when
 * row and list-element indexes coexist.
 *
 * <p>Match queries use exact term matching by default. In overloads that take a fuzziness argument,
 * pass {@code Optional.of(0)} for exact matching or {@code Optional.empty()} to select the edit
 * distance by the length of each analyzed term.
 */
public abstract class FullTextQuery {
  public enum Type {
    MATCH,
    MATCH_PHRASE,
    BOOST,
    MULTI_MATCH,
    COMBINED_FIELDS,
    BOOLEAN
  }

  public enum Operator {
    AND,
    OR
  }

  public enum Occur {
    /** The clause may match and contributes its score when it does. */
    SHOULD,
    /** The clause must match and contributes its score. */
    MUST,
    /** The clause must not match and never contributes to the score. */
    MUST_NOT
  }

  public static final class BooleanClause {
    private final Occur occur;
    private final FullTextQuery query;

    public BooleanClause(Occur occur, FullTextQuery query) {
      this.occur = Objects.requireNonNull(occur, "occur must not be null");
      this.query = Objects.requireNonNull(query, "query must not be null");
    }

    public Occur getOccur() {
      return occur;
    }

    public FullTextQuery getQuery() {
      return query;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof BooleanClause)) return false;
      BooleanClause other = (BooleanClause) o;
      return occur == other.occur && Objects.equals(query, other.query);
    }

    @Override
    public int hashCode() {
      return Objects.hash(occur, query);
    }
  }

  public abstract Type getType();

  public static FullTextQuery match(String queryText, String column) {
    return match(queryText, column, 1.0f, Optional.of(0), 50, Operator.OR, 0);
  }

  public static FullTextQuery match(
      String queryText, String column, DocumentGranularity documentGranularity) {
    return match(queryText, column, 1.0f, Optional.of(0), 50, Operator.OR, 0, documentGranularity);
  }

  public static FullTextQuery match(
      String queryText,
      String column,
      float boost,
      Optional<Integer> fuzziness,
      int maxExpansions,
      Operator operator,
      int prefixLength) {
    return new MatchQuery(
        queryText,
        column,
        boost,
        fuzziness,
        maxExpansions,
        operator,
        prefixLength,
        Optional.empty());
  }

  public static FullTextQuery match(
      String queryText,
      String column,
      float boost,
      Optional<Integer> fuzziness,
      int maxExpansions,
      Operator operator,
      int prefixLength,
      DocumentGranularity documentGranularity) {
    return new MatchQuery(
        queryText,
        column,
        boost,
        fuzziness,
        maxExpansions,
        operator,
        prefixLength,
        Optional.of(
            Objects.requireNonNull(documentGranularity, "documentGranularity must not be null")));
  }

  public static FullTextQuery phrase(String queryText, String column) {
    return new PhraseQuery(queryText, column, 0, false, Optional.empty());
  }

  public static FullTextQuery phrase(
      String queryText, String column, DocumentGranularity documentGranularity) {
    return phrase(queryText, column, 0, documentGranularity);
  }

  public static FullTextQuery phrase(String queryText, String column, int slop) {
    return new PhraseQuery(queryText, column, slop, false, Optional.empty());
  }

  public static FullTextQuery phrase(
      String queryText, String column, int slop, DocumentGranularity documentGranularity) {
    return new PhraseQuery(
        queryText,
        column,
        slop,
        false,
        Optional.of(
            Objects.requireNonNull(documentGranularity, "documentGranularity must not be null")));
  }

  /**
   * Phrase query that can run on an index without positions.
   *
   * @param queryText the phrase to search for
   * @param column the column to search
   * @param slop the maximum distance between the phrase's terms
   * @param allowTextFallback see {@link PhraseQuery#isAllowTextFallback()}
   * @return the phrase query
   */
  public static FullTextQuery phrase(
      String queryText, String column, int slop, boolean allowTextFallback) {
    return new PhraseQuery(queryText, column, slop, allowTextFallback, Optional.empty());
  }

  public static FullTextQuery multiMatch(String queryText, List<String> columns) {
    return multiMatch(queryText, columns, null, Operator.OR);
  }

  public static FullTextQuery multiMatch(
      String queryText, List<String> columns, List<Float> boosts, Operator operator) {
    return new MultiMatchQuery(queryText, columns, boosts, operator);
  }

  /**
   * Matches any of the given match queries and keeps the highest score per document. Each query has
   * its own text, column and match options. Columns may repeat.
   *
   * <p>Each column must resolve to a field in the dataset. Multi-match supports row documents only.
   * The scanner rejects clauses that resolve to {@link DocumentGranularity#LIST_ELEMENT}.
   *
   * <pre>{@code
   * FullTextQuery query = FullTextQuery.multiMatch(List.of(
   *     FullTextQuery.match("car", "body"), FullTextQuery.match("auto", "body")));
   * }</pre>
   *
   * @param matchQueries a non-empty list of {@link MatchQuery} instances
   * @return a multi-match query with the supplied clauses in order
   * @throws IllegalArgumentException if the list is null, empty or contains a non-match clause
   */
  public static MultiMatchQuery multiMatch(List<? extends FullTextQuery> matchQueries) {
    return new MultiMatchQuery(matchQueries);
  }

  public static FullTextQuery combinedFields(String queryText, List<String> columns) {
    return combinedFields(queryText, columns, null, Operator.OR);
  }

  public static FullTextQuery combinedFields(
      String queryText, List<String> columns, List<Float> boosts, Operator operator) {
    return new CombinedFieldsQuery(queryText, columns, boosts, operator);
  }

  public static FullTextQuery boost(FullTextQuery positive, FullTextQuery negative) {
    return boost(positive, negative, 0.5f);
  }

  public static FullTextQuery boost(
      FullTextQuery positive, FullTextQuery negative, float negativeBoost) {
    return new BoostQuery(positive, negative, negativeBoost);
  }

  public static FullTextQuery booleanQuery(List<BooleanClause> clauses) {
    return new BooleanQuery(clauses);
  }

  /** Match query on a single column. */
  public static final class MatchQuery extends FullTextQuery {
    private final String queryText;
    private final String column;
    private final float boost;
    private final Optional<Integer> fuzziness;
    private final int maxExpansions;
    private final Operator operator;
    private final int prefixLength;
    private final Optional<DocumentGranularity> documentGranularity;

    MatchQuery(
        String queryText,
        String column,
        float boost,
        Optional<Integer> fuzziness,
        int maxExpansions,
        Operator operator,
        int prefixLength,
        Optional<DocumentGranularity> documentGranularity) {
      Preconditions.checkArgument(
          queryText != null && !queryText.isEmpty(), "queryText must not be null or empty");
      Preconditions.checkArgument(
          column != null && !column.isEmpty(), "column must not be null or empty");
      Preconditions.checkArgument(maxExpansions >= 1, "maxExpansions must be >= 1");
      Preconditions.checkArgument(prefixLength >= 0, "prefixLength must be >= 0");

      this.queryText = queryText;
      this.column = column;
      this.boost = boost;
      this.fuzziness = fuzziness;
      this.maxExpansions = maxExpansions;
      this.operator = operator == null ? Operator.OR : operator;
      this.prefixLength = prefixLength;
      this.documentGranularity = Objects.requireNonNull(documentGranularity);
    }

    @Override
    public Type getType() {
      return Type.MATCH;
    }

    public String getQueryText() {
      return queryText;
    }

    public String getColumn() {
      return column;
    }

    public float getBoost() {
      return boost;
    }

    /** Maximum edit distance, or empty to select the distance by term length. Defaults to zero. */
    public Optional<Integer> getFuzziness() {
      return fuzziness;
    }

    public int getMaxExpansions() {
      return maxExpansions;
    }

    public Operator getOperator() {
      return operator;
    }

    public int getPrefixLength() {
      return prefixLength;
    }

    /** Returns the explicit granularity, or empty when query planning should infer it. */
    public Optional<DocumentGranularity> getDocumentGranularity() {
      return documentGranularity;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof MatchQuery)) return false;
      MatchQuery other = (MatchQuery) o;
      return Float.compare(boost, other.boost) == 0
          && maxExpansions == other.maxExpansions
          && prefixLength == other.prefixLength
          && operator == other.operator
          && Objects.equals(documentGranularity, other.documentGranularity)
          && Objects.equals(queryText, other.queryText)
          && Objects.equals(column, other.column)
          && Objects.equals(fuzziness, other.fuzziness);
    }

    @Override
    public int hashCode() {
      return Objects.hash(
          queryText,
          column,
          boost,
          fuzziness,
          maxExpansions,
          operator,
          prefixLength,
          documentGranularity);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("queryText", queryText)
          .add("column", column)
          .add("boost", boost)
          .add("fuzziness", fuzziness)
          .add("maxExpansions", maxExpansions)
          .add("operator", operator)
          .add("prefixLength", prefixLength)
          .add("documentGranularity", documentGranularity)
          .toString();
    }
  }

  /** Phrase query on a single column. */
  public static final class PhraseQuery extends FullTextQuery {
    private final String queryText;
    private final String column;
    private final int slop;
    private final boolean allowTextFallback;
    private final Optional<DocumentGranularity> documentGranularity;

    PhraseQuery(
        String queryText,
        String column,
        int slop,
        boolean allowTextFallback,
        Optional<DocumentGranularity> documentGranularity) {
      Preconditions.checkArgument(
          queryText != null && !queryText.isEmpty(), "queryText must not be null or empty");
      Preconditions.checkArgument(
          column != null && !column.isEmpty(), "column must not be null or empty");
      Preconditions.checkArgument(slop >= 0, "slop must be >= 0");

      this.queryText = queryText;
      this.column = column;
      this.slop = slop;
      this.allowTextFallback = allowTextFallback;
      this.documentGranularity = Objects.requireNonNull(documentGranularity);
    }

    @Override
    public Type getType() {
      return Type.MATCH_PHRASE;
    }

    public String getQueryText() {
      return queryText;
    }

    public String getColumn() {
      return column;
    }

    public int getSlop() {
      return slop;
    }

    /**
     * Whether to confirm the phrase on the text of each candidate row if the index stores no
     * positions, instead of failing.
     *
     * <p>The rows and scores are those of an index with positions, but reading the text is much
     * slower. It has no effect on an index with positions. A phrase inside a Boolean or Boost query
     * always needs positions, and so do list-element documents and the ngram and JSON tokenizers.
     * Defaults to false.
     */
    public boolean isAllowTextFallback() {
      return allowTextFallback;
    }

    /** Returns the explicit granularity, or empty when query planning should infer it. */
    public Optional<DocumentGranularity> getDocumentGranularity() {
      return documentGranularity;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof PhraseQuery)) return false;
      PhraseQuery other = (PhraseQuery) o;
      return slop == other.slop
          && allowTextFallback == other.allowTextFallback
          && Objects.equals(documentGranularity, other.documentGranularity)
          && Objects.equals(queryText, other.queryText)
          && Objects.equals(column, other.column);
    }

    @Override
    public int hashCode() {
      return Objects.hash(queryText, column, slop, allowTextFallback, documentGranularity);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("queryText", queryText)
          .add("column", column)
          .add("slop", slop)
          .add("allowTextFallback", allowTextFallback)
          .add("documentGranularity", documentGranularity)
          .toString();
    }
  }

  /** Multi-match query that keeps the best matching clause's score per document. */
  public static final class MultiMatchQuery extends FullTextQuery {
    private final String queryText;
    private final List<String> columns;
    private final Optional<List<Float>> boosts;
    private final Operator operator;
    private final Optional<List<MatchQuery>> matchQueries;

    MultiMatchQuery(String queryText, List<String> columns, List<Float> boosts, Operator operator) {
      Preconditions.checkArgument(
          queryText != null && !queryText.isEmpty(), "queryText must not be null or empty");
      Preconditions.checkArgument(
          columns != null && !columns.isEmpty(), "columns must not be null or empty");

      this.queryText = queryText;
      this.columns =
          Collections.unmodifiableList(new java.util.ArrayList<>(Objects.requireNonNull(columns)));
      this.boosts = boosts == null ? Optional.empty() : Optional.of(boosts);
      this.operator = operator == null ? Operator.OR : operator;
      this.matchQueries = Optional.empty();
    }

    private MultiMatchQuery(List<? extends FullTextQuery> queries) {
      Preconditions.checkArgument(
          queries != null && !queries.isEmpty(), "matchQueries must not be null or empty");
      List<MatchQuery> matches = new ArrayList<>(queries.size());
      for (FullTextQuery query : queries) {
        Preconditions.checkArgument(
            query instanceof MatchQuery, "multiMatch requires MatchQuery clauses");
        matches.add((MatchQuery) query);
      }
      this.matchQueries = Optional.of(Collections.unmodifiableList(matches));
      this.columns =
          matches.stream().map(MatchQuery::getColumn).collect(Collectors.toUnmodifiableList());
      this.boosts =
          Optional.of(
              matches.stream().map(MatchQuery::getBoost).collect(Collectors.toUnmodifiableList()));
      MatchQuery first = matches.get(0);
      this.queryText =
          matches.stream().allMatch(m -> m.getQueryText().equals(first.getQueryText()))
              ? first.getQueryText()
              : null;
      this.operator =
          matches.stream().allMatch(m -> m.getOperator() == first.getOperator())
              ? first.getOperator()
              : null;
    }

    @Override
    public Type getType() {
      return Type.MULTI_MATCH;
    }

    /** Returns the explicit clauses, or empty for the shared-text overloads. */
    public Optional<List<MatchQuery>> getMatchQueries() {
      return matchQueries;
    }

    /**
     * @throws IllegalStateException if the clauses use different query texts
     */
    public String getQueryText() {
      Preconditions.checkState(queryText != null, "Query texts differ. Use getMatchQueries()");
      return queryText;
    }

    /** Returns the columns in clause order, including repeated columns. */
    public List<String> getColumns() {
      return columns;
    }

    /** For explicit clauses, returns each clause's boost in order, including default boosts. */
    public Optional<List<Float>> getBoosts() {
      return boosts;
    }

    /**
     * @throws IllegalStateException if the clauses use different operators
     */
    public Operator getOperator() {
      Preconditions.checkState(operator != null, "Operators differ. Use getMatchQueries()");
      return operator;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof MultiMatchQuery)) return false;
      MultiMatchQuery other = (MultiMatchQuery) o;
      return operator == other.operator
          && Objects.equals(matchQueries, other.matchQueries)
          && Objects.equals(queryText, other.queryText)
          && Objects.equals(columns, other.columns)
          && Objects.equals(boosts, other.boosts);
    }

    @Override
    public int hashCode() {
      return Objects.hash(queryText, columns, operator, boosts, matchQueries);
    }

    @Override
    public String toString() {
      if (matchQueries.isPresent()) {
        return MoreObjects.toStringHelper(this)
            .add("type", getType())
            .add("matchQueries", matchQueries.get())
            .toString();
      }
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("queryText", queryText)
          .add("columns", columns)
          .add("boosts", boosts)
          .add("operator", operator)
          .toString();
    }
  }

  /**
   * Combined-fields (BM25F) query across multiple columns.
   *
   * <p>Unlike {@link MultiMatchQuery}, which scores each column independently and keeps the best
   * field, this query treats the target columns as a single virtual field so that term statistics
   * are blended across fields (Lucene {@code CombinedFieldQuery}). A term that is rare in one field
   * but common in another then scores consistently, and a single query term can match across fields
   * (for example a first name in one column and a last name in another).
   *
   * <p>Target columns must be unique and share the same tokenizer/index configuration. When {@code
   * boosts} is given, its length must equal the number of columns and each per-column weight must
   * be a finite value in {@code [1, 2^20]} (fractional weights allowed); when {@code null}, every
   * column defaults to {@code 1.0}. A {@code null} operator defaults to {@link Operator#OR}. These
   * constraints are validated in the Rust core and surface as an {@link IllegalArgumentException}
   * from {@code Dataset.newScan}, which builds the query when the scanner is created.
   *
   * <p>At least one target column needs an FTS index. Columns without an index, and rows added
   * since the last index build, are read from the data and scored together with the indexed rows.
   *
   * <p>BM25F adds up each column's contribution for a whole row, so a column indexed only with
   * {@link DocumentGranularity#LIST_ELEMENT} granularity is rejected, because its element
   * coordinates have no counterpart in the other columns. A column that has both indexes uses the
   * row one.
   */
  public static final class CombinedFieldsQuery extends FullTextQuery {
    private final String queryText;
    private final List<String> columns;
    private final Optional<List<Float>> boosts;
    private final Operator operator;

    CombinedFieldsQuery(
        String queryText, List<String> columns, List<Float> boosts, Operator operator) {
      Preconditions.checkArgument(
          queryText != null && !queryText.isEmpty(), "queryText must not be null or empty");
      Preconditions.checkArgument(
          columns != null && !columns.isEmpty(), "columns must not be null or empty");

      this.queryText = queryText;
      this.columns =
          Collections.unmodifiableList(new java.util.ArrayList<>(Objects.requireNonNull(columns)));
      this.boosts =
          boosts == null
              ? Optional.empty()
              : Optional.of(Collections.unmodifiableList(new java.util.ArrayList<>(boosts)));
      this.operator = operator == null ? Operator.OR : operator;
    }

    @Override
    public Type getType() {
      return Type.COMBINED_FIELDS;
    }

    public String getQueryText() {
      return queryText;
    }

    public List<String> getColumns() {
      return columns;
    }

    public Optional<List<Float>> getBoosts() {
      return boosts;
    }

    public Operator getOperator() {
      return operator;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof CombinedFieldsQuery)) return false;
      CombinedFieldsQuery other = (CombinedFieldsQuery) o;
      return operator == other.operator
          && Objects.equals(queryText, other.queryText)
          && Objects.equals(columns, other.columns)
          && Objects.equals(boosts, other.boosts);
    }

    @Override
    public int hashCode() {
      return Objects.hash(queryText, columns, operator, boosts);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("queryText", queryText)
          .add("columns", columns)
          .add("boosts", boosts)
          .add("operator", operator)
          .toString();
    }
  }

  /** Boost query combining positive and negative queries. */
  public static final class BoostQuery extends FullTextQuery {
    private final FullTextQuery positive;
    private final FullTextQuery negative;
    private final Float negativeBoost;

    BoostQuery(FullTextQuery positive, FullTextQuery negative, float negativeBoost) {
      this.positive = Objects.requireNonNull(positive, "positive must not be null");
      this.negative = Objects.requireNonNull(negative, "negative must not be null");
      this.negativeBoost = negativeBoost;
    }

    @Override
    public Type getType() {
      return Type.BOOST;
    }

    public FullTextQuery getPositive() {
      return positive;
    }

    public FullTextQuery getNegative() {
      return negative;
    }

    public float getNegativeBoost() {
      return negativeBoost;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof BoostQuery)) return false;
      BoostQuery other = (BoostQuery) o;
      return Float.compare(negativeBoost, other.negativeBoost) == 0
          && Objects.equals(positive, other.positive)
          && Objects.equals(negative, other.negative);
    }

    @Override
    public int hashCode() {
      return Objects.hash(positive, negative, negativeBoost);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("positive", positive)
          .add("negative", negative)
          .add("negativeBoost", negativeBoost)
          .toString();
    }
  }

  /** Boolean query composed of multiple clauses. */
  public static final class BooleanQuery extends FullTextQuery {
    private final List<BooleanClause> clauses;

    BooleanQuery(List<BooleanClause> clauses) {
      Preconditions.checkArgument(
          clauses != null && !clauses.isEmpty(), "clauses must not be null or empty");
      this.clauses =
          Collections.unmodifiableList(new java.util.ArrayList<>(Objects.requireNonNull(clauses)));
    }

    @Override
    public Type getType() {
      return Type.BOOLEAN;
    }

    public List<BooleanClause> getClauses() {
      return clauses;
    }

    @Override
    public boolean equals(Object o) {
      if (this == o) return true;
      if (!(o instanceof BooleanQuery)) return false;
      BooleanQuery other = (BooleanQuery) o;
      return Objects.equals(clauses, other.clauses);
    }

    @Override
    public int hashCode() {
      return Objects.hash(clauses);
    }

    @Override
    public String toString() {
      return MoreObjects.toStringHelper(this)
          .add("type", getType())
          .add("clauses", clauses)
          .toString();
    }
  }
}
