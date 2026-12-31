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

import org.lance.index.DistanceType;

import com.google.common.base.MoreObjects;
import org.apache.arrow.util.Preconditions;

import java.util.Optional;

public class Query {

  private final String column;
  private final float[] key;
  private final int queryVectorDim;
  private final int k;
  private final Optional<Float> lowerBound;
  private final Optional<Float> upperBound;
  private final int minimumNprobes;
  private final Optional<Integer> maximumNprobes;
  private final Optional<Double> searchEffort;
  private final Optional<Integer> ef;
  private final Optional<Integer> refineFactor;
  private final Optional<Integer> quantizedRefineFactor;
  private final Optional<DistanceType> distanceType;
  private final boolean useIndex;
  private final int queryParallelism;
  private final ApproxMode approxMode;
  private final Optional<String> indexName;

  private Query(Builder builder) {
    this.column = Preconditions.checkNotNull(builder.column, "Columns must be set");
    Preconditions.checkArgument(!builder.column.isEmpty(), "Column must not be empty");
    this.key = Preconditions.checkNotNull(builder.key, "Key must be set");
    Preconditions.checkArgument(
        builder.queryVectorDim >= 0, "Query vector dimension must not be negative");
    if (builder.queryVectorDim > 0) {
      Preconditions.checkArgument(
          builder.key.length > 0 && builder.key.length % builder.queryVectorDim == 0,
          "Batch query buffer length must be a positive multiple of the query vector dimension");
    }
    this.queryVectorDim = builder.queryVectorDim;
    Optional<Integer> fixedNprobes =
        builder.searchEffort.isPresent() ? Optional.empty() : builder.nprobes;
    this.minimumNprobes = builder.minimumNprobes.orElse(fixedNprobes.orElse(1));
    this.maximumNprobes = builder.maximumNprobes.or(() -> fixedNprobes);
    Preconditions.checkArgument(builder.k > 0, "K must be greater than 0");
    Preconditions.checkArgument(minimumNprobes > 0, "Minimum Nprobes must be greater than 0");
    Preconditions.checkArgument(
        !maximumNprobes.isPresent() || maximumNprobes.get() >= minimumNprobes,
        "Maximum Nprobes must be greater than minimum Nprobes");
    this.k = builder.k;
    this.lowerBound = builder.lowerBound;
    this.upperBound = builder.upperBound;
    this.searchEffort = builder.searchEffort;
    this.ef = builder.ef;
    this.refineFactor = builder.refineFactor;
    Preconditions.checkArgument(
        !builder.quantizedRefineFactor.isPresent() || builder.quantizedRefineFactor.get() > 0,
        "Quantized refine factor must be greater than 0");
    this.quantizedRefineFactor = builder.quantizedRefineFactor;
    this.distanceType = builder.distanceType;
    this.useIndex = builder.useIndex;
    this.queryParallelism = builder.queryParallelism;
    this.approxMode = builder.approxMode;
    this.indexName = builder.indexName;
  }

  public String getColumn() {
    return column;
  }

  public float[] getKey() {
    return key;
  }

  /**
   * Returns the length of each query vector when {@link #getKey()} packs a batch of query vectors,
   * or {@code 0} for a single-vector query.
   *
   * @return The per-vector dimension of a batch query, or {@code 0} for a single-vector query.
   */
  public int getQueryVectorDim() {
    return queryVectorDim;
  }

  public int getK() {
    return k;
  }

  /**
   * Returns the inclusive lower distance bound.
   *
   * @return The lower bound, or empty if the query has no lower distance bound.
   */
  public Optional<Float> getLowerBound() {
    return lowerBound;
  }

  /**
   * Returns the exclusive upper distance bound.
   *
   * @return The upper bound, or empty if the query has no upper distance bound.
   */
  public Optional<Float> getUpperBound() {
    return upperBound;
  }

  public int getMinimumNprobes() {
    return minimumNprobes;
  }

  public Optional<Integer> getMaximumNprobes() {
    return maximumNprobes;
  }

  /** Returns the resolved initial IVF search effort; absent effort resolves to 0.5. */
  public double getSearchEffort() {
    return searchEffort.orElse(0.5);
  }

  /**
   * Returns the configured effort, or empty when it was omitted.
   *
   * <p>An explicit effort, including 0.5, ignores fixed nprobes. For example, {@code new
   * Query.Builder().setColumn("vector").setKey(vector).build() .getSearchEffortOption()} is empty.
   */
  public Optional<Double> getSearchEffortOption() {
    return searchEffort;
  }

  public Optional<Integer> getEf() {
    return ef;
  }

  public Optional<Integer> getRefineFactor() {
    return refineFactor;
  }

  public Optional<Integer> getQuantizedRefineFactor() {
    return quantizedRefineFactor;
  }

  public Optional<DistanceType> getDistanceType() {
    return distanceType;
  }

  public Optional<String> getDistanceTypeString() {
    return distanceType.map(DistanceType::toString);
  }

  public boolean isUseIndex() {
    return useIndex;
  }

  public int getQueryParallelism() {
    return queryParallelism;
  }

  public ApproxMode getApproxMode() {
    return approxMode;
  }

  public String getApproxModeString() {
    return approxMode.toRustString();
  }

  /**
   * Returns the selected logical vector index name, or empty for implicit selection.
   *
   * @return The selected logical index name, or empty if unset.
   */
  public Optional<String> getIndexName() {
    return indexName;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("column", column)
        .add("key", key)
        .add("queryVectorDim", queryVectorDim)
        .add("k", k)
        .add("lowerBound", lowerBound.orElse(null))
        .add("upperBound", upperBound.orElse(null))
        .add("minimumNprobes", minimumNprobes)
        .add("maximumNprobes", maximumNprobes.orElse(null))
        .add("searchEffort", searchEffort.orElse(null))
        .add("ef", ef.orElse(null))
        .add("refineFactor", refineFactor.orElse(null))
        .add("quantizedRefineFactor", quantizedRefineFactor.orElse(null))
        .add("distanceType", distanceType.orElse(null))
        .add("useIndex", useIndex)
        .add("queryParallelism", queryParallelism)
        .add("approxMode", approxMode)
        .add("indexName", indexName.orElse(null))
        .toString();
  }

  public static class Builder {
    private String column;
    private float[] key;
    private int queryVectorDim = 0;
    private int k = 10;
    private Optional<Float> lowerBound = Optional.empty();
    private Optional<Float> upperBound = Optional.empty();
    private Optional<Integer> nprobes = Optional.empty();
    private Optional<Integer> minimumNprobes = Optional.empty();
    private Optional<Integer> maximumNprobes = Optional.empty();
    private Optional<Double> searchEffort = Optional.empty();
    private Optional<Integer> ef = Optional.empty();
    private Optional<Integer> refineFactor = Optional.empty();
    private Optional<Integer> quantizedRefineFactor = Optional.empty();
    private Optional<DistanceType> distanceType = Optional.empty();
    private boolean useIndex = true;
    private int queryParallelism = 0;
    private ApproxMode approxMode = ApproxMode.NORMAL;
    private Optional<String> indexName = Optional.empty();

    /**
     * Sets the column to be searched.
     *
     * @param column The name of the column to search in.
     * @return The Builder instance for method chaining.
     */
    public Builder setColumn(String column) {
      this.column = column;
      return this;
    }

    /**
     * Sets the vector to be searched.
     *
     * <p>This API accepts a single query vector. The array length must match the target vector
     * column dimension. To search multiple query vectors in one scan, use {@link
     * #setKeys(float[][])}.
     *
     * @param key The search vector.
     * @return The Builder instance for method chaining.
     */
    public Builder setKey(float[] key) {
      this.key = key;
      this.queryVectorDim = 0;
      return this;
    }

    /**
     * Sets multiple query vectors for a batch nearest-neighbor search.
     *
     * <p>Every row must be non-null and share the same length, which must match the target vector
     * column dimension. The rows are flattened row-major into a single query buffer.
     *
     * <p>Unlike {@link #setKey(float[])}, a batch query prepends a non-nullable {@code query_index}
     * column holding the zero-based offset of the query vector that produced each row, and returns
     * up to {@code k} rows per query vector (results are grouped by {@code query_index}, ordered by
     * distance within each group). This column is added even when a single query vector is
     * supplied. The scan fails if the dataset already contains a column named {@code query_index}.
     *
     * <p>Scan-level {@code limit} / {@code offset} apply to the combined result across all query
     * vectors, not per query vector. Batch search is not supported on multivector columns.
     *
     * @param keys The search vectors, one per row.
     * @return The Builder instance for method chaining.
     */
    public Builder setKeys(float[][] keys) {
      Preconditions.checkNotNull(keys, "Keys must not be null");
      Preconditions.checkArgument(keys.length > 0, "Keys must not be empty");
      Preconditions.checkNotNull(keys[0], "Query vector must not be null");
      int dim = keys[0].length;
      Preconditions.checkArgument(dim > 0, "Query vector dimension must be greater than 0");
      long totalLength = (long) keys.length * dim;
      Preconditions.checkArgument(
          totalLength <= Integer.MAX_VALUE,
          "Batch query of %s vectors x %s dimensions exceeds the maximum buffer length %s",
          keys.length,
          dim,
          Integer.MAX_VALUE);
      float[] flattened = new float[(int) totalLength];
      for (int i = 0; i < keys.length; i++) {
        Preconditions.checkNotNull(keys[i], "Query vector must not be null");
        Preconditions.checkArgument(
            keys[i].length == dim, "All query vectors must have the same dimension");
        System.arraycopy(keys[i], 0, flattened, i * dim, dim);
      }
      this.key = flattened;
      this.queryVectorDim = dim;
      return this;
    }

    /**
     * Sets the number of top results to return.
     *
     * @param k The number of top results to return.
     * @return The Builder instance for method chaining.
     */
    public Builder setK(int k) {
      this.k = k;
      return this;
    }

    /**
     * Sets the inclusive lower bound for distances returned by the nearest-neighbor search.
     *
     * <p>This can be set independently of {@link #setUpperBound(float)}. A query with lower bound
     * {@code lower} retains results whose distance satisfies {@code distance >= lower}.
     *
     * <p>In a cosine multivector query, remove all-zero vectors first. Depending on the index, each
     * one adds 1 to the distance or the search returns no rows.
     *
     * <p>Without a refine factor, an RQ index compares and returns estimated distances, which can
     * be negative even for L2 and cosine, with or without a range. For these metrics a lower bound
     * of zero or less excludes no result of an RQ index, not even one whose estimate is below it,
     * because no exact distance is.
     *
     * @param lowerBound The inclusive lower distance bound.
     * @return The Builder instance for method chaining.
     */
    public Builder setLowerBound(float lowerBound) {
      this.lowerBound = Optional.of(lowerBound);
      return this;
    }

    /**
     * Sets the exclusive upper bound for distances returned by the nearest-neighbor search.
     *
     * <p>This can be set independently of {@link #setLowerBound(float)}. A query with upper bound
     * {@code upper} retains results whose distance satisfies {@code distance < upper}.
     *
     * <p>In a cosine multivector query, remove all-zero vectors first. Depending on the index, each
     * one adds 1 to the distance or the search returns no rows.
     *
     * @param upperBound The exclusive upper distance bound.
     * @return The Builder instance for method chaining.
     */
    public Builder setUpperBound(float upperBound) {
      this.upperBound = Optional.of(upperBound);
      return this;
    }

    /**
     * Sets the number of probes to load and search.
     *
     * <p>Used only when search effort is absent. Explicit minimum and maximum bounds override the
     * corresponding fixed-count bounds, regardless of setter order.
     *
     * @param nprobes The number of probes.
     * @return The Builder instance for method chaining.
     */
    public Builder setNprobes(int nprobes) {
      this.nprobes = Optional.of(nprobes);
      return this;
    }

    /**
     * Sets the minimum number of partitions to search.
     *
     * <p>This many partitions will always be loaded and searched on the query. Increasing this
     * number can improve recall at the cost of latency.
     *
     * @param minimumNprobes The minimum number of partitions to search.
     * @return The Builder instance for method chaining.
     */
    public Builder setMinimumNprobes(int minimumNprobes) {
      this.minimumNprobes = Optional.of(minimumNprobes);
      return this;
    }

    /**
     * Sets the maximum number of partitions to search.
     *
     * <p>This bounds both the initial budget and later probing to find enough candidates. An unset
     * maximum allows all available partitions. With {@link #setSearchEffort(double)} set to 1, all
     * partitions up to this limit are included in the initial search. At lower efforts, additional
     * partitions may be searched if the initial budget does not find enough candidates.
     *
     * @param maximumNprobes The maximum number of partitions to search.
     * @return The Builder instance for method chaining.
     */
    public Builder setMaximumNprobes(int maximumNprobes) {
      this.maximumNprobes = Optional.of(maximumNprobes);
      return this;
    }

    /**
     * Sets the initial IVF search effort, a finite value in [0, 1].
     *
     * <p>Absent effort resolves to 0.5 and preserves Auto. Zero starts at the caller minimum (at
     * least one available partition); one starts at all available partitions, subject to the caller
     * maximum. For L2, cosine and dot with k up to 100000, efforts 0.1, 0.25 and 0.5 target 80%,
     * 90% and 95% mean partition-routing recall, respectively. These are empirical targets, not
     * guaranteed end-to-end Recall@k. Intermediate budgets interpolate geometrically between these
     * anchors. Larger k extrapolates the float-metric probe budgets. Later expansion to find enough
     * candidates is unchanged. This is independent of approximation mode, HNSW ef and refinement,
     * and is not a recall guarantee. Any explicit effort, including 0.5, ignores fixed nprobes
     * regardless of setter order. Explicit minimum and maximum bounds remain effective. Effort
     * validation occurs in the Rust core when the query is executed.
     *
     * <p>Example: {@code new
     * Query.Builder().setColumn("vector").setKey(vector).setSearchEffort(0.75).build()}.
     *
     * @param searchEffort The initial partition search effort.
     * @return The Builder instance for method chaining.
     */
    public Builder setSearchEffort(double searchEffort) {
      this.searchEffort = Optional.of(searchEffort);
      return this;
    }

    /**
     * Sets the number of candidates to reserve while searching. This is an optional parameter for
     * HNSW related index types. Defaults to {@code 1.5 * k * refineFactor} with a partition-size
     * dependent floor, up to 256 for million-row graphs. IVF_HNSW_SQ quantized refinement includes
     * the quantized factor before applying the floor.
     *
     * @param ef The number of candidates to reserve.
     * @return The Builder instance for method chaining.
     */
    public Builder setEf(int ef) {
      this.ef = Optional.of(ef);
      return this;
    }

    /**
     * Sets the refine factor for applying a refine step.
     *
     * @param refineFactor The refine factor.
     * @return The Builder instance for method chaining.
     */
    public Builder setRefineFactor(int refineFactor) {
      this.refineFactor = Optional.of(refineFactor);
      return this;
    }

    /**
     * Scores IVF_RQ or SQ8 candidates using stored index data.
     *
     * <p>IVF_RQ overfetches one-bit candidates and reranks them with its most accurate stored
     * multi-bit representation.
     *
     * <p>Indexed candidates are reranked without reading their original vectors. Unindexed
     * fragments and stale overlay rows still use flat fallback and may read original vectors. It
     * can be combined with {@link #setRefineFactor(int)}, in which case exact refinement remains
     * the final stage and reads original vectors for its candidates. With a distance range, the
     * selected partitions use Accurate RQ search directly so the range applies before top-k
     * truncation.
     *
     * <p>IVF_SQ uses its native eight-bit scan directly. IVF_HNSW_SQ expands the graph candidate
     * pool and reuses graph search distances at the native eight-bit precision. Explicit ef must
     * cover k * quantizedRefineFactor * refineFactor (missing factors are 1). The default grows
     * with that budget. Legacy indices, other quantizers, and multivectors are unsupported.
     *
     * <pre>{@code
     * Query query = new Query.Builder()
     *     .setColumn("vector").setKey(new float[128]).setK(10)
     *     .setQuantizedRefineFactor(4).build();
     * }</pre>
     *
     * @param quantizedRefineFactor Candidate overfetch factor; must be greater than zero.
     * @return The Builder instance for method chaining.
     */
    public Builder setQuantizedRefineFactor(int quantizedRefineFactor) {
      this.quantizedRefineFactor = Optional.of(quantizedRefineFactor);
      return this;
    }

    /**
     * Sets the distance metric type.
     *
     * <p>If not set, the query will use the index's metric type (if an index is available), or the
     * default metric for the data type (L2 for float vectors, Hamming for binary).
     *
     * @param distanceType The DistanceType to use for the query.
     * @return The Builder instance for method chaining.
     */
    public Builder setDistanceType(DistanceType distanceType) {
      this.distanceType = Optional.ofNullable(distanceType);
      return this;
    }

    /**
     * Sets whether to use an ANN index if available.
     *
     * @param useIndex True to use the index, false otherwise.
     * @return The Builder instance for method chaining.
     */
    public Builder setUseIndex(boolean useIndex) {
      this.useIndex = useIndex;
      return this;
    }

    /**
     * Sets vector partition search concurrency for each query.
     *
     * <p>The default is 0. Value 0 uses the automatic policy, which currently maps to the
     * single-worker sequential path. Value -1 uses the CPU pool size. Value 1 uses the
     * single-worker sequential path. Values greater than or equal to 2 use the partition-parallel
     * path and are clamped to the CPU pool size.
     *
     * @param queryParallelism The partition search concurrency policy.
     * @return The Builder instance for method chaining.
     */
    public Builder setQueryParallelism(int queryParallelism) {
      Preconditions.checkArgument(
          queryParallelism >= -1, "Query parallelism must be greater than or equal to -1");
      this.queryParallelism = queryParallelism;
      return this;
    }

    /**
     * Sets the speed / accuracy tradeoff for approximate vector search.
     *
     * <p>This setting currently affects RQ-quantized vector indexes (such as IVF_RQ) and HNSW
     * sub-index searches that exclude rows (for example through a prefilter or deletions), where
     * {@code FAST} enables the ACORN traversal. Other index types ignore this setting.
     *
     * @param approxMode The approximate search mode to use for the query.
     * @return The Builder instance for method chaining.
     */
    public Builder setApproxMode(ApproxMode approxMode) {
      this.approxMode = Preconditions.checkNotNull(approxMode, "ApproxMode must not be null");
      return this;
    }

    /**
     * Selects one logical vector index by name when the target column has multiple vector indices.
     *
     * <p>A {@code null} value restores implicit selection (the first metric-compatible index in
     * snapshot metadata order). Empty names are rejected when creating the scanner, and missing
     * indices, non-vector indices, column or metric mismatches, {@code useIndex=false}, and
     * mismatched {@code indexSegments} fail during planning. Empty or partial fragment coverage
     * remains valid: uncovered fragments fall back to flat KNN using the selected index's metric
     * unless fast search is enabled.
     *
     * @param indexName The logical vector index name, or {@code null} to clear the selection.
     * @return The Builder instance for method chaining.
     */
    public Builder setIndexName(String indexName) {
      this.indexName = Optional.ofNullable(indexName);
      return this;
    }

    /**
     * Builds the Query object.
     *
     * @return A new immutable Query instance.
     * @throws IllegalStateException if any required fields are not set or have invalid values.
     */
    public Query build() {
      return new Query(this);
    }
  }
}
