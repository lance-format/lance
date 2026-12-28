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
package org.lance.index.vector;

import com.google.common.base.MoreObjects;

import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Parameters for building an IVF index. Train IVF centroids for the given vector column. This will
 * run k-means clustering on the given vector column to train the IVF centroids. This is the first
 * step in several vector indices. The centroids will be used to partition the vectors into
 * different clusters. IVF centroids are trained from a sample of the data (determined by the
 * sample_rate). While this sample is not huge it might still be quite large.
 */
public class IvfBuildParams {
  private final int numPartitions;
  private final int maxIters;
  private final int sampleRate;
  private final int shufflePartitionBatches;
  private final int shufflePartitionConcurrency;
  private final boolean useResidual;
  private final float[] centroids;
  private final String precomputedPartitionArtifactUri;
  private final Map<String, String> storageOptions;

  private IvfBuildParams(Builder builder) {
    this.numPartitions = builder.numPartitions;
    this.maxIters = builder.maxIters;
    this.sampleRate = builder.sampleRate;
    this.shufflePartitionBatches = builder.shufflePartitionBatches;
    this.shufflePartitionConcurrency = builder.shufflePartitionConcurrency;
    this.useResidual = builder.useResidual;
    this.centroids = builder.centroids;
    this.precomputedPartitionArtifactUri = builder.precomputedPartitionArtifactUri;
    this.storageOptions = builder.storageOptions;
  }

  public static class Builder {
    private int numPartitions = 32;
    private int maxIters = 50;
    private int sampleRate = 256;
    private int shufflePartitionBatches = 1024 * 10;
    private int shufflePartitionConcurrency = 2;
    private boolean useResidual = true;
    private float[] centroids = null;
    private String precomputedPartitionArtifactUri = null;
    private Map<String, String> storageOptions = null;

    /**
     * Parameters for building an IVF index. Train IVF centroids for the given vector column. This
     * will run k-means clustering on the given vector column to train the IVF centroids. This is
     * the first step in several vector indices. The centroids will be used to partition the vectors
     * into different clusters. IVF centroids are trained from a sample of the data (determined by
     * the sample_rate). While this sample is not huge it might still be quite large.
     */
    public Builder() {}

    /**
     * @param numPartitions set the number of partitions of IVF (Inverted File Index) Default to 32
     * @return Builder
     */
    public Builder setNumPartitions(int numPartitions) {
      this.numPartitions = numPartitions;
      return this;
    }

    /**
     * @param maxIters set the maximum number of iterations for k-means clustering. Default to 50.
     * @return Builder
     */
    public Builder setMaxIters(int maxIters) {
      this.maxIters = maxIters;
      return this;
    }

    /**
     * Set the sample rate for training IVF centroids IVF centroids are trained from a sample of the
     * data (determined by the sample_rate). While this sample is not huge it might still be quite
     * large. Default to 256.
     *
     * @param sampleRate set the sample rate for training IVF centroids
     * @return Builder
     */
    public Builder setSampleRate(int sampleRate) {
      this.sampleRate = sampleRate;
      return this;
    }

    /**
     * Sets the number of batches, using the row group size of the dataset, to include in each
     * shuffle partition. Default value is 10240. Assuming the row group size is 1024, each shuffle
     * partition will hold 10240 * 1024 = 10,485,760 rows. By making this value smaller, this
     * shuffle will consume less memory but will take longer to complete, and vice versa.
     *
     * @param shufflePartitionBatches the number of batches to include in shuffle
     * @return Builder
     */
    public Builder setShufflePartitionBatches(int shufflePartitionBatches) {
      this.shufflePartitionBatches = shufflePartitionBatches;
      return this;
    }

    /**
     * Set the number of shuffle partitions to process concurrently. Default value is 2. By making
     * this value smaller, this shuffle will consume less memory but will take longer to complete,
     * and vice versa.
     *
     * @param shufflePartitionConcurrency the number of shuffle partitions to process concurrently
     * @return Builder
     */
    public Builder setShufflePartitionConcurrency(int shufflePartitionConcurrency) {
      this.shufflePartitionConcurrency = shufflePartitionConcurrency;
      return this;
    }

    /**
     * @param useResidual the value returned by {@link IvfBuildParams#useResidual()}
     * @return this builder
     * @deprecated This option has no effect on index construction. The quantizer and distance type
     *     determine whether to use residual encoding.
     */
    @Deprecated
    public Builder setUseResidual(boolean useResidual) {
      this.useResidual = useResidual;
      return this;
    }

    /**
     * Set pre-trained IVF centroids.
     *
     * <p>The centroids are flattened as [numPartitions][dimension].
     *
     * @param centroids pre-trained IVF centroids
     * @return Builder
     */
    public Builder setCentroids(float[] centroids) {
      this.centroids = centroids;
      return this;
    }

    /**
     * Set the URI of a precomputed partition artifact for whole-dataset V3 IVF_PQ index creation.
     *
     * <p>Pass the artifact root directory URI, not a bucket file or {@code manifest.json}.
     *
     * @param uri non-blank artifact root URI
     * @return Builder
     */
    public Builder setPrecomputedPartitionArtifactUri(String uri) {
      Objects.requireNonNull(uri, "precomputedPartitionArtifactUri must not be null");
      if (uri.isBlank()) {
        throw new IllegalArgumentException("precomputedPartitionArtifactUri must be non-blank");
      }
      this.precomputedPartitionArtifactUri = uri;
      return this;
    }

    /**
     * Set static storage options used only to read the precomputed partition artifact. This does
     * not change storage options for the dataset itself. The map is copied.
     *
     * @param storageOptions non-null storage options map
     * @return Builder
     */
    public Builder setStorageOptions(Map<String, String> storageOptions) {
      Objects.requireNonNull(storageOptions, "storageOptions must not be null");
      this.storageOptions = Map.copyOf(storageOptions);
      return this;
    }

    public IvfBuildParams build() {
      if (storageOptions != null && precomputedPartitionArtifactUri == null) {
        throw new IllegalArgumentException(
            "storageOptions requires precomputedPartitionArtifactUri to be set");
      }
      return new IvfBuildParams(this);
    }
  }

  public int getNumPartitions() {
    return numPartitions;
  }

  public int getMaxIters() {
    return maxIters;
  }

  public int getSampleRate() {
    return sampleRate;
  }

  public int getShufflePartitionBatches() {
    return shufflePartitionBatches;
  }

  public int getShufflePartitionConcurrency() {
    return shufflePartitionConcurrency;
  }

  /**
   * @return the configured value, which defaults to {@code true}
   * @deprecated This value does not indicate whether the index uses residual encoding.
   */
  @Deprecated
  public boolean useResidual() {
    return useResidual;
  }

  public float[] getCentroids() {
    return centroids;
  }

  /**
   * @return the precomputed partition artifact root URI, if set
   */
  public Optional<String> getPrecomputedPartitionArtifactUri() {
    return Optional.ofNullable(precomputedPartitionArtifactUri);
  }

  /**
   * @return immutable storage options for reading the partition artifact, if set
   */
  public Optional<Map<String, String>> getStorageOptions() {
    return Optional.ofNullable(storageOptions);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("numPartitions", numPartitions)
        .add("maxIters", maxIters)
        .add("sampleRate", sampleRate)
        .add("shufflePartitionBatches", shufflePartitionBatches)
        .add("shufflePartitionConcurrency", shufflePartitionConcurrency)
        .add("useResidual", useResidual)
        .add("hasCentroids", centroids != null)
        .add("hasPrecomputedPartitionArtifactUri", precomputedPartitionArtifactUri != null)
        .add("hasStorageOptions", storageOptions != null)
        .toString();
  }
}
