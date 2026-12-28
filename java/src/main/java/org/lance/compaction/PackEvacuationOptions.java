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
package org.lance.compaction;

import com.google.common.base.MoreObjects;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Selection policy for {@link org.lance.Dataset#evacuateBlobPacks(PackEvacuationOptions)}.
 *
 * <p>All fields are optional. Defaults live on the Rust side so Java, Python, and Rust cannot
 * disagree. Ratio range and finiteness checks are also performed in Rust so behavior under {@code
 * force = false} and {@code force = true} stays identical across bindings.
 *
 * <p>In routine mode ({@code force = false}), objects protected by tags, branch heads or fork
 * points, detached snapshots, and version hints are skipped. With {@code force = true}, targeted
 * Managed or Packed payloads are moved and deleted slots are cleared at the current branch head
 * only, ignoring cost thresholds, {@code maxBytesToRewrite}, and snapshot pins. This may
 * temporarily increase storage. Physical deletion still requires removing remaining references,
 * expiring old snapshots, and running cleanup.
 */
public class PackEvacuationOptions {
  private final List<String> columns;
  private final Optional<Double> minDeadBytesRatio;
  private final Optional<Double> minReclaimToRewriteRatio;
  private final Optional<Long> maxBytesToRewrite;
  private final Optional<Boolean> force;

  private PackEvacuationOptions(
      List<String> columns,
      Optional<Double> minDeadBytesRatio,
      Optional<Double> minReclaimToRewriteRatio,
      Optional<Long> maxBytesToRewrite,
      Optional<Boolean> force) {
    this.columns = columns;
    this.minDeadBytesRatio = minDeadBytesRatio;
    this.minReclaimToRewriteRatio = minReclaimToRewriteRatio;
    this.maxBytesToRewrite = maxBytesToRewrite;
    this.force = force;
  }

  /** Returns a new builder with default (unset) options. */
  public static Builder builder() {
    return new Builder();
  }

  /** Returns target Blob v2 leaf paths. An empty list selects every Managed Blob v2 leaf. */
  public List<String> getColumns() {
    return columns;
  }

  /**
   * Returns the minimum fraction of an object unreferenced by live rows, or empty to use the Rust
   * default (0.3).
   */
  public Optional<Double> getMinDeadBytesRatio() {
    return minDeadBytesRatio;
  }

  /** Returns the minimum dead bytes per byte copied, or empty to use the Rust default (0.5). */
  public Optional<Double> getMinReclaimToRewriteRatio() {
    return minReclaimToRewriteRatio;
  }

  /**
   * Returns the limit on relocated pack bytes in routine mode, or empty for no limit. A value of
   * {@code 0} is valid and still evacuates 100%-dead objects with no live bytes.
   */
  public Optional<Long> getMaxBytesToRewrite() {
    return maxBytesToRewrite;
  }

  /**
   * Returns whether forced purge mode is enabled, or empty to use the Rust default ({@code false}).
   */
  public Optional<Boolean> getForce() {
    return force;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (!(o instanceof PackEvacuationOptions)) {
      return false;
    }
    PackEvacuationOptions that = (PackEvacuationOptions) o;
    return Objects.equals(columns, that.columns)
        && Objects.equals(minDeadBytesRatio, that.minDeadBytesRatio)
        && Objects.equals(minReclaimToRewriteRatio, that.minReclaimToRewriteRatio)
        && Objects.equals(maxBytesToRewrite, that.maxBytesToRewrite)
        && Objects.equals(force, that.force);
  }

  @Override
  public int hashCode() {
    return Objects.hash(
        columns, minDeadBytesRatio, minReclaimToRewriteRatio, maxBytesToRewrite, force);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("columns", columns)
        .add("minDeadBytesRatio", minDeadBytesRatio.orElse(null))
        .add("minReclaimToRewriteRatio", minReclaimToRewriteRatio.orElse(null))
        .add("maxBytesToRewrite", maxBytesToRewrite.orElse(null))
        .add("force", force.orElse(null))
        .toString();
  }

  /** Builder for {@link PackEvacuationOptions}. */
  public static class Builder {
    private List<String> columns = Collections.emptyList();
    private Optional<Double> minDeadBytesRatio = Optional.empty();
    private Optional<Double> minReclaimToRewriteRatio = Optional.empty();
    private Optional<Long> maxBytesToRewrite = Optional.empty();
    private Optional<Boolean> force = Optional.empty();

    /**
     * Sets target Blob v2 leaf column paths (nested leaves use dot-separated paths). An empty list
     * selects every Managed Blob v2 leaf.
     *
     * @param columns non-null list of non-null column paths
     * @return this builder
     * @throws NullPointerException if {@code columns} is null
     * @throws IllegalArgumentException if any element in {@code columns} is null
     */
    public Builder withColumns(List<String> columns) {
      Objects.requireNonNull(columns, "columns cannot be null");
      List<String> copy = new ArrayList<>(columns.size());
      for (String column : columns) {
        if (column == null) {
          throw new IllegalArgumentException("columns cannot contain null");
        }
        copy.add(column);
      }
      this.columns = Collections.unmodifiableList(copy);
      return this;
    }

    /**
     * Sets the minimum fraction of an object unreferenced by live rows in {@code [0.0, 1.0]}.
     * Ignored when {@code force = true}.
     *
     * @param minDeadBytesRatio dead-byte ratio threshold
     * @return this builder
     */
    public Builder withMinDeadBytesRatio(double minDeadBytesRatio) {
      this.minDeadBytesRatio = Optional.of(minDeadBytesRatio);
      return this;
    }

    /**
     * Sets the minimum finite, non-negative ratio of dead bytes per byte copied. Ignored when
     * {@code force = true}.
     *
     * @param minReclaimToRewriteRatio reclaim-to-rewrite ratio threshold
     * @return this builder
     */
    public Builder withMinReclaimToRewriteRatio(double minReclaimToRewriteRatio) {
      this.minReclaimToRewriteRatio = Optional.of(minReclaimToRewriteRatio);
      return this;
    }

    /**
     * Sets the non-negative limit on relocated pack bytes in routine mode. {@code 0} is allowed and
     * still evacuates 100%-dead objects with no live bytes. Inline bytes copied with a column are
     * excluded. Ignored when {@code force = true}.
     *
     * @param maxBytesToRewrite non-negative byte budget
     * @return this builder
     * @throws IllegalArgumentException if {@code maxBytesToRewrite} is negative
     */
    public Builder withMaxBytesToRewrite(long maxBytesToRewrite) {
      if (maxBytesToRewrite < 0) {
        throw new IllegalArgumentException(
            "maxBytesToRewrite must be non-negative, got " + maxBytesToRewrite);
      }
      this.maxBytesToRewrite = Optional.of(maxBytesToRewrite);
      return this;
    }

    /**
     * Enables or disables forced purge mode. When {@code true}, targeted Managed or Packed objects
     * are moved and deleted slots are cleared at the current branch head only, ignoring cost
     * thresholds, {@code maxBytesToRewrite}, and snapshot pins.
     *
     * @param force whether to run forced purge at the current branch head
     * @return this builder
     */
    public Builder withForce(boolean force) {
      this.force = Optional.of(force);
      return this;
    }

    /** Builds an immutable {@link PackEvacuationOptions} instance. */
    public PackEvacuationOptions build() {
      return new PackEvacuationOptions(
          columns, minDeadBytesRatio, minReclaimToRewriteRatio, maxBytesToRewrite, force);
    }
  }
}
