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
package org.lance.delta;

import org.lance.Dataset;
import org.lance.JniLoader;
import org.lance.LockManager;

import org.apache.arrow.util.Preconditions;

import java.time.Instant;
import java.util.Optional;

/**
 * Builder for creating a {@link DatasetDelta} to explore changes between versions.
 *
 * <ul>
 *   <li>Use {@link #comparedAgainstVersion(long)} to compare against the current dataset version.
 *   <li>Or specify an explicit version range with {@link #withBeginVersion(long)} and {@link
 *       #withEndVersion(long)}.
 *   <li>Or specify a timestamp window with {@link #withBeginDate(Instant)} and an optional {@link
 *       #withEndDate(Instant)}.
 *   <li>These three modes are mutually exclusive.
 * </ul>
 */
public class DatasetDeltaBuilder {
  static {
    JniLoader.ensureLoaded();
  }

  private final Dataset dataset;
  private Optional<Long> comparedAgainst = Optional.empty();
  private Optional<Long> beginVersion = Optional.empty();
  private Optional<Long> endVersion = Optional.empty();
  private Optional<Instant> beginDate = Optional.empty();
  private Optional<Instant> endDate = Optional.empty();
  private Optional<Long> expectedBeginVersion = Optional.empty();
  private Optional<Long> expectedEndVersion = Optional.empty();

  public DatasetDeltaBuilder(Dataset dataset) {
    this.dataset = Preconditions.checkNotNull(dataset, "dataset cannot be null");
  }

  /**
   * Compare the current dataset version against the specified version. The delta will automatically
   * order the versions so that `begin_version` is less than `end_version`. Cannot be used together
   * with explicit `with_begin_version` and `with_end_version`.
   */
  public DatasetDeltaBuilder comparedAgainstVersion(long version) {
    this.comparedAgainst = Optional.of(version);
    return this;
  }

  /**
   * Set the beginning version for the delta (exclusive). Must be used together with
   * `with_end_version`.
   */
  public DatasetDeltaBuilder withBeginVersion(long version) {
    this.beginVersion = Optional.of(version);
    return this;
  }

  /**
   * Set the ending version for the delta (inclusive). Must be used together with
   * `with_begin_version`. Cannot be used together with `compared_against_version`.
   */
  public DatasetDeltaBuilder withEndVersion(long version) {
    this.endVersion = Optional.of(version);
    return this;
  }

  /**
   * Set the beginning timestamp for the delta (exclusive version boundary).
   *
   * <p>The resolved {@code beginVersion} is the latest version whose commit timestamp is strictly
   * before {@code beginDate} (or {@code 0} if no version commits before it), compared at full
   * nanosecond precision. Commits at or after {@code beginDate} are included up to the end bound.
   *
   * <p>Unlike microsecond-truncated bindings, {@code beginDate} is not rounded up to the next
   * microsecond; to exclude a commit at {@code t}, pass {@code t.plusNanos(1)}.
   *
   * <p>May be used alone to scan through the latest committed version, or paired with {@link
   * #withEndDate(Instant)}. Cannot be combined with {@link #comparedAgainstVersion(long)}, {@link
   * #withBeginVersion(long)}, or {@link #withEndVersion(long)}.
   *
   * @param beginDate start timestamp (must not be null)
   * @return this builder
   * @throws NullPointerException if beginDate is null
   */
  public DatasetDeltaBuilder withBeginDate(Instant beginDate) {
    this.beginDate = Optional.of(Preconditions.checkNotNull(beginDate, "beginDate cannot be null"));
    return this;
  }

  /**
   * Set the ending timestamp for the delta (inclusive version boundary).
   *
   * <p>The resolved {@code endVersion} is the latest version whose commit timestamp is at or before
   * {@code endDate} (or {@code 0} if no version commits at or before it), compared at full
   * nanosecond precision.
   *
   * <p>Must be used together with {@link #withBeginDate(Instant)}. Cannot be combined with {@link
   * #comparedAgainstVersion(long)}, {@link #withBeginVersion(long)}, or {@link
   * #withEndVersion(long)}.
   *
   * @param endDate end timestamp (must not be null)
   * @return this builder
   * @throws NullPointerException if endDate is null
   */
  public DatasetDeltaBuilder withEndDate(Instant endDate) {
    this.endDate = Optional.of(Preconditions.checkNotNull(endDate, "endDate cannot be null"));
    return this;
  }

  /**
   * Require the version strictly before {@link #withBeginDate(Instant)} to match a saved
   * checkpoint. After expiry an unchecked date may select an earlier retained version. Zero denotes
   * an empty baseline. Each accessor checks the version number only.
   *
   * <pre>{@code
   * builder.withBeginDate(start).withExpectedBeginVersion(previousVersion);
   * }</pre>
   */
  public DatasetDeltaBuilder withExpectedBeginVersion(long version) {
    this.expectedBeginVersion = Optional.of(version);
    return this;
  }

  /**
   * Require the inclusive {@link #withEndDate(Instant)} to resolve to this version on each read.
   * Zero denotes an empty snapshot. Each expectation requires its corresponding date.
   *
   * <pre>{@code
   * builder.withEndDate(end).withExpectedEndVersion(lastVersion);
   * }</pre>
   */
  public DatasetDeltaBuilder withExpectedEndVersion(long version) {
    this.expectedEndVersion = Optional.of(version);
    return this;
  }

  /**
   * Build the {@link DatasetDelta} after validating builder state.
   *
   * <p>Date ranges are resolved lazily when a delta accessor is called. Accessors throw {@link
   * IllegalArgumentException} if {@code beginDate} is after {@code endDate} or if {@code
   * beginVersion} is greater than {@code endVersion}, or if a date resolves to a version different
   * from the expected one.
   *
   * @return the constructed {@link DatasetDelta}
   * @throws IllegalArgumentException if the dataset is closed, an instant is outside the supported
   *     timestamp range, or the builder parameters are missing or conflicting
   */
  public DatasetDelta build() {
    try (LockManager.ReadLock readLock = dataset.acquireReadLock()) {
      if (expectedBeginVersion.isPresent() || expectedEndVersion.isPresent()) {
        return nativeBuildWithDateChecks(
            dataset,
            comparedAgainst,
            beginVersion,
            endVersion,
            beginDate,
            endDate,
            expectedBeginVersion,
            expectedEndVersion);
      }
      if (!beginDate.isPresent() && !endDate.isPresent()) {
        return nativeBuild(dataset, comparedAgainst, beginVersion, endVersion);
      }
      return nativeBuildWithDates(
          dataset, comparedAgainst, beginVersion, endVersion, beginDate, endDate);
    }
  }

  private static native DatasetDelta nativeBuildWithDateChecks(
      Dataset dataset,
      Optional<Long> comparedAgainst,
      Optional<Long> beginVersion,
      Optional<Long> endVersion,
      Optional<Instant> beginDate,
      Optional<Instant> endDate,
      Optional<Long> expectedBeginVersion,
      Optional<Long> expectedEndVersion);

  private static native DatasetDelta nativeBuild(
      Dataset dataset,
      Optional<Long> comparedAgainst,
      Optional<Long> beginVersion,
      Optional<Long> endVersion);

  private static native DatasetDelta nativeBuildWithDates(
      Dataset dataset,
      Optional<Long> comparedAgainst,
      Optional<Long> beginVersion,
      Optional<Long> endVersion,
      Optional<Instant> beginDate,
      Optional<Instant> endDate);
}
