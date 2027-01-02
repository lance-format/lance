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
package org.lance.cleanup;

import org.apache.arrow.util.Preconditions;

import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;

/**
 * Cleanup policy for dataset cleanup.
 *
 * <p>Construct with ordered CleanupRule entries, or use the builder for legacy filters. The
 * no-argument constructor defaults to a single two-week RemoveAll rule. All builder fields are
 * optional. We intentionally do not set default values here to avoid conflicting with Rust-side
 * defaults. Refer to Rust CleanupPolicy for defaults.
 */
public class CleanupPolicy {
  private final Optional<Long> beforeTimestampMillis;
  private final Optional<Long> beforeVersion;
  private final Optional<Long> retainVersions;
  private final Optional<List<Long>> versions;
  private final Optional<Boolean> deleteUnverified;
  private final Optional<Boolean> errorIfTaggedOldVersions;
  private final Optional<Boolean> cleanReferencedBranches;
  private final Optional<Long> deleteRateLimit;
  private final Optional<List<CleanupRule>> rules;

  private CleanupPolicy(
      Optional<Long> beforeTimestampMillis,
      Optional<Long> beforeVersion,
      Optional<Long> retainVersions,
      Optional<List<Long>> versions,
      Optional<Boolean> deleteUnverified,
      Optional<Boolean> errorIfTaggedOldVersions,
      Optional<Boolean> cleanReferencedBranches,
      Optional<Long> deleteRateLimit,
      Optional<List<CleanupRule>> rules) {
    this.beforeTimestampMillis = beforeTimestampMillis;
    this.beforeVersion = beforeVersion;
    this.retainVersions = retainVersions;
    this.versions = versions;
    this.deleteUnverified = deleteUnverified;
    this.errorIfTaggedOldVersions = errorIfTaggedOldVersions;
    this.cleanReferencedBranches = cleanReferencedBranches;
    this.deleteRateLimit = deleteRateLimit;
    this.rules = rules;
  }

  /** Create a policy with a single RemoveAll rule expiring history after two weeks. */
  public CleanupPolicy() {
    this(List.of(CleanupRule.removeAll(Duration.ofDays(14))));
  }

  /**
   * Create a policy of ordered rules, validated during cleanup.
   *
   * <p>Example: {@code new CleanupPolicy(List.of( CleanupRule.keepOne(Duration.ofHours(1),
   * Duration.ofDays(2)), CleanupRule.removeAll(Duration.ofDays(30))))}.
   *
   * @param rules ordered rules with increasing ages; RemoveAll may only appear last
   */
  public CleanupPolicy(List<CleanupRule> rules) {
    this(
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.empty(),
        Optional.of(List.copyOf(rules)));
  }

  /** Ordered retention rules; absent for policies built using only legacy filters. */
  public Optional<List<CleanupRule>> getRules() {
    return rules;
  }

  public static Builder builder() {
    return new Builder();
  }

  public Optional<Long> getBeforeTimestampMillis() {
    return beforeTimestampMillis;
  }

  public Optional<Long> getBeforeVersion() {
    return beforeVersion;
  }

  /** Minimum number of recent versions to keep, or empty if no count was specified. */
  public Optional<Long> getRetainVersions() {
    return retainVersions;
  }

  public Optional<List<Long>> getVersions() {
    return versions;
  }

  public Optional<Boolean> getDeleteUnverified() {
    return deleteUnverified;
  }

  public Optional<Boolean> getErrorIfTaggedOldVersions() {
    return errorIfTaggedOldVersions;
  }

  public Optional<Boolean> getCleanReferencedBranches() {
    return cleanReferencedBranches;
  }

  public Optional<Long> getDeleteRateLimit() {
    return deleteRateLimit;
  }

  /** Builder for CleanupPolicy. */
  public static class Builder {
    private Optional<Long> beforeTimestampMillis = Optional.empty();
    private Optional<Long> beforeVersion = Optional.empty();
    private Optional<Long> retainVersions = Optional.empty();
    private Optional<List<Long>> versions = Optional.empty();
    private Optional<Boolean> deleteUnverified = Optional.empty();
    private Optional<Boolean> errorIfTaggedOldVersions = Optional.empty();
    private Optional<Boolean> cleanReferencedBranches = Optional.empty();
    private Optional<Long> deleteRateLimit = Optional.empty();
    private Optional<List<CleanupRule>> rules = Optional.empty();

    private Builder() {}

    /** Set a timestamp threshold in milliseconds since UNIX epoch (UTC). */
    public Builder withBeforeTimestampMillis(long beforeTimestampMillis) {
      this.beforeTimestampMillis = Optional.of(beforeTimestampMillis);
      return this;
    }

    /**
     * Select versions below this threshold. Cannot be combined with {@link #withRetainVersions}.
     */
    public Builder withBeforeVersion(long beforeVersion) {
      this.beforeVersion = Optional.of(beforeVersion);
      return this;
    }

    /**
     * Protect the newest {@code retainVersions} versions on the current branch, including the
     * latest version. Preview and execution each count existing versions, even when version numbers
     * have gaps. If fewer versions exist, all are kept.
     *
     * <p>This protection applies only to this cleanup. A concurrent cleanup through another dataset
     * handle or process can remove protected versions. To keep at least this many versions, avoid
     * overlapping cleanup operations on the same branch.
     *
     * <p>Other filters and retention rules may keep additional versions. For example, a timestamp
     * cutoff only applies to versions outside the protected set. The builder rejects combining this
     * option with {@link #withBeforeVersion}.
     *
     * <p>Example: {@code CleanupPolicy.builder().withRetainVersions(8).build()}.
     *
     * @param retainVersions positive number of versions to keep
     * @return this builder
     * @throws IllegalArgumentException if the count is not positive
     */
    public Builder withRetainVersions(long retainVersions) {
      Preconditions.checkArgument(
          retainVersions > 0, "retainVersions must be positive, got %s", retainVersions);
      this.retainVersions = Optional.of(retainVersions);
      return this;
    }

    /** Set the exact dataset versions to clean. */
    public Builder withVersions(List<Long> versions) {
      this.versions = Optional.of(Collections.unmodifiableList(new ArrayList<>(versions)));
      return this;
    }

    /**
     * If true, delete files that no manifest references, such as the data, transaction and deletion
     * files of a failed commit, even if they are recent. Only safe when no other operation is in
     * progress on the dataset.
     *
     * <p>Exception: objects under {@code _blobs/} modified within the Blob v2 upload deadline (five
     * minutes by default) before cleanup starts are kept regardless of this flag or the unverified
     * minimum age, because a MemWAL writer may not have recorded them yet. On a table with a
     * MemWAL, cleanup also keeps those that may belong to data not yet compacted into the table.
     * Compact the MemWAL and run cleanup again to reclaim them.
     */
    public Builder withDeleteUnverified(boolean deleteUnverified) {
      this.deleteUnverified = Optional.of(deleteUnverified);
      return this;
    }

    /** If true, raise error when tagged versions are old and matched by policy. */
    public Builder withErrorIfTaggedOldVersions(boolean errorIfTaggedOldVersions) {
      this.errorIfTaggedOldVersions = Optional.of(errorIfTaggedOldVersions);
      return this;
    }

    /** If true, clean referenced branches before clean the current branch. */
    public Builder withCleanReferencedBranches(boolean cleanReferencedBranches) {
      this.cleanReferencedBranches = Optional.of(cleanReferencedBranches);
      return this;
    }

    /**
     * Set delete requests per second, shared with all cascaded branches. An explicit operation rate
     * overrides this value.
     */
    public Builder withDeleteRateLimit(long deleteRateLimit) {
      this.deleteRateLimit = Optional.of(deleteRateLimit);
      return this;
    }

    /** Set ordered retention rules, validated on explain/execute. */
    public Builder withRules(List<CleanupRule> rules) {
      this.rules = Optional.of(List.copyOf(rules));
      return this;
    }

    public CleanupPolicy build() {
      Preconditions.checkArgument(
          !(beforeVersion.isPresent() && retainVersions.isPresent()),
          "beforeVersion and retainVersions cannot be combined");
      return new CleanupPolicy(
          beforeTimestampMillis,
          beforeVersion,
          retainVersions,
          versions,
          deleteUnverified,
          errorIfTaggedOldVersions,
          cleanReferencedBranches,
          deleteRateLimit,
          rules);
    }
  }
}
