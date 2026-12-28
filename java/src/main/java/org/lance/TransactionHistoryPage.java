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
package org.lance;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** Retained transactions and inclusive gaps returned by {@link Dataset#transactionHistory}. */
public final class TransactionHistoryPage {
  private final List<Entry> entries;
  private final List<Gap> gaps;

  private TransactionHistoryPage(List<Entry> entries, List<Gap> gaps) {
    this.entries = List.copyOf(entries);
    this.gaps = List.copyOf(gaps);
  }

  /** Returns one entry per retained version, newest first. */
  public List<Entry> getEntries() {
    return entries;
  }

  /** Returns inclusive ranges of unlisted numbers, newest range first. */
  public List<Gap> getGaps() {
    return gaps;
  }

  /** A retained version with selected transaction properties. */
  public static final class Entry {
    private final long version;
    private final Instant timestamp;
    private final String operation;
    private final Map<String, String> transactionProperties;

    private Entry(
        long version,
        long seconds,
        int nanos,
        String operation,
        Map<String, String> transactionProperties) {
      this.version = version;
      this.timestamp = Instant.ofEpochSecond(seconds, nanos);
      this.operation = operation;
      this.transactionProperties = Map.copyOf(transactionProperties);
    }

    /** Returns the attached version number. */
    public long getVersion() {
      return version;
    }

    /** Returns the commit time from the manifest. */
    public Instant getTimestamp() {
      return timestamp;
    }

    /** Returns the operation name, empty when no transaction was recorded. */
    public Optional<String> getOperation() {
      return Optional.ofNullable(operation);
    }

    /** Returns only the requested keys present in the transaction. */
    public Map<String, String> getTransactionProperties() {
      return transactionProperties;
    }
  }

  /** An inclusive range of version numbers absent from this listing. */
  public static final class Gap {
    private final long start;
    private final long end;

    private Gap(long start, long end) {
      this.start = start;
      this.end = end;
    }

    /** Returns the lowest missing version number. */
    public long getStart() {
      return start;
    }

    /** Returns the highest missing version number. */
    public long getEnd() {
      return end;
    }
  }
}
