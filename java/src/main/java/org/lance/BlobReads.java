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

import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Planned reads from already-open {@link BlobFile} handles, including mixed datasets and snapshots.
 *
 * <p>The Rust reader groups requests by store and object, coalesces physical reads and preserves
 * original request indices. Handles closed before stream creation are rejected. Closing a handle
 * after stream creation does not cancel reads already planned. Retain backing files until all
 * consumers finish; handles do not provide snapshot retention.
 *
 * <pre>{@code
 * try (BlobReadStream stream = BlobReads.readFileRanges(
 *     List.of(new BlobReads.FileRange(handle, 0, 4096)))) {
 *   byte[] header = stream.next().getData();
 * }
 * }</pre>
 */
public final class BlobReads {
  static {
    JniLoader.ensureLoaded();
  }

  private BlobReads() {}

  /** Read whole handles with store defaults and ordered results. Null handles yield null bytes. */
  public static BlobReadStream readFiles(List<BlobFile> files) throws IOException {
    return readFiles(files, BlobReadOptions.defaults());
  }

  /**
   * Read whole handles with explicit scheduling options. Duplicate requests retain separate
   * indices; empty and all-null lists perform no payload I/O.
   */
  public static BlobReadStream readFiles(List<BlobFile> files, BlobReadOptions options)
      throws IOException {
    return readFilesNative(
        Objects.requireNonNull(files, "files"),
        null,
        null,
        Objects.requireNonNull(options, "options"));
  }

  /** Read blob-local handle ranges with store defaults and ordered results. */
  public static BlobReadStream readFileRanges(List<FileRange> requests) throws IOException {
    return readFileRanges(requests, BlobReadOptions.defaults());
  }

  /**
   * Read blob-local ranges. Offsets and lengths must be nonnegative and fit the selected handle. A
   * null handle yields null bytes; an empty range on a non-null handle yields an empty array.
   */
  public static BlobReadStream readFileRanges(List<FileRange> requests, BlobReadOptions options)
      throws IOException {
    Objects.requireNonNull(requests, "requests");
    List<BlobFile> files = new ArrayList<>(requests.size());
    long[] offsets = new long[requests.size()];
    long[] lengths = new long[requests.size()];
    for (int i = 0; i < requests.size(); i++) {
      FileRange request = Objects.requireNonNull(requests.get(i), "request");
      files.add(request.getFile());
      offsets[i] = request.getOffset();
      lengths[i] = request.getLength();
    }
    return readFilesNative(files, offsets, lengths, Objects.requireNonNull(options, "options"));
  }

  /** A row selector and a byte range relative to the selected blob's beginning. */
  public static final class RowRange {
    private final long row;
    private final long offset;
    private final long length;

    /** Construct a range; the Dataset method specifies whether row means ID, index or address. */
    public RowRange(long row, long offset, long length) {
      this.row = row;
      this.offset = offset;
      this.length = length;
    }

    /** Selector interpreted by the chosen Dataset read method. */
    public long getRow() {
      return row;
    }

    /** Nonnegative blob-local byte offset. */
    public long getOffset() {
      return offset;
    }

    /** Nonnegative number of requested bytes. */
    public long getLength() {
      return length;
    }
  }

  /** A handle and a byte range relative to that handle's logical blob. */
  public static final class FileRange {
    private final BlobFile file;
    private final long offset;
    private final long length;

    /** Construct a range; a null file represents a SQL null request. */
    public FileRange(BlobFile file, long offset, long length) {
      this.file = file;
      this.offset = offset;
      this.length = length;
    }

    /** The original handle, or null for a SQL null blob. */
    public BlobFile getFile() {
      return file;
    }

    /** Nonnegative blob-local byte offset. */
    public long getOffset() {
      return offset;
    }

    /** Nonnegative number of requested bytes. */
    public long getLength() {
      return length;
    }
  }

  private static native BlobReadStream readFilesNative(
      List<BlobFile> files, long[] offsets, long[] lengths, BlobReadOptions options)
      throws IOException;
}
