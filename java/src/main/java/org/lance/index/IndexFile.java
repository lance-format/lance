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

import com.google.common.base.MoreObjects;

import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;

/** Metadata for a file within an index segment. */
public final class IndexFile {
  private final String path;
  private final long sizeBytes;
  private final Long fileMetadataSizeBytes;
  private final byte[] digest;

  public IndexFile(String path, long sizeBytes) {
    this(path, sizeBytes, null, null);
  }

  public IndexFile(String path, long sizeBytes, Long fileMetadataSizeBytes) {
    this(path, sizeBytes, fileMetadataSizeBytes, null);
  }

  public IndexFile(String path, long sizeBytes, Long fileMetadataSizeBytes, byte[] digest) {
    this.path = Objects.requireNonNull(path, "path must not be null");
    if (sizeBytes < 0) {
      throw new IllegalArgumentException("sizeBytes must be non-negative");
    }
    if (fileMetadataSizeBytes != null && fileMetadataSizeBytes <= 0) {
      throw new IllegalArgumentException("fileMetadataSizeBytes must be positive");
    }
    this.sizeBytes = sizeBytes;
    this.fileMetadataSizeBytes = fileMetadataSizeBytes;
    this.digest = digest == null ? null : digest.clone();
  }

  public String getPath() {
    return path;
  }

  public long getSizeBytes() {
    return sizeBytes;
  }

  public Optional<Long> getFileMetadataSizeBytes() {
    return Optional.ofNullable(fileMetadataSizeBytes);
  }

  /**
   * Digest of the file's raw bytes (BLAKE3-256, 32 bytes), when recorded.
   *
   * <p>Empty marks a legacy or imported file whose content is not pinned by a digest. Column-group
   * layout writers record a digest for every file they write or rebuild.
   */
  public Optional<byte[]> getDigest() {
    return Optional.ofNullable(digest).map(byte[]::clone);
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    IndexFile indexFile = (IndexFile) o;
    return sizeBytes == indexFile.sizeBytes
        && Objects.equals(path, indexFile.path)
        && Objects.equals(fileMetadataSizeBytes, indexFile.fileMetadataSizeBytes)
        && Arrays.equals(digest, indexFile.digest);
  }

  @Override
  public int hashCode() {
    int result = Objects.hash(path, sizeBytes, fileMetadataSizeBytes);
    result = 31 * result + Arrays.hashCode(digest);
    return result;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("path", path)
        .add("sizeBytes", sizeBytes)
        .add("fileMetadataSizeBytes", fileMetadataSizeBytes)
        .add("digest", digest == null ? null : digest.length + " bytes")
        .toString();
  }
}
