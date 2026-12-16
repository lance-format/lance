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
package org.lance.fragment;

import com.google.common.base.MoreObjects;

import java.io.Serializable;
import java.util.Arrays;
import java.util.Objects;
import java.util.Optional;

public class DeletionFile implements Serializable {
  private static final long serialVersionUID = 3786348766842875859L;

  private final long id;
  private final long readVersion;
  private final Long numDeletedRows;
  private final DeletionFileType fileType;
  private final Integer baseId;
  private final byte[] inline;
  private final String path;

  public DeletionFile(
      long id, long readVersion, Long numDeletedRows, DeletionFileType fileType, Integer baseId) {
    this(id, readVersion, numDeletedRows, fileType, baseId, null, null);
  }

  /**
   * Creates deletion metadata.
   *
   * @param inline the serialized Roaring bitmap when the vector is stored in the manifest, or null
   *     when it is stored in a file
   */
  public DeletionFile(
      long id,
      long readVersion,
      Long numDeletedRows,
      DeletionFileType fileType,
      Integer baseId,
      byte[] inline) {
    this(id, readVersion, numDeletedRows, fileType, baseId, inline, null);
  }

  /**
   * Creates deletion metadata.
   *
   * @param inline the serialized Roaring bitmap when the vector is stored in the manifest, or null
   *     when it is stored in a file
   * @param path explicit path relative to the dataset root under {@code _deletions/}, or null to
   *     derive the location from the fragment id
   */
  public DeletionFile(
      long id,
      long readVersion,
      Long numDeletedRows,
      DeletionFileType fileType,
      Integer baseId,
      byte[] inline,
      String path) {
    if (inline != null && path != null) {
      throw new IllegalArgumentException("a deletion file cannot set both path and inline");
    }
    this.id = id;
    this.readVersion = readVersion;
    this.numDeletedRows = numDeletedRows;
    this.fileType = fileType;
    this.baseId = baseId;
    this.inline = inline == null ? null : inline.clone();
    this.path = path;
  }

  public long getId() {
    return id;
  }

  public long getReadVersion() {
    return readVersion;
  }

  public Long getNumDeletedRows() {
    return numDeletedRows;
  }

  public DeletionFileType getFileType() {
    return fileType;
  }

  /**
   * Returns the base ID as unsigned {@code int} bits, if present. Use {@link
   * Integer#toUnsignedLong(int)} to get its numeric value.
   */
  public Optional<Integer> getBaseId() {
    return Optional.ofNullable(baseId);
  }

  /**
   * Returns the serialized Roaring bitmap when the deletion vector is stored in the manifest, or
   * null when it is stored in a file.
   */
  public byte[] getInline() {
    return inline == null ? null : inline.clone();
  }

  public Optional<String> getPath() {
    return Optional.ofNullable(path);
  }

  /**
   * Returns the deletion file path relative to its dataset-root base.
   *
   * @param fragmentId fragment that owns this deletion file
   * @return the relative path, or null when the deletion vector is stored inline in the manifest
   */
  public String getRelativePath(long fragmentId) {
    if (fragmentId < 0) {
      throw new IllegalArgumentException("fragmentId must be non-negative");
    }
    if (path != null) {
      return path;
    }
    if (inline != null) {
      return null;
    }
    String suffix;
    switch (fileType) {
      case ARRAY:
        suffix = "arrow";
        break;
      case BITMAP:
        suffix = "bin";
        break;
      default:
        throw new IllegalStateException("Unsupported deletion file type: " + fileType);
    }
    return "_deletions/"
        + fragmentId
        + "-"
        + readVersion
        + "-"
        + Long.toUnsignedString(id)
        + "."
        + suffix;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    DeletionFile that = (DeletionFile) o;
    return id == that.id
        && readVersion == that.readVersion
        && fileType == that.fileType
        && Objects.equals(numDeletedRows, that.numDeletedRows)
        && Objects.equals(baseId, that.baseId)
        && Arrays.equals(inline, that.inline)
        && Objects.equals(path, that.path);
  }

  @Override
  public int hashCode() {
    return Objects.hash(
        id, readVersion, numDeletedRows, fileType, baseId, Arrays.hashCode(inline), path);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("id", id)
        .add("readVersion", readVersion)
        .add("numDeletedRows", numDeletedRows)
        .add("fileType", fileType)
        .add("baseId", baseId)
        .add("inlineBytes", inline == null ? null : inline.length)
        .add("path", path)
        .toString();
  }
}
