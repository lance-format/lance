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

public class DataFile implements Serializable {
  private static final long serialVersionUID = -2827710928026343591L;
  private final String path;
  private final int[] fields;
  private final int[] columnIndices;
  private final int fileMajorVersion;
  private final int fileMinorVersion;
  private final Long fileSizeBytes;
  private final Integer baseId;
  private final Long fileMetadataSizeBytes;
  private final int[] managedBaseIds;

  public DataFile(
      String path,
      int[] fields,
      int[] columnIndices,
      int fileMajorVersion,
      int fileMinorVersion,
      Long fileSizeBytes,
      Integer baseId) {
    this(
        path,
        fields,
        columnIndices,
        fileMajorVersion,
        fileMinorVersion,
        fileSizeBytes,
        baseId,
        null,
        new int[0]);
  }

  /**
   * Creates a data file description with every field, including the metadata size hint and the
   * bases its Managed blob descriptors name. Callers that rebuild a {@code DataFile} from another
   * one must pass {@link #getManagedBaseIds()} through.
   */
  public DataFile(
      String path,
      int[] fields,
      int[] columnIndices,
      int fileMajorVersion,
      int fileMinorVersion,
      Long fileSizeBytes,
      Integer baseId,
      Long fileMetadataSizeBytes,
      int[] managedBaseIds) {
    this.path = path;
    this.fields = fields;
    this.columnIndices = columnIndices;
    this.fileMajorVersion = fileMajorVersion;
    this.fileMinorVersion = fileMinorVersion;
    this.fileSizeBytes = fileSizeBytes;
    this.baseId = baseId;
    this.fileMetadataSizeBytes = fileMetadataSizeBytes;
    this.managedBaseIds = managedBaseIds;
  }

  public String getPath() {
    return path;
  }

  public int[] getFields() {
    return fields;
  }

  public int[] getColumnIndices() {
    return columnIndices;
  }

  public int getFileMajorVersion() {
    return fileMajorVersion;
  }

  public int getFileMinorVersion() {
    return fileMinorVersion;
  }

  public Long getFileSizeBytes() {
    return fileSizeBytes;
  }

  /**
   * Returns the file's metadata suffix size as an unsigned byte count, or null if unknown. The
   * suffix starts at global buffer 0 (the file descriptor) and ends at EOF. For example, a value of
   * 4096 describes the last 4096 bytes of the file. Lance readers use this size as a hint and
   * validate it against the file footer.
   */
  public Long getFileMetadataSizeBytes() {
    return fileMetadataSizeBytes;
  }

  /**
   * Returns the base ID as unsigned {@code int} bits, if present. Use {@link
   * Integer#toUnsignedLong(int)} to get its numeric value.
   */
  public Optional<Integer> getBaseId() {
    return Optional.ofNullable(baseId);
  }

  /**
   * Returns the registered bases, as unsigned {@code int} bits, that this file's Managed blob
   * descriptors name explicitly. Lance uses them to track base references; keep them when passing
   * the file back to a commit.
   */
  public int[] getManagedBaseIds() {
    return managedBaseIds == null ? new int[0] : managedBaseIds;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) return true;
    if (o == null || getClass() != o.getClass()) return false;
    DataFile that = (DataFile) o;
    return fileMajorVersion == that.fileMajorVersion
        && fileMinorVersion == that.fileMinorVersion
        && Objects.equals(path, that.path)
        && Arrays.equals(fields, that.fields)
        && Arrays.equals(columnIndices, that.columnIndices)
        && Objects.equals(fileSizeBytes, that.fileSizeBytes)
        && Objects.equals(baseId, that.baseId)
        && Objects.equals(fileMetadataSizeBytes, that.fileMetadataSizeBytes)
        && Arrays.equals(getManagedBaseIds(), that.getManagedBaseIds());
  }

  @Override
  public int hashCode() {
    int result =
        Objects.hash(
            path, fileMajorVersion, fileMinorVersion, fileSizeBytes, baseId, fileMetadataSizeBytes);
    result = 31 * result + Arrays.hashCode(fields);
    result = 31 * result + Arrays.hashCode(columnIndices);
    result = 31 * result + Arrays.hashCode(getManagedBaseIds());
    return result;
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("path", path)
        .add("fields", fields)
        .add("columnIndices", columnIndices)
        .add("fileMajorVersion", fileMajorVersion)
        .add("fileMinorVersion", fileMinorVersion)
        .add("fileSizeBytes", fileSizeBytes)
        .add("baseId", baseId)
        .add("fileMetadataSizeBytes", fileMetadataSizeBytes)
        .add("managedBaseIds", getManagedBaseIds())
        .toString();
  }
}
