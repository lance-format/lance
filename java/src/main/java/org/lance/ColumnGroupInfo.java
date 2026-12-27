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

import org.apache.arrow.util.Preconditions;

import java.util.List;
import java.util.Optional;

/** A persisted business column group returned by {@link Dataset#listColumnGroups()}. */
public final class ColumnGroupInfo {
  private final Optional<String> name;
  private final Optional<String> version;
  private final Optional<Integer> baseId;
  private final int groupId;
  private final List<Integer> fieldIds;
  private final List<String> fieldNames;
  private final String manifestPath;
  private final Optional<Long> manifestSize;

  /**
   * Creates a column group descriptor.
   *
   * <p>This constructor is public so the native layer can create instances; callers normally obtain
   * them from {@link Dataset#listColumnGroups()}.
   */
  public ColumnGroupInfo(
      Optional<String> name,
      Optional<String> version,
      Optional<Integer> baseId,
      int groupId,
      List<Integer> fieldIds,
      List<String> fieldNames,
      String manifestPath,
      Optional<Long> manifestSize) {
    this.name = Preconditions.checkNotNull(name, "name must not be null");
    this.version = Preconditions.checkNotNull(version, "version must not be null");
    this.baseId = Preconditions.checkNotNull(baseId, "baseId must not be null");
    this.groupId = groupId;
    this.fieldIds = List.copyOf(Preconditions.checkNotNull(fieldIds, "fieldIds must not be null"));
    this.fieldNames =
        List.copyOf(Preconditions.checkNotNull(fieldNames, "fieldNames must not be null"));
    this.manifestPath = Preconditions.checkNotNull(manifestPath, "manifestPath must not be null");
    this.manifestSize = Preconditions.checkNotNull(manifestSize, "manifestSize must not be null");
  }

  /** Business name, empty for a group created by width packing. */
  public Optional<String> getName() {
    return name;
  }

  /** Business version, empty for an anonymous group. */
  public Optional<String> getVersion() {
    return version;
  }

  /**
   * Registered base holding the group data and manifest as unsigned int bits; empty for primary
   * storage.
   */
  public Optional<Integer> getBaseId() {
    return baseId;
  }

  public int getGroupId() {
    return groupId;
  }

  public List<Integer> getFieldIds() {
    return fieldIds;
  }

  public List<String> getFieldNames() {
    return fieldNames;
  }

  public String getManifestPath() {
    return manifestPath;
  }

  /** Manifest size in bytes when recorded, otherwise empty. */
  public Optional<Long> getManifestSize() {
    return manifestSize;
  }

  @Override
  public String toString() {
    return "ColumnGroupInfo{"
        + "name="
        + name
        + ", version="
        + version
        + ", baseId="
        + baseId
        + ", groupId="
        + groupId
        + ", fieldNames="
        + fieldNames
        + ", manifestPath='"
        + manifestPath
        + '\''
        + ", manifestSize="
        + manifestSize
        + '}';
  }
}
