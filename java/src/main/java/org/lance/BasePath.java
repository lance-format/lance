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

import com.google.common.base.MoreObjects;

import java.util.Objects;
import java.util.Optional;

public final class BasePath {
  private final int id;
  private final Optional<String> name;
  private final String path;
  private final boolean isDatasetRoot;

  /**
   * Creates a storage base.
   *
   * @param id the unsigned 32-bit ID stored in the bits of an {@code int}, or {@code 0} to let
   *     Lance assign the ID on registration. For example, {@code (int) 0x80000000L} represents base
   *     ID {@code 2147483648}.
   * @param name optional name for the base
   * @param path storage path for the base
   * @param isDatasetRoot whether the path points to a dataset root
   */
  public BasePath(int id, Optional<String> name, String path, boolean isDatasetRoot) {
    this.id = id;
    this.name = name == null ? Optional.empty() : name;
    this.path = path;
    this.isDatasetRoot = isDatasetRoot;
  }

  /**
   * Returns the base ID as unsigned {@code int} bits. Use {@link Integer#toUnsignedLong(int)} to
   * get its numeric value.
   */
  public int getId() {
    return id;
  }

  public Optional<String> getName() {
    return name;
  }

  public String getPath() {
    return path;
  }

  public boolean isDatasetRoot() {
    return isDatasetRoot;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (o == null || getClass() != o.getClass()) {
      return false;
    }
    BasePath basePath = (BasePath) o;
    return id == basePath.id
        && isDatasetRoot == basePath.isDatasetRoot
        && Objects.equals(name, basePath.name)
        && Objects.equals(path, basePath.path);
  }

  @Override
  public int hashCode() {
    return Objects.hash(id, name, path, isDatasetRoot);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("id", id)
        .add("name", name)
        .add("path", path)
        .add("isDatasetRoot", isDatasetRoot)
        .toString();
  }
}
