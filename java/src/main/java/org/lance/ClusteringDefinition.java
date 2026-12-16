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

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/**
 * A clustering definition recorded in the table manifest.
 *
 * <p>A definition names the columns a clustering layout is keyed on, by schema field id, and the
 * implementation that owns the layout. Fragments organized under a definition carry its id (see
 * {@link FragmentMetadata#getClusteringId()}), and so do index segments built for it (see {@link
 * org.lance.index.Index#clusteringId()}). A definition never changes: a changed layout is a new
 * definition under a new id. A new definition takes the next id after {@link
 * Dataset#getMaxClusteringId()}; ids start at 1 and are never reused.
 *
 * <p>Read the definitions with {@link Dataset#getClusteringDefinitions()} and change them with
 * {@link CommitBuilder#clusteringDefinitions(List)}.
 */
public final class ClusteringDefinition implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long id;
  private final List<Integer> columns;
  private final String provider;
  private final long version;

  /**
   * Create a clustering definition. The invariants below are checked when the definition is
   * committed.
   *
   * @param id non-zero table-local id, within the unsigned 32-bit range
   * @param columns ordered, non-empty list of distinct schema field ids the layout is keyed on
   * @param provider non-empty, case-sensitive name of the clustering implementation
   * @param version non-zero layout or configuration identifier owned by the provider, read as an
   *     unsigned 64-bit value; it is neither a dataset version nor a software version
   */
  public ClusteringDefinition(long id, List<Integer> columns, String provider, long version) {
    this.id = id;
    this.columns =
        Collections.unmodifiableList(new ArrayList<>(Objects.requireNonNull(columns, "columns")));
    this.provider = Objects.requireNonNull(provider, "provider");
    this.version = version;
  }

  /** The table-local id of this definition. */
  public long getId() {
    return id;
  }

  /** The schema field ids the layout is keyed on, in order. */
  public List<Integer> getColumns() {
    return columns;
  }

  /** The name of the clustering implementation that owns the layout. */
  public String getProvider() {
    return provider;
  }

  /** The provider's layout or configuration identifier, as an unsigned 64-bit value. */
  public long getVersion() {
    return version;
  }

  @Override
  public boolean equals(Object o) {
    if (this == o) {
      return true;
    }
    if (o == null || getClass() != o.getClass()) {
      return false;
    }
    ClusteringDefinition that = (ClusteringDefinition) o;
    return id == that.id
        && version == that.version
        && columns.equals(that.columns)
        && provider.equals(that.provider);
  }

  @Override
  public int hashCode() {
    return Objects.hash(id, columns, provider, version);
  }

  @Override
  public String toString() {
    return MoreObjects.toStringHelper(this)
        .add("id", id)
        .add("columns", columns)
        .add("provider", provider)
        .add("version", Long.toUnsignedString(version))
        .toString();
  }
}
