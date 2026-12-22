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

import com.google.common.base.Preconditions;

import java.util.Map;

/** A process-local observation returned by {@link Dataset.Tags#observe(String)}. */
public final class TagSnapshot implements AutoCloseable {
  private final Tag contents;
  private long nativeSnapshotHandle;

  private TagSnapshot(Tag contents) {
    this.contents = contents;
  }

  /** The tag record captured together with its storage generation. */
  public Tag getContents() {
    return contents;
  }

  /**
   * Consume this observation and publish the reference if the tag has not changed. If a cloud
   * response is lost, read the tag again before deciding whether to publish.
   */
  public synchronized void update(Ref reference) {
    Preconditions.checkNotNull(reference, "reference");
    Preconditions.checkState(nativeSnapshotHandle != 0, "Tag observation is closed");
    nativeUpdate(reference);
  }

  /**
   * Publish the checked-out target and replace all tag metadata in one conditional write. Keep the
   * target unchanged from validation to publication. Use an empty map to clear metadata. This
   * consumes the observation. If the response is lost, read the tag before retrying.
   *
   * <pre>{@code
   * try (TagSnapshot release = dataset.tags().observe("release");
   *      Dataset target = dataset.checkoutVersion(2)) {
   *   if (validate(target)) {
   *     release.publish(target, Map.of("qa", "passed"));
   *   }
   * }
   * }</pre>
   */
  public synchronized void publish(Dataset target, Map<String, String> metadata) {
    Preconditions.checkNotNull(target, "target");
    Preconditions.checkNotNull(metadata, "metadata");
    Preconditions.checkState(nativeSnapshotHandle != 0, "Tag observation is closed");
    try (LockManager.ReadLock readLock = target.acquireReadLock()) {
      nativePublish(target, metadata);
    }
  }

  /** Discard the observation, releasing any native file descriptor. */
  @Override
  public synchronized void close() {
    if (nativeSnapshotHandle != 0) {
      nativeClose();
    }
  }

  private native void nativeUpdate(Ref reference);

  private native void nativePublish(Dataset target, Map<String, String> metadata);

  private native void nativeClose();
}
