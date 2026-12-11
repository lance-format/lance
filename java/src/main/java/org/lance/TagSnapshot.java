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

  /** Discard the observation, releasing any native file descriptor. */
  @Override
  public synchronized void close() {
    if (nativeSnapshotHandle != 0) {
      nativeClose();
    }
  }

  private native void nativeUpdate(Ref reference);

  private native void nativeClose();
}
