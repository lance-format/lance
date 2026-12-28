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
package org.lance.namespace;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests for RestAdapter lifecycle synchronization. */
public class RestAdapterTest {
  @TempDir Path tempDir;

  @Test
  void testConcurrentLifecycleAndClose() throws Exception {
    // getPort(), stop(), and close() race on the native handle; no call may crash or corrupt
    // state, and post-close operations must report the closed state.
    ExecutorService pool = Executors.newFixedThreadPool(4);
    try {
      for (int round = 0; round < 50; round++) {
        Map<String, String> config = new HashMap<>();
        config.put("root", tempDir.resolve("concurrent_" + round).toString());
        RestAdapter adapter = new RestAdapter("dir", config, "127.0.0.1", 0);
        adapter.start();

        CountDownLatch start = new CountDownLatch(1);
        List<Future<?>> futures = new ArrayList<>();
        futures.add(
            pool.submit(
                () -> {
                  start.await();
                  for (int i = 0; i < 20; i++) {
                    int port = adapter.getPort();
                    assertTrue(
                        port == 0 || (port > 0 && port <= 65535),
                        "Expected 0 or a valid TCP port, got: " + port);
                  }
                  return null;
                }));
        futures.add(
            pool.submit(
                () -> {
                  start.await();
                  adapter.stop();
                  return null;
                }));
        for (int closer = 0; closer < 2; closer++) {
          futures.add(
              pool.submit(
                  () -> {
                    start.await();
                    adapter.close();
                    return null;
                  }));
        }
        start.countDown();
        for (Future<?> future : futures) {
          future.get(30, TimeUnit.SECONDS);
        }

        assertEquals(0, adapter.getPort());
        assertDoesNotThrow(adapter::stop);
        IllegalStateException e = assertThrows(IllegalStateException.class, adapter::start);
        assertEquals("RestAdapter not initialized", e.getMessage());
      }
    } finally {
      pool.shutdownNow();
    }
  }

  @Test
  void testStopRestartAndIdempotentClose() {
    Map<String, String> config = new HashMap<>();
    config.put("root", tempDir.resolve("restart").toString());
    RestAdapter adapter = new RestAdapter("dir", config, "127.0.0.1", 0);

    assertEquals(0, adapter.getPort());
    adapter.start();
    int firstPort = adapter.getPort();
    assertTrue(firstPort > 0 && firstPort <= 65535);

    IllegalStateException alreadyStarted =
        assertThrows(IllegalStateException.class, adapter::start);
    assertEquals("Server already started", alreadyStarted.getMessage());

    adapter.stop();
    assertEquals(0, adapter.getPort());
    assertDoesNotThrow(adapter::stop);

    adapter.start();
    int secondPort = adapter.getPort();
    assertTrue(secondPort > 0 && secondPort <= 65535);

    adapter.close();
    assertDoesNotThrow(adapter::close);
    assertEquals(0, adapter.getPort());
    IllegalStateException closed = assertThrows(IllegalStateException.class, adapter::start);
    assertEquals("RestAdapter not initialized", closed.getMessage());
  }
}
