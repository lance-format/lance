# Stable row ID workload benchmark

Run this example from the repository root. It builds a small fixture with
stable row IDs off and on, collects one scan and one append result per arm,
and removes the fixture and its writable copies when it exits.

```sh
python3 - <<'PY'
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

cargo = ["cargo", "bench", "-p", "lance", "--profile", "release-with-debug",
         "--bench", "srid_workloads", "--"]
with tempfile.TemporaryDirectory(prefix="lance-srid-") as tmp:
    root = Path(tmp)
    fixture = root / "fixture"
    subprocess.run([*cargo, "prepare", fixture, "--fragments", "4",
                    "--rows-per-fragment", "2000"], check=True)
    for mode in ("off", "on"):
        partition = fixture / mode
        for operation in ("scan", "append"):
            table = partition / "table"
            options = []
            if operation == "append":
                table = root / f"append-{mode}"
                shutil.copytree(partition / "table", table)
                options = ["--writable-copy", "--batch-size", "1"]
            ready = root / f"{mode}-{operation}.port"
            cmd = [*cargo, "serve", table, partition / "clean.json", ready,
                   operation, *options]
            # Include the benchmark process when stopping Cargo's process group.
            with subprocess.Popen(cmd, start_new_session=True) as service:
                try:
                    deadline = time.monotonic() + 120
                    while not ready.exists():
                        if service.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f"{operation} server did not start")
                        time.sleep(0.05)
                    with socket.create_connection(("127.0.0.1", int(ready.read_text())),
                                                  timeout=30) as connection:
                        connection.sendall(b"run\n")
                        with connection.makefile("rb") as response:
                            print(mode, operation, json.loads(response.readline()))
                finally:
                    if service.poll() is None:
                        os.killpg(service.pid, signal.SIGTERM)
PY
```

`elapsed_ns` measures native work through the result or commit. A scan measures
fresh-session open by default. Add `--hot` and send a warmup request before
sampling to measure a reused session. Append accepts one request on a copy and
starts its timer after fixture open and input batch preparation. On Linux,
`operation_peak_rss_bytes` is the process RSS high-water mark for that interval.

Use `prepare --search` to add two IVF_RQ and two FTS segments and an unindexed
tail. Both arms use the same deterministic model. `models.json` records the
persisted model digests and segment coverage. Use a fresh output directory for
each independent `prepare` run. `prepare --help` and `serve --help` list the
fixture and workload options.
