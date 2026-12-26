# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import os
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import lance
import pyarrow as pa
import pytest
from lance.progress import IndexProgress, MemorySnapshot

# The metrics recorder is process-global and installed once, so the whole
# bridge is exercised in a single test to avoid cross-test global-state coupling.


def test_index_progress_memory_dataclasses():
    event = IndexProgress("progress", "shuffle", 2, 4, "rows")
    assert event.memory is None
    assert event.fraction == 0.5
    snapshot = MemorySnapshot(1024, None, 4096, None)
    assert MemorySnapshot() == MemorySnapshot(None, None, None, None)
    assert IndexProgress("start", "shuffle", memory=snapshot).memory is snapshot
    with pytest.raises(FrozenInstanceError):
        snapshot.rss_bytes = 2048
    with pytest.raises(FrozenInstanceError):
        event.memory = snapshot


@pytest.mark.parametrize(
    "module,test",
    [
        ("test_scalar_index", "test_create_inverted_index_progress_callback"),
        (
            "test_scalar_index",
            "test_create_inverted_index_progress_callback_error_after_completion_is_ignored",
        ),
        ("test_vector_index", "test_create_index_progress_callback_vector"),
        (
            "test_vector_index",
            "test_create_index_progress_callback_error_before_completion_propagates",
        ),
    ],
)
def test_index_progress_memory_in_observed_subprocess(tmp_path, module, test):
    # Reuse the existing multi-fragment, event-order and callback-error tests.
    # Isolation keeps the global switch out of the parent test process.
    script = """
import importlib
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
getattr(importlib.import_module(sys.argv[2]), sys.argv[3])(Path(sys.argv[4]))
assert "opentelemetry" not in sys.modules
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(__file__).parent),
            module,
            test,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "LANCE_MEMORY_OBSERVE": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


_PROGRESS_MEMORY_SWITCH = """
import sys

import lance
import pyarrow as pa
from conftest import assert_progress_memory
from lance.otel import set_memory_observation

dataset = lance.write_dataset(pa.table({"text": ["one two", "two three"]}), sys.argv[1])

for enabled in (False, True, False, True):
    set_memory_observation(enabled)
    events = []

    def callback(event):
        events.append(event)
        # The operation keeps the decision it made before its first stage,
        # including when its callback changes the switch while it runs.
        set_memory_observation(not enabled)

    dataset.create_scalar_index("text", "INVERTED", progress_callback=callback)
    assert {event.event for event in events} == {"start", "progress", "complete"}
    assert_progress_memory(events, enabled)

set_memory_observation(True)
definition_events = []
dataset.create_scalar_index(
    "text", "BTREE", name="text_btree", train=False,
    progress_callback=definition_events.append,
)
assert_progress_memory(definition_events, observed=False)
assert "opentelemetry" not in sys.modules
"""


def test_index_progress_memory_switch_is_captured_per_operation(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", _PROGRESS_MEMORY_SWITCH, str(tmp_path / "switch.lance")],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "LANCE_MEMORY_OBSERVE": "0",
            "PYTHONPATH": str(Path(__file__).parent),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _metrics_by_name(reader):
    data = reader.get_metrics_data()
    result = {}
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                result[metric.name] = metric
    return result


def test_instrument_lance_metrics_exports_object_store_metrics(tmp_path):
    pytest.importorskip("opentelemetry.sdk.metrics")
    from lance.otel import instrument_lance_metrics
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    assert instrument_lance_metrics(provider)

    # The catalog is populated once the recorder is installed.
    from lance.lance import lance_metrics_catalog

    catalog = {desc.name: desc for desc in lance_metrics_catalog()}
    assert "lance_object_store_requests_total" in catalog
    assert catalog["lance_object_store_request_duration_seconds"].kind == "histogram"
    # Gauges and the retryable counter are described too, so they surface in the
    # export even when a plain write doesn't happen to emit them.
    assert catalog["lance_object_store_retryable_responses_total"].kind == "counter"
    assert catalog["lance_object_store_in_flight_requests"].kind == "gauge"
    # Memory metrics are described whether or not memory observation is on;
    # they stay empty until it is first switched on.
    for name in (
        "lance_memory_rss_bytes",
        "lance_memory_rss_peak_bytes",
        "lance_memory_cgroup_bytes",
        "lance_memory_cgroup_limit_bytes",
        "lance_memory_component_bytes",
        "lance_memory_heap_in_use_bytes",
        "lance_memory_heap_free_bytes",
    ):
        assert catalog[name].kind == "gauge"
    assert catalog["lance_memory_stage_peak_bytes"].kind == "histogram"
    assert catalog["lance_memory_operation_peak_bytes"].kind == "histogram"
    assert catalog["lance_spill_write_bytes_total"].kind == "counter"
    assert catalog["lance_spill_write_bytes_total"].unit == "B"
    assert catalog["lance_spill_charged_bytes"].kind == "gauge"
    assert catalog["lance_spill_io_duration_seconds"].kind == "histogram"
    commit_retries = "lance_manifest_commit_retries"
    assert catalog[commit_retries].kind == "histogram"

    # Generate object store activity on the local filesystem (scheme "file").
    table = pa.table({"id": pa.array(range(256))})
    dataset = lance.write_dataset(table, str(tmp_path / "ds.lance"))
    assert dataset.to_table().num_rows == 256

    metrics = _metrics_by_name(reader)
    assert f"{commit_retries}_count" not in metrics

    requests = metrics["lance_object_store_requests_total"]
    points = list(requests.data.data_points)
    assert points, "expected at least one request data point"
    # The `base` label carries the store scheme ("file") by default.
    assert all("base" in p.attributes and "operation" in p.attributes for p in points)
    assert sum(p.value for p in points) > 0

    # Histograms are decomposed into bucket / count / sum observable counters.
    bucket = metrics["lance_object_store_request_duration_seconds_bucket"]
    bucket_points = list(bucket.data.data_points)
    assert bucket_points
    assert all("le" in p.attributes for p in bucket_points)
    # The implicit +Inf bucket must be present and is the cumulative maximum.
    assert any(p.attributes["le"] == "+Inf" for p in bucket_points)

    count = metrics["lance_object_store_request_duration_seconds_count"]
    assert sum(p.value for p in count.data.data_points) > 0

    # The `_sum` instrument must also be wired and report positive latency.
    duration_sum = metrics["lance_object_store_request_duration_seconds_sum"]
    assert sum(p.value for p in duration_sum.data.data_points) > 0

    # The scan timers (`decode_time` / `task_wait_time` on the plan) are
    # mirrored as cumulative counters; `to_table()` above ran a scan.
    for name in (
        "lance_scan_decode_time_nanoseconds_total",
        "lance_scan_task_wait_time_nanoseconds_total",
    ):
        assert catalog[name].kind == "counter"
        points = list(metrics[name].data.data_points)
        assert sum(p.value for p in points) > 0
        assert all(dict(p.attributes) == {"base": "file"} for p in points)

    appended = lance.write_dataset(table, dataset.uri, mode="append")
    assert appended.version == 2
    assert appended.count_rows() == 512
    metrics = _metrics_by_name(reader)
    (count,) = metrics[f"{commit_retries}_count"].data.data_points
    assert count.value == 1
    assert dict(count.attributes) == {"outcome": "success"}
    (total,) = metrics[f"{commit_retries}_sum"].data.data_points
    assert total.value == 0
    assert dict(total.attributes) == {"outcome": "success"}
    (zero_bucket,) = [
        p
        for p in metrics[f"{commit_retries}_bucket"].data.data_points
        if p.attributes["le"] == "0"
    ]
    assert zero_bucket.value == 1
    assert dict(zero_bucket.attributes) == {"le": "0", "outcome": "success"}


_OBSERVED_BUILD = """
import ctypes
import sys

import lance
import pyarrow as pa
from lance.otel import instrument_lance_metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

reader = InMemoryMetricReader()
assert instrument_lance_metrics(MeterProvider(metric_readers=[reader]))
dataset = lance.write_dataset(pa.table({"id": pa.array(range(256))}), sys.argv[1])
dataset.create_scalar_index("id", "BTREE")

points = {}
for resource_metrics in reader.get_metrics_data().resource_metrics:
    for scope_metrics in resource_metrics.scope_metrics:
        for metric in scope_metrics.metrics:
            points[metric.name] = list(metric.data.data_points)

assert points["lance_memory_rss_bytes"][0].value > 0
heap_in_use = points.get("lance_memory_heap_in_use_bytes", [])
heap_free = points.get("lance_memory_heap_free_bytes", [])
if hasattr(ctypes.CDLL(None), "mallinfo2"):
    assert len(heap_in_use) == 1 and heap_in_use[0].value >= 0, heap_in_use
    assert len(heap_free) == 1 and heap_free[0].value >= 0, heap_free
else:
    assert not heap_in_use, heap_in_use
    assert not heap_free, heap_free
build = {"operation": "create_index", "index_type": "btree"}
builds = [
    point.value
    for point in points["lance_memory_operation_peak_bytes_count"]
    if dict(point.attributes) == build
]
assert builds == [1], builds
# Peaks fall into byte buckets, the smallest of which is 16 MiB.
bounds = {
    point.attributes["le"]
    for point in points["lance_memory_operation_peak_bytes_bucket"]
}
assert "16777216" in bounds, bounds
"""


@pytest.mark.skipif(
    sys.platform != "linux", reason="process memory is only read on Linux"
)
def test_instrument_lance_metrics_exports_memory_while_observed(tmp_path):
    pytest.importorskip("opentelemetry.sdk.metrics")
    # LANCE_MEMORY_OBSERVE is read once per process, so the observed build
    # runs in a process of its own.
    result = subprocess.run(
        [sys.executable, "-c", _OBSERVED_BUILD, str(tmp_path / "ds.lance")],
        capture_output=True,
        text=True,
        env={**os.environ, "LANCE_MEMORY_OBSERVE": "1"},
    )
    assert result.returncode == 0, result.stderr


_NATIVE_MEMORY_SNAPSHOT_BUILD = """
import ctypes
import sys

import lance
import pyarrow as pa
from lance.lance import register_lance_metrics_recorder, snapshot_lance_metrics
from lance.otel import set_memory_observation

assert register_lance_metrics_recorder()
dataset = lance.write_dataset(pa.table({"id": pa.array(range(256))}), sys.argv[1])
dataset.create_scalar_index("id", "BTREE")

points = snapshot_lance_metrics()
by_name = {}
for point in points:
    by_name.setdefault(point.name, []).append(point)

rss = by_name["lance_memory_rss_bytes"]
assert len(rss) == 1 and rss[0].value > 0, rss
peak = by_name["lance_memory_rss_peak_bytes"]
assert len(peak) == 1 and peak[0].value >= rss[0].value, peak
heap_available = hasattr(ctypes.CDLL(None), "mallinfo2")
heap_in_use = by_name.get("lance_memory_heap_in_use_bytes")
heap_free = by_name.get("lance_memory_heap_free_bytes")
if heap_available:
    assert len(heap_in_use) == 1 and heap_in_use[0].value >= 0, heap_in_use
    assert len(heap_free) == 1 and heap_free[0].value >= 0, heap_free
    heap_before = heap_in_use[0].value
else:
    assert heap_in_use is None, heap_in_use
    assert heap_free is None, heap_free

build = {"operation": "create_index", "index_type": "btree"}
builds = [
    point
    for point in by_name["lance_memory_operation_peak_bytes"]
    if point.attributes == build
]
assert len(builds) == 1, builds
build_peak = builds[0]
assert build_peak.count == 1, build_peak.count
assert build_peak.sum > 0, build_peak.sum
buckets = dict(build_peak.buckets)
assert "16777216" in buckets, buckets
assert buckets["+Inf"] == 1, buckets

stages = [
    point
    for point in by_name["lance_memory_stage_peak_bytes"]
    if point.attributes.get("operation") == "create_index"
    and point.attributes.get("index_type") == "btree"
]
assert stages, "expected at least one completed stage peak"
for stage in stages:
    assert "stage" in stage.attributes, stage.attributes
    assert stage.count > 0, stage.count
    assert dict(stage.buckets)["+Inf"] == stage.count, stage.buckets


def snapshot(name):
    return [point for point in snapshot_lance_metrics() if point.name == name]


def observed(name):
    # How many builds, or stages of builds, have reported a peak.
    points = snapshot(name)
    return sum(p.count for p in points if build.items() <= p.attributes.items())


def resident_bytes():
    with open("/proc/self/status") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise AssertionError("no VmRSS in /proc/self/status")


build_count = observed("lance_memory_operation_peak_bytes")
stage_count = observed("lance_memory_stage_peak_bytes")
# A call takes over from LANCE_MEMORY_OBSERVE=1.
set_memory_observation(False)
dataset.create_scalar_index("id", "BTREE")
assert observed("lance_memory_operation_peak_bytes") == build_count
assert observed("lance_memory_stage_peak_bytes") == stage_count
# While observation is off, a snapshot leaves the gauges as they were, even
# once the process has grown by 64 MiB.
(frozen,) = snapshot("lance_memory_rss_bytes")
if heap_available:
    (frozen_heap_in_use,) = snapshot("lance_memory_heap_in_use_bytes")
    (frozen_heap_free,) = snapshot("lance_memory_heap_free_bytes")
before = resident_bytes()
libc = ctypes.CDLL("libc.so.6" if heap_available else None)
libc.malloc.argtypes = [ctypes.c_size_t]
libc.malloc.restype = ctypes.c_void_p
libc.free.argtypes = [ctypes.c_void_p]
libc.free.restype = None
ballast = libc.malloc(64 << 20)
assert ballast, "libc malloc failed"
ctypes.memset(ballast, 0, 64 << 20)
assert resident_bytes() - before >= 48 << 20, "the ballast is not resident"
(current,) = snapshot("lance_memory_rss_bytes")
assert current.value == frozen.value, (current.value, frozen.value)
if heap_available:
    (current_heap_in_use,) = snapshot("lance_memory_heap_in_use_bytes")
    assert current_heap_in_use.value == frozen_heap_in_use.value
    (current_heap_free,) = snapshot("lance_memory_heap_free_bytes")
    assert current_heap_free.value == frozen_heap_free.value
else:
    assert not snapshot("lance_memory_heap_in_use_bytes")
    assert not snapshot("lance_memory_heap_free_bytes")
# Switched back on, the gauges follow the process again. The live ballast
# raises glibc's in-use bytes, including its mmap-backed allocation.
set_memory_observation(True)
(current,) = snapshot("lance_memory_rss_bytes")
assert current.value >= before + (48 << 20), (current.value, before)
if heap_available:
    (current_heap_in_use,) = snapshot("lance_memory_heap_in_use_bytes")
    assert current_heap_in_use.value >= heap_before + (48 << 20), (
        current_heap_in_use.value,
        heap_before,
    )
else:
    assert not snapshot("lance_memory_heap_in_use_bytes")
    assert not snapshot("lance_memory_heap_free_bytes")
dataset.create_scalar_index("id", "BTREE")
assert observed("lance_memory_operation_peak_bytes") == build_count + 1
assert observed("lance_memory_stage_peak_bytes") > stage_count
libc.free(ballast)
"""


@pytest.mark.skipif(
    sys.platform != "linux", reason="process memory is only read on Linux"
)
def test_native_snapshot_reports_memory_while_observed(tmp_path):
    # This exercises the recorder and snapshot directly, without the optional
    # OpenTelemetry SDK used by the export test above, and then switches
    # observation from code.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _NATIVE_MEMORY_SNAPSHOT_BUILD,
            str(tmp_path / "ds.lance"),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "LANCE_MEMORY_OBSERVE": "1"},
    )
    assert result.returncode == 0, result.stderr


_UNOBSERVED_HEAP_SNAPSHOT = """
from lance.lance import register_lance_metrics_recorder, snapshot_lance_metrics

assert register_lance_metrics_recorder()
heap = [
    point
    for point in snapshot_lance_metrics()
    if point.name.startswith("lance_memory_heap_")
]
assert not heap, heap
"""


def test_native_snapshot_omits_heap_while_unobserved():
    env = {k: v for k, v in os.environ.items() if k != "LANCE_MEMORY_OBSERVE"}
    result = subprocess.run(
        [sys.executable, "-c", _UNOBSERVED_HEAP_SNAPSHOT],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


_SNAPSHOTS_PER_COLLECTION = """
import lance.otel as otel
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

snapshots = 0
heap_refreshes = 0
failures = 0
name = "lance_object_store_request_duration_seconds"


class Point:
    attributes = {}
    value = None

    def __init__(self, count):
        self.name = name
        self.count = count
        self.sum = float(count)
        self.buckets = [("+Inf", count)]


def growing_snapshot(refresh_heap=True):
    # Requests keep finishing, so every snapshot differs from the one before.
    global snapshots, heap_refreshes, failures
    if failures:
        failures -= 1
        raise RuntimeError("snapshot failed")
    snapshots += 1
    heap_refreshes += int(refresh_heap)
    return [Point(snapshots)]


def collect():
    metrics = {}
    for resource_metrics in reader.get_metrics_data().resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                (point,) = metric.data.data_points
                metrics[metric.name] = point.value
    return [metrics.get(f"{name}_{field}") for field in ("bucket", "count", "sum")]


otel.snapshot_lance_metrics = growing_snapshot
# The catalog has no fixed order. Put this histogram first.
catalog = otel.lance_metrics_catalog
otel.lance_metrics_catalog = lambda: sorted(catalog(), key=lambda d: d.name != name)
reader = InMemoryMetricReader()
other_reader = InMemoryMetricReader()
provider = MeterProvider(metric_readers=[reader, other_reader])
assert otel.instrument_lance_metrics(provider)
first = collect()
assert first == [1, 1, 1], first
assert collect() == [2, 2, 2]
other_reader.get_metrics_data()
assert collect() == [4, 4, 4]
failures = 1
assert collect() == [None, 5, 5]
assert collect() == [6, 6, 6]
assert snapshots == heap_refreshes == 6, (snapshots, heap_refreshes)
"""


def test_otel_collection_reads_one_snapshot():
    pytest.importorskip("opentelemetry.sdk.metrics")
    result = subprocess.run(
        [sys.executable, "-c", _SNAPSHOTS_PER_COLLECTION],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


_OBSERVED_SCAN = """
import sys

import lance
import pyarrow as pa
from lance.lance import register_lance_metrics_recorder, snapshot_lance_metrics
from lance.otel import set_memory_observation

if sys.argv[2] == "call":
    set_memory_observation(True)
assert register_lance_metrics_recorder()
dataset = lance.write_dataset(pa.table({"id": pa.array(range(256))}), sys.argv[1])
assert dataset.to_table().num_rows == 256

components = {
    point.attributes["component"]: point.value
    for point in snapshot_lance_metrics()
    if point.name == "lance_memory_component_bytes"
}
# The scan has finished, so its schedulers and pools may hold nothing by now.
assert {"io_scheduler", "datafusion_pool"} <= components.keys(), components
assert all(value >= 0 for value in components.values()), components
"""


@pytest.mark.parametrize("switch", ["variable", "call"])
def test_native_snapshot_reports_components_while_observed(tmp_path, switch):
    # The component gauges come from Lance's own accounting rather than /proc,
    # so unlike the process gauges they are checked on every platform.
    env = {k: v for k, v in os.environ.items() if k != "LANCE_MEMORY_OBSERVE"}
    if switch == "variable":
        env["LANCE_MEMORY_OBSERVE"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _OBSERVED_SCAN, str(tmp_path / "ds.lance"), switch],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, result.stderr


_INVALID_SWITCH = """
import sys

import lance
import pyarrow as pa
from lance.otel import set_memory_observation

invalid = 'LANCE_MEMORY_OBSERVE="maybe" is invalid'
dataset = lance.dataset(sys.argv[1])
try:
    dataset.create_scalar_index("id", "BTREE")
except ValueError as error:
    assert invalid in str(error), error
else:
    raise AssertionError("the build ignored an invalid LANCE_MEMORY_OBSERVE")
try:
    lance.write_dataset(
        pa.table({"id": pa.array(range(4))}), sys.argv[1], mode="append"
    )
except OSError as error:
    assert invalid in str(error), error
else:
    raise AssertionError("the write ignored an invalid LANCE_MEMORY_OBSERVE")

# A call takes over from the invalid variable, whichever way it switches.
for enabled in (True, False):
    set_memory_observation(enabled)
    dataset.create_scalar_index("id", "BTREE")
    lance.write_dataset(
        pa.table({"id": pa.array(range(4))}), sys.argv[1], mode="append"
    )
"""


def test_invalid_memory_switch_fails_observed_operations(tmp_path):
    # LANCE_MEMORY_OBSERVE is read once per process, so the failures are
    # exercised in a child, which finds the dataset this process wrote.
    # Invalid values are rejected before the Linux-only observation support
    # is checked, until a call takes over.
    uri = str(tmp_path / "ds.lance")
    lance.write_dataset(pa.table({"id": pa.array(range(16))}), uri)
    result = subprocess.run(
        [sys.executable, "-c", _INVALID_SWITCH, uri],
        capture_output=True,
        text=True,
        env={**os.environ, "LANCE_MEMORY_OBSERVE": "maybe"},
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_empty_before_install_is_safe():
    # snapshot is callable regardless of installation state and never raises.
    from lance.lance import snapshot_lance_metrics

    assert isinstance(snapshot_lance_metrics(), list)


def test_instrument_warns_when_recorder_unavailable(monkeypatch):
    # A foreign `metrics` recorder already installed -> register returns False;
    # instrument_lance_metrics must warn and return False without instrumenting.
    pytest.importorskip("opentelemetry.sdk.metrics")
    import lance.otel as otel
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    monkeypatch.setattr(otel, "register_lance_metrics_recorder", lambda: False)

    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    with pytest.warns(UserWarning, match="recorder"):
        assert otel.instrument_lance_metrics(provider) is False
