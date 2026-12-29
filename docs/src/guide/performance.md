# Lance Performance Guide

This guide provides tips and tricks for optimizing the performance of your Lance applications.

## Logging

Lance emits log messages through the `log` crate and structured events through the `tracing` crate.
Rust applications configure their own logger and tracing subscriber, including filtering and output
destinations; the Rust library does not install either globally. See the
[log](https://docs.rs/log/latest/log/) and [tracing](https://docs.rs/tracing/latest/tracing/) docs.
The Python and Java clients configure a default logger that logs to stderr.

The Python/Java logger can be configured with several environment variables:

- `LANCE_LOG`: Controls log filtering based on log level and target. See the [env_logger](https://docs.rs/env_logger/latest/env_logger/) docs for more details. The `LANCE_LOG` environment variable replaces the `RUST_LOG` environment variable.
- `LANCE_TRACING`: Controls tracing filtering based on log level. Key tracing events described below are emitted at
  the `info` level. However, additional spans and events are available at the `debug` level which may be useful for
  debugging performance issues. The default tracing level is `info`.
- `LANCE_LOG_STYLE`: Controls whether colors are used in the log messages. Valid values are `auto`, `always`, `never`.
- `LANCE_LOG_TS_PRECISION`: The precision of the timestamp in the log messages. Valid values are `ns`, `us`, `ms`, `s`.
- `LANCE_LOG_FILE`: Redirects Rust log messages to the specified file path instead of stderr. When set, Lance will create the file and any necessary parent directories. If the file cannot be created (e.g., due to permission issues), Lance will fall back to logging to stderr.

## Trace Events

Lance uses tracing to log events. If you are running `pylance` then these events will be emitted
as log messages. For Rust connections you can use the `tracing` crate to capture these events.

Rust tracing targets are listed below. In `pylance` logs, trace events are emitted under a
`lance::events::` prefix so they can be filtered separately from normal log records. For example,
`LANCE_LOG="warn,lance::events::object_store::throttle=info"` shows storage throttling events
without enabling other Lance event logs.

### File Audit

File audit events are emitted when significant files are created or deleted.

| Event               | Parameter | Description                                                                |
| ------------------- | --------- | -------------------------------------------------------------------------- |
| `lance::file_audit` | `mode`    | The mode of I/O operation (create, delete, delete_unverified)              |
| `lance::file_audit` | `type`    | The type of file affected (manifest, data file, index file, deletion file) |

### Dataset Events

Dataset events are emitted when datasets are loaded, written, committed, deleted, compacted, or cleaned.

| Event                   | Parameter   | Description                                                               |
| ----------------------- | ----------- | ------------------------------------------------------------------------- |
| `lance::dataset_events` | `event`     | The dataset event type (loading, writing, committed, deleting, and others) |
| `lance::dataset_events` | `uri`       | The dataset URI                                                           |
| `lance::dataset_events` | `mode`      | The write mode                                                            |
| `lance::dataset_events` | `operation` | The committed transaction operation                                       |
| `lance::dataset_events` | `predicate` | The delete predicate                                                      |
| `lance::dataset_events` | `columns`   | The removed columns                                                       |

### Object Store Throttle Events

Object store throttle events are emitted when Lance observes cloud storage throttle responses and
reduces or retries request rates.

| Event                            | Parameter       | Description                              |
| -------------------------------- | --------------- | ---------------------------------------- |
| `lance::object_store::throttle`  | `previous_rate` | The request rate before AIMD adjustment  |
| `lance::object_store::throttle`  | `new_rate`      | The request rate after AIMD adjustment   |
| `lance::object_store::throttle`  | `attempt`       | The retry attempt for retry debug events |
| `lance::object_store::throttle`  | `error`         | The underlying object store throttle error      |

### I/O Events

I/O events are emitted when significant I/O operations are performed, particularly
those related to indices. These events are NOT emitted when the index is loaded from
the in-memory cache. Correct cache utilization is important for performance and these
events are intended to help you debug cache usage.

BTree indices emit a `load_scalar_part` event for every page they load, so those events are at
the `debug` level. To see them in `pylance`, set `LANCE_TRACING=debug` and
`LANCE_LOG="warn,lance::events::io_events=debug"`.

| Event              | Parameter | Description                                                                                          |
| ------------------ | --------- | ---------------------------------------------------------------------------------------------------- |
| `lance::io_events` | `type`    | The type of I/O operation (open_scalar_index, open_vector_index, load_vector_part, load_scalar_part) |

### Execution Events

Execution events are emitted when an execution plan is run. These events are useful for
debugging query performance.

| Event              | Parameter           | Description                                                    |
| ------------------ | ------------------- | -------------------------------------------------------------- |
| `lance::execution` | `type`              | The type of execution event (plan_run is the only type today)  |
| `lance::execution` | `output_rows`       | The number of rows in the output of the plan                   |
| `lance::execution` | `iops`              | The number of I/O operations performed by the plan             |
| `lance::execution` | `bytes_read`        | The number of bytes read by the plan                           |
| `lance::execution` | `indices_loaded`    | The number of indices loaded by the plan                       |
| `lance::execution` | `parts_loaded`      | The number of index partitions loaded by the plan              |
| `lance::execution` | `index_comparisons` | The number of comparisons performed inside the various indices |
| `lance::execution` | `peak_reserved_bytes` | The most bytes the plan's operators held reserved at once in DataFusion's memory pool: sort, aggregation and join buffers, batches queued for repartitioning, and the merge headroom of a sort that may spill. Lance's own read buffers are not included |

### Memory Events

Memory events are emitted while memory observation is on, which works on Linux only; [Observability](observability.md#memory-metrics) describes how `LANCE_MEMORY_OBSERVE` or a call switches it on, and the index builds, maintenance operations and writes it observes. Every stage of an observed operation emits an event when it starts and another when it completes, and so does the whole operation; an operation that commits, such as `create_index` or compaction, completes only after its commit. All events of one operation carry its `operation_id`, unique within the process, and the `pid` of the process, which together tell apart operations that run at the same time. Ids start from a random value in every process, so a process that restarts with the same pid, as in a container, does not repeat them. A start without a completion marks work that failed, was cancelled, or was still running when the process died, for example because it exceeded its memory limit. For most scalar indices the `load_data` stage completes before the index is sorted or trained, so a build that dies in that work leaves only the start of the build itself open. A MemWAL flush is one operation per attempt, so a retried flush starts again with a new `operation_id`, while a `merge_insert`, update or delete is one operation over all its attempts, so its retry reports the `execute` and `commit` stages again under the same `operation_id`. A field without a value, such as the cgroup fields of a process outside a memory cgroup, is left out. In `pylance`, `LANCE_MEMORY_OBSERVE=1 LANCE_LOG="warn,lance::events::memory=info"` logs these events and no other Lance events. Peaks are lower bounds and cover the whole process, like the memory metrics.

| Event           | Parameter            | Description                                                                                        |
| --------------- | -------------------- | -------------------------------------------------------------------------------------------------- |
| `lance::memory` | `event`              | The event type (operation_start, operation_complete, stage_start, stage_complete)                  |
| `lance::memory` | `pid`                | The id of the process that emitted the event                                                       |
| `lance::memory` | `operation_id`       | An id unique within the process, shared by every event of one operation                            |
| `lance::memory` | `operation`          | The observed operation (create_index, compaction, optimize_indices, mem_wal_flush, write, merge_insert, update, delete) |
| `lance::memory` | `index_type`         | The lowercase type of the index being built (btree, inverted, ivf_pq, ...), on index builds only   |
| `lance::memory` | `stage`              | The stage of the operation, on stage events                                                        |
| `lance::memory` | `peak_bytes`         | The peak resident set size of the process while the stage or operation ran, on completion events   |
| `lance::memory` | `rss_bytes`          | The resident set size of the process when the event was emitted                                    |
| `lance::memory` | `cgroup_bytes`       | The memory charged to the cgroup that sets the tightest limit on the process, or to its own cgroup |
| `lance::memory` | `cgroup_limit_bytes` | The tightest memory limit over the process's cgroup and its ancestors, when one is set             |

## Threading Model

Lance is designed to be thread-safe and performant. Lance APIs can be called concurrently unless
explicitly stated otherwise. Users may create multiple tables and share tables between threads.
Operations may run in parallel on the same table, but some operations may lead to conflicts. For
details see [conflict resolution](../format/table/transaction.md/#conflict-resolution).

Tune storage request concurrency separately from the compute thread pool. An object store's default
I/O parallelism is 8 for local storage and 64 for cloud storage. To change it, set
`LANCE_IO_THREADS` to a positive integer before opening the dataset. Each store reads the
environment at construction; an explicit Rust `StorageParams::io_parallelism` takes precedence.
This setting controls how many I/O requests operations can issue in parallel, not how many OS
threads Lance creates. When increasing concurrency, you may also need to increase `io_buffer_size`.

The compute thread pool is used for performing computations on data. The number of threads in the
compute thread pool is determined by the number of cores on the machine: it is the number of logical
CPUs minus a reservation for I/O and control tasks, with a minimum of 1. The reservation defaults to
a quarter of the logical CPUs, rounded down and capped at 2, so a 4-CPU machine gets 3 compute threads
and a machine with 8 or more CPUs gets `num_cpus - 2`. The reservation can be set with the
`LANCE_IO_CORE_RESERVATION` environment variable (`0` reserves nothing). Machines with 3 or fewer
CPUs reserve nothing by default; small deployments that want dedicated I/O headroom can set
`LANCE_IO_CORE_RESERVATION=1`, which holds one core back from the compute pool (a 3-CPU machine then
gets 2 compute threads). The number of threads in the compute thread pool can be overridden by
setting the `LANCE_CPU_THREADS` environment variable.
This is commonly done when running multiple Lance processes on the same machine (e.g when working with
tools like Ray). Keep in mind that decoding data is a compute intensive operation, even if a workload
seems I/O bound (like scanning a table) it may still need quite a few compute threads to achieve peak
performance.

## Memory Requirements

Lance is designed to be memory efficient. Operations should stream data from disk and not require
loading the entire dataset into memory. However, there are a few components of Lance that can use
a lot of memory.

### Metadata Cache

Lance uses a metadata cache to speed up operations. This cache holds various pieces of metadata such
as file metadata, dataset manifests, etc. This cache is an LRU cache that is sized by bytes. The default
size is 1 GiB.

The metadata cache is not shared between tables by default. For best performance you should create a
single table and share it across your application. Alternatively, you can create a single session
and specify it when you open tables.

Keys are often a composite of multiple fields and all keys are scoped to the dataset URI. The following items are stored in the metadata cache:

| Item              | Key                                              | What is stored                      |
| ----------------- | ------------------------------------------------ | ----------------------------------- |
| Dataset Manifests | Dataset URI, version, and etag                   | The manifest for the dataset        |
| Transactions      | Dataset URI, version                             | The transaction for the dataset     |
| Deletion Files    | Dataset URI, fragment_id, version, id, file_type | The deletion vector for a frag      |
| Row Id Mask       | Dataset URI, version                             | The row id sequence for the dataset |
| Row Id Index      | Dataset URI, version                             | The row id index for the dataset    |
| Row Id Sequence   | Dataset URI, fragment_id, row_id_meta            | The row id sequence for a fragment  |
| Index Metadata    | Dataset URI, version                             | The index metadata for the dataset  |
| Index Details¹    | Dataset URI, index uuid                          | The index details for an index      |
| File Global Meta  | Dataset URI, file path                           | The global metadata for a file      |
| File Column Meta  | Dataset URI, file path, column index             | The search cache for a column       |

Notes:

1. This is only stored for very old indexes which don't store their details in the manifest.

### Index Cache

Lance uses an index cache to speed up queries. This caches vector and scalar indices in memory. The
max size of this cache can be configured when creating a `LanceDataset` using the `index_cache_size_bytes`
parameter. This cache is an LRU cached that is sized by bytes. The default size is 6 GiB.
Use `dataset.session().cache_diagnostics()` to inspect the index and metadata caches separately.
`dataset.session().size_bytes()` remains available for the session's deep-size estimate.

The index cache is not shared between tables. For best performance you should create a single table and
share it across your application.

A session's cache capacities can be changed after construction with
`session.set_index_cache_capacity(...)` and `session.set_metadata_cache_capacity(...)`. Shrinking a
capacity evicts entries as needed, so an application that manages several sessions can bound their
combined memory usage without dropping or recreating them.

**Note**: `index_cache_size` (specified in entries) was deprecated since version 0.30.0. Use
`index_cache_size_bytes` (specified in bytes) for new code.

### Diagnosing Cache Behavior

Session cache diagnostics are available without configuring OpenTelemetry. Python returns a nested
dictionary for both cache tiers:

```python
diagnostics = dataset.session().cache_diagnostics()
index = diagnostics["index"]
metadata = diagnostics["metadata"]

print(index["activity"]["hits"], index["activity"]["misses"])
print(index["backend"]["size_bytes"], index["backend"]["capacity_bytes"])
print(metadata["utilization"])
```

Java provides the same complete snapshot through `Session.getCacheDiagnostics()`, and Rust through
`Session::cache_diagnostics()`. Request a refreshed snapshot only when current Moka occupancy matters:
`cache_diagnostics(refresh=True)` in Python, `getCacheDiagnostics(true)` in Java, or
`cache_diagnostics_with_mode(CacheSnapshotMode::Refreshed)` in Rust. Refresh asks the backend to run
maintenance and still samples fields independently while concurrent work continues.

Request per-type detail only when you need to identify which cache contents cause the activity or
occupancy. This scans resident records in the built-in backends, so its cost grows with the number of
entries:

```python
detailed = dataset.session().cache_diagnostics(by_type=True)
for type_name, activity in detailed["index"]["by_type"]["activity"].items():
    print(type_name, activity["hits"], activity["misses"])

occupancy = detailed["index"]["by_type"]["occupancy"]
if occupancy is not None:
    for type_name, resident in occupancy["types"].items():
        print(type_name, resident["num_entries"], resident["size_bytes"])
```

Java passes `CacheDiagnosticsOptions.builder().byType(true).build()` to
`getCacheDiagnostics`, and Rust uses
`cache_diagnostics_by_type(CacheSnapshotMode::Approximate)`. Adding refresh requests backend
maintenance before the scan. Ordinary diagnostics do not scan entries and omit `by_type`.

Activity is grouped by stable cache-key identity, so two logical key types remain distinct even when
they store the same Rust value type. Each logical cache retains at most 64 activity names and combines
later names into `other`. OpenTelemetry also bounds exported type names process-wide and reports
overflow through `lance_cache_type_overflow_total`. After operations finish, per-type activity rows sum
to the aggregate activity. During concurrent work, the independently sampled fields may temporarily
differ.

Per-type occupancy uses the backend's recorded entry weight. Entries written directly through the old
backend interface appear in the explicit untagged totals. A custom backend reports occupancy as
unavailable unless it implements tagged enumeration. The scan remains approximate while entries are
inserted, replaced, or removed.

Compare snapshots around the same operation when diagnosing a workload:

- A cold run normally increases `misses`, `loads_started`, and `loads_succeeded`. A warm repeat should
  increase `hits` while executed-load counters stay stable.
- For explicit prewarming, compare `activity.warm.attempts` with `activity.warm.hits` and
  `activity.warm.loads_started`. The warm load counters include direct cache insertions as well as
  loader executions; `load_bytes` uses cache-accounted value size. `loads_succeeded` means a value
  was submitted, not that the backend admitted or retained it. Warm counters cover operations made
  through prewarm-origin handles, including MemWAL and index prewarm paths.
- A high `load_success_duration_ns` delta identifies time spent in expensive loaders. Divide the delta
  by the `loads_succeeded` delta for an average across that interval, or use the exported loader-duration
  histogram for a distribution.
- Growth in `size_removals` and `size_removed_bytes` together with repeated loads indicates capacity or
  admission pressure. Built-in policy callbacks can combine a resident victim with a candidate that was
  never admitted, so `resident_evictions` and `admissions` remain absent when the backend cannot prove
  those outcomes. Quick reports size removals by default. Standard Moka reports these fields as
  unsupported unless size-removal collection is enabled with
  `moka://?capacity=<bytes>&size_removal_metrics=true` or
  `MokaCacheBackend::builder(capacity).with_size_removal_metrics().build()`. The opt-in listener
  adds work to cache removals and replacements.
- A zero-capacity cache reports `enabled=False` and no utilization. Depending on the backend path,
  `disabled_write_rejections` or `disabled_bypasses` explains why loaded values were not retained.
  Low utilization can also accompany an entry that is too large for policy admission.
- Compare the index and metadata snapshots before changing either budget. Index-heavy queries and
  repeated dataset opens stress different tiers, and one healthy tier does not compensate for churn in
  the other.

Activity belongs to a logical wrapper and is shared by its clones and child namespaces. Backend fields
belong to a physical pool. Equal non-null `pool_id` values identify the same process-local pool, so its
occupancy should be counted once. The counters are lifetime values and do not reset when a cache is
cleared. Snapshot fields are approximate and can change concurrently.

A hit means the caller's loader was skipped. With concurrent requests, this includes callers that shared
another request's successful load as well as callers that found an already-resident entry. Neither
standard Moka nor Quick can always distinguish those cases, so `coalesced_loads` is absent for both
built-in backends and neither emits `lance_cache_coalesced_loads_total`. Query execution statistics
cover cache observations made by that query; session diagnostics also cover metadata access, backend
writes, loaders, and activity from other operations sharing the session.

Metrics exporters also publish `lance_cache_warm_attempts_total`, `lance_cache_warm_hits_total`,
`lance_cache_warm_loads_total` (labelled by outcome), `lance_cache_warm_load_bytes_total`, and
`lance_cache_warm_errors_total`. Each carries a bounded `type` label; sum over it for aggregate
activity. The warm counters do not reset when a cache is cleared.

`size_bytes`, `capacity_bytes`, write bytes, and removal bytes are cache-policy weights. They include key
accounting and can count a shared allocation for each entry that references it. They are different from
the deep-size estimate returned by `Session.size_bytes()` and from process RSS. Cache fullness by itself
is therefore weak evidence: a full cache serving warm hits can be healthy, while a partly empty cache can
repeatedly reject an oversized entry. Use hit/miss deltas, loader time, and removal churn with occupancy.

### Scanning Data

Searches (e.g. vector search, full text search) do not use a lot of memory to hold data because they don't
typically return a lot of data. However, scanning data can use a lot of memory. Scanning is a streaming
operation but we need enough memory to hold the data that we are scanning. The amount of memory needed is
largely determined by the `io_buffer_size` and the `batch_size` variables.

A scheduler sizes its default read-ahead budget independently of the I/O thread count. On Linux, the default
is 1/32 of the process's finite cgroup memory limit, between 32 MiB and 2 GiB. When the limit is unavailable,
the default is 256 MiB. New schedulers reuse the last limit observation for up to one second. An existing
scheduler keeps the budget it received at construction. Concurrent schedulers each receive a budget. Use `io_buffer_size` or
`LANCE_DEFAULT_IO_BUFFER_SIZE` to set a scan's read-ahead budget explicitly.

Scans will also decode data (and run any filtering or compute) in parallel on CPU threads. The amount of data
decoded at any one time is determined by the `batch_size` and the size of your rows. Each CPU thread will
need enough memory to hold one batch. Once batches are delivered to your application, they are no longer tracked
by Lance and so if memory is a concern then you should also be careful not to accumulate memory in your own
application (e.g. by running `to_table` or otherwise collecting all batches in memory.)

#### Large allocations and transparent huge pages

Decoding allocates a fresh output buffer for every batch, and large columns (long strings, JSON documents,
vectors) fill gigabytes of such buffers per scan. With the default glibc allocator every 4 KiB page of those
buffers is faulted in on first touch, and on a scan that produces several gigabytes of Arrow data the page
faults can cost as much CPU as the decoding itself (one profile of an 11 GB string scan showed 5.4 million
page faults and about half of the CPU time in the kernel memory manager).

On Linux with transparent huge pages in `madvise` mode (the default on most distributions, see
`/sys/kernel/mm/transparent_hugepage/enabled`) you can let glibc back large allocations with 2 MiB pages:

```shell
GLIBC_TUNABLES=glibc.malloc.hugetlb=1 python scan.py
```

On the same 11 GB scan this cut page faults by 9x and the scan time by 2-3.5x, both for 2.0 files and for
compressed 2.2 files, and it made a full-table rewrite to 2.2 about 1.5x faster. Takes of a few rows are not
affected.

The setting is opt-in because its effect depends on the host. Huge pages are managed in 2 MiB units, so
check the resident set against your memory limits. When free memory is fragmented and
`/sys/kernel/mm/transparent_hugepage/defrag` is `madvise`, the kernel may compact memory synchronously on
first touch: one 256 MiB allocation measured 0.09 s without the tunable and 1.2 s with it on a long-running
host. Measure scan latency and memory on the deployment host before enabling it.

The default `batch_size` is 8192 rows. When you are working with mostly scalar data you want to keep batches
around 1MB and so the amount of memory needed by the compute threads is fairly small. However, when working with
large data you may need to turn down the `batch_size` to keep memory usage under control. For example, when
working with 1024-dimensional vector embeddings (e.g. 32-bit floats) then 8192 rows would be 32MB of data. If you
spread that across 16 CPU threads then you would need 512MB of compute memory per scan. You might find working
with 1024 rows per batch is more appropriate.

#### Tuning remote scans

An ordered dataset scan still overlaps I/O from multiple fragments. `scan_in_order=True` controls the order in
which batches are returned; it does not make fragment reads sequential. This is why a dataset scan can issue
more concurrent requests than scanning one fragment directly. The following controls tune different parts of
the scan:

* `fragment_readahead` limits how many fragments may have reads scheduled concurrently. Set it to `1` to match
  the fragment-level I/O pattern, then increase it if the storage connection has spare bandwidth.
  By default, an indexed scan can read more fragments ahead when their projected columns fit within the
  byte budget. The estimate uses physical row counts and includes columns needed to recheck the filter.
  Scans with unknown row counts or variable-width fields use the budget-based fallback. An explicit
  `fragment_readahead` takes precedence over `LANCE_DEFAULT_FRAGMENT_READAHEAD`; either overrides automatic
  window selection.
* `LANCE_IO_THREADS` sets the storage parallelism used by a scan. Separate scans do not share a
  process-wide request budget through this setting. The cloud default of 64 can be too aggressive
  across regions or over the public internet.
* `io_buffer_size` limits buffered I/O bytes and applies backpressure when decoding falls behind.
* `batch_readahead` limits concurrent batch decoding. It does not control the size of storage range requests.
  An ordered scan also reads the columns it fetches after the filter this many batches at a time, and at least 4.
  The default follows the number of CPU cores, so such reads hold more memory on larger machines, even if you
  configure nothing. If they use too much, lower `batch_readahead` or `batch_size`, or set `read_memory_limit` on the
  session. On a machine with few cores, raise `batch_readahead` if such reads from object storage are slow.

For a bandwidth-constrained remote connection, start with conservative settings and tune upward:

```shell
LANCE_IO_THREADS=8 python scan.py
```

```python
scanner = dataset.scanner(
    fragment_readahead=1,
    batch_readahead=2,
    io_buffer_size=64 * 1024 * 1024,
)
for batch in scanner.to_batches():
    process(batch)
```

Lance reads encoded pages from storage, so reducing `batch_size` changes the returned and decoded batch sizes
but may not reduce the initial range request. The first batch can require loading one encoded page for each
selected column.

In summary, scans could use up to `(2 * io_buffer_size) + (batch_size * num_compute_threads)` bytes of memory.
Keep in mind that `io_buffer_size` is a soft limit (e.g. we cannot read less than one page at a time right now)
and so it is not necessarily a bug if you see memory usage exceed this limit by a small margin.

### Cloud Store Throttling

Cloud object stores (S3, GCS, Azure) are automatically wrapped with an AIMD (Additive Increase / Multiplicative
Decrease) rate limiter. When the store returns throttle errors (HTTP 429/503), the request rate decreases
multiplicatively. During sustained success, the rate increases additively. This applies to all operations
(reads, writes, deletes, lists) and replaces the old `LANCE_PROCESS_IO_THREADS_LIMIT` process-wide cap.

Local and in-memory stores are **not** throttled.

Tune each AIMD controller independently using `lance_aimd_<category>_<setting>` or its
uppercase environment variable. The categories are `read` (GET and HEAD), `write`,
`delete`, and `list`. Lance resolves each controller setting in this order.

1. Category storage option, for example `lance_aimd_read_max_rate`.
2. Category environment variable, for example `LANCE_AIMD_READ_MAX_RATE`.
3. Generic storage option, for example `lance_aimd_max_rate`.
4. Generic environment variable, for example `LANCE_AIMD_MAX_RATE`.
5. Category default.

| Controller setting | Generic storage option          | Generic environment variable    | Default |
| ------------------ | ------------------------------- | ------------------------------- | ------- |
| Initial rate       | `lance_aimd_initial_rate`       | `LANCE_AIMD_INITIAL_RATE`       | 2000 (5000 for native S3 Express reads) |
| Min rate           | `lance_aimd_min_rate`           | `LANCE_AIMD_MIN_RATE`           | 1       |
| Max rate           | `lance_aimd_max_rate`           | `LANCE_AIMD_MAX_RATE`           | 10000 (20000 for native S3 and S3 Express reads) |
| Decrease factor    | `lance_aimd_decrease_factor`    | `LANCE_AIMD_DECREASE_FACTOR`    | 0.5     |
| Additive increment | `lance_aimd_additive_increment` | `LANCE_AIMD_ADDITIVE_INCREMENT` | 300 (600 for native S3 reads; 2000 for native S3 Express reads) |

Burst capacity and retry settings are shared across categories. Each takes its
generic storage option first, then its uppercase environment variable, then its default.

| Shared setting       | Storage option              | Environment variable       | Default |
| -------------------- | --------------------------- | -------------------------- | ------- |
| Burst capacity       | `lance_aimd_burst_capacity` | `LANCE_AIMD_BURST_CAPACITY` | 100 (250 for native S3 Express reads) |
| Max retries          | `lance_aimd_max_retries`    | `LANCE_AIMD_MAX_RETRIES`    | 3       |
| Min backoff (ms)     | `lance_aimd_min_backoff_ms` | `LANCE_AIMD_MIN_BACKOFF_MS` | 100     |
| Max backoff (ms)     | `lance_aimd_max_backoff_ms` | `LANCE_AIMD_MAX_BACKOFF_MS` | 300     |
| Backoff multiplier | `lance_aimd_backoff_multiplier` | `LANCE_AIMD_BACKOFF_MULTIPLIER` | 1.0 |

The default multiplier of `1.0` samples each retry delay uniformly between the
minimum and maximum. A multiplier greater than `1.0` grows the upper bound as
`min(max_backoff_ms, min_backoff_ms * multiplier^attempt)`, where the first retry
has attempt `0`. The delay is sampled between the minimum and that upper bound.
For example, a minimum of 100 ms and multiplier of 2 give upper bounds of 100,
200, 400 ms and so on, up to the configured maximum. A zero minimum keeps
exponential backoff at zero. The multiplier must be finite and at least `1.0`.

```python
dataset = lance.dataset(
    "az://my-container/my-dataset.lance",
    storage_options={
        "lance_aimd_min_backoff_ms": "100",
        "lance_aimd_max_backoff_ms": "10000",
        "lance_aimd_backoff_multiplier": "2.0",
    },
)
```

Rates are in requests per second. The controller adds the increment after each
one-second success window. Setting the max rate to `0` removes the client-side
ceiling while leaving AIMD feedback active. Cloud stores with the same bucket
and store parameters share each category's budget within a process.

For GET and HEAD on general purpose buckets using the built-in S3 client and
the default AWS endpoint, the read rate grows by 600 requests/s per successful
window, up to 20,000 requests/s.

For GET and HEAD on S3 Express One Zone directory buckets using the built-in S3
client and the default AWS endpoint, the read burst capacity defaults to 250
and the read rate starts at 5,000 requests/s, growing by 2,000 requests/s per
successful one-second window up to 20,000 requests/s. Write, delete, and list
operations keep the conservative defaults (burst capacity 100, initial rate
2,000, increment 300, max rate 10,000). Setting `lance_aimd_burst_capacity` (or
`LANCE_AIMD_BURST_CAPACITY`) overrides burst capacity for all four categories.
To restore the previous S3 Express read settings, set
`lance_aimd_burst_capacity=100`, `lance_aimd_read_initial_rate=2000`,
`lance_aimd_read_additive_increment=300`, and `lance_aimd_read_max_rate=10000`.
Custom endpoints, OpenDAL, GCS, and Azure use the general defaults of 100
burst, 2,000 initial, 300 increment, and 10,000 requests/s max rate.

AWS reports at least 11,000 GET/HEAD requests/s per partitioned prefix on
general purpose buckets and up to 200,000 GET/HEAD requests/s per S3 Express
One Zone directory bucket. Each process has its own controller for a given
bucket and store configuration (and distinct store options create separate
controllers), so multiple processes or store configurations sharing a bucket
can exceed a single controller's ceiling. To use the previous general-purpose
S3 read settings, set `lance_aimd_read_additive_increment=300` and
`lance_aimd_read_max_rate=11000` in the storage options. Read AIMD observes
outcomes after native SDK retries at one-second window boundaries, so SDK
retries can issue additional HTTP attempts under the same READ permit.
See [the AWS S3 announcement](https://aws.amazon.com/about-aws/whats-new/2026/11/amazon-s3-increases-read-request-rate/).

## Fragment Sizing

A Lance table is a collection of fragments tracked by a manifest. How you size those fragments
trades off two classes of work:

- **Manifest-level operations** scale with the *number* of fragments. Every dataset mutation
  (appends, metadata updates, schema changes, compactions, etc.) rewrites the manifest, so a
  larger fragment list makes every write slower. Reads pay a similar cost up front: opening a
  dataset, listing fragments, planning a scan, and resolving transaction conflicts at the
  dataset level all walk the manifest.
- **Fragment-level operations** scale with the *size* of a fragment. These include scans
  against a matching fragment, compaction, updates, deletes, and `merge_insert`. Conflict
  detection for these operations is also done at the fragment level.

Fewer, larger fragments make manifest-level operations cheap but make each fragment-level
operation heavier and increase the chance of conflicts when many writers target the same
fragment. More, smaller fragments do the reverse.

Practical guidance:

- The default of 1M rows per fragment works well up to ~1B rows. Past that, bumping toward
  ~100M rows per fragment is reasonable, though fragment-count limits are rarely the bottleneck
  in practice.
- Tens of thousands of fragments per table is generally fine.
- Keep individual fragments well under object-store object-size limits (S3 caps at 5 TB, and
  stores tend to misbehave well before that). 10 GB–100 GB per fragment is a reasonable upper
  range; 1 TB is a hard ceiling.
- If you run many concurrent updates, deletes, or `merge_insert` operations, err toward more
  fragments — conflict detection is per-fragment, so too few fragments leads to excess
  retries.

## Conflict Handling

Lance supports concurrent operations on the same table using optimistic concurrency control. When two
operations conflict, one of them must be retried. Retries are handled automatically but they repeat
work that has already been done, which can hurt throughput. Understanding and minimizing conflicts is
important for maintaining good performance in write-heavy workloads.

Common sources of conflicts include:

- Concurrent compaction and index building, since both need to modify the same indices
- Update operations that affect the same fragments, since both need to rewrite the same data files

For more details on which operations conflict with each other, see
[conflict resolution](../format/table/transaction.md#conflict-resolution).

### Fragment Reuse Index

Compaction is one of the most expensive write operations because it rewrites data files and, by
default, remaps all indices to reflect the new row addresses. When compaction and index building
run concurrently, they often conflict because both need to modify the same indices. This typically
causes the compaction to fail and retry, and repeated failures can cause table layout to degrade
over time.

The Fragment Reuse Index (FRI) solves this by allowing compaction to skip the index remap step.
Instead of immediately updating indices, compaction records a mapping from old fragment row
addresses to new ones. When indices are loaded into the cache, the FRI is applied to translate
the old row addresses to the current ones. This adds a small cost to index load time but does
not affect query performance once the index is cached.

This decoupling means compaction and index building no longer conflict, which is especially
valuable for tables that are continuously ingesting data while also maintaining indices.

To enable the FRI, set `defer_index_remap=True` when compacting:

```python
dataset.optimize.compact_files(defer_index_remap=True)
```

#### Tables with stable row IDs

On a table with [stable row IDs](row_ids.md), every index must store row addresses **and** apply
the FRI when loaded. The [`results_are_row_addrs` flag](indexing.md#inspect-indexes-and-index-coverage) in each segment's statistics
checks only the first requirement. If Lance cannot verify both, `compact_files` fails with
`Cannot compact with defer_index_remap` and lists the blocking indices and reasons.

- Current BTree, Bitmap, LabelList, ListElement, NGram, RTree, ZoneMap, BloomFilter, FM,
  MinHash LSH, JSON (over a compatible address-domain scalar target index), and inverted
  (full-text) indices support deferred remapping when they store row addresses.
- Older segments may store stable row IDs or lack index details (including legacy JSON or
  MinHash LSH segments, or JSON indices over an incompatible target). For a supported scalar
  type, rebuild the index with its original options and `replace=True`. Lance also rejects
  custom plugins without FRI support and index types or versions it cannot read.
- Vector indices on these tables store stable row IDs by default.

If an index blocks deferred remapping, use `dataset.optimize.compact_files(defer_index_remap=False)`
only when the FRI has no pending remaps from an earlier compaction.

Deferred compaction on a table with stable row IDs also changes which readers can open it. The
first such compaction sets a [feature flag](../format/index/system/frag_reuse.md#stable-row-ids),
and Lance releases older than 17 cannot open that version or any later one. Rebuilding the indices
and running `cleanup_frag_reuse_index()` does not lift this: the table keeps its FRI entry, so the
flag stays set. Upgrade every reader and writer before the first deferred compaction.

Rust callers can open the FRI for the dataset version they have loaded with
`Dataset::frag_reuse_index()`, which returns `None` when that version has no FRI. The returned
index exposes the raw remap: a physical row address is either unmapped, deleted by a recorded
compaction, or mapped to the last address reached through the retained mappings. Neither outcome
is validated against the loaded manifest. Unmapped addresses may still have moved in a compaction
whose history was trimmed, and mapped destinations may since have been removed, so callers that
need a complete translation must verify coverage and destinations themselves.

For details on the index format and usage patterns, see the
[Fragment Reuse Index specification](../format/index/system/frag_reuse.md).

#### Returning to eager compaction

Each deferred compaction that moves rows records a generation of address
mappings in the FRI. A generation is needed as long as any index segment
still relies on it to translate old row addresses.

With new data, `optimize_indices()` can bring scalar and full-text indices
up to date if it merges the old segments. With no new data it can leave them
unchanged. Adding a vector segment does not update the older ones, and even
merged vector segments can still use old addresses. To rebuild vector indices
from the current data, use `optimize_indices(retrain=True)`. This does not
retrain scalar or full-text indices.

If `compact_files()` reports pending remaps, you can keep compacting with
`defer_index_remap=True` or switch back to eager compaction in two steps.

1. Rebuild each named index with `replace=True`, keeping its original name,
   columns and options. Skip this step if the error lists no indices.
2. Run `dataset.optimize.cleanup_frag_reuse_index()`. This removes history that
   indices no longer need. It cannot update an index that still uses an old
   address. Cleaning up old dataset versions does not clear pending remaps.

On [tables with stable row IDs](#tables-with-stable-row-ids), the FRI entry
remains even after cleanup. As long as it exists, vector builds must store
row addresses. Lance rejects the default vector build on these tables
because it stores stable row IDs.

For example, suppose the only index named in the error is a Bitmap index
called `by_value` on `val`, built with the default options.

```python
dataset.create_scalar_index("val", "BITMAP", name="by_value", replace=True)
dataset.optimize.cleanup_frag_reuse_index()
if dataset.stats.index_stats("__lance_frag_reuse")["num_versions"] == 0:
    dataset.optimize.compact_files(defer_index_remap=False)
```

The count measures recorded generations. Several indices can depend on the same
generation, so rebuilding just one of them may leave the count unchanged.

## Indexes

Training and searching indexes can have unique requirements for compute and memory. This section provides some
guidance on what can be expected for different index types.

### BTree Index

The BTree index is a two-level structure that provides efficient range queries and sorted access.
It strikes a balance between an expensive memory structure containing all values and an expensive disk
structure that can't be efficiently searched.

Training a BTree index is done by sorting the column. This is done using an [external sort](https://en.wikipedia.org/wiki/External_sorting) to constrain the total memory usage to a reasonable amount. Updating a BTree index does not
require re-sorting the entire column. The new values are sorted and the existing values are merged into the new sorted
values in linear time.

#### Storage Requirements

The BTree index is essentially a sorted copy of a column. The storage requirements are therefore the same as the column
but an additional 4 bytes per value is required to store the row ID and there is a small lookup structure which
should be roughly 0.001% of the size of the column.

#### Memory Requirements

Training a BTree index requires some RAM but the current implementation spills to disk rather aggressively and so the
total memory usage is fairly low.

When searching a BTree index, the index is loaded into the index cache in pages. Each page contains 4096 values.

#### Performance

The sort stage is the most expensive step in training a BTree index. The time complexity is O(n log n) where n is the number of rows in the column. At very large scales this can be a bottleneck and a distributed sort may be necessary. Lance currently does
not have anything builtin for this but work is underway to add this functionality. Training an index in parts as the data grows
may be slightly more efficient than training the entire index at once if you have the flexibility to do so.

When the BTree index is fully loaded into the index cache, the search time scales linearly with the number of rows that match the
query. When the BTree index is not fully loaded into the index cache, the search time will be controlled by the number of pages
that need to be loaded from disk and the speed of storage. The parts_loaded metric in the execution metrics can tell you how many
pages were loaded from disk to satisfy a query.

### Bitmap Index

The Bitmap index is an inverted lookup table that stores a bitmap for each possible value in the column. These bitmaps are compressed and serialized as a [Roaring Bitmap](https://roaringbitmap.org/).

A bitmap index is currently trained by accumulating the column into a hash map from value to a vector of row ids. Each value
is then serialized into a bitmap and stored in a file.

### Storage Requirements

The size of a bitmap index is difficult to calculate precisely but will generally scale with the number of unique values in the
column since a unique bitmap is required for each value and a single bitmap with all rows will compress more efficiently than
many bitmaps with a small number of rows.

#### Memory Requirements

Since training a bitmap index requires collecting the values into a hash map you will need at least 8 bytes of memory per row.
In addition, if you have many unique values, then you will need additional memory for the keys of the hash map. Training large
bitmaps with many unique values at scale can be memory intensive.

When a bitmap index is searched, bitmaps are loaded into the session cache individually. The size of the bitmap will depend on
the number of rows that match the token.

### Performance

When the bitmap index is fully loaded into the index cache, the search time scales linearly with the number of values that the
query requires. This makes the bitmap very fast for equality queries or very small ranges. Queries against large ranges are
currently extremely slow and the btree index is much faster for large range queries.

When a bitmap index is not fully loaded into the index cache, the search time will be controlled by the number of bitmaps that
need to be loaded from disk and the speed of storage. The parts_loaded metric in the execution metrics can tell you how many
bitmaps were loaded from disk to satisfy a query.

### Vector Index

Vector indexes (IVF_PQ, IVF_HNSW_SQ, etc.) are built in multiple phases, each with different memory requirements.

#### IVF Training

The IVF (Inverted File) phase clusters vectors into partitions using KMeans. To train the KMeans model, a sample of the
dataset is loaded into memory. The size of this sample is determined by:

```
training_data = num_partitions * sample_rate * dimension * sizeof(data_type)
```

The default `sample_rate` is 256. For example, with 1024 partitions, 768-dimensional float32 vectors, and the default
sample rate:

```
1024 * 256 * 768 * 4 bytes = 768 MiB
```

In addition to the training data, each KMeans iteration allocates membership and distance vectors proportional to the
number of training vectors (8 bytes per vector). The centroids themselves require `num_partitions * dimension *
sizeof(data_type)` bytes. In practice, the training data dominates and these additional allocations are small in
comparison.

If the dataset has fewer rows than `num_partitions * sample_rate`, the entire dataset is used for training instead.

The sample of a fixed-size-list vector column is drawn as independent random rows. On object storage this costs about
one request per sampled row once the sample is sparse, which can dominate training time on large tables. Set
`LANCE_IVF_TRAINING_SAMPLE_BLOCK_ROWS` to read the IVF sample as random contiguous runs of that many rows instead:

```shell
export LANCE_IVF_TRAINING_SAMPLE_BLOCK_ROWS=64
```

Each run costs about one request, so the request count drops by roughly the run length. Rows inside a run are neighbors
in the table, so when neighbors are similar (for example consecutive video frames) a longer run trains slightly worse
centroids. The value must be a positive integer; unset or `1` keeps independent rows. Quantizer training samples are
small and always use independent rows.

#### Quantizer Training

After IVF training, a quantizer (e.g. PQ, SQ) is trained to compress vectors. This phase may sample some of the
dataset, but the sample size is tied to properties of the quantizer and the vector dimension rather than the size of the
dataset. As a result, quantizer training typically requires very little RAM compared to the IVF phase.

#### Shuffling

The final phase scans the entire vector column, transforms each vector (assigning it to an IVF partition and quantizing
it), and writes the results into per-partition files on disk. This is a streaming operation — data is not accumulated in
memory.

The input scan uses the default I/O readahead budget (configurable via `LANCE_DEFAULT_IO_BUFFER_SIZE`) and reads
batches of 8,192 rows. Incoming batches are transformed in parallel, with one batch in flight per compute thread (by
default `num_cpus - min(2, num_cpus / 4)`; see [Threading Model](#threading-model) for the `LANCE_IO_CORE_RESERVATION`
and `LANCE_CPU_THREADS` overrides). Each batch is sorted by partition ID and the slices are written directly to the
corresponding partition file. The in-flight memory during this phase is roughly:

```
io_readahead_buffer + num_cpu_threads * batch_size * (raw_vector_size + transformed_vector_size)
```

Each partition has an open file writer with roughly 8 MiB of accumulation buffer. In practice there shouldn't be that
much data accumulated in a single partition anyways. Instead, the max accumulation will be roughly the final size of
the partitions which comes out to `num_rows * (num_sub_vectors + 8) bytes`. For example, 100M rows with a 1536-dimensional
vector will have 96 sub-vectors and so the max accumulation will be ~10GB. The additional 8 bytes per row is for the row ID.

#### Storage Requirements

The on-disk size of a vector index consists of the IVF centroids and the quantized vectors.

The centroids require:

```
num_partitions * dimension * sizeof(data_type)
```

This is typically small. For example, 10K partitions with 768-dimensional float32 vectors is only 30 MiB.

The quantized vectors make up the bulk of the index. Each row stores a quantized code plus an 8-byte row ID. The
exact size depends on the quantizer:

**PQ (Product Quantization):** Each sub-vector is quantized to a single byte, so each row requires
`num_sub_vectors + 8` bytes. For example, 100M rows with 96 sub-vectors:

```
100M * (96 + 8) = ~9.7 GiB
```

**SQ (Scalar Quantization):** Each dimension is independently quantized to a single byte, so each row requires
`dimension + 8` bytes. SQ preserves more information than PQ but requires more storage. For example, 100M rows with
768-dimensional vectors:

```
100M * (768 + 8) = ~72.3 GiB
```

**RQ (RaBitQ):** New indexes default to 5 bits per dimension. Every bit width stores a 1-bit sign
code plus three 4-byte correction factors. Multi-bit indexes also store the remaining bits in
64-dimension-padded blocks and two additional 4-byte correction factors. Including the 8-byte row
ID, the approximate size per row is:

- 1-bit: `dimension / 8 + 20` bytes
- Multi-bit: `dimension / 8 + round_up(dimension, 64) * (num_bits - 1) / 8 + 28` bytes

For example, the default 5-bit index for 100M rows with 768 dimensions requires:

```
100M * (768 / 8 + 768 * 4 / 8 + 28) = ~47.3 GiB
```

The 5-bit default retains more information for the higher-fidelity distance estimates used by
`Normal` and `Accurate` search modes, at the cost of more quantization work and index I/O during
the build and a larger index. `Fast` search mode uses only the 1-bit sign code even when the index
stores additional bits. Set `num_bits=1` explicitly to minimize index size and build I/O; the same
100M-row example uses about 10.8 GiB, but searches cannot use the multi-bit distance estimate and
may have lower recall.

#### AMX Acceleration

On Linux x86_64 with an AMX-FP16 CPU (Intel Granite Rapids / Xeon 6 and newer), a `float16`
vector column indexed with `dot` distance uses the AMX tile instructions, provided the build
machine had clang >= 16 or gcc >= 13 to compile the kernel. There is nothing to enable —
Lance checks the CPU at run time and falls back to the previous implementation everywhere else.

The accelerated paths are also shape-gated, because below these sizes a tile pass costs more
than it saves and the kernel declines the work:

| Condition | Why |
|---|---|
| `float16` vectors, `dot` distance | The kernel is fp16-specific; other types and metrics keep their existing paths |
| `dimension >= 32` | One tile pass covers 32 dimensions; a shorter vector would be all scalar cleanup |
| `num_centroids >= 32` | The GEMM steps its centroid loop by 32 and has no partial-tile path |

Anything outside them behaves exactly as it does today, so a small dataset or a low-dimensional
column simply keeps the previous implementation rather than changing behaviour.

Index build also changes algorithm where all of the above hold: comparing every vector against
every centroid becomes affordable, so partition assignment is exact instead of approximated with
a graph search over the centroids. Recall improves, and partition assignments differ from what an
older build produced.

Set `LANCE_DISABLE_AMX=1` to take the AMX paths out of service without rebuilding — for
A/B measurement, or to get the previous behaviour back. Because it also moves partition
assignment back to the approximate path, an index built with it set is not equivalent to one
built without it; compare recall, not just build time.
