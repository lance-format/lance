# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Bridge Lance's internal metrics into OpenTelemetry.

Lance core publishes metrics (currently object store request counts, bytes,
latency, errors, and throttles, plus memory while memory observation is on, see
:func:`set_memory_observation`) through the Rust ``metrics`` facade. This module
installs a process-global recorder that aggregates them and registers
OpenTelemetry observable instruments that report the aggregated values into the
user's ``MeterProvider``.

The bridge is generic: every metric Lance describes is surfaced automatically,
with no per-metric Python code. Histograms have no asynchronous OpenTelemetry
instrument, so each is exported Prometheus-style as cumulative ``le`` buckets
plus ``_count`` and ``_sum`` observable counters.
"""

from __future__ import annotations

import itertools
import threading
import warnings
from typing import TYPE_CHECKING, Optional

from .lance import (
    lance_metrics_catalog,
    register_lance_metrics_recorder,
    snapshot_lance_metrics,
)
from .lance import (
    set_memory_observation as _set_memory_observation,
)

if TYPE_CHECKING:
    from opentelemetry.metrics import MeterProvider

_INSTRUMENTED = False


def instrument_lance_metrics(meter_provider: Optional["MeterProvider"] = None) -> bool:
    """Register Lance metrics as OpenTelemetry observable instruments.

    Installs a process-global metrics recorder and creates one observable
    instrument per Lance metric on the given (or global) ``MeterProvider``. The
    user's configured ``MetricReader`` then collects them on its own schedule.

    Counters and gauges map directly to observable counters/gauges. Each
    histogram is exported as cumulative ``le`` bucket counts (``<name>_bucket``,
    with an ``le`` attribute) plus ``<name>_count`` and ``<name>_sum``.

    Parameters
    ----------
    meter_provider : opentelemetry.metrics.MeterProvider, optional
        The provider to register instruments on. Defaults to the global provider
        from ``opentelemetry.metrics.get_meter_provider()``.

    Returns
    -------
    bool
        ``True`` if the recorder is installed and instruments are registered.
        ``False`` if a different ``metrics`` recorder is already installed in
        this process (``metrics`` permits only one global recorder), in which
        case a warning is emitted and no instruments are created.

    Notes
    -----
    Requires the OpenTelemetry SDK (``pip install pylance[otel]``). Calling this
    more than once is safe; instruments are created only on the first successful
    call.
    """
    global _INSTRUMENTED

    try:
        from opentelemetry.metrics import Observation, get_meter_provider
    except ImportError as exc:
        raise ImportError(
            "instrument_lance_metrics requires the OpenTelemetry API/SDK. "
            "Install it with `pip install pylance[otel]` or "
            "`pip install opentelemetry-sdk`."
        ) from exc

    if not register_lance_metrics_recorder():
        warnings.warn(
            "Could not install the Lance metrics recorder: another `metrics` "
            "recorder is already installed in this process. Lance metrics will "
            "not be exported via OpenTelemetry.",
            stacklevel=2,
        )
        return False

    if _INSTRUMENTED:
        return True

    provider = meter_provider or get_meter_provider()
    meter = provider.get_meter("lance")

    lock = threading.Lock()
    callback_numbers = itertools.count()
    last_number = -1
    points_by_name = None

    def points_for(number: int, metric_name: str):
        # A collection calls the callbacks once each and in order, so all of them
        # can share one snapshot. A number that is not higher than the last one
        # starts the next collection.
        nonlocal last_number, points_by_name
        with lock:
            if number <= last_number:
                points_by_name = None
            last_number = number
            if points_by_name is None:
                points = {}
                for point in snapshot_lance_metrics():
                    points.setdefault(point.name, []).append(point)
                points_by_name = points
            return points_by_name.get(metric_name, [])

    def bucket_callback(metric_name: str):
        number = next(callback_numbers)

        def callback(_options):
            observations = []
            for point in points_for(number, metric_name):
                for le, cumulative in point.buckets or []:
                    attributes = dict(point.attributes)
                    attributes["le"] = le
                    observations.append(Observation(cumulative, attributes))
            return observations

        return callback

    def field_callback(metric_name: str, field: str):
        number = next(callback_numbers)

        def callback(_options):
            observations = []
            for point in points_for(number, metric_name):
                value = getattr(point, field)
                if value is not None:
                    observations.append(Observation(value, point.attributes))
            return observations

        return callback

    for desc in lance_metrics_catalog():
        unit = desc.unit or ""
        if desc.kind == "counter":
            meter.create_observable_counter(
                desc.name,
                callbacks=[field_callback(desc.name, "value")],
                unit=unit,
                description=desc.description,
            )
        elif desc.kind == "gauge":
            meter.create_observable_gauge(
                desc.name,
                callbacks=[field_callback(desc.name, "value")],
                unit=unit,
                description=desc.description,
            )
        elif desc.kind == "histogram":
            # `_bucket` and `_count` observe cumulative counts, so they are
            # unitless; only `_sum` carries the histogram's unit (e.g. seconds).
            meter.create_observable_counter(
                f"{desc.name}_bucket",
                callbacks=[bucket_callback(desc.name)],
                description=f"{desc.description} (cumulative buckets)",
            )
            meter.create_observable_counter(
                f"{desc.name}_count",
                callbacks=[field_callback(desc.name, "count")],
                description=f"{desc.description} (count)",
            )
            meter.create_observable_counter(
                f"{desc.name}_sum",
                callbacks=[field_callback(desc.name, "sum")],
                unit=unit,
                description=f"{desc.description} (sum)",
            )

    _INSTRUMENTED = True
    return True


def set_memory_observation(enabled: bool) -> None:
    """Switch memory observation on or off for this process.

    This takes over from the ``LANCE_MEMORY_OBSERVE`` environment variable:
    until the first call the variable decides, including failing index builds
    when its value is not a boolean, and from then on, for the rest of the
    process, the latest call decides, whatever the variable holds. An
    operation, such as an index build, checks the switch once, before its first
    stage, so switching observation off does not cut short the report of one
    already running. While observation is off, the memory gauges keep their
    last values.

    The setting belongs to this process: a child created with ``fork`` starts
    with it, and a worker started with ``spawn`` or ``forkserver`` follows its
    own environment. On Linux, observation reads the process and cgroup memory,
    keeps the peak of every operation and stage, and emits the memory events.
    On GNU/Linux with glibc 2.33 or newer it also reads heap memory.
    Events need no recorder; the gauges and histograms need the ``metrics``
    feature and a recorder, so call :func:`instrument_lance_metrics` before the
    operations to observe. The component gauge is independent of the platform,
    and in a build with the ``metrics`` feature it counts the I/O schedulers,
    DataFusion pools and MemWAL writers created while observation is on, never
    one created before.

    Parameters
    ----------
    enabled : bool
        Whether to observe the memory of the operations that start from now on.

    Examples
    --------
    >>> from lance.otel import set_memory_observation
    >>> set_memory_observation(True)
    >>> # ... the operations to observe ...
    >>> set_memory_observation(False)
    """
    _set_memory_observation(enabled)
