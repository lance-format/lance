# Aggregate plans for the Java scanner tests

These Substrait fixtures use positional references (id = 0, k = 1, x = 2, keep = 3).
Lance resolves them against the dataset schema, so the tests can vary the physical
types. The group key precedes the measures in grouped queries.

To regenerate, run the following in this directory with datafusion 55.0.0 and
pyarrow. The SQL projection supplies the aliases on the Substrait root. The
aggregate itself must be the root input.

```python
import json
from pathlib import Path

import pyarrow as pa
from datafusion import SessionContext
from datafusion.substrait import Plan, Producer

ctx = SessionContext()
source = pa.table({"id": pa.array([1], pa.int32()), "k": ["A"],
                   "x": pa.array([1], pa.int32()), "keep": [True]})
ctx.register_record_batches("source", [source.to_batches()])
queries = {
    "count": "SELECT count(*) AS n, avg(id) AS mean FROM source",
    "where": "SELECT count(*) AS n FROM source WHERE id < 1",
    "index_splits": (
        "SELECT count(*) AS n, count(DISTINCT k) AS ids, sum(id) AS total, "
        "avg(id) AS mean FROM source"
    ),
    "grouped": (
        "SELECT k, count(*) AS n, count(x) AS present, sum(x) AS total, avg(x) AS "
        "mean, min(x) AS lo, max(x) AS hi, sum(x) FILTER (WHERE keep) AS kept FROM "
        "source GROUP BY k"
    ),
    "ordered": (
        "SELECT k, count(DISTINCT x, keep) AS pairs, count(DISTINCT k, x) AS keys, "
        "sum(DISTINCT x) AS total, avg(DISTINCT x) AS mean, sum(DISTINCT x) FILTER "
        "(WHERE keep) AS kept, count(id ORDER BY x) AS n, first_value(x ORDER BY "
        "id) AS first_x, last_value(x ORDER BY id) AS last_x, last_value(x ORDER "
        "BY id) FILTER (WHERE x IS NOT NULL) AS last_valid FROM source GROUP BY k"
    ),
    "extrema": (
        "SELECT k, min(id) AS lo, max(id) AS hi, min(DISTINCT id) AS dlo, "
        "max(DISTINCT id) AS dhi FROM source GROUP BY k"
    ),
    "keys": "SELECT k, count(*) AS n FROM source GROUP BY k",
    "distinct_avg": "SELECT avg(DISTINCT id) AS mean FROM source",
    "decimal": "SELECT min(x) AS lo, max(x) AS hi, count(DISTINCT x) AS n FROM source",
}
for name, sql in queries.items():
    query = ctx.sql(sql)
    aggregate = query.logical_plan().inputs()[0]
    plan = json.loads(Producer.to_substrait_plan(aggregate, ctx).to_json())
    plan["relations"][0]["root"]["names"] = query.schema().names
    Path(name + ".substrait").write_bytes(Plan.from_json(json.dumps(plan)).encode())
```
