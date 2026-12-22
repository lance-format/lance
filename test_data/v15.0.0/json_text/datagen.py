# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Generate the Lance 15.0.0 JSON-text fixture.

`json_text.lance` has a `lance.json` column whose physical type is
`large_binary`, but whose values are the JSON documents themselves instead of
the JSONB encoding the column is documented to hold. `@lancedb/lancedb`
0.42.1, which embeds Lance 15.0.0, writes tables in this shape: it casts the
caller's JSON text to the storage type without encoding it. A reader must
return the complete documents and still reject bytes that are not JSON.

Run with: uv run --no-project --with pylance==15.0.0 --with pyarrow==20.0.0 datagen.py
"""

import shutil
from pathlib import Path

import lance
import pyarrow as pa

EXPECTED_LANCE_VERSION = "15.0.0"
assert lance.__version__ == EXPECTED_LANCE_VERSION, (
    f"Expected lance {EXPECTED_LANCE_VERSION}, got {lance.__version__}"
)

ROOT = Path(__file__).parent
path = ROOT / "json_text.lance"
shutil.rmtree(path, ignore_errors=True)

# A `lance.json` field over `large_binary` is the storage shape Lance uses for
# an encoded JSON column. These values are text, not JSONB.
schema = pa.schema(
    [
        pa.field("id", pa.int32(), nullable=True),
        pa.field(
            "meta",
            pa.large_binary(),
            nullable=True,
            metadata={b"ARROW:extension:name": b"lance.json"},
        ),
    ]
)
documents = [b'{"x":1}', b"[1, 2, 3]"]
table = pa.table({"id": pa.array([1, 2], pa.int32()), "meta": documents}, schema=schema)
lance.write_dataset(table, path)

# This version reads the fixture back through its lossy text fallback, so the
# values come out exactly as written.
assert lance.dataset(path).to_table().to_pylist() == [
    {"id": 1, "meta": '{"x":1}'},
    {"id": 2, "meta": "[1, 2, 3]"},
]

print(f"Generated json_text.lance with Lance {lance.__version__}")
