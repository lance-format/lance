# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import lance
import pyarrow as pa
from lance.query import PhraseQuery

# Generate a Lance 0.34.0 dataset with a partitioned FTS index whose manifest
# entry carries blank InvertedIndexDetails while metadata.lance stores the real
# tokenizer and position parameters (pre-#4584, Lance 0.28.0 through 0.34.0).
assert lance.__version__ == "0.34.0", f"Expected lance 0.34.0, got {lance.__version__}"

data = pa.table(
    {
        "id": pa.array([1, 2, 3], type=pa.int64()),
        "tag": pa.array(["a", "b", "a"], type=pa.utf8()),
        "ws": pa.array(
            ["Quick BROWN fox", "quick brown dog", "BROWN Quick fox"], type=pa.utf8()
        ),
    }
)

ds = lance.write_dataset(data, "fts_blank_details")
ds.create_scalar_index(
    "ws",
    "INVERTED",
    base_tokenizer="whitespace",
    lower_case=False,
    stem=False,
    remove_stop_words=False,
    ascii_folding=False,
    with_position=True,
)

assert ds.to_table(full_text_query=PhraseQuery("Quick BROWN", "ws"))[
    "id"
].to_pylist() == [1]
