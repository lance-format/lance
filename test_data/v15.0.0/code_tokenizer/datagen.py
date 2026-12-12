# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

from pathlib import Path

import lance
import pyarrow as pa
from lance.query import MatchQuery

assert lance.__version__ == "15.0.0", lance.__version__

root = Path(__file__).resolve().parent
documents = [
    "__init__ next",
    "self._cache next",
    "_id next",
    "foo_ next",
    None,
    "unrelated",
]
identifiers = ["__init__", "_cache", "_id", "foo_"]
subwords = ["init", "cache", "id", "foo"]

for preserve_original in [True, False]:
    target = root / f"released-15-preserve-{str(preserve_original).lower()}.lance"
    assert not target.exists(), f"fixture already exists: {target}"
    dataset = lance.write_dataset(
        pa.table({"id": range(len(documents)), "code": documents}),
        str(target),
        max_rows_per_file=2,
        data_storage_version="stable",
    )
    assert len(dataset.get_fragments()) == 3
    options = dict(
        base_tokenizer="code",
        split_identifiers=True,
        preserve_original=preserve_original,
    )
    dataset.create_scalar_index("code", "INVERTED", with_position=True, **options)
    for row_id, (identifier, subword) in enumerate(zip(identifiers, subwords)):
        for query, expected in [(identifier, [row_id]), (subword, [])]:
            table = dataset.to_table(
                columns=["id"],
                disable_scoring_autoprojection=True,
                full_text_query=MatchQuery(query, "code"),
            )
            assert sorted(table["id"].to_pylist()) == expected
        assert [token.text for token in lance.tokenize(identifier, **options)] == [
            identifier
        ]
