# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Type-checking regressions for timestamp parameters; part of the ty target.

Rejected cases use ``ty: ignore``, so an overly permissive annotation fails
too. Like ``test_fragment_typing.py``, this module does not import ``pytest``.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import datetime
    from typing import assert_type

    import lance
    import pandas as pd
    from lance.util import sanitize_ts

    def _check_asof_types() -> None:
        assert_type(sanitize_ts(pd.Timestamp("2026-01-01")), datetime)
        assert_type(sanitize_ts(datetime(2026, 1, 1)), datetime)
        assert_type(sanitize_ts("2026-01-01"), datetime)
        lance.dataset("memory://", asof=pd.Timestamp("2026-01-01"))
        lance.dataset("memory://", asof=pd.NaT)
        lance.dataset("memory://", asof=datetime(2026, 1, 1))
        lance.dataset("memory://", asof="2026-01-01")
        lance.dataset("memory://", asof=None)
        lance.dataset("memory://", version=1)
        lance.dataset("memory://", version="release")
        lance.dataset("memory://", asof=1)  # ty: ignore[invalid-argument-type]
        lance.dataset("memory://", asof=object())  # ty: ignore[invalid-argument-type]
        sanitize_ts(1)  # ty: ignore[invalid-argument-type]
        sanitize_ts(object())  # ty: ignore[invalid-argument-type]

    def _check_delta_types(dataset: lance.LanceDataset) -> None:
        dataset.delta(begin_date=pd.Timestamp("2026-01-01"), end_date="2026-01-02")
        dataset.delta(begin_date=datetime(2026, 1, 1), end_date=None)
        dataset.delta(begin_date=1)  # ty: ignore[invalid-argument-type]
        dataset.delta(end_date=object())  # ty: ignore[invalid-argument-type]
