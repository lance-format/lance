# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

"""Structured native error information for scan failures."""


class ScanError(RuntimeError):
    """Native cause of an error from a Lance scanner.

    Scanner ``to_table()``, ``to_batches()`` and ``count_rows()`` preserve their
    existing exception classes and attach this object as ``__cause__``.

    Parameters
    ----------
    error_code : str
        Stable native category, such as ``"EXECUTION"`` for query execution
        failures or ``"IO"`` for storage failures. Independent of platform errno.
    message : str
        Native error description.

    Examples
    --------
    >>> cause = ScanError("EXECUTION", "query failed")
    >>> cause.error_code
    'EXECUTION'
    """

    def __init__(self, error_code: str, message: str):
        super().__init__(message)
        self.error_code = error_code
