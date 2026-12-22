# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright The Lance Authors

import logging
import os
from typing import Optional, Union

ENV_NAME_PYLANCE_LOGGING_LEVEL = "LANCE_LOG"


# Rust levels that Python does not know. Python has no 'trace', so it maps to
# 'DEBUG', and 'off' disables the logger.
_RUST_ONLY_LOG_LEVELS = {"TRACE": "DEBUG", "OFF": logging.CRITICAL + 1}


def get_python_log_level(rust_log_level: str) -> Optional[Union[str, int]]:
    """The Python level for a log level name, or None if it is not a level."""
    level = rust_log_level.strip().upper()
    if level in _RUST_ONLY_LOG_LEVELS:
        return _RUST_ONLY_LOG_LEVELS[level]
    if isinstance(logging.getLevelName(level), int):
        return level
    return None


def get_log_level() -> Union[str, int]:
    lance_log_level = os.environ.get(ENV_NAME_PYLANCE_LOGGING_LEVEL, "INFO")
    # The value is an env_logger filter: comma separated directives, each a
    # level, a target or ``target=level``, optionally followed by ``/regex``.
    # Only a bare level sets the global level; targets are not Python levels.
    for directive in lance_log_level.split("/", 1)[0].split(","):
        level = get_python_log_level(directive)
        if level is not None:
            return level
    return "INFO"


LOGGER = logging.getLogger("pylance")
LOGGER.setLevel(get_log_level())


def set_logger(
    file_path: Optional[str] = "pylance.log",
    name="pylance",
    level=logging.INFO,
    format_string=None,
    log_handler=None,
):
    global LOGGER
    if not format_string:
        format_string = "%(asctime)s %(name)s [%(levelname)s] %(filename)s:%(lineno)d %(funcName)s : %(message)s"  # noqa E501
    LOGGER = logging.getLogger(name)
    LOGGER.setLevel(level)
    lh = log_handler
    if lh is None:
        lh = logging.FileHandler(file_path)
    lh.setLevel(level)
    formatter = logging.Formatter(format_string)
    lh.setFormatter(formatter)
    LOGGER.addHandler(lh)
