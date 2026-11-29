// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Shared defaults for reading table fragments.

use std::sync::LazyLock;

use lance_core::{Error, Result};
use lance_io::scheduler::SchedulerConfig;

/// Rows per output batch when neither the scan options nor
/// `LANCE_DEFAULT_BATCH_SIZE` specify one.
pub const BATCH_SIZE_FALLBACK: usize = 8192;

pub fn validate_batch_size(batch_size: usize) -> Result<u32> {
    let validated = u32::try_from(batch_size).map_err(|_| {
        Error::invalid_input(format!(
            "batch_size must be between 1 and {}, got {batch_size}",
            u32::MAX
        ))
    })?;
    if validated == 0 {
        return Err(Error::invalid_input(format!(
            "batch_size must be between 1 and {}, got {batch_size}",
            u32::MAX
        )));
    }
    Ok(validated)
}

/// Parse an environment variable as a specific type, logging a warning on parse failure.
pub fn parse_env_var<T: std::str::FromStr>(env_var_name: &str, default_val: &str) -> Option<T>
where
    T::Err: std::fmt::Display,
{
    std::env::var(env_var_name)
        .ok()
        .and_then(|val| match val.parse() {
            Ok(value) => Some(value),
            Err(e) => {
                log::warn!(
                    "Failed to parse the environment variable {}='{}': {}, the default value is: {}.",
                    env_var_name,
                    val,
                    e,
                    default_val
                );
                None
            }
        })
}

// For backwards compatibility / historical reasons we re-calculate the default batch size
// on each call
pub fn get_default_batch_size() -> Option<usize> {
    parse_env_var("LANCE_DEFAULT_BATCH_SIZE", &BATCH_SIZE_FALLBACK.to_string())
}

pub const LEGACY_DEFAULT_FRAGMENT_READAHEAD: usize = 4;

pub static DEFAULT_FRAGMENT_READAHEAD: LazyLock<Option<usize>> = LazyLock::new(|| {
    parse_env_var(
        "LANCE_DEFAULT_FRAGMENT_READAHEAD",
        &LEGACY_DEFAULT_FRAGMENT_READAHEAD.to_string(),
    )
});

/// Size the default fragment window from the scan's read-ahead budget. Allow
/// one fragment per 16 MiB (the default maximum physical I/O size). An
/// unlimited byte budget uses the process default for this separate window.
pub fn fragment_readahead_for_budget(io_buffer_size: u64) -> usize {
    let bytes = if io_buffer_size == 0 {
        SchedulerConfig::default_io_buffer_bytes()
    } else {
        io_buffer_size
    };
    (bytes / (16 << 20)).clamp(1, 128) as usize
}

pub static DEFAULT_IO_BUFFER_SIZE: LazyLock<u64> = LazyLock::new(|| {
    get_default_io_buffer_size_override().unwrap_or_else(SchedulerConfig::default_io_buffer_bytes)
});

/// The user-set value of `LANCE_DEFAULT_IO_BUFFER_SIZE`, or `None` if the env var
/// is unset or unparsable. Consult this from paths that have a sensible non-fixed
/// default (e.g. `SchedulerConfig::max_bandwidth`) so the env var still takes
/// precedence over that default. Re-reads the env var on each call so tests can
/// mutate it.
pub fn get_default_io_buffer_size_override() -> Option<u64> {
    parse_env_var("LANCE_DEFAULT_IO_BUFFER_SIZE", "automatic")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fragment_window_tracks_budget() {
        assert_eq!(fragment_readahead_for_budget(1), 1);
        assert_eq!(fragment_readahead_for_budget(256 << 20), 16);
        assert_eq!(fragment_readahead_for_budget(u64::MAX), 128);
        assert_eq!(
            fragment_readahead_for_budget(0),
            fragment_readahead_for_budget(SchedulerConfig::default_io_buffer_bytes())
        );
    }
}
