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

/// Effective default for a newly planned scan. Preserve the scan default's
/// first-use environment override while allowing automatic sizing to refresh.
pub fn default_io_buffer_size() -> u64 {
    static OVERRIDE: LazyLock<Option<u64>> = LazyLock::new(get_default_io_buffer_size_override);
    OVERRIDE.unwrap_or_else(SchedulerConfig::default_io_buffer_bytes)
}

/// First-use snapshot retained for callers of the historical static.
pub static DEFAULT_IO_BUFFER_SIZE: LazyLock<u64> = LazyLock::new(default_io_buffer_size);

/// The user-set value of `LANCE_DEFAULT_IO_BUFFER_SIZE`, or `None` if the env var
/// is unset or unparsable. Consult this from paths that have a sensible non-fixed
/// default (e.g. `SchedulerConfig::max_bandwidth`) so the env var still takes
/// precedence over that default. Re-reads the env var on each call so tests can
/// mutate it.
pub fn get_default_io_buffer_size_override() -> Option<u64> {
    parse_env_var("LANCE_DEFAULT_IO_BUFFER_SIZE", "automatic")
}

/// The I/O buffer of a read: `explicit` if set; else none when the read is
/// admitted by a session read memory limit, whose admissions already count
/// the bytes it has in flight; else the `LANCE_DEFAULT_IO_BUFFER_SIZE`
/// override. `None` means the store's max bandwidth, and `Some(0)` no
/// per-read buffer.
pub fn io_buffer_size(explicit: Option<u64>, admitted: bool) -> Option<u64> {
    explicit.or_else(|| {
        if admitted {
            Some(0)
        } else {
            get_default_io_buffer_size_override()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_io_buffer_size() {
        assert_eq!(io_buffer_size(Some(4096), true), Some(4096));
        assert_eq!(io_buffer_size(Some(4096), false), Some(4096));
        assert_eq!(io_buffer_size(None, true), Some(0));
        assert_eq!(
            io_buffer_size(None, false),
            get_default_io_buffer_size_override()
        );
    }

    #[test]
    fn scan_budget_environment_precedence() {
        const CHILD: &str = "LANCE_TEST_SCAN_BUDGET_CHILD";
        if let Some(expected) = std::env::var_os(CHILD) {
            let expected = match expected.to_str().unwrap() {
                "auto" => SchedulerConfig::default_io_buffer_bytes(),
                bytes => bytes.parse().unwrap(),
            };
            assert_eq!(default_io_buffer_size(), expected);
            assert_eq!(*DEFAULT_IO_BUFFER_SIZE, expected);
            return;
        }
        // Each child observes its own initial environment without mutating
        // the process-wide defaults of other tests.
        let exe = std::env::current_exe().unwrap();
        let name = std::thread::current().name().unwrap().to_owned();
        for (setting, expected) in [
            (None, "auto"),
            (Some("bad"), "auto"),
            (Some("0"), "0"),
            (Some("4194304"), "4194304"),
        ] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args(["--exact", &name])
                .env(CHILD, expected)
                .env_remove("LANCE_DEFAULT_IO_BUFFER_SIZE");
            if let Some(value) = setting {
                cmd.env("LANCE_DEFAULT_IO_BUFFER_SIZE", value);
            }
            let child = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&child.stdout);
            assert!(
                child.status.success() && stdout.contains("1 passed"),
                "{stdout} {}",
                String::from_utf8_lossy(&child.stderr)
            );
        }
    }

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
