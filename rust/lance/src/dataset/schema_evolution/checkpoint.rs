// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Checks of the fragments that an interrupted UDF run of `add_columns` saved.

use lance_table::format::Fragment;

use crate::dataset::fragment::FileFragment;
use crate::{Error, Result};

pub(super) fn validate_checkpoint_context(
    value: Option<&String>,
    expected: &str,
    fragment_id: u64,
) -> Result<Option<String>> {
    let marker =
        value.and_then(|value| serde_json::from_str::<(String, Option<String>)>(value).ok());
    match marker {
        Some((context, previous)) if context == expected => Ok(previous),
        _ => Err(Error::invalid_input(format!(
            "UDF checkpoint for fragment {fragment_id} is incompatible with this add_columns \
             invocation. Resume with the original dataset snapshot, read_columns, output schema \
             and batch_size, or use a new checkpoint store."
        ))),
    }
}

/// Whether the data files a checkpointed fragment adds to `fragment` still exist.
///
/// No version references them until add_columns commits, so
/// [`cleanup_old_versions`](crate::Dataset::cleanup_old_versions) can remove them
/// before the call is resumed.
pub(super) async fn checkpointed_files_exist(
    fragment: &FileFragment,
    cached: &Fragment,
) -> Result<bool> {
    let existing = &fragment.metadata().files;
    for file in &cached.files {
        if existing
            .iter()
            .any(|other| other.base_id == file.base_id && other.path == file.path)
        {
            continue;
        }
        let (store, path) = fragment.dataset().resolve_data_file_location(file).await?;
        if !store.exists(&path).await? {
            return Ok(false);
        }
    }
    Ok(true)
}
