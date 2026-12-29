// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::{Dataset, Error, Result};
use lance_index::scalar::label_list::LABEL_LIST_NULLS_MIN_VERSION;
use lance_table::format::IndexMetadata;

/// Check whether a merge can reuse the stored postings and list-null rows.
pub(in crate::index) fn segments_support_merge(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> Result<bool> {
    let Some(first) = segments.first() else {
        return Ok(false);
    };
    let field = first
        .keyed_field()
        .and_then(|id| dataset.schema().field_by_id(id))
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "LabelList segment {} is missing its indexed field",
                first.uuid
            ))
        })?;
    let row_addresses = first.results_are_row_addrs();
    Ok(segments.iter().all(|segment| {
        segment.results_are_row_addrs() == row_addresses
            && (!field.nullable || segment.index_version >= LABEL_LIST_NULLS_MIN_VERSION)
    }))
}
