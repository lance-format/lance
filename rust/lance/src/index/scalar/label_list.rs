// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::{Dataset, Error, Result};
use lance_index::scalar::label_list::{
    LABEL_LIST_NULLS_MIN_VERSION, LABEL_LIST_ROW_ADDR_DOMAIN_VERSION,
    LABEL_LIST_ROW_ID_DOMAIN_VERSION,
};
use lance_table::format::IndexMetadata;

/// Every partial build uses the current writer, including its list-null encoding.
pub(in crate::index) fn matches_writer_domain(
    dataset: &Dataset,
    segments: &[&IndexMetadata],
) -> bool {
    let version = if dataset.manifest.uses_stable_row_ids() {
        LABEL_LIST_ROW_ADDR_DOMAIN_VERSION
    } else {
        LABEL_LIST_ROW_ID_DOMAIN_VERSION
    } as i32;
    segments
        .iter()
        .all(|segment| segment.index_version == version)
}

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
