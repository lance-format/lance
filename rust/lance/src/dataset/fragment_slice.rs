// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::Dataset;
use crate::dataset::fragment::FileFragment;
use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_select::{RowAddrSelection, RowAddrTreeMap};
use lance_table::format::{Fragment, Manifest};
use lance_table_runtime::fragment::trusted_manifest_physical_rows;
use roaring::RoaringBitmap;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

// Per-fragment scan ranges cannot represent different ranges for repeated IDs.
pub fn has_repeated_fragment_ids(fragments: &[Fragment]) -> bool {
    let mut ids = HashSet::with_capacity(fragments.len());
    fragments
        .iter()
        .any(|fragment| !ids.insert(fragment.id as u32))
}

/// A physical row range in a fragment of a particular dataset snapshot.
///
/// Use with [`super::scanner::Scanner::with_fragment_slices`]. For example,
/// `FragmentSlice { fragment_id: 0, row_offset: 10, row_count: 5 }` selects
/// physical offsets 10 through 14, omitting deleted rows during ordinary scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FragmentSlice {
    /// Fragment identifier in the scanner's dataset snapshot.
    pub fragment_id: u32,
    /// Zero-based physical offset; deletions do not compact this coordinate.
    pub row_offset: u64,
    /// Number of physical slots. Zero selects no rows but still validates the offset.
    pub row_count: u64,
}

pub(super) fn supports_physical_row_selection(manifest: &Manifest) -> bool {
    manifest.data_storage_format.lance_file_format() != ConcreteFileVersion::V1
}

/// Return the trusted manifest physical row count and whether a fragment can
/// be split without reading its data files. Pass a fragment from the given
/// manifest. The row count can be known even when the storage format disallows
/// splitting. Query options and actual slice ranges are checked by the scanner.
///
/// ```
/// # use lance::{Dataset, dataset::fragment_slice_planning_metadata};
/// # fn example(dataset: &Dataset) {
/// for fragment in dataset.iter_fragments() {
///     let (physical_rows, can_split) =
///         fragment_slice_planning_metadata(dataset.manifest(), fragment);
///     // Use the physical count for slice planning only if can_split is true.
/// #   let _ = (physical_rows, can_split);
/// }
/// # }
/// ```
pub fn fragment_slice_planning_metadata(
    manifest: &Manifest,
    fragment: &Fragment,
) -> (Option<usize>, bool) {
    let physical_rows = trusted_manifest_physical_rows(manifest, fragment);
    let can_split = physical_rows.is_some()
        && supports_physical_row_selection(manifest)
        && !fragment.files.is_empty()
        && fragment.files.iter().all(|file| {
            file.file_version()
                .is_ok_and(|version| version != ConcreteFileVersion::V1)
        });
    (physical_rows, can_split)
}

pub(super) async fn physical_rows_from_slices(
    dataset: &Dataset,
    slices: &[FragmentSlice],
) -> Result<RowAddrTreeMap> {
    let mut grouped = BTreeMap::<u32, Vec<&FragmentSlice>>::new();
    for slice in slices {
        grouped.entry(slice.fragment_id).or_default().push(slice);
    }
    if grouped.is_empty() {
        return Ok(RowAddrTreeMap::new());
    }
    let ids: Vec<u64> = grouped.keys().copied().map(u64::from).collect();
    let resolved = dataset.load_fragments(&ids).await?;
    let ds = Arc::new(dataset.clone());
    let mut rows = RowAddrTreeMap::new();
    for ((fragment_id, slices), metadata) in grouped.into_iter().zip(resolved) {
        let metadata = metadata.ok_or_else(|| Error::invalid_input(format!(
            "fragment slice references a fragment that is not present: fragment_id={fragment_id}, row_offset={}, row_count={}, physical_row_count=unknown, dataset_version={}",
            slices[0].row_offset, slices[0].row_count, dataset.version().version
        )))?;
        let fragment = FileFragment::new(Arc::clone(&ds), metadata.into_owned());
        let physical_row_count = fragment.physical_rows().await? as u64;
        let mut offsets = RoaringBitmap::new();
        for slice in slices {
            let FragmentSlice {
                row_offset,
                row_count,
                ..
            } = *slice;
            let end = row_offset.checked_add(row_count).ok_or_else(|| Error::invalid_input(format!(
                "fragment slice end overflow: fragment_id={fragment_id}, row_offset={row_offset}, row_count={row_count}, physical_row_count={physical_row_count}, dataset_version={}", dataset.version().version
            )))?;
            if end > physical_row_count || end > RowAddress::FRAGMENT_SIZE {
                return Err(Error::invalid_input(format!(
                    "fragment slice is outside fragment bounds: fragment_id={fragment_id}, row_offset={row_offset}, row_count={row_count}, physical_row_count={physical_row_count}, dataset_version={}",
                    dataset.version().version
                )));
            }
            if row_count != 0 {
                // Nonempty, validated ranges start strictly below FRAGMENT_SIZE.
                // Bitmap insertion unions overlapping ranges without enumerating rows.
                offsets.insert_range(row_offset as u32..=(end - 1) as u32);
            }
        }
        if !offsets.is_empty() {
            rows.insert_bitmap(fragment_id, offsets);
        }
    }
    Ok(rows)
}

pub async fn validate_physical_rows(dataset: &Dataset, rows: &RowAddrTreeMap) -> Result<()> {
    let ids: Vec<u64> = rows.iter().map(|(id, _)| u64::from(*id)).collect();
    let fragments = dataset.load_fragments(&ids).await?;
    let ds = Arc::new(dataset.clone());
    for ((fragment_id, selection), fragment) in rows.iter().zip(fragments) {
        let fragment = fragment.ok_or_else(|| {
            Error::invalid_input(format!(
                "physical row selection references fragment_id={fragment_id}, which is not present in dataset version={}",
                dataset.version().version
            ))
        })?;
        if let RowAddrSelection::Partial(offsets) = selection
            && let Some(max_offset) = offsets.max()
        {
            let fragment = FileFragment::new(Arc::clone(&ds), fragment.into_owned());
            let physical_row_count = fragment.physical_rows().await? as u64;
            if u64::from(max_offset) >= physical_row_count {
                return Err(Error::invalid_input(format!(
                    "physical row selection for fragment_id={fragment_id} contains row_offset={max_offset}, but the fragment has physical_row_count={physical_row_count} in dataset version={}",
                    dataset.version().version
                )));
            }
        }
    }
    Ok(())
}
