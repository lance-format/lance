// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Per-fragment column-layout statistics.
//!
//! An `add_columns` call that writes data files writes one per fragment, so a
//! wide fragment can end up split across many small files. These stats, from
//! [`Table::column_layout_stats`], make that layout visible. The default
//! compaction planner considers repacking a fragment's columns when its
//! `live_file_count` is above
//! [`max_data_files_per_fragment`](super::CompactionOptions::max_data_files_per_fragment);
//! a custom
//! [`CompactionPlanner`](super::CompactionPlanner) can use
//! the rest.

use std::collections::HashSet;

use lance_core::datatypes::{FieldId, Schema};
use lance_table::format::Fragment;
use lance_table::format::overlay::TOMBSTONE_FIELD_ID;

use crate::Table;

fn is_user_slot(id: FieldId) -> bool {
    id.get() >= 0 || id == TOMBSTONE_FIELD_ID
}

pub(super) fn is_dead_user_slot(id: FieldId, schema_ids: &HashSet<FieldId>) -> bool {
    is_user_slot(id) && !schema_ids.contains(&id)
}

/// Column-layout statistics for a single fragment.
///
/// This is an experimental API. It may change at any time.
#[derive(Debug, Clone, PartialEq)]
pub struct FragmentColumnLayoutStats {
    /// The fragment these stats describe.
    pub fragment_id: u64,
    /// Number of data files holding at least one column of the dataset schema.
    /// A file holding only tombstones, dropped columns, or the fragment's
    /// spilled row lineage holds no schema column and is not counted.
    pub live_file_count: usize,
    /// Recorded size in bytes of each data file, in the fragment's file order.
    /// `None` when the manifest has no size for the file.
    pub file_sizes: Vec<Option<u64>>,
    /// Number of fields of the dataset schema each data file holds, in the
    /// fragment's file order. A file counted in `live_file_count` holds at
    /// least one.
    pub fields_per_file: Vec<usize>,
    /// The share of the fragment's field slots that hold no live data: slots
    /// tombstoned by a column update or repack, or left by a dropped column.
    /// The reserved ids of spilled row lineage are not counted on either side.
    /// A fragment rewrite or eligible single-file repack reclaims these slots.
    pub dead_slot_ratio: f64,
    /// Number of overlay files attached to the fragment.
    pub overlay_count: usize,
}

/// Per-fragment column-layout stats, in fragment order.
///
/// This is an experimental API. It may change at any time.
pub fn column_layout_stats(
    schema: &Schema,
    fragments: &[Fragment],
) -> Vec<FragmentColumnLayoutStats> {
    let schema_ids: HashSet<FieldId> = schema.fields_pre_order().map(|field| field.id).collect();
    fragments
        .iter()
        .map(|fragment| {
            let fields_per_file: Vec<usize> = fragment
                .files
                .iter()
                .map(|file| {
                    file.fields
                        .iter()
                        .filter(|id| schema_ids.contains(id))
                        .count()
                })
                .collect();
            // Field slots of user columns, live or dead; the other negative
            // ids are spilled row lineage and are left out. Dead slots are
            // counted directly rather than as user minus live, since
            // `Schema::validate` lets a schema carry a lineage id.
            let field_ids = fragment.files.iter().flat_map(|file| file.fields.iter());
            let user_slots = field_ids.clone().filter(|id| is_user_slot(**id)).count();
            let dead_slots = field_ids
                .filter(|id| is_dead_user_slot(**id, &schema_ids))
                .count();
            FragmentColumnLayoutStats {
                fragment_id: fragment.id,
                live_file_count: fields_per_file.iter().filter(|count| **count > 0).count(),
                file_sizes: fragment
                    .files
                    .iter()
                    .map(|file| file.file_size_bytes.get().map(|size| size.get()))
                    .collect(),
                fields_per_file,
                dead_slot_ratio: if user_slots == 0 {
                    0.0
                } else {
                    dead_slots as f64 / user_slots as f64
                },
                overlay_count: fragment.overlays.len(),
            }
        })
        .collect()
}

impl Table {
    /// Per-fragment column-layout stats, in manifest fragment order.
    ///
    /// Reads only fragment metadata, never a data file.
    ///
    /// This is an experimental API. It may change at any time.
    ///
    /// # Example
    ///
    /// ```
    /// # use lance_table_runtime::Table;
    /// # fn example(dataset: &Table) {
    /// for stats in dataset.column_layout_stats() {
    ///     println!(
    ///         "fragment {}: {} live files",
    ///         stats.fragment_id, stats.live_file_count
    ///     );
    /// }
    /// # }
    /// ```
    pub fn column_layout_stats(&self) -> Vec<FragmentColumnLayoutStats> {
        column_layout_stats(self.schema(), &self.manifest.fragments)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZero;
    use std::sync::Arc;

    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use lance_core::datatypes::Field as LanceField;
    use lance_file::version::ConcreteFileVersion;
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use lance_table::format::{
        DataFile, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
    };
    use roaring::RoaringBitmap;

    use super::*;

    fn test_schema(names: &[&str]) -> Schema {
        let fields = names
            .iter()
            .map(|name| ArrowField::new(*name, DataType::Int32, false))
            .collect::<Vec<_>>();
        Schema::try_from(&ArrowSchema::new(fields)).unwrap()
    }

    fn data_file(fields: Vec<FieldId>, size: Option<u64>) -> DataFile {
        let indices = (0..fields.len() as i32).collect();
        DataFile::new(
            "data.lance",
            fields,
            indices,
            ConcreteFileVersion::V2_0,
            size.and_then(NonZero::new),
            None,
        )
    }

    #[test]
    fn column_layout_stats_counts_live_files_sizes_and_overlays() {
        let schema = test_schema(&["a", "b"]);
        let a_id = schema.field("a").unwrap().id;
        let b_id = schema.field("b").unwrap().id;

        let mut fragment = Fragment::new(7);
        fragment.files = vec![
            data_file(vec![a_id], Some(128)),
            data_file(vec![b_id], None),
        ];
        fragment.overlays = vec![DataOverlayFile {
            data_file: data_file(vec![a_id], Some(64)),
            coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0u32]))),
            committed_version: 1,
        }];

        let stats = column_layout_stats(&schema, &[fragment]);
        assert_eq!(
            stats,
            vec![FragmentColumnLayoutStats {
                fragment_id: 7,
                live_file_count: 2,
                file_sizes: vec![Some(128), None],
                fields_per_file: vec![1, 1],
                dead_slot_ratio: 0.0,
                overlay_count: 1,
            }]
        );
    }

    #[test]
    fn column_layout_stats_counts_dropped_and_tombstone_slots_as_dead() {
        let schema = test_schema(&["a"]);
        let a_id = schema.field("a").unwrap().id;
        let dropped_id = FieldId::from(schema.max_field_id().unwrap().get() + 1);

        let mut fragment = Fragment::new(3);
        fragment.files = vec![
            data_file(vec![a_id, dropped_id], Some(256)),
            data_file(vec![TOMBSTONE_FIELD_ID], Some(64)),
            data_file(vec![dropped_id], None),
        ];

        let stats = column_layout_stats(&schema, &[fragment]);
        assert_eq!(stats[0].live_file_count, 1);
        assert_eq!(stats[0].fields_per_file, vec![1, 0, 0]);
        assert_eq!(stats[0].file_sizes, vec![Some(256), Some(64), None]);
        assert_eq!(stats[0].dead_slot_ratio, 0.75);
    }

    #[test]
    fn column_layout_stats_excludes_lineage_slots_from_dead_ratio() {
        let mut schema = test_schema(&["a"]);
        let mut row_id =
            LanceField::new_arrow(lance_core::ROW_ID, DataType::UInt64, false).unwrap();
        row_id.id = ROW_ID_FIELD_ID;
        schema.fields.push(row_id);
        let a_id = schema.field("a").unwrap().id;

        let mut fragment = Fragment::new(1);
        fragment.files = vec![
            data_file(vec![a_id], Some(100)),
            data_file(
                vec![
                    ROW_ID_FIELD_ID,
                    ROW_CREATED_AT_VERSION_FIELD_ID,
                    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
                ],
                Some(50),
            ),
        ];

        let stats = column_layout_stats(&schema, &[fragment]);
        assert_eq!(stats[0].live_file_count, 2);
        assert_eq!(stats[0].fields_per_file, vec![1, 1]);
        assert_eq!(stats[0].dead_slot_ratio, 0.0);
    }

    #[test]
    fn column_layout_stats_handles_fragment_without_user_slots() {
        let schema = test_schema(&["a"]);
        let mut fragment = Fragment::new(0);
        fragment.files = vec![data_file(vec![ROW_ID_FIELD_ID], None)];

        let stats = column_layout_stats(&schema, &[fragment]);
        assert_eq!(stats[0].live_file_count, 0);
        assert_eq!(stats[0].fields_per_file, vec![0]);
        assert_eq!(stats[0].dead_slot_ratio, 0.0);
    }
}
