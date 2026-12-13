// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Spilling a fragment's row lineage sequences -- its row ids and its
//! created-at and last-updated-at versions -- out of the manifest and into
//! hidden columns of a Lance data file.
//!
//! A row id sequence is run-encoded, so an appended fragment costs about 20
//! bytes of manifest and never needs to leave it. A fragment whose rows came
//! from many places -- the output of compacting a shuffled table, for instance
//! -- has no runs to exploit and falls back to 8 bytes per row. The version
//! sequences are run-length encoded and degrade the same way once a fragment
//! interleaves rows written at many versions. Inline, that cost is paid again
//! in every manifest version, so the manifest grows with the table and every
//! commit rewrites all of it.
//!
//! Spilled, each sequence is an ordinary `UInt64` column carrying one of the
//! reserved field ids [`ROW_ID_FIELD_ID`], [`ROW_CREATED_AT_VERSION_FIELD_ID`]
//! or [`ROW_LAST_UPDATED_AT_VERSION_FIELD_ID`], written with the same encodings
//! and read with the same reader as user data. The file is one of the
//! fragment's own data files, found by that field id; the fragment's metadata
//! only marks the sequence as spilled. A fragment's spilled sequences written
//! here share one such file.

use crate::{Dataset, Result};
use lance_table::format::RowDatasetVersionSequence;
use lance_table::rowids::RowIdSequence;
use lance_table_runtime::rowids::{self as runtime, CarriedRowLineage};

pub use runtime::{
    DEFAULT_INLINE_ROW_LINEAGE_MAX_BYTES, INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY,
    PlacedRowLineage, RowLineage, SPILL_ROW_LINEAGE_CONFIG_KEY,
};
#[cfg(test)]
pub use runtime::{RowLineagePlan, RowLineageSpill, plan_row_lineage_spill};

/// The largest encoded lineage sequence kept inline, if spilling is enabled.
pub fn inline_row_lineage_max_bytes(dataset: &Dataset) -> Result<Option<usize>> {
    runtime::inline_row_lineage_max_bytes(&dataset.table_view().to_table())
}

/// Place carried lineage inline or in a hidden-column file using the table's spill policy.
pub async fn place_row_lineage(
    dataset: &Dataset,
    lineage: &RowLineage,
) -> Result<PlacedRowLineage> {
    runtime::place_row_lineage(&dataset.table_view().to_table(), lineage).await
}

pub async fn place_carried_row_lineage(
    dataset: &Dataset,
    limit: usize,
    row_ids: &RowIdSequence,
    created_at: &RowDatasetVersionSequence,
) -> Result<CarriedRowLineage> {
    runtime::place_carried_row_lineage(&dataset.table_view().to_table(), limit, row_ids, created_at)
        .await
}

#[cfg(test)]
mod tests {
    mod commit_scoping;

    use super::*;
    use crate::Error;
    use crate::dataset::cleanup::{CleanupPolicyBuilder, cleanup_old_versions};
    use crate::dataset::fragment::FileFragment;
    use crate::dataset::optimize::{
        CompactionMode, CompactionOptions, IgnoreRemap, commit_compaction, compact_files,
        plan_compaction,
    };
    use crate::dataset::rowids::{
        RowVersionKind, load_row_id_sequence, load_row_version_sequence, read_spilled_row_ids,
        read_spilled_versions,
    };
    use crate::dataset::transaction::Operation;
    use crate::dataset::{
        ColumnAlteration, MergeInsertBuilder, MergeInsertWriteMode, NewColumnTransform,
        UpdateBuilder, WhenMatched, WhenNotMatched, WriteMode, WriteParams,
    };
    use crate::index::DatasetIndexExt;
    use arrow_array::builder::{ListBuilder, StringBuilder};
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int32Type;
    use arrow_array::{Array, ArrayRef, RecordBatch, UInt64Array};
    use arrow_array::{Int32Array, RecordBatchIterator, StringArray, StructArray};
    use arrow_schema::Field;
    use arrow_schema::{DataType, Schema as ArrowSchema};
    use chrono::Utc;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_core::{ROW_CREATED_AT_VERSION, ROW_ID, ROW_LAST_UPDATED_AT_VERSION};
    use lance_file::version::LanceFileVersion;
    use lance_index::IndexType;
    use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_table::feature_flags::{
        FLAG_SPILLED_ROW_LINEAGE, frag_reuse_with_stable_row_ids_enabled,
    };
    use lance_table::format::overlay::TOMBSTONE_FIELD_ID;
    use lance_table::format::{
        Fragment, ManifestBuildConfig, ROW_CREATED_AT_VERSION_FIELD_ID, ROW_ID_FIELD_ID,
        ROW_LAST_UPDATED_AT_VERSION_FIELD_ID, RowDatasetVersionMeta, RowIdMeta,
    };
    use lance_table::rowids::write_row_ids;
    use rstest::rstest;
    use std::sync::Arc;

    /// A sequence with no runs to exploit, which is what a globally shuffled
    /// table produces and what forces the spill path.
    fn scattered_row_ids(len: u64) -> RowIdSequence {
        // A stride coprime with `len` visits every id exactly once in an order
        // with no ascending run longer than one.
        let ids: Vec<u64> = (0..len).map(|i| (i * 7919) % len).collect();
        RowIdSequence::from(ids.as_slice())
    }

    /// A version per row that alternates, so every row is its own run.
    fn alternating_versions(len: u64, first: u64) -> RowDatasetVersionSequence {
        let versions: Vec<u64> = (0..len).map(|i| first + i % 2).collect();
        RowDatasetVersionSequence::from_versions(&versions)
    }

    fn test_schema() -> Arc<ArrowSchema> {
        Arc::new(ArrowSchema::new(vec![Field::new(
            "i",
            DataType::Int32,
            false,
        )]))
    }

    async fn tiny_dataset(uri: &str) -> Dataset {
        tiny_dataset_with_version(uri, LanceFileVersion::default()).await
    }

    async fn tiny_dataset_with_version(uri: &str, version: LanceFileVersion) -> Dataset {
        let schema = test_schema();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                data_storage_version: Some(version),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    fn versions_of(sequence: &RowDatasetVersionSequence) -> Vec<u64> {
        sequence.versions().collect()
    }

    #[tokio::test]
    async fn spilled_lineage_shares_one_file_and_round_trips() {
        let dir = TempStrDir::default();
        let mut dataset = tiny_dataset(dir.as_str()).await;
        spill_everything(&mut dataset).await;

        let lineage = RowLineage {
            row_ids: scattered_row_ids(20_000),
            created_at: alternating_versions(20_000, 1),
            last_updated_at: alternating_versions(20_000, 3),
        };
        let placed = place_row_lineage(&dataset, &lineage).await.unwrap();
        assert!(
            matches!(placed.row_ids, RowIdMeta::Column)
                && matches!(placed.created_at, RowDatasetVersionMeta::Column)
                && matches!(placed.last_updated_at, RowDatasetVersionMeta::Column),
            "expected every sequence to spill"
        );
        // One file carries all three, and it becomes one of the fragment's
        // data files; the metadata only marks the sequences as spilled.
        let mut fragment = Fragment::new(0);
        fragment.physical_rows = Some(20_000);
        placed.apply(&mut fragment);
        assert_eq!(fragment.files.len(), 1);
        assert_eq!(
            fragment.files[0].fields.as_ref(),
            [
                ROW_ID_FIELD_ID,
                ROW_CREATED_AT_VERSION_FIELD_ID,
                ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
            ]
        );

        let row_ids = read_spilled_row_ids(&dataset, &fragment).await.unwrap();
        assert_eq!(
            row_ids.iter().collect::<Vec<_>>(),
            lineage.row_ids.iter().collect::<Vec<_>>()
        );
        let created_at =
            read_spilled_versions(&dataset, &fragment, ROW_CREATED_AT_VERSION_FIELD_ID)
                .await
                .unwrap();
        assert_eq!(versions_of(&created_at), versions_of(&lineage.created_at));
        let last_updated_at =
            read_spilled_versions(&dataset, &fragment, ROW_LAST_UPDATED_AT_VERSION_FIELD_ID)
                .await
                .unwrap();
        assert_eq!(
            versions_of(&last_updated_at),
            versions_of(&lineage.last_updated_at)
        );

        // A data file entry that points past the file's columns is corruption
        // of that file, not a bad projection from the caller.
        fragment.files[0].column_indices = vec![3, 1, 2].into();
        let error = read_spilled_row_ids(&dataset, &fragment).await.unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("is at column index 3, but the file has only 3 columns"),
            "{error}"
        );
    }

    #[rstest]
    #[case::default(None)]
    #[case::disabled(Some("false"))]
    #[tokio::test]
    async fn only_the_sequences_over_the_limit_spill(#[case] spill_config: Option<&str>) {
        let dir = TempStrDir::default();
        let mut dataset = tiny_dataset(dir.as_str()).await;
        if let Some(value) = spill_config {
            dataset
                .update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, value)])
                .await
                .unwrap();
        }
        assert_eq!(inline_row_lineage_max_bytes(&dataset).unwrap(), None);
        // An appended fragment's row ids are a single `Range` and its versions
        // a single run, so they encode to a few dozen bytes and must never
        // leave the manifest, even next to a sequence that does.
        let lineage = RowLineage {
            row_ids: RowIdSequence::from(0..20_000),
            created_at: alternating_versions(20_000, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(20_000, 1),
        };

        // A table that has not opted in never spills, whatever the size.
        let placed = place_row_lineage(&dataset, &lineage).await.unwrap();
        assert!(matches!(
            placed.created_at,
            RowDatasetVersionMeta::Inline(_)
        ));
        assert!(placed.file.is_none());

        dataset
            .update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, "true")])
            .await
            .unwrap();
        assert_eq!(
            inline_row_lineage_max_bytes(&dataset).unwrap(),
            Some(DEFAULT_INLINE_ROW_LINEAGE_MAX_BYTES)
        );
        let placed = place_row_lineage(&dataset, &lineage).await.unwrap();
        assert!(
            matches!(placed.row_ids, RowIdMeta::Inline(_)),
            "a range sequence must stay inline, got {:?}",
            placed.row_ids
        );
        assert!(
            matches!(placed.last_updated_at, RowDatasetVersionMeta::Inline(_)),
            "a single-run sequence must stay inline, got {:?}",
            placed.last_updated_at
        );
        assert!(
            matches!(placed.created_at, RowDatasetVersionMeta::Column),
            "an alternating version sequence encodes past 200 KiB"
        );
        assert_eq!(
            placed.file.as_ref().unwrap().fields.as_ref(),
            [ROW_CREATED_AT_VERSION_FIELD_ID]
        );
    }

    /// What an update carries over is placed in full only once something
    /// spills: the commit resolves created-at versions from inline row ids but
    /// cannot from spilled ones, and it always stamps last-updated-at itself.
    #[rstest]
    #[case::nothing_spills(false, false)]
    #[case::row_ids_spill(true, false)]
    #[case::created_at_spills(false, true)]
    #[case::both_spill(true, true)]
    #[tokio::test]
    async fn carried_lineage_places_created_at_once_anything_spills(
        #[case] spill_row_ids: bool,
        #[case] spill_created_at: bool,
    ) {
        let dir = TempStrDir::default();
        let dataset = tiny_dataset(dir.as_str()).await;
        // Under a 100-byte budget a scattered or alternating sequence of 1,000
        // rows spills, and a range or a single run stays inline.
        let row_ids = if spill_row_ids {
            scattered_row_ids(1_000)
        } else {
            RowIdSequence::from(0..1_000)
        };
        let created_at = if spill_created_at {
            alternating_versions(1_000, 1)
        } else {
            RowDatasetVersionSequence::from_uniform_row_count(1_000, 1)
        };

        let mut fragment = Fragment::new(42);
        fragment.physical_rows = Some(1_000);
        place_carried_row_lineage(&dataset, 100, &row_ids, &created_at)
            .await
            .unwrap()
            .apply(&mut fragment);

        assert_eq!(
            matches!(fragment.row_id_meta, Some(RowIdMeta::Column)),
            spill_row_ids
        );
        assert_eq!(fragment.last_updated_at_version_meta, None);
        let placed_row_ids = load_row_id_sequence(&dataset, &fragment).await.unwrap();
        assert_eq!(
            placed_row_ids.iter().collect::<Vec<_>>(),
            row_ids.iter().collect::<Vec<_>>()
        );
        if !spill_row_ids && !spill_created_at {
            assert_eq!(fragment.created_at_version_meta, None);
            assert!(fragment.files.is_empty());
        } else {
            let spilled = [
                (spill_row_ids, ROW_ID_FIELD_ID),
                (spill_created_at, ROW_CREATED_AT_VERSION_FIELD_ID),
            ]
            .into_iter()
            .filter_map(|(spills, field_id)| spills.then_some(field_id))
            .collect::<Vec<_>>();
            assert_eq!(fragment.files.len(), 1);
            assert_eq!(fragment.files[0].fields.as_ref(), spilled.as_slice());
            assert_eq!(
                matches!(
                    fragment.created_at_version_meta,
                    Some(RowDatasetVersionMeta::Column)
                ),
                spill_created_at
            );
            let placed_created_at =
                load_row_version_sequence(&dataset, &fragment, RowVersionKind::CreatedAt)
                    .await
                    .unwrap()
                    .expect("created-at versions are placed once anything spills");
            assert_eq!(versions_of(&placed_created_at), versions_of(&created_at));
        }
    }

    /// The format allows the columns only in v2 files, so a legacy v1 table
    /// keeps everything inline however it is configured.
    #[tokio::test]
    async fn a_legacy_v1_table_never_spills() {
        let dir = TempStrDir::default();
        let mut dataset = tiny_dataset_with_version(dir.as_str(), LanceFileVersion::Legacy).await;
        spill_everything(&mut dataset).await;
        assert_eq!(inline_row_lineage_max_bytes(&dataset).unwrap(), None);

        let lineage = RowLineage {
            row_ids: RowIdSequence::from(0..20_000),
            created_at: alternating_versions(20_000, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(20_000, 1),
        };
        let placed = place_row_lineage(&dataset, &lineage).await.unwrap();
        assert!(matches!(placed.row_ids, RowIdMeta::Inline(_)));
        assert!(matches!(
            placed.created_at,
            RowDatasetVersionMeta::Inline(_)
        ));
        assert!(matches!(
            placed.last_updated_at,
            RowDatasetVersionMeta::Inline(_)
        ));
        assert!(placed.file.is_none());
    }

    /// Compaction writes a sequence type into its data files only when it is
    /// over the budget in every output fragment. A type over it in only some
    /// of them sends the task down the per-fragment path, so the sequences
    /// that fit stay inline.
    #[rstest]
    #[case::all_over(
        vec![scattered_row_ids(500), scattered_row_ids(500)],
        RowLineagePlan::InFile(RowLineageSpill { row_ids: true, ..Default::default() })
    )]
    #[case::none_over(
        vec![RowIdSequence::from(0..500), RowIdSequence::from(500..1000)],
        RowLineagePlan::InFile(RowLineageSpill::default())
    )]
    #[case::mixed(
        vec![RowIdSequence::from(0..500), scattered_row_ids(500)],
        RowLineagePlan::PerFragment
    )]
    fn plan_row_lineage_spill_decides_per_kind(
        #[case] row_ids: Vec<RowIdSequence>,
        #[case] expected: RowLineagePlan,
    ) {
        // Single-run version sequences encode to a few bytes, far under the
        // budget, so the row ids alone decide.
        let lineages = row_ids
            .into_iter()
            .map(|row_ids| {
                let created_at =
                    RowDatasetVersionSequence::from_uniform_row_count(row_ids.len(), 1);
                RowLineage {
                    row_ids,
                    last_updated_at: created_at.clone(),
                    created_at,
                }
            })
            .collect::<Vec<_>>();
        assert_eq!(plan_row_lineage_spill(100, &lineages), expected);
    }

    /// Opt the table into spilling, at a zero inline budget so every sequence
    /// spills regardless of size: reaching the natural 200 KiB threshold needs
    /// ~25k scattered rows, more than these tests need to prove.
    async fn spill_everything(dataset: &mut Dataset) {
        dataset
            .update_config([
                (SPILL_ROW_LINEAGE_CONFIG_KEY, "true"),
                (INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "0"),
            ])
            .await
            .unwrap();
    }

    /// The user columns of a test table: its key column `i`, and possibly one
    /// more column next to it.
    #[derive(Clone, Copy, Debug)]
    enum UserColumns {
        KeyOnly,
        /// Adds `meta: struct<a: int32, b: utf8>`, which from 2.1 on takes one
        /// physical column per child and none for the struct itself.
        WithStruct,
        /// Adds `tags: list<utf8>`, which in 2.0 takes one physical column for
        /// the list and one for its items.
        WithList,
        /// Adds `j: int32` holding the key again, so a schema change has a
        /// column to rename, drop or cast while `i` still identifies every
        /// row.
        WithCopy,
        WithTwoCopies,
    }

    /// A batch of `columns` holding `keys` in column `i`.
    fn keyed_batch(columns: UserColumns, keys: std::ops::Range<i32>) -> RecordBatch {
        let mut fields = vec![Field::new("i", DataType::Int32, false)];
        let mut arrays: Vec<ArrayRef> = vec![Arc::new(Int32Array::from_iter_values(keys.clone()))];
        match columns {
            UserColumns::KeyOnly => {}
            UserColumns::WithStruct => {
                let a: ArrayRef = Arc::new(Int32Array::from_iter_values(keys.clone()));
                let b: ArrayRef = Arc::new(StringArray::from_iter_values(
                    keys.map(|key| format!("b{key}")),
                ));
                let meta = StructArray::from(vec![
                    (Arc::new(Field::new("a", DataType::Int32, true)), a),
                    (Arc::new(Field::new("b", DataType::Utf8, true)), b),
                ]);
                fields.push(Field::new("meta", meta.data_type().clone(), true));
                arrays.push(Arc::new(meta));
            }
            UserColumns::WithList => {
                let mut tags = ListBuilder::new(StringBuilder::new());
                for key in keys {
                    tags.values().append_value(format!("t{key}"));
                    tags.append(true);
                }
                let tags = tags.finish();
                fields.push(Field::new("tags", tags.data_type().clone(), true));
                arrays.push(Arc::new(tags));
            }
            UserColumns::WithCopy | UserColumns::WithTwoCopies => {
                fields.push(Field::new("j", DataType::Int32, true));
                arrays.push(Arc::new(Int32Array::from_iter_values(keys.clone())));
                if matches!(columns, UserColumns::WithTwoCopies) {
                    fields.push(Field::new("k", DataType::Int32, true));
                    arrays.push(Arc::new(Int32Array::from_iter_values(keys)));
                }
            }
        }
        RecordBatch::try_new(Arc::new(ArrowSchema::new(fields)), arrays).unwrap()
    }

    /// A stable-row-id dataset built from `chunks` separate appends, so
    /// compacting it has several sequences to concatenate.
    async fn appended_dataset(uri: &str, chunks: i32, rows_per_chunk: i32) -> Dataset {
        appended_dataset_with(uri, chunks, rows_per_chunk, UserColumns::KeyOnly, None).await
    }

    /// [`appended_dataset`] with the given user columns, written in `version`,
    /// or the default version when that is `None`.
    async fn appended_dataset_with(
        uri: &str,
        chunks: i32,
        rows_per_chunk: i32,
        columns: UserColumns,
        version: Option<LanceFileVersion>,
    ) -> Dataset {
        let mut dataset: Option<Dataset> = None;
        for chunk in 0..chunks {
            let keys = (chunk * rows_per_chunk)..((chunk + 1) * rows_per_chunk);
            let batch = keyed_batch(columns, keys);
            let schema = batch.schema();
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
            dataset = Some(
                Dataset::write(
                    reader,
                    uri,
                    Some(WriteParams {
                        enable_stable_row_ids: true,
                        data_storage_version: version,
                        mode: if chunk == 0 {
                            WriteMode::Create
                        } else {
                            WriteMode::Append
                        },
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
        }
        dataset.unwrap()
    }

    fn one_fragment() -> CompactionOptions {
        CompactionOptions {
            target_rows_per_fragment: 1_000,
            ..Default::default()
        }
    }

    /// The lineage columns of every row, in scan order.
    async fn collect_lineage(dataset: &Dataset) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
        let mut scanner = dataset.scan();
        scanner
            .project(&[ROW_ID, ROW_CREATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION])
            .unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let column = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        (
            column(ROW_ID),
            column(ROW_CREATED_AT_VERSION),
            column(ROW_LAST_UPDATED_AT_VERSION),
        )
    }

    /// The table [`compaction_spills_and_reads_back_row_lineage`] compacts,
    /// and the fragments the compaction writes from it.
    #[derive(Clone, Copy, Debug)]
    enum CompactionShape {
        /// Four appends of 250 rows, compacted into one fragment.
        OneOutput,
        /// Three appends of 250 rows under a 300-row target. They make one
        /// task, which writes them as two fragments of 375 rows, so the
        /// hidden columns have to break at the row the writer ends a file.
        TwoOutputs,
        /// Four appends of 250 rows with every seventh row deleted, compacted
        /// into one fragment of the 857 left. A deleted row leaves the lineage
        /// sequences at the offset it leaves the data.
        WithDeletions,
    }

    /// Compaction writes the spilled columns after the user columns of each
    /// file it writes. A column index counts physical columns, so after a
    /// struct, or a list in 2.0, a lineage column's index no longer matches
    /// its position among the file's top-level fields.
    #[rstest]
    #[case::flat(UserColumns::KeyOnly, None, CompactionShape::OneOutput)]
    #[case::nested_v2_2(
        UserColumns::WithStruct,
        Some(LanceFileVersion::V2_2),
        CompactionShape::OneOutput
    )]
    #[case::list_v2_0(
        UserColumns::WithList,
        Some(LanceFileVersion::V2_0),
        CompactionShape::OneOutput
    )]
    #[case::multi_output(UserColumns::KeyOnly, None, CompactionShape::TwoOutputs)]
    #[case::with_deletions(UserColumns::KeyOnly, None, CompactionShape::WithDeletions)]
    #[tokio::test]
    async fn compaction_spills_and_reads_back_row_lineage(
        #[case] columns: UserColumns,
        #[case] version: Option<LanceFileVersion>,
        #[case] shape: CompactionShape,
    ) {
        let (appends, target_rows_per_fragment, output_rows) = match shape {
            CompactionShape::OneOutput => (4, 1_000, vec![1_000]),
            CompactionShape::TwoOutputs => (3, 300, vec![375, 375]),
            CompactionShape::WithDeletions => (4, 1_000, vec![857]),
        };
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset_with(uri, appends, 250, columns, version).await;
        spill_everything(&mut dataset).await;
        if matches!(shape, CompactionShape::WithDeletions) {
            dataset.delete("i % 7 = 0").await.unwrap();
        }
        // One version per append, so the compacted created-at sequence has a
        // run per append rather than one.
        let before = collect_rows(&dataset).await;
        let created_at_versions = before
            .iter()
            .map(|(_, _, created_at, _)| *created_at)
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(created_at_versions.len(), appends as usize);

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        let written_rows = fragments
            .iter()
            .map(|fragment| fragment.metadata().physical_rows.unwrap())
            .collect::<Vec<_>>();
        assert_eq!(written_rows, output_rows);
        for fragment in &fragments {
            let metadata = fragment.metadata();
            assert!(
                matches!(metadata.row_id_meta, Some(RowIdMeta::Column))
                    && matches!(
                        metadata.created_at_version_meta,
                        Some(RowDatasetVersionMeta::Column)
                    )
                    && matches!(
                        metadata.last_updated_at_version_meta,
                        Some(RowDatasetVersionMeta::Column)
                    ),
                "compaction must spill every sequence under a zero budget, got {metadata:?}"
            );
            // The three columns ride in the fragment's own data file, after
            // the user columns, so the fragment has no extra file to
            // reference. Their column indices continue from the last physical
            // user column.
            assert_eq!(metadata.files.len(), 1);
            let data_file = &metadata.files[0];
            let (user_fields, lineage_fields) =
                data_file.fields.split_at(data_file.fields.len() - 3);
            assert!(
                user_fields.iter().all(|field| *field >= 0),
                "unexpected data file fields {:?}",
                data_file.fields
            );
            assert_eq!(
                lineage_fields,
                [
                    ROW_ID_FIELD_ID,
                    ROW_CREATED_AT_VERSION_FIELD_ID,
                    ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
                ]
            );
            let (user_columns, lineage_columns) =
                data_file.column_indices.split_at(user_fields.len());
            let next = user_columns.iter().filter(|column| **column >= 0).count() as i32;
            assert_eq!(lineage_columns, [next, next + 1, next + 2]);
            for field_id in data_file.fields.iter().filter(|id| **id < 0) {
                assert_eq!(
                    metadata.row_lineage_file(*field_id).unwrap(),
                    Some(data_file)
                );
            }
            // Each fragment's columns hold its own rows and no others.
            let row_ids = load_row_id_sequence(&dataset, metadata).await.unwrap();
            assert_eq!(Some(row_ids.len() as usize), metadata.physical_rows);
        }
        assert_ne!(
            dataset.manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE,
            0,
            "a spilled sequence must set the reader feature flag"
        );
        assert_ne!(
            dataset.manifest.writer_feature_flags & FLAG_SPILLED_ROW_LINEAGE,
            0,
            "a spilled sequence must set the writer feature flag"
        );

        // The lineage survives the rewrite and is still served through the
        // ordinary scan path, now from the data file columns.
        assert_eq!(collect_rows(&dataset).await, before);
        // `validate_stable_row_ids` reads every fragment's sequences back and
        // checks them against the fragment length, so this covers the loaders
        // independently of the scan.
        dataset.validate().await.unwrap();

        // Re-opened cold, so nothing is served from this process's caches.
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(collect_rows(&reopened).await, before);
        let mut row_ids = Vec::with_capacity(before.len());
        let mut created_at = Vec::with_capacity(before.len());
        for fragment in reopened.get_fragments() {
            let metadata = fragment.metadata();
            let row_id_sequence = load_row_id_sequence(&reopened, metadata).await.unwrap();
            row_ids.extend(row_id_sequence.iter());
            let kind = RowVersionKind::CreatedAt;
            let created_at_sequence = load_row_version_sequence(&reopened, metadata, kind)
                .await
                .unwrap()
                .expect("a compacted fragment carries created-at versions");
            created_at.extend(created_at_sequence.versions());
        }
        let expected_row_ids = before.iter().map(|(_, row_id, _, _)| *row_id);
        assert_eq!(row_ids, expected_row_ids.collect::<Vec<_>>());
        let expected_created_at = before.iter().map(|(_, _, created, _)| *created);
        assert_eq!(created_at, expected_created_at.collect::<Vec<_>>());

        // A take by row id resolves each id through the index built from the
        // loaded sequences, so a sequence cut at the wrong row returns the
        // wrong key.
        let (sample_keys, sample_ids): (Vec<i32>, Vec<u64>) = before
            .iter()
            .step_by(61)
            .map(|(key, row_id, _, _)| (*key, *row_id))
            .unzip();
        let taken = reopened
            .take_rows(&sample_ids, reopened.schema().project(&["i"]).unwrap())
            .await
            .unwrap();
        let taken_keys = taken["i"].as_primitive::<Int32Type>().values().to_vec();
        assert_eq!(taken_keys, sample_keys);
    }

    /// Binary-copy compaction copies the input files page by page and cannot
    /// add columns to them, so its spilled lineage goes to a separate file.
    #[tokio::test]
    async fn binary_copy_compaction_spills_to_a_separate_file() {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, 250).await;
        spill_everything(&mut dataset).await;
        let before = collect_lineage(&dataset).await;

        compact_files(
            &mut dataset,
            CompactionOptions {
                compaction_mode: Some(CompactionMode::ForceBinaryCopy),
                ..one_fragment()
            },
            None,
        )
        .await
        .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        let metadata = fragments[0].metadata();
        assert!(
            matches!(metadata.row_id_meta, Some(RowIdMeta::Column)),
            "compaction must spill the row ids under a zero inline budget, got {metadata:?}"
        );
        // The copied data file carries only the user column; the lineage
        // follows it as a file of its own.
        assert_eq!(metadata.files.len(), 2);
        assert!(metadata.files[0].fields.iter().all(|field| *field >= 0));
        assert_eq!(
            metadata.files[1].fields.as_ref(),
            [
                ROW_ID_FIELD_ID,
                ROW_CREATED_AT_VERSION_FIELD_ID,
                ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
            ]
        );
        assert_eq!(collect_lineage(&dataset).await, before);
        dataset.validate().await.unwrap();

        // The lineage-only file holds no dead user column, so it is no reason
        // to compact the fragment again.
        let plan = plan_compaction(&dataset, &one_fragment()).await.unwrap();
        assert_eq!(plan.num_tasks(), 0);
    }

    /// A second compaction reads the lineage back from the columns the first
    /// one wrote into the data file. Its scan must not return those columns
    /// with the user data: the task appends the lineage columns itself, and a
    /// second copy would clash by name.
    #[rstest]
    #[case::keep_spilling(true, None)]
    #[case::disable_spilling(false, None)]
    #[case::one_byte_over_budget(true, Some(false))]
    #[case::exactly_at_budget(true, Some(true))]
    #[tokio::test]
    async fn compact_twice_reads_back_in_file_lineage(
        #[case] keep_spilling: bool,
        #[case] at_inline_budget: Option<bool>,
    ) {
        const CHUNK_ROWS: i32 = 49_152;
        const ROWS: i32 = 4 * CHUNK_ROWS;
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, CHUNK_ROWS).await;
        let options = CompactionOptions {
            target_rows_per_fragment: ROWS as usize,
            ..one_fragment()
        };
        spill_everything(&mut dataset).await;
        compact_files(&mut dataset, options.clone(), None)
            .await
            .unwrap();
        assert_eq!(dataset.manifest.fragments.len(), 1);
        let first_compaction_version = dataset.version().version;
        if !keep_spilling {
            let before = collect_rows(&dataset).await;
            dataset
                .update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, "false")])
                .await
                .unwrap();
            // Disabling future spills must not prevent a fresh reader from
            // opening or loading sequences that are already stored in files.
            dataset = Dataset::open(uri).await.unwrap();
            assert_eq!(collect_rows(&dataset).await, before);
            assert!(dataset.manifest.fragments[0].has_spilled_row_lineage());
            assert_ne!(
                dataset.manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE,
                0
            );
        }
        // Include both sides of a 64K lineage decode boundary.
        dataset
            .delete("i % 7 = 0 OR i = 65535 OR i = 65536")
            .await
            .unwrap();
        let before = collect_rows(&dataset).await;
        let expected = (0..ROWS).filter(|key| key % 7 != 0 && ![65_535, 65_536].contains(key));
        assert!(
            before
                .iter()
                .map(|row| (row.0, row.1))
                .eq(expected.map(|key| (key, key as u64)))
        );
        let encoded_bytes = if let Some(at_budget) = at_inline_budget {
            // The pre-spill input has one contiguous range. Derive the exact
            // inline size from that range and the known deletions.
            let mut expected_row_ids = RowIdSequence::from(0..ROWS as u64);
            expected_row_ids
                .mask((0..ROWS as u32).filter(|key| key % 7 == 0 || [65_535, 65_536].contains(key)))
                .unwrap();
            let bytes = write_row_ids(&expected_row_ids).len();
            let limit = bytes - usize::from(!at_budget);
            dataset
                .update_config([(
                    INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY.to_owned(),
                    limit.to_string(),
                )])
                .await
                .unwrap();
            Some(bytes)
        } else {
            None
        };

        let metrics = compact_files(&mut dataset, options, None).await.unwrap();
        assert_eq!(metrics.fragments_removed, 1);

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        let metadata = fragments[0].metadata();
        assert_eq!(metadata.physical_rows, Some(before.len()));
        assert_eq!(metadata.files.len(), 1, "{metadata:?}");
        let expected_spill = keep_spilling && at_inline_budget != Some(true);
        let expected_fields: &[i32] = if at_inline_budget == Some(false) {
            &[0, ROW_ID_FIELD_ID]
        } else if expected_spill {
            &[
                0,
                ROW_ID_FIELD_ID,
                ROW_CREATED_AT_VERSION_FIELD_ID,
                ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
            ]
        } else {
            &[0]
        };
        assert_eq!(metadata.files[0].fields.as_ref(), expected_fields);
        assert_eq!(metadata.has_spilled_row_lineage(), expected_spill);
        if at_inline_budget == Some(true) {
            let Some(RowIdMeta::Inline(row_ids)) = &metadata.row_id_meta else {
                panic!("row IDs at the inline limit should remain inline");
            };
            assert_eq!(Some(row_ids.len()), encoded_bytes);
        }
        for flags in [
            dataset.manifest.reader_feature_flags,
            dataset.manifest.writer_feature_flags,
        ] {
            assert_eq!(flags & FLAG_SPILLED_ROW_LINEAGE != 0, expected_spill);
        }
        assert_eq!(collect_rows(&dataset).await, before);
        dataset.validate().await.unwrap();

        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(collect_rows(&reopened).await, before);
        for size in [1, 100, 10_000] {
            let expected_keys: Vec<_> = before.iter().rev().take(size).map(|row| row.0).collect();
            let ids: Vec<_> = expected_keys.iter().map(|key| *key as u64).collect();
            let projection =
                crate::dataset::ProjectionRequest::from_columns(["i"], reopened.schema());
            let batch = reopened.take_rows(&ids, projection).await.unwrap();
            assert_eq!(
                batch["i"].as_primitive::<Int32Type>().values().as_ref(),
                expected_keys.as_slice()
            );
        }
        let last_key = before.last().unwrap().0;
        let projection = crate::dataset::ProjectionRequest::from_columns(["i"], reopened.schema());
        let batch = reopened
            .take_rows(
                &[last_key as u64, 65_535, ROWS as u64, last_key as u64],
                projection,
            )
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[last_key, last_key]
        );
        let previous = reopened
            .checkout_version(first_compaction_version)
            .await
            .unwrap();
        assert!(
            collect_rows(&previous)
                .await
                .into_iter()
                .map(|row| (row.0, row.1))
                .eq((0..ROWS).map(|key| (key, key as u64)))
        );
    }

    #[tokio::test]
    async fn compaction_preserves_unsorted_spilled_ids_after_deletion() {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = tiny_dataset_with_version(uri, LanceFileVersion::V2_2).await;
        spill_everything(&mut dataset).await;

        let lineage = RowLineage {
            row_ids: RowIdSequence::from([10, 70_000, 12, 11].as_slice()),
            created_at: RowDatasetVersionSequence::from_uniform_row_count(4, 1),
            last_updated_at: RowDatasetVersionSequence::from_uniform_row_count(4, 1),
        };
        let placed = place_row_lineage(&dataset, &lineage).await.unwrap();
        assert!(matches!(placed.row_ids, RowIdMeta::Column));
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.version += 1;
        manifest.next_row_id = 70_001;
        placed.apply(&mut Arc::make_mut(&mut manifest.fragments)[0]);
        crate::dataset::write_manifest_file(
            dataset.table_state.object_store.as_ref(),
            dataset.table_state.commit_handler.as_ref(),
            &dataset.table_state.base,
            &mut manifest,
            None,
            &ManifestBuildConfig::default(),
            dataset.manifest_location().naming_scheme,
            None,
            true,
        )
        .await
        .unwrap();

        let mut dataset = Dataset::open(uri).await.unwrap();
        dataset.delete("i = 3").await.unwrap();
        let metrics = compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();
        assert_eq!(metrics.fragments_removed, 1);

        let reopened = Dataset::open(uri).await.unwrap();
        assert!(reopened.manifest.fragments[0].has_spilled_row_lineage());
        assert!(
            collect_rows(&reopened)
                .await
                .into_iter()
                .map(|(key, id, _, _)| (key, id))
                .eq([(1, 10), (2, 70_000), (4, 11)])
        );
        let projection = crate::dataset::ProjectionRequest::from_columns(["i"], reopened.schema());
        let batch = reopened
            .take_rows(&[70_000, 10, 12, 11, 4_464], projection)
            .await
            .unwrap();
        assert_eq!(
            batch["i"].as_primitive::<Int32Type>().values().as_ref(),
            &[2, 1, 4]
        );
    }

    /// Cleanup decides what to delete by walking
    /// [`Fragment::referenced_lance_files`], so the file carrying a spilled
    /// sequence has to be reachable from there. If it were not, an ordinary
    /// cleanup would delete a live file and leave the fragment claiming row
    /// ids it can no longer read. A reencoding compaction writes the lineage
    /// into the fragment's data file, which cleanup keeps for the user columns
    /// anyway; binary copy writes a file holding nothing but lineage, which
    /// only the lineage keeps.
    #[rstest]
    #[case::in_file(CompactionMode::Reencode)]
    #[case::lineage_file(CompactionMode::ForceBinaryCopy)]
    #[tokio::test]
    async fn cleanup_keeps_a_live_spilled_file(#[case] mode: CompactionMode) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, 250).await;
        spill_everything(&mut dataset).await;
        let before = collect_lineage(&dataset).await;

        compact_files(
            &mut dataset,
            CompactionOptions {
                compaction_mode: Some(mode),
                ..one_fragment()
            },
            None,
        )
        .await
        .unwrap();

        // Pin the layout, so each case keeps covering the file it is named
        // after.
        let fragments = dataset.get_fragments();
        let metadata = fragments[0].metadata();
        let carrier = metadata
            .row_lineage_file(ROW_ID_FIELD_ID)
            .unwrap()
            .expect("compaction must spill under a zero inline budget");
        if matches!(mode, CompactionMode::ForceBinaryCopy) {
            assert_eq!(metadata.files.len(), 2, "{metadata:?}");
            assert_eq!(carrier, &metadata.files[1]);
            assert!(
                carrier.fields.iter().all(|field| *field < 0),
                "binary copy must write a lineage-only file: {metadata:?}"
            );
        } else {
            assert_eq!(metadata.files.len(), 1, "{metadata:?}");
            assert_eq!(carrier, &metadata.files[0]);
        }
        let on_disk = std::path::Path::new(uri).join("data").join(&carrier.path);
        assert!(on_disk.exists(), "no spilled file written at {on_disk:?}");

        // Everything written so far is older than this instant, so the
        // pre-compaction versions and their data files are all candidates.
        let removed = cleanup_old_versions(
            &dataset,
            CleanupPolicyBuilder::default()
                .before_timestamp(Utc::now())
                .delete_unverified(true)
                .build(),
        )
        .await
        .unwrap();
        assert!(
            removed.old_versions > 0,
            "expected the pre-compaction versions to be cleaned up"
        );
        assert!(
            on_disk.exists(),
            "cleanup deleted the live spilled row lineage file at {on_disk:?}"
        );

        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(collect_lineage(&reopened).await, before);
    }
    /// Every row's key, row id, created-at and last-updated-at version.
    async fn collect_rows(dataset: &Dataset) -> Vec<(i32, u64, u64, u64)> {
        let mut scanner = dataset.scan();
        scanner
            .project(&[
                "i",
                ROW_ID,
                ROW_CREATED_AT_VERSION,
                ROW_LAST_UPDATED_AT_VERSION,
            ])
            .unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let u64s = |name: &str| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<UInt64Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        let keys = batch
            .column_by_name("i")
            .unwrap()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .to_vec();
        let (ids, created, updated) = (
            u64s(ROW_ID),
            u64s(ROW_CREATED_AT_VERSION),
            u64s(ROW_LAST_UPDATED_AT_VERSION),
        );
        keys.into_iter()
            .zip(ids)
            .zip(created)
            .zip(updated)
            .map(|(((key, id), created), updated)| (key, id, created, updated))
            .collect()
    }

    fn by_key(rows: &[(i32, u64, u64, u64)]) -> std::collections::BTreeMap<i32, (u64, u64, u64)> {
        rows.iter()
            .map(|(key, id, created, updated)| (*key, (*id, *created, *updated)))
            .collect()
    }

    /// Updating rows whose lineage is spilled keeps every row's created-at
    /// version. The update's scan reads each rewritten row's created-at
    /// version, spilled column included. When what the update carries over
    /// spills again, the writer places those versions and the commit only
    /// stamps last-updated-at; when it fits inline, the commit resolves them
    /// from the row ids, reading the source fragment's spilled sequences ahead
    /// of the build. Deleted rows and a selection across the compacted
    /// fragment's created-at runs mean a version read at the wrong offset
    /// would show up as a neighbour's.
    #[rstest]
    #[case::writer_spills(true)]
    #[case::commit_resolves(false)]
    #[tokio::test]
    async fn updating_rows_with_spilled_lineage_keeps_their_created_at(
        #[case] update_spills: bool,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, 250).await;
        spill_everything(&mut dataset).await;
        compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();
        // Deleted rows move the compacted fragment's scan positions away from
        // its physical offsets, which its lineage is indexed by.
        dataset.delete("i % 7 = 0").await.unwrap();
        if !update_spills {
            // A budget the update's carried-over lineage fits in, which leaves
            // resolving the created-at versions to the commit.
            dataset
                .update_config([(INLINE_ROW_LINEAGE_MAX_BYTES_CONFIG_KEY, "1000000")])
                .await
                .unwrap();
        }
        let before = by_key(&collect_rows(&dataset).await);
        let selected = |key: i32| (240..260).contains(&key) || (745..755).contains(&key);
        // The selection spans the run boundaries at 250, between the first
        // and second appends, and at 750, between the third and fourth.
        assert_eq!(
            before
                .iter()
                .filter(|(key, _)| selected(**key))
                .map(|(_, (_, created, _))| *created)
                .collect::<std::collections::BTreeSet<_>>(),
            std::collections::BTreeSet::from([1, 2, 3, 4])
        );

        let updated = UpdateBuilder::new(Arc::new(dataset))
            .update_where("(i >= 240 AND i < 260) OR (i >= 745 AND i < 755)")
            .unwrap()
            .set("i", "i + 10000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let updated = updated.new_dataset.as_ref();
        let update_version = updated.version().version;
        let rewritten = updated
            .manifest
            .fragments
            .last()
            .expect("the update adds a fragment");
        assert_eq!(
            matches!(rewritten.row_id_meta, Some(RowIdMeta::Column)),
            update_spills,
            "{rewritten:?}"
        );
        assert_eq!(
            matches!(
                rewritten.created_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            ),
            update_spills,
            "{rewritten:?}"
        );

        // Each rewritten row keeps its id and its created-at, and is stamped
        // with the update's version; every other row is untouched.
        let after = by_key(&collect_rows(updated).await);
        assert_eq!(after.len(), before.len());
        for (key, (id, created, updated_at)) in before.iter() {
            if selected(*key) {
                assert_eq!(
                    after[&(key + 10000)],
                    (*id, *created, update_version),
                    "row {key}"
                );
            } else {
                assert_eq!(after[key], (*id, *created, *updated_at), "row {key}");
            }
        }
        updated.validate().await.unwrap();
    }

    /// merge_insert rewrites the matched rows and appends the inserted ones in
    /// one fragment; the former keep their lineage, the latter start at the
    /// commit version. Both resolve through the read-ahead spilled sequences.
    #[tokio::test]
    async fn merge_insert_on_spilled_table_keeps_matched_lineage() {
        use crate::dataset::{MergeInsertBuilder, WhenMatched, WhenNotMatched};

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, 250).await;
        spill_everything(&mut dataset).await;
        compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();
        let before = by_key(&collect_rows(&dataset).await);

        // Keys 300 and 700 exist and were appended at different versions;
        // 5000 does not exist and is inserted.
        let schema = test_schema();
        let source = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![300, 700, 5000]))],
        )
        .unwrap();
        let (merged, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["i".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::InsertAll)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new([Ok(source)], schema)))
            .await
            .unwrap();
        assert_eq!((stats.num_updated_rows, stats.num_inserted_rows), (2, 1));
        let merge_version = merged.version().version;
        let after = by_key(&collect_rows(&merged).await);

        for key in [300, 700] {
            let (id, created, _) = before[&key];
            assert_eq!(after[&key], (id, created, merge_version), "row {key}");
        }
        let (_, created, updated) = after[&5000];
        assert_eq!((created, updated), (merge_version, merge_version));
        for (key, lineage) in before.iter().filter(|(key, _)| ![300, 700].contains(key)) {
            assert_eq!(after[key], *lineage, "row {key} must be untouched");
        }
        merged.validate().await.unwrap();
    }

    /// A partial column rewrite patches an existing fragment in place and
    /// stamps only the patched rows' last-updated-at, which means overlaying
    /// the fragment's existing sequence; on a spilled fragment that sequence
    /// is read ahead of the commit and the refreshed one goes back inline.
    #[tokio::test]
    async fn partial_column_rewrite_on_spilled_fragment_stamps_only_matched_rows() {
        use crate::dataset::{
            MergeInsertBuilder, MergeInsertWriteMode, WhenMatched, WhenNotMatched,
        };

        let dir = TempStrDir::default();
        let uri = dir.as_str();
        // A third column keeps the patch source a strict subset of the schema,
        // which is what makes this an in-place column rewrite.
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, true),
            Field::new("other", DataType::Utf8, true),
        ]));
        let mut dataset: Option<Dataset> = None;
        for chunk in 0..4 {
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(
                        (chunk * 250)..((chunk + 1) * 250),
                    )),
                    Arc::new(StringArray::from(vec!["t"; 250])),
                    Arc::new(StringArray::from(vec!["o"; 250])),
                ],
            )
            .unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
            dataset = Some(
                Dataset::write(
                    reader,
                    uri,
                    Some(WriteParams {
                        enable_stable_row_ids: true,
                        mode: if chunk == 0 {
                            WriteMode::Create
                        } else {
                            WriteMode::Append
                        },
                        ..Default::default()
                    }),
                )
                .await
                .unwrap(),
            );
        }
        let mut dataset = dataset.unwrap();
        spill_everything(&mut dataset).await;
        compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();
        assert!(
            matches!(
                dataset.get_fragments()[0]
                    .metadata()
                    .last_updated_at_version_meta,
                Some(RowDatasetVersionMeta::Column)
            ),
            "the fixture must start with spilled last-updated-at versions"
        );
        let before = by_key(&collect_rows(&dataset).await);

        let source_schema = Arc::new(ArrowSchema::new(vec![
            Field::new("i", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let source = RecordBatch::try_new(
            source_schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![300, 700])),
                Arc::new(StringArray::from(vec!["patched"; 2])),
            ],
        )
        .unwrap();
        let (patched, stats) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["i".into()])
            .unwrap()
            .when_matched(WhenMatched::UpdateAll)
            .when_not_matched(WhenNotMatched::DoNothing)
            .write_mode(MergeInsertWriteMode::RewriteColumns)
            .try_build()
            .unwrap()
            .execute_reader(Box::new(RecordBatchIterator::new(
                [Ok(source)],
                source_schema,
            )))
            .await
            .unwrap();
        assert_eq!(stats.num_updated_rows, 2);
        assert_eq!(
            patched.get_fragments().len(),
            1,
            "in-place patches add no fragment"
        );
        let patch_version = patched.version().version;
        let after = by_key(&collect_rows(&patched).await);

        for key in [300, 700] {
            let (id, created, _) = before[&key];
            assert_eq!(after[&key], (id, created, patch_version), "row {key}");
        }
        for (key, lineage) in before.iter().filter(|(key, _)| ![300, 700].contains(key)) {
            assert_eq!(after[key], *lineage, "row {key} must be untouched");
        }
        patched.validate().await.unwrap();
    }

    /// An update carries the rewritten rows' ids and created-at versions over
    /// and the commit stamps their last-updated-at version. On an opted-in
    /// table what the update carries over spills at write time -- it is known
    /// before the commit and a retry cannot change it -- while the commit's
    /// stamp stays inline. Without the opt-in everything stays inline and the
    /// lineage is the same.
    #[rstest]
    #[case::opted_in(true)]
    #[case::not_opted_in(false)]
    #[tokio::test]
    async fn update_places_the_rewritten_rows_lineage(#[case] opted_in: bool) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset(uri, 4, 250).await;
        if opted_in {
            spill_everything(&mut dataset).await;
        }
        let before = by_key(&collect_rows(&dataset).await);

        let updated = UpdateBuilder::new(Arc::new(dataset))
            .update_where("i >= 500")
            .unwrap()
            .set("i", "i + 10000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
        let updated = updated.new_dataset.as_ref();
        let update_version = updated.version().version;

        if opted_in {
            let rewritten = updated
                .get_fragments()
                .into_iter()
                .map(|fragment| fragment.metadata().clone())
                .find(|metadata| matches!(metadata.row_id_meta, Some(RowIdMeta::Column)))
                .expect("the rewritten rows' fragment must spill its row ids");
            assert!(
                matches!(
                    rewritten.created_at_version_meta,
                    Some(RowDatasetVersionMeta::Column)
                ),
                "the created-at versions must spill with the row ids"
            );
            // The lineage file is one of the fragment's files, after its data,
            // and holds only what the update carried over.
            assert_eq!(rewritten.files.len(), 2);
            assert_eq!(
                rewritten.files[1].fields.as_ref(),
                [ROW_ID_FIELD_ID, ROW_CREATED_AT_VERSION_FIELD_ID]
            );
            assert!(
                matches!(
                    rewritten.last_updated_at_version_meta,
                    Some(RowDatasetVersionMeta::Inline(_))
                ),
                "the commit stamps last-updated-at inline, got {:?}",
                rewritten.last_updated_at_version_meta
            );
            // The source fragments were plain appends, so this update is the
            // commit that first spills anything and has to raise the flag.
            assert_ne!(
                updated.manifest.reader_feature_flags & FLAG_SPILLED_ROW_LINEAGE,
                0,
                "a spilled sequence must set the reader feature flag"
            );
            assert_ne!(
                updated.manifest.writer_feature_flags & FLAG_SPILLED_ROW_LINEAGE,
                0,
                "a spilled sequence must set the writer feature flag"
            );
        } else {
            for fragment in updated.get_fragments() {
                assert!(
                    !fragment.metadata().has_spilled_row_lineage(),
                    "fragment {} spilled without the table opting in",
                    fragment.id()
                );
            }
        }

        let after = by_key(&collect_rows(updated).await);
        for (key, (id, created, updated_at)) in before.iter() {
            if *key >= 500 {
                assert_eq!(
                    after[&(key + 10000)],
                    (*id, *created, update_version),
                    "row {key}"
                );
            } else {
                assert_eq!(after[key], (*id, *created, *updated_at), "row {key}");
            }
        }
        updated.validate().await.unwrap();

        // Re-opened cold, so the lineage is read through the committed
        // manifest rather than from this process's caches.
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(by_key(&collect_rows(&reopened).await), after);
        reopened.validate().await.unwrap();
    }

    /// The write that spills the fixture's lineage ahead of a schema change.
    /// Both leave it in a lineage-only file next to the fragment's data.
    #[derive(Debug, Clone, Copy)]
    enum SpillingWrite {
        /// An update rewriting the rows with `i >= 500`.
        Update,
        /// A binary-copy compaction into a single fragment. A reencoding one
        /// would write the lineage next to `i` in the data file, which the
        /// schema change keeps for `i` alone.
        Compaction,
    }

    /// A change to column `j` that adds or removes no rows.
    #[derive(Debug, Clone, Copy)]
    enum SchemaChange {
        Rename,
        Drop,
        Cast,
    }

    /// A schema change keeps only the data files that still hold a schema
    /// field, and the reserved ids of spilled lineage never are one. Renames
    /// and drops commit a projection and a cast rewrites the column; each must
    /// keep the file carrying the lineage, which is its only copy. A data file
    /// holding the lineage next to user columns the change removes is covered
    /// by [`dropping_every_column_of_a_lineage_carrier_keeps_lineage_until_compaction`].
    #[rstest]
    #[case::update_then_rename(SpillingWrite::Update, SchemaChange::Rename)]
    #[case::update_then_drop(SpillingWrite::Update, SchemaChange::Drop)]
    #[case::update_then_cast(SpillingWrite::Update, SchemaChange::Cast)]
    #[case::compact_then_drop(SpillingWrite::Compaction, SchemaChange::Drop)]
    #[case::compact_then_cast(SpillingWrite::Compaction, SchemaChange::Cast)]
    #[tokio::test]
    async fn schema_change_keeps_spilled_lineage(
        #[case] spilling_write: SpillingWrite,
        #[case] change: SchemaChange,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset_with(uri, 4, 250, UserColumns::WithCopy, None).await;
        spill_everything(&mut dataset).await;
        match spilling_write {
            SpillingWrite::Update => {
                let updated = UpdateBuilder::new(Arc::new(dataset))
                    .update_where("i >= 500")
                    .unwrap()
                    .set("i", "i + 10000")
                    .unwrap()
                    .build()
                    .unwrap()
                    .execute()
                    .await
                    .unwrap();
                dataset = updated.new_dataset.as_ref().clone();
            }
            SpillingWrite::Compaction => {
                let options = CompactionOptions {
                    compaction_mode: Some(CompactionMode::ForceBinaryCopy),
                    ..one_fragment()
                };
                compact_files(&mut dataset, options, None).await.unwrap();
            }
        }
        // Each spilled fragment keeps its lineage in a file of its own, which
        // nothing but the lineage keeps alive through the schema change.
        let spilled = dataset
            .manifest
            .fragments
            .iter()
            .filter(|fragment| fragment.has_spilled_row_lineage())
            .collect::<Vec<_>>();
        assert!(
            !spilled.is_empty(),
            "the fixture must spill before the schema change"
        );
        for fragment in spilled {
            assert_eq!(fragment.files.len(), 2, "{fragment:?}");
            assert!(
                fragment.files[1].fields.iter().all(|field| *field < 0),
                "expected a lineage-only file: {fragment:?}"
            );
        }
        let before = by_key(&collect_rows(&dataset).await);

        let j = || ColumnAlteration::new("j".to_string());
        let changed = match change {
            SchemaChange::Rename => dataset.alter_columns(&[j().rename("k".to_string())]).await,
            SchemaChange::Drop => dataset.drop_columns(&["j"]).await,
            SchemaChange::Cast => dataset.alter_columns(&[j().cast_to(DataType::Int64)]).await,
        };
        changed.unwrap();

        let mut expected = before;
        if matches!(change, SchemaChange::Cast) {
            // A cast rewrites `j` in every fragment, which the commit records
            // as an update of every row; ids and created-at stay.
            let cast_version = dataset.version().version;
            for (_, _, updated_at) in expected.values_mut() {
                *updated_at = cast_version;
            }
        }
        assert_eq!(by_key(&collect_rows(&dataset).await), expected);
        dataset.validate().await.unwrap();

        // Re-opened cold, so the lineage is read back from the committed files.
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(by_key(&collect_rows(&reopened).await), expected);
    }

    /// How [`dropping_every_column_of_a_lineage_carrier_keeps_lineage_until_compaction`]
    /// takes every user column away from the data file that compaction wrote
    /// the lineage into.
    #[derive(Debug, Clone, Copy)]
    enum CarrierChange {
        /// `k` is added in a file of its own and `i` and `j` are dropped. A
        /// drop leaves the files it keeps as they are, so the data file still
        /// lists the ids of `i` and `j`, which the schema no longer has.
        Drop,
        /// The remaining column is all null, leaving only the lineage carrier.
        DropForNulls,
        /// `i` and `j` are cast. A cast rewrites the columns under new field
        /// ids into a new file and leaves their old ids, now dead, in the data
        /// file.
        Cast,
        /// `i` and `j` are rewritten under their own field ids by a
        /// `DataReplacement`, which tombstones them in the data file.
        Replace,
    }

    /// Compaction writes the lineage into the fragment's data file, which
    /// then outlives its user columns. It stays, as the lineage's only copy,
    /// and neither reads nor `validate` open it for user data. The next
    /// compaction rewrites the fragment, which moves the lineage next to the
    /// live columns and lets the old file go. Binary copy cannot rewrite it,
    /// so a compaction restricted to binary copy leaves the fragment alone
    /// rather than planning a task that fails.
    #[rstest]
    #[case::drop(CarrierChange::Drop)]
    #[case::drop_for_nulls(CarrierChange::DropForNulls)]
    #[case::cast(CarrierChange::Cast)]
    #[case::replace(CarrierChange::Replace)]
    #[tokio::test]
    async fn dropping_every_column_of_a_lineage_carrier_keeps_lineage_until_compaction(
        #[case] change: CarrierChange,
    ) {
        let dir = TempStrDir::default();
        let uri = dir.as_str();
        let mut dataset = appended_dataset_with(uri, 4, 250, UserColumns::WithCopy, None).await;
        spill_everything(&mut dataset).await;
        compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();
        let (row_ids, created_at, _) = collect_lineage(&dataset).await;

        // The ids the data file lists for `i` and `j` once the change is made.
        let carrier_user_fields = match change {
            CarrierChange::Drop | CarrierChange::DropForNulls => {
                // Dropping i and j leaves the carrier with no schema field.
                // An all-null k needs no file, so only the carrier remains.
                let transform = if matches!(change, CarrierChange::DropForNulls) {
                    NewColumnTransform::AllNulls(Arc::new(ArrowSchema::new(vec![Field::new(
                        "k",
                        DataType::Int32,
                        true,
                    )])))
                } else {
                    NewColumnTransform::SqlExpressions(vec![("k".into(), "i + 1".into())])
                };
                dataset.add_columns(transform, None, None).await.unwrap();
                dataset.drop_columns(&["i", "j"]).await.unwrap();
                [0, 1]
            }
            CarrierChange::Cast => {
                let alterations = [
                    ColumnAlteration::new("i".into()).cast_to(DataType::Int64),
                    ColumnAlteration::new("j".into()).cast_to(DataType::Int64),
                ];
                dataset.alter_columns(&alterations).await.unwrap();
                [0, 1]
            }
            CarrierChange::Replace => {
                let batch = keyed_batch(UserColumns::WithCopy, 0..1_000);
                let fragments = dataset.get_fragments();
                let replacement = fragments[0]
                    .write_columns(futures::stream::iter([Ok(batch)]), dataset.schema())
                    .await
                    .unwrap();
                let read_version = dataset.manifest.version;
                let operation = Operation::DataReplacement {
                    replacements: vec![replacement],
                    data_change: true,
                };
                dataset = Dataset::commit(
                    Arc::new(dataset),
                    operation,
                    Some(read_version),
                    None,
                    None,
                    Arc::new(Default::default()),
                    false,
                )
                .await
                .unwrap();
                [TOMBSTONE_FIELD_ID, TOMBSTONE_FIELD_ID]
            }
        };

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        let metadata = fragments[0].metadata();
        let carrier = metadata
            .row_lineage_file(ROW_ID_FIELD_ID)
            .unwrap()
            .expect("the schema change must keep the lineage carrier");
        let (user_fields, lineage_fields) = carrier.fields.split_at(2);
        assert_eq!(user_fields, carrier_user_fields, "{metadata:?}");
        assert_eq!(
            lineage_fields,
            [
                ROW_ID_FIELD_ID,
                ROW_CREATED_AT_VERSION_FIELD_ID,
                ROW_LAST_UPDATED_AT_VERSION_FIELD_ID
            ]
        );
        assert!(
            carrier
                .fields
                .iter()
                .all(|field_id| dataset.schema().field_by_id(*field_id).is_none()),
            "the carrier must have lost every user column: {metadata:?}"
        );
        if matches!(change, CarrierChange::DropForNulls) {
            assert_eq!(metadata.files.len(), 1);
            let reopened = Dataset::open(uri).await.unwrap();
            reopened.validate().await.unwrap();
            let batch = reopened.scan().try_into_batch().await.unwrap();
            assert_eq!(batch.num_rows(), row_ids.len());
            assert_eq!(batch["k"].null_count(), row_ids.len());

            // With no user file to measure, validation must still read and
            // check the length of the retained lineage.
            let mut corrupt = Dataset::open(uri).await.unwrap();
            Arc::make_mut(&mut Arc::make_mut(&mut corrupt.manifest).fragments)[0].physical_rows =
                Some(row_ids.len() + 1);
            let error = corrupt.validate().await.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(error.to_string().contains("physical rows"), "{error}");
        }
        dataset.validate().await.unwrap();
        // A change may stamp every row as updated, so only the row ids and
        // created-at versions are compared.
        let changed = collect_lineage(&dataset).await;
        assert_eq!((&changed.0, &changed.1), (&row_ids, &created_at));

        let binary_copy_only = CompactionOptions {
            compaction_mode: Some(CompactionMode::ForceBinaryCopy),
            ..one_fragment()
        };
        let plan = plan_compaction(&dataset, &binary_copy_only).await.unwrap();
        assert_eq!(plan.num_tasks(), 0);

        compact_files(&mut dataset, one_fragment(), None)
            .await
            .unwrap();

        let fragments = dataset.get_fragments();
        assert_eq!(fragments.len(), 1);
        let metadata = fragments[0].metadata();
        let mut expected_fields = dataset.schema().field_ids();
        expected_fields.extend([
            ROW_ID_FIELD_ID,
            ROW_CREATED_AT_VERSION_FIELD_ID,
            ROW_LAST_UPDATED_AT_VERSION_FIELD_ID,
        ]);
        assert_eq!(metadata.files.len(), 1, "{metadata:?}");
        assert_eq!(
            metadata.files[0].fields.as_ref(),
            expected_fields.as_slice()
        );
        assert_eq!(collect_lineage(&dataset).await, changed);
        dataset.validate().await.unwrap();
        let reopened = Dataset::open(uri).await.unwrap();
        assert_eq!(collect_lineage(&reopened).await, changed);

        // What compaction wrote holds no dead user column, so it plans no
        // further rewrite.
        let plan = plan_compaction(&dataset, &one_fragment()).await.unwrap();
        assert_eq!(plan.num_tasks(), 0);
    }

    /// `FileFragment::validate` leaves a file without a schema field unopened
    /// only when the fragment keeps it for a spilled sequence it carries, as
    /// it keeps a lineage carrier whose user columns are gone. Any other file
    /// whose user fields are all outside the schema is opened and reported, as
    /// it always was, even when it lists a lineage id the fragment does not
    /// spill.
    #[rstest]
    #[case::stale_user_file(vec![7], false)]
    #[case::dead_lineage_carrier(vec![7, ROW_ID_FIELD_ID], true)]
    #[case::unspilled_lineage_id(vec![7, ROW_ID_FIELD_ID], false)]
    #[tokio::test]
    async fn validate_skips_only_files_kept_for_spilled_lineage(
        #[case] fields: Vec<i32>,
        #[case] spills_row_ids: bool,
    ) {
        let dir = TempStrDir::default();
        let dataset = tiny_dataset(dir.as_str()).await;
        let mut fragment = dataset.manifest.fragments[0].clone();
        // A second entry for the fragment's data file, under field ids the
        // schema does not have.
        let mut extra = fragment.files[0].clone();
        extra.column_indices = (0..fields.len() as i32).collect();
        extra.fields = fields.into();
        fragment.files.push(extra);
        if spills_row_ids {
            fragment.row_id_meta = Some(RowIdMeta::Column);
        }

        let result = FileFragment::new(Arc::new(dataset), fragment)
            .validate()
            .await;
        if spills_row_ids {
            result.unwrap();
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("did not have any fields in common with the dataset schema"),
                "{error}"
            );
        }
    }

    /// Rows per append in a [`spilled_lineage_reads_like_inline_lineage`]
    /// table, which starts as four of them.
    const MATRIX_ROWS_PER_APPEND: i32 = 100;

    /// The new key [`Step::Update`] gives a row. Rows are matched by key
    /// across the two tables, so keys have to stay unique, which
    /// [`assert_twins_agree`] checks.
    const MATRIX_UPDATED_KEY: &str = "i + 100000";

    /// One operation of a [`spilled_lineage_reads_like_inline_lineage`]
    /// scenario. [`Step::Append`] and [`Step::Upsert`] write `(i, j)` rows, so
    /// they come before any step that changes the schema.
    #[derive(Debug, Clone, Copy)]
    enum Step {
        /// Compact every candidate fragment into one, in the given mode.
        Compact(CompactionMode),
        /// Compact every candidate fragment into one with `defer_index_remap`.
        /// The rewrite captures the address each row moved from, and when an
        /// index covers a rewritten fragment, the commit records the moves in
        /// a fragment reuse index rather than remapping the index. Builds that
        /// do not support stable row ids with FRI must reject the commit.
        CompactDeferringRemap,
        /// Build a zone map on `j`. It holds row addresses, so a compaction
        /// that defers its remap leaves it to the fragment reuse index.
        IndexColumn,
        /// Append [`MATRIX_ROWS_PER_APPEND`] keys after the largest one.
        Append,
        /// Delete the rows matching the predicate.
        Delete(&'static str),
        /// Rewrite the rows matching the predicate into a new fragment, with
        /// the key [`MATRIX_UPDATED_KEY`].
        Update(&'static str),
        /// merge_insert of every ninth key and ten new ones, which rewrites
        /// the matched rows and inserts the others.
        Upsert,
        /// merge_insert of `j` for every ninth key, patched into the existing
        /// fragments. Only a source that is a strict subset of the schema is
        /// patched in place, so this needs [`Step::AddColumn`] first.
        PatchColumn,
        /// Add `k = i * 2` from an SQL expression.
        AddColumn,
        /// Cast `j` to `Int64`, which rewrites it in every fragment.
        CastColumn,
        /// Drop `j`.
        DropColumn,
        /// Add `m = i * 3` through [`Dataset::merge`], a left join on `i`.
        JoinColumn,
        /// Replace `j` in every fragment through a `DataReplacement`.
        ReplaceColumn,
        /// Restore the version before the latest.
        RestorePrevious,
        /// Remove every version but the latest.
        Cleanup,
        /// Continue on a shallow clone of the latest version, which reads its
        /// files from the source table.
        ShallowClone,
        /// Continue on a deep clone of the latest version.
        DeepClone,
        /// Continue on a branch of the latest version.
        Branch,
        /// An update of `i % 3 = 0` built on the version before a compaction
        /// commits, which has to retry against the compacted fragment.
        UpdateAcrossCompaction,
        /// A compaction that rewrites its fragments, then commits after an
        /// [`Step::Append`] it did not read.
        CompactionAcrossAppend,
        /// A compaction that rewrites its fragments while a delete of
        /// `i % 11 = 0` commits in them. The compaction has to lose with a
        /// retryable conflict and leave the table as the delete left it.
        CompactionAcrossDelete,
    }

    /// One side of a [`spilled_lineage_reads_like_inline_lineage`] scenario.
    struct Twin {
        dataset: Dataset,
        /// Every directory the scenario has written a table to. A clone or a
        /// branch still reads files from the table it came from, so they all
        /// live as long as the scenario.
        dirs: Vec<TempStrDir>,
    }

    impl Twin {
        /// Four appends of `(i, j)`, then a config change that opts the table
        /// into spilling every sequence, or explicitly out of spilling, so
        /// that both sides commit the same versions.
        async fn new(spill: bool) -> Self {
            let dir = TempStrDir::default();
            let mut dataset = appended_dataset_with(
                dir.as_str(),
                4,
                MATRIX_ROWS_PER_APPEND,
                UserColumns::WithCopy,
                None,
            )
            .await;
            if spill {
                spill_everything(&mut dataset).await;
            } else {
                dataset
                    .update_config([(SPILL_ROW_LINEAGE_CONFIG_KEY, "false")])
                    .await
                    .unwrap();
            }
            Self {
                dataset,
                dirs: vec![dir],
            }
        }

        async fn keys(&self) -> Vec<i32> {
            sorted_keys(&self.dataset, None).await
        }

        async fn append(&mut self) -> Result<()> {
            let start = self.keys().await.last().map_or(0, |key| key + 1);
            let batch = keyed_batch(UserColumns::WithCopy, start..start + MATRIX_ROWS_PER_APPEND);
            let schema = batch.schema();
            self.dataset
                .append(RecordBatchIterator::new([Ok(batch)], schema), None)
                .await
        }

        async fn update(&mut self, predicate: &str) -> Result<()> {
            let updated = UpdateBuilder::new(Arc::new(self.dataset.clone()))
                .update_where(predicate)?
                .set("i", MATRIX_UPDATED_KEY)?
                .build()?
                .execute()
                .await?;
            self.dataset = updated.new_dataset.as_ref().clone();
            Ok(())
        }

        async fn merge_insert(
            &mut self,
            source: RecordBatch,
            when_not_matched: WhenNotMatched,
            write_mode: MergeInsertWriteMode,
        ) -> Result<()> {
            let schema = source.schema();
            let (merged, _) =
                MergeInsertBuilder::try_new(Arc::new(self.dataset.clone()), vec!["i".into()])?
                    .when_matched(WhenMatched::UpdateAll)
                    .when_not_matched(when_not_matched)
                    .write_mode(write_mode)
                    .try_build()?
                    .execute_reader(Box::new(RecordBatchIterator::new([Ok(source)], schema)))
                    .await?;
            self.dataset = merged.as_ref().clone();
            Ok(())
        }

        /// Plan a compaction and rewrite its fragments, run `concurrent`
        /// against the table, and only then commit the compaction.
        async fn compact_across(&mut self, concurrent: Step) -> Result<()> {
            let options = one_fragment();
            let plan = plan_compaction(&self.dataset, &options).await?;
            assert!(
                plan.num_tasks() > 0,
                "the scenario leaves nothing to compact"
            );
            let mut rewritten = Vec::with_capacity(plan.num_tasks());
            for task in plan.compaction_tasks() {
                rewritten.push(task.execute(&self.dataset).await?);
            }
            match concurrent {
                Step::Append => self.append().await?,
                Step::Delete(predicate) => {
                    self.dataset.delete(predicate).await?;
                }
                other => unreachable!("no concurrent {other:?} in the matrix"),
            }
            let remap = Arc::new(IgnoreRemap {});
            commit_compaction(&mut self.dataset, rewritten, remap, &options).await?;
            Ok(())
        }

        async fn apply(&mut self, step: Step) -> Result<()> {
            match step {
                Step::Compact(mode) => {
                    let options = CompactionOptions {
                        compaction_mode: Some(mode),
                        ..one_fragment()
                    };
                    compact_files(&mut self.dataset, options, None).await?;
                }
                Step::CompactDeferringRemap => {
                    let options = CompactionOptions {
                        defer_index_remap: true,
                        ..one_fragment()
                    };
                    let read_version = self.dataset.version().version;
                    let result = compact_files(&mut self.dataset, options, None).await;
                    if !frag_reuse_with_stable_row_ids_enabled() {
                        // FRI with stable row ids has its own release gate,
                        // independent of where the row lineage is stored.
                        let error = result.expect_err("stable row ids with FRI remain gated");
                        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
                        assert!(
                            error
                                .to_string()
                                .contains("stable row IDs and carries a fragment reuse index"),
                            "{error}"
                        );
                        assert_eq!(self.dataset.version().version, read_version);
                        return Ok(());
                    }
                    result?;
                    if self.dataset.load_index_by_name("j_idx").await?.is_some() {
                        assert!(
                            self.dataset
                                .load_index_by_name(FRAG_REUSE_INDEX_NAME)
                                .await?
                                .is_some(),
                            "a deferred remap over the zone map must write a fragment reuse index"
                        );
                    }
                }
                Step::IndexColumn => {
                    let params = ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap);
                    self.dataset
                        .create_index(
                            &["j"],
                            IndexType::ZoneMap,
                            Some("j_idx".into()),
                            &params,
                            false,
                        )
                        .await?;
                }
                Step::Append => self.append().await?,
                Step::Delete(predicate) => {
                    self.dataset.delete(predicate).await?;
                }
                Step::Update(predicate) => self.update(predicate).await?,
                Step::Upsert => {
                    let keys = self.keys().await;
                    let next = keys.last().map_or(0, |key| key + 1);
                    let source_keys = keys
                        .iter()
                        .step_by(9)
                        .copied()
                        .chain(next..next + 10)
                        .collect::<Vec<_>>();
                    let source = RecordBatch::try_new(
                        keyed_batch(UserColumns::WithCopy, 0..0).schema(),
                        vec![
                            Arc::new(Int32Array::from(source_keys.clone())),
                            Arc::new(Int32Array::from(source_keys)),
                        ],
                    )
                    .unwrap();
                    self.merge_insert(
                        source,
                        WhenNotMatched::InsertAll,
                        MergeInsertWriteMode::Auto,
                    )
                    .await?;
                }
                Step::PatchColumn => {
                    let keys = self.keys().await.into_iter().step_by(9).collect::<Vec<_>>();
                    let patched = keys.iter().map(|key| -key).collect::<Vec<_>>();
                    let source = RecordBatch::try_new(
                        keyed_batch(UserColumns::WithCopy, 0..0).schema(),
                        vec![
                            Arc::new(Int32Array::from(keys)),
                            Arc::new(Int32Array::from(patched)),
                        ],
                    )
                    .unwrap();
                    let fragments = self.dataset.manifest.fragments.len();
                    self.merge_insert(
                        source,
                        WhenNotMatched::DoNothing,
                        MergeInsertWriteMode::RewriteColumns,
                    )
                    .await?;
                    assert_eq!(
                        self.dataset.manifest.fragments.len(),
                        fragments,
                        "a column patch must not add a fragment"
                    );
                }
                Step::AddColumn => {
                    let transform =
                        NewColumnTransform::SqlExpressions(vec![("k".into(), "i * 2".into())]);
                    self.dataset.add_columns(transform, None, None).await?;
                }
                Step::CastColumn => {
                    let cast = ColumnAlteration::new("j".into()).cast_to(DataType::Int64);
                    self.dataset.alter_columns(&[cast]).await?;
                }
                Step::DropColumn => self.dataset.drop_columns(&["j"]).await?,
                Step::JoinColumn => {
                    let keys = self.keys().await;
                    let tripled = keys.iter().map(|key| key * 3).collect::<Vec<_>>();
                    let schema = Arc::new(ArrowSchema::new(vec![
                        Field::new("i", DataType::Int32, false),
                        Field::new("m", DataType::Int32, true),
                    ]));
                    let batch = RecordBatch::try_new(
                        schema.clone(),
                        vec![
                            Arc::new(Int32Array::from(keys)),
                            Arc::new(Int32Array::from(tripled)),
                        ],
                    )
                    .unwrap();
                    let reader = RecordBatchIterator::new([Ok(batch)], schema);
                    self.dataset.merge(reader, "i", "i").await?;
                }
                Step::ReplaceColumn => {
                    let projection = self.dataset.schema().project(&["j"])?;
                    let arrow_projection = Arc::new(ArrowSchema::from(&projection));
                    let mut replacements = Vec::new();
                    for fragment in self.dataset.get_fragments() {
                        let rows = fragment.metadata().physical_rows.unwrap() as i32;
                        let batch = RecordBatch::try_new(
                            arrow_projection.clone(),
                            vec![Arc::new(Int32Array::from_iter_values(
                                (0..rows).map(|offset| -offset),
                            ))],
                        )
                        .unwrap();
                        let stream = futures::stream::iter([Ok(batch)]);
                        replacements.push(fragment.write_columns(stream, &projection).await?);
                    }
                    let read_version = self.dataset.manifest.version;
                    self.dataset = Dataset::commit(
                        Arc::new(self.dataset.clone()),
                        Operation::DataReplacement {
                            replacements,
                            data_change: true,
                        },
                        Some(read_version),
                        None,
                        None,
                        Arc::new(Default::default()),
                        false,
                    )
                    .await?;
                }
                Step::RestorePrevious => {
                    let previous = self.dataset.version().version - 1;
                    let mut restored = self.dataset.checkout_version(previous).await?;
                    restored.restore().await?;
                    self.dataset = restored;
                }
                Step::Cleanup => {
                    let policy = CleanupPolicyBuilder::default()
                        .before_timestamp(Utc::now())
                        .delete_unverified(true)
                        .build();
                    cleanup_old_versions(&self.dataset, policy).await?;
                }
                Step::ShallowClone | Step::DeepClone => {
                    let target = TempStrDir::default();
                    let version = self.dataset.version().version;
                    let clone = if matches!(step, Step::ShallowClone) {
                        self.dataset
                            .shallow_clone(target.as_str(), version, None)
                            .await?
                    } else {
                        self.dataset
                            .deep_clone(target.as_str(), version, None)
                            .await?
                    };
                    self.dirs.push(target);
                    self.dataset = clone;
                }
                Step::Branch => {
                    let version = self.dataset.version().version;
                    self.dataset = self.dataset.create_branch("matrix", version, None).await?;
                }
                Step::UpdateAcrossCompaction => {
                    let stale = self.dataset.clone();
                    let metrics = compact_files(&mut self.dataset, one_fragment(), None).await?;
                    assert!(
                        metrics.fragments_removed > 0,
                        "the scenario leaves nothing to compact"
                    );
                    self.dataset = stale;
                    self.update("i % 3 = 0").await?;
                }
                Step::CompactionAcrossAppend => self.compact_across(Step::Append).await?,
                Step::CompactionAcrossDelete => {
                    let error = self
                        .compact_across(Step::Delete("i % 11 = 0"))
                        .await
                        .expect_err("a compaction must not commit over a delete in its fragments");
                    assert!(
                        matches!(error, Error::RetryableCommitConflict { .. }),
                        "{error}"
                    );
                }
            }
            Ok(())
        }
    }

    /// The keys of the rows `filter` selects, or of every row, in key order.
    async fn sorted_keys(dataset: &Dataset, filter: Option<&str>) -> Vec<i32> {
        let mut scanner = dataset.scan();
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        scanner.project(&["i"]).unwrap();
        let batch = scanner.try_into_batch().await.unwrap();
        let mut keys = batch["i"].as_primitive::<Int32Type>().values().to_vec();
        keys.sort_unstable();
        keys
    }

    /// Assert that `spilled` reads exactly like `inline` after `step`, and
    /// that each places and validates its own lineage. Returns whether any
    /// fragment of `spilled` spills.
    async fn assert_twins_agree(spilled: &Dataset, inline: &Dataset, step: &str) -> bool {
        assert_eq!(
            spilled.version().version,
            inline.version().version,
            "versions diverged after {step}"
        );
        let rows = collect_rows(inline).await;
        let expected = by_key(&rows);
        assert_eq!(expected.len(), rows.len(), "duplicate keys after {step}");
        assert_eq!(
            by_key(&collect_rows(spilled).await),
            expected,
            "lineage diverged after {step}"
        );
        // When a scenario indexes `j`, the filter is answered through the
        // zone map, and after a deferred remap through the fragment reuse
        // index as well.
        if inline.schema().field("j").is_some() {
            assert_eq!(
                sorted_keys(spilled, Some("j < 150")).await,
                sorted_keys(inline, Some("j < 150")).await,
                "filtered scan after {step}"
            );
        }

        for fragment in inline.manifest.fragments.iter() {
            assert!(
                !fragment.has_spilled_row_lineage(),
                "the inline table spilled after {step}: {fragment:?}"
            );
        }
        let spills = spilled
            .manifest
            .fragments
            .iter()
            .any(|fragment| fragment.has_spilled_row_lineage());
        for flags in [
            spilled.manifest.reader_feature_flags,
            spilled.manifest.writer_feature_flags,
        ] {
            assert_eq!(
                flags & FLAG_SPILLED_ROW_LINEAGE != 0,
                spills,
                "the spilled row lineage flag disagrees with the fragments after {step}"
            );
        }
        spilled.validate().await.unwrap();
        inline.validate().await.unwrap();

        // A take by row id resolves each id through the sequences, so one read
        // from the wrong offset or the wrong file returns the wrong key.
        let (keys, row_ids): (Vec<i32>, Vec<u64>) = rows
            .iter()
            .step_by(37)
            .map(|(key, row_id, _, _)| (*key, *row_id))
            .unzip();
        let taken = spilled
            .take_rows(&row_ids, spilled.schema().project(&["i"]).unwrap())
            .await
            .unwrap();
        assert_eq!(
            taken["i"].as_primitive::<Int32Type>().values().to_vec(),
            keys,
            "take by row id after {step}"
        );
        spills
    }

    /// Where a sequence lives must not change what any operation does to it.
    /// Each scenario runs on a table that spills every sequence it can and on
    /// one that keeps them all inline. After each step
    /// the two must hold the same rows with the same ids, created-at and
    /// last-updated-at versions, both must validate, rows must come back by
    /// id, and the spilled table must raise the feature flag exactly while a
    /// fragment spills. At the end both are reopened cold, and every version
    /// they keep is compared as well.
    ///
    /// The tests above pin how each write places lineage. These cover what
    /// later operations do with it, which is where spilled lineage has broken
    /// before: an update dropped a fragment's lineage file because no column
    /// of the schema lived in it.
    #[rstest]
    #[case::update_twice(vec![Step::Update("i >= 200"), Step::Update("i % 3 = 0")])]
    #[case::update_delete_compact(vec![
        Step::Update("i >= 200"),
        Step::Delete("i % 7 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::append_after_compaction(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::Append,
        Step::Update("i >= 350"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::binary_copy(vec![
        Step::Compact(CompactionMode::ForceBinaryCopy),
        Step::Update("i % 4 = 0"),
        Step::Delete("i % 5 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::upsert(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::Upsert,
        Step::Update("i % 4 = 0"),
        Step::Upsert,
    ])]
    #[case::patch_column(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::AddColumn,
        Step::PatchColumn,
        Step::Delete("i % 7 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::schema_changes(vec![
        Step::Update("i >= 200"),
        Step::AddColumn,
        Step::CastColumn,
        Step::DropColumn,
        Step::Update("i % 3 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::join_column(vec![
        Step::Compact(CompactionMode::ForceBinaryCopy),
        Step::JoinColumn,
        Step::Update("i % 4 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::replace_column(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::ReplaceColumn,
        Step::Update("i % 4 = 0"),
        Step::Delete("i % 7 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::deferred_remap(vec![
        Step::IndexColumn,
        Step::Update("i >= 200"),
        Step::Delete("i % 7 = 0"),
        Step::CompactDeferringRemap,
        Step::Update("i % 3 = 0"),
    ])]
    #[case::compaction_across_append(vec![
        Step::Update("i >= 200"),
        Step::CompactionAcrossAppend,
        Step::Update("i % 3 = 0"),
    ])]
    #[case::compaction_across_delete(vec![
        Step::Update("i >= 200"),
        Step::CompactionAcrossDelete,
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::update_across_compaction(vec![
        Step::Update("i >= 200"),
        Step::UpdateAcrossCompaction,
        Step::Delete("i % 7 = 0"),
    ])]
    #[case::restore(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::Update("i % 3 = 0"),
        Step::RestorePrevious,
        Step::Update("i % 4 = 0"),
    ])]
    #[case::cleanup(vec![
        Step::Compact(CompactionMode::ForceBinaryCopy),
        Step::Update("i % 3 = 0"),
        Step::Cleanup,
        Step::Delete("i % 7 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::shallow_clone(vec![
        Step::Compact(CompactionMode::ForceBinaryCopy),
        Step::Update("i % 3 = 0"),
        Step::ShallowClone,
        Step::Update("i % 4 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::deep_clone(vec![
        Step::Compact(CompactionMode::Reencode),
        Step::Update("i % 3 = 0"),
        Step::DeepClone,
        Step::Delete("i % 7 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[case::branch(vec![
        Step::Compact(CompactionMode::ForceBinaryCopy),
        Step::Update("i % 3 = 0"),
        Step::Branch,
        Step::Update("i % 4 = 0"),
        Step::Compact(CompactionMode::Reencode),
    ])]
    #[tokio::test]
    async fn spilled_lineage_reads_like_inline_lineage(#[case] steps: Vec<Step>) {
        let mut spilled = Twin::new(true).await;
        let mut inline = Twin::new(false).await;
        let mut spilled_anything = false;
        for (index, step) in steps.into_iter().enumerate() {
            let label = format!("step {index} ({step:?})");
            if let Err(error) = Box::pin(inline.apply(step)).await {
                panic!("{label} failed on the inline table: {error}");
            }
            if let Err(error) = Box::pin(spilled.apply(step)).await {
                panic!("{label} failed on the spilled table: {error}");
            }
            spilled_anything |= assert_twins_agree(&spilled.dataset, &inline.dataset, &label).await;
        }
        assert!(spilled_anything, "the scenario never spilled any lineage");

        let reopened_spilled = crate::utils::test::reopen_with_base_bindings(&spilled.dataset)
            .load()
            .await
            .unwrap();
        let reopened_inline = crate::utils::test::reopen_with_base_bindings(&inline.dataset)
            .load()
            .await
            .unwrap();
        assert_twins_agree(&reopened_spilled, &reopened_inline, "a cold reopen").await;

        let mut kept = Vec::with_capacity(2);
        for twin in [&spilled, &inline] {
            let versions = twin.dataset.versions().await.unwrap();
            kept.push(
                versions
                    .iter()
                    .map(|version| version.version)
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(kept[0], kept[1], "the two tables keep different versions");
        for version in kept.swap_remove(0) {
            let spilled_version = spilled.dataset.checkout_version(version).await.unwrap();
            let inline_version = inline.dataset.checkout_version(version).await.unwrap();
            assert_eq!(
                by_key(&collect_rows(&spilled_version).await),
                by_key(&collect_rows(&inline_version).await),
                "version {version} diverged"
            );
        }
    }
}
