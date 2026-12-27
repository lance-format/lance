// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::index::DatasetIndexRemapperOptions;
use crate::dataset::optimize::{
    CompactionOptions, commit_compaction, compact_files, plan_compaction,
};
use crate::dataset::write::WriteProgressFn;
use crate::dataset::{DeleteBuilder, MergeInsertBuilder, WhenMatched, WhenNotMatched};
use crate::index::DatasetIndexExt;
use crate::io::exec::filtered_read::FilteredReadExec;
use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{ArrayRef, Int32Array, record_batch};
use datafusion::error::DataFusionError;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use lance_core::utils::tempfile::TempStrDir;
use lance_file::version::LanceFileVersion;
use lance_table::format::RowIdMeta;
use lance_table::rowids::{RowIdSequence, write_row_ids};
use rstest::rstest;

fn id_batch(ids: impl IntoIterator<Item = i32>) -> RecordBatch {
    let ids = Arc::new(Int32Array::from_iter_values(ids)) as ArrayRef;
    RecordBatch::try_from_iter([("id", ids)]).unwrap()
}

async fn ids(dataset: &Dataset) -> Vec<i32> {
    scan_ids(&dataset.scan()).await
}

async fn scan_ids(scanner: &Scanner) -> Vec<i32> {
    let batch = scanner.try_into_batch().await.unwrap();
    let mut values = batch["id"].as_primitive::<Int32Type>().values().to_vec();
    values.sort_unstable();
    values
}

fn fragment_ids(dataset: &Dataset) -> Vec<u64> {
    dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .collect()
}

async fn table_with_staged_append(uri: &str) -> (Dataset, StagedTransaction) {
    let dataset = InsertBuilder::new(uri)
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![id_batch(0..4)])
        .await
        .unwrap();
    let mut tx = dataset.begin_experimental_transaction().await.unwrap();
    tx.append(vec![id_batch([10, 11])]).await.unwrap();
    (dataset, tx)
}

async fn snapshot_from_scan_plan(tx: &mut StagedTransaction) -> Arc<Dataset> {
    let mut plans = vec![tx.scan().unwrap().create_plan().await.unwrap()];
    loop {
        let plan = plans.pop().expect("scan must contain a FilteredReadExec");
        if let Some(read) = plan.downcast_ref::<FilteredReadExec>() {
            return read.dataset().clone();
        }
        plans.extend(plan.children().into_iter().cloned());
    }
}

fn merge_small_fragments() -> CompactionOptions {
    CompactionOptions {
        target_rows_per_fragment: 100,
        ..Default::default()
    }
}

fn is_conflict_error(err: &Error) -> bool {
    matches!(
        err,
        Error::CommitConflict { .. } | Error::RetryableCommitConflict { .. }
    )
}

fn list_all_files_rel(root: &str, subdir: &str) -> std::collections::BTreeSet<String> {
    let dir = std::path::Path::new(root).join(subdir);
    if !dir.exists() {
        return std::collections::BTreeSet::new();
    }
    let mut out = std::collections::BTreeSet::new();
    let mut stack = vec![dir.clone()];
    while let Some(cur) = stack.pop() {
        for entry in std::fs::read_dir(&cur).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                out.insert(
                    path.strip_prefix(&dir)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    out
}

fn managed_blob_schema(dedicated_threshold: &str) -> Arc<arrow_schema::Schema> {
    use lance_core::datatypes::LANCE_UNENFORCED_PRIMARY_KEY;
    use lance_table::feature_flags::MANAGED_BLOBS_META_KEY;
    use lance_table_runtime::blob::{BlobFieldOptions, blob_field_with_options};
    use std::collections::HashMap;
    use std::num::NonZeroUsize;

    let dedicated = NonZeroUsize::new(dedicated_threshold.parse().unwrap()).unwrap();
    let blob_field = blob_field_with_options(
        "blob",
        true,
        BlobFieldOptions::default()
            .with_inline_size_threshold(0)
            .with_dedicated_size_threshold(dedicated),
    );
    Arc::new(arrow_schema::Schema::new_with_metadata(
        vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Int32, false).with_metadata(
                HashMap::from([(LANCE_UNENFORCED_PRIMARY_KEY.to_string(), "true".to_string())]),
            ),
            blob_field,
        ],
        HashMap::from([(MANAGED_BLOBS_META_KEY.to_string(), "true".to_string())]),
    ))
}

fn managed_blob_batch(schema: Arc<arrow_schema::Schema>, rows: &[(i32, &[u8])]) -> RecordBatch {
    use lance_table_runtime::blob::BlobArrayBuilder;

    let ids = Int32Array::from_iter_values(rows.iter().map(|r| r.0));
    let mut blobs = BlobArrayBuilder::new(rows.len());
    for (_, data) in rows {
        blobs.push_bytes(data).unwrap();
    }
    RecordBatch::try_new(schema, vec![Arc::new(ids), blobs.finish().unwrap()]).unwrap()
}

mod append;
mod column_groups;
mod delete_update;
mod isolation;
mod merge_insert;
