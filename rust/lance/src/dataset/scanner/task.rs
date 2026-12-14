// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Experimental distributed scans: one scan divided into tasks that travel as bytes.
//!
//! ```text
//! Coordinator: plan_scan_tasks(dataset, options)
//! +-- descriptor   -> every reader: table, columns, predicates and the
//! |                   digest of each task
//! `-- assignments  -> one per task: task-set ID, task ID and slices
//!
//! Reader:      execute_scan_task(own dataset, descriptor, assignment)
//!              -> stream of the task's rows
//! ```
//!
//! The task-set ID digests the request bytes together with the task digests,
//! so two divisions of the same scan have different IDs. A reader admits a
//! task only when its assignment names the descriptor's task set and its bytes
//! match the descriptor's digest for its ID. The digests detect mismatched
//! plans; they do not authenticate the producer.

mod execute;
mod plan;

pub use execute::execute_scan_task;
pub use plan::{FragmentScope, TaskPlanOptions, plan_scan_tasks};

use lance_core::utils::address::RowAddress;
use lance_core::{Error, Result};
use lance_datafusion::pb::TableIdentifier;
use prost::Message;
use uuid::Uuid;

use super::FragmentSlice;

/// Wire messages, kept private to this module.
mod pb {
    #![allow(clippy::use_self)]
    include!("../../pb/lance.scan_task.rs");
}

/// Revision of the descriptor and assignment messages and of their digests.
const PROTOCOL_VERSION: u32 = 1;

/// A scan divided into tasks by [`plan_scan_tasks`], encoded for [`execute_scan_task`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ScanTaskPlan {
    /// Sent unchanged to every reader.
    pub descriptor: Vec<u8>,
    /// One per task in task ID order, each holding that task alone.
    pub assignments: Vec<Vec<u8>>,
}

impl ScanTaskPlan {
    /// Encode `request` divided into `tasks`, numbered in the order given.
    fn encode(request: &pb::ScanRequestProto, tasks: &[Vec<FragmentSlice>]) -> Result<Self> {
        validate_tasks(tasks)?;
        let request = request.encode_to_vec();
        let tasks = tasks
            .iter()
            .map(|slices| {
                pb::ScanTaskProto {
                    slices: slices
                        .iter()
                        .map(|slice| pb::FragmentSliceProto {
                            fragment_id: slice.fragment_id,
                            row_offset: slice.row_offset,
                            row_count: slice.row_count,
                        })
                        .collect(),
                }
                .encode_to_vec()
            })
            .collect::<Vec<_>>();
        let task_digests = tasks
            .iter()
            .map(|task| task_digest(task))
            .collect::<Vec<_>>();
        let task_set_id = task_set_id(&request, &task_digests);
        // `plan_splits` returns at most 100,000 splits, so task IDs fit.
        let assignments = (0..)
            .zip(tasks)
            .map(|(task_id, task)| {
                pb::ScanAssignmentProto {
                    protocol_version: PROTOCOL_VERSION,
                    task_set_id: task_set_id.to_vec(),
                    tasks: vec![pb::AssignedScanTaskProto { task_id, task }],
                }
                .encode_to_vec()
            })
            .collect();
        let descriptor = pb::ScanDescriptorProto {
            protocol_version: PROTOCOL_VERSION,
            request,
            task_digests: task_digests.iter().map(|digest| digest.to_vec()).collect(),
        }
        .encode_to_vec();
        Ok(Self {
            descriptor,
            assignments,
        })
    }
}

/// A descriptor as a reader decodes it.
struct ScanDescriptor {
    table: TableIdentifier,
    table_uuid: Option<Uuid>,
    /// The planned version's snapshot identity, if it has one.
    snapshot_id: Option<String>,
    columns: Vec<String>,
    /// Encoded Substrait predicates, joined by AND.
    predicates: Vec<Vec<u8>>,
    /// Digest of each task's encoded bytes, indexed by task ID.
    task_digests: Vec<[u8; 32]>,
    task_set_id: [u8; 32],
}

impl ScanDescriptor {
    fn decode(bytes: &[u8]) -> Result<Self> {
        let proto = pb::ScanDescriptorProto::decode(bytes).map_err(|err| {
            Error::invalid_input(format!(
                "cannot decode a scan descriptor of {} bytes: {err}",
                bytes.len()
            ))
        })?;
        check_protocol_version("descriptor", proto.protocol_version)?;
        let task_digests = proto
            .task_digests
            .iter()
            .enumerate()
            .map(|(task_id, digest)| {
                <[u8; 32]>::try_from(digest.as_slice()).map_err(|_| {
                    Error::invalid_input(format!(
                        "scan descriptor task_digests[{task_id}] has {} bytes, expected 32",
                        digest.len()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let request = pb::ScanRequestProto::decode(proto.request.as_slice()).map_err(|err| {
            Error::invalid_input(format!(
                "cannot decode the scan request of {} bytes: {err}",
                proto.request.len()
            ))
        })?;
        let table = request
            .table
            .ok_or_else(|| Error::invalid_input("scan request names no table"))?;
        Ok(Self {
            table,
            table_uuid: request
                .table_uuid
                .as_ref()
                .map(Uuid::try_from)
                .transpose()?,
            snapshot_id: request.snapshot_id,
            columns: request.columns,
            predicates: request.predicates,
            task_set_id: task_set_id(&proto.request, &task_digests),
            task_digests,
        })
    }

    /// The slices of the single task `bytes` assigns, after checking that the
    /// task belongs to this descriptor's task set.
    fn decode_assignment(&self, bytes: &[u8]) -> Result<Vec<FragmentSlice>> {
        let proto = pb::ScanAssignmentProto::decode(bytes).map_err(|err| {
            Error::invalid_input(format!(
                "cannot decode a scan assignment of {} bytes: {err}",
                bytes.len()
            ))
        })?;
        check_protocol_version("assignment", proto.protocol_version)?;
        let task_set_id = hex::encode(self.task_set_id);
        if proto.task_set_id != self.task_set_id {
            return Err(Error::invalid_input(format!(
                "scan assignment belongs to task set {}, but the descriptor describes task set \
                 {task_set_id}",
                hex::encode(&proto.task_set_id)
            )));
        }
        let [assigned] = proto.tasks.as_slice() else {
            return Err(Error::invalid_input(format!(
                "a reader runs one task per scan assignment, but the assignment for task set \
                 {task_set_id} holds {} tasks",
                proto.tasks.len()
            )));
        };
        let task_id = assigned.task_id;
        let digest = self.task_digests.get(task_id as usize).ok_or_else(|| {
            Error::invalid_input(format!(
                "scan assignment has task_id={task_id}, but task set {task_set_id} has {} tasks",
                self.task_digests.len()
            ))
        })?;
        if task_digest(&assigned.task) != *digest {
            return Err(Error::invalid_input(format!(
                "scan task_id={task_id} differs from the task with that ID in task set \
                 {task_set_id}"
            )));
        }
        let task = pb::ScanTaskProto::decode(assigned.task.as_slice()).map_err(|err| {
            Error::invalid_input(format!(
                "cannot decode scan task_id={task_id} of {} bytes: {err}",
                assigned.task.len()
            ))
        })?;
        Ok(task
            .slices
            .into_iter()
            .map(|slice| FragmentSlice {
                fragment_id: slice.fragment_id,
                row_offset: slice.row_offset,
                row_count: slice.row_count,
            })
            .collect())
    }
}

fn check_protocol_version(message: &str, protocol_version: u32) -> Result<()> {
    if protocol_version == PROTOCOL_VERSION {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "scan {message} uses protocol_version={protocol_version}, but this reader uses \
         protocol_version={PROTOCOL_VERSION}; the planner and the readers must run the same \
         Lance build"
    )))
}

/// Check that every task has slices, every slice is nonempty and within the
/// row-address range of a fragment, and no two slices share a row.
fn validate_tasks(tasks: &[Vec<FragmentSlice>]) -> Result<()> {
    // (fragment_id, start, end, task_id) of every slice.
    let mut ranges = Vec::with_capacity(tasks.iter().map(Vec::len).sum());
    for (task_id, slices) in tasks.iter().enumerate() {
        if slices.is_empty() {
            return Err(Error::invalid_input(format!(
                "scan task_id={task_id} has no fragment slices"
            )));
        }
        for &FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        } in slices
        {
            let end = row_offset
                .checked_add(row_count)
                .filter(|&end| row_count > 0 && end <= RowAddress::FRAGMENT_SIZE)
                .ok_or_else(|| {
                    Error::invalid_input(format!(
                        "scan task_id={task_id} has fragment slice fragment_id={fragment_id}, \
                         row_offset={row_offset}, row_count={row_count}; a slice must be \
                         nonempty and end at or below offset {}",
                        RowAddress::FRAGMENT_SIZE
                    ))
                })?;
            ranges.push((fragment_id, row_offset, end, task_id));
        }
    }
    // Slices are nonempty, so once sorted by start any overlap is between neighbors.
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        let (fragment_id, start, end, task_id) = pair[0];
        let (next_fragment_id, next_start, next_end, next_task_id) = pair[1];
        if fragment_id == next_fragment_id && next_start < end {
            return Err(Error::invalid_input(format!(
                "fragment_id={fragment_id} offsets [{start}, {end}) of scan task_id={task_id} \
                 overlap offsets [{next_start}, {next_end}) of scan task_id={next_task_id}"
            )));
        }
    }
    Ok(())
}

fn task_digest(task: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new_derive_key("lance scan task v1")
        .update(task)
        .finalize()
        .as_bytes()
}

fn task_set_id(request: &[u8], task_digests: &[[u8; 32]]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("lance scan task set v1");
    hasher.update(blake3::hash(request).as_bytes());
    // Every digest has a fixed size, so the count makes the input unambiguous.
    hasher.update(&(task_digests.len() as u64).to_le_bytes());
    for digest in task_digests {
        hasher.update(digest);
    }
    *hasher.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::types::{Float32Type, UInt64Type};
    use arrow_array::{RecordBatch, RecordBatchReader};
    use arrow_ord::sort::sort_to_indices;
    use arrow_schema::{DataType, TimeUnit};
    use arrow_select::concat::concat_batches;
    use arrow_select::take::take_record_batch;
    use datafusion::prelude::{col, lit};
    use futures::TryStreamExt;
    use lance_core::utils::tempfile::TempStdDir;
    use lance_datagen::{BatchCount, Dimension, RowCount, array, gen_batch};
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_table::io::commit::ManifestLocation;
    use mock_instant::thread_local::MockClock;
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::scanner::{ExprFilter, SplitOptions};
    use crate::index::DatasetIndexExt;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    type Descriptor = pb::ScanDescriptorProto;
    type Assignment = pb::ScanAssignmentProto;

    fn slice(fragment_id: u32, row_offset: u64, row_count: u64) -> FragmentSlice {
        FragmentSlice {
            fragment_id,
            row_offset,
            row_count,
        }
    }

    /// `rows` consecutive values of `id`, starting at `first_id`.
    fn ids(first_id: u64, rows: u64) -> impl RecordBatchReader + Send + 'static {
        gen_batch()
            .col("id", array::step_custom::<UInt64Type>(first_id, 1))
            .into_reader_rows(RowCount::from(rows), BatchCount::from(1))
    }

    fn id_scan() -> TaskPlanOptions {
        TaskPlanOptions {
            columns: vec!["id".to_string()],
            ..Default::default()
        }
    }

    /// `id` 0 through 219 in fragments of 80, 20 and 120 rows, without the
    /// rows at offsets 5, 0 and 119.
    async fn split_fixture(enable_stable_row_ids: bool) -> Dataset {
        let params = WriteParams {
            enable_stable_row_ids,
            ..Default::default()
        };
        let mut dataset = Dataset::write(ids(0, 80), "memory://", Some(params))
            .await
            .unwrap();
        dataset.append(ids(80, 20), None).await.unwrap();
        dataset.append(ids(100, 120), None).await.unwrap();
        dataset.delete("id IN (5, 80, 219)").await.unwrap();
        dataset
    }

    /// `batches` concatenated and sorted by their unique `id`.
    fn sorted_by_id(batches: &[RecordBatch]) -> RecordBatch {
        let batch = concat_batches(&batches[0].schema(), batches).unwrap();
        let indices = sort_to_indices(batch["id"].as_ref(), None, None).unwrap();
        take_record_batch(&batch, &indices).unwrap()
    }

    async fn execute(dataset: &Dataset, descriptor: &[u8], assignment: &[u8]) -> Vec<RecordBatch> {
        execute_scan_task(dataset, descriptor, assignment)
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap()
    }

    async fn execute_err(dataset: &Dataset, descriptor: &[u8], assignment: &[u8]) -> Error {
        match execute_scan_task(dataset, descriptor, assignment).await {
            Ok(_) => panic!("the scan task opened a stream"),
            Err(err) => err,
        }
    }

    /// Plan `options`, run every task from its own assignment and check that
    /// the rows equal those of the unsplit scan, each once. Returns the task count.
    async fn check_tasks_match_unsplit_scan(dataset: &Dataset, options: TaskPlanOptions) -> usize {
        let plan = plan_scan_tasks(dataset, &options).await.unwrap();
        let mut batches = Vec::new();
        for assignment in &plan.assignments {
            batches.extend(execute(dataset, &plan.descriptor, assignment).await);
        }

        let mut unsplit = dataset.scan();
        unsplit.project(&options.columns).unwrap();
        let filters = options
            .predicates
            .iter()
            .map(|predicate| match predicate {
                ExprFilter::Sql(sql) => format!("({sql})"),
                other => panic!("expected a SQL predicate, got {other:?}"),
            })
            .collect::<Vec<_>>();
        if !filters.is_empty() {
            unsplit.filter(&filters.join(" AND ")).unwrap();
        }
        let expected = unsplit.try_into_batch().await.unwrap();
        assert_eq!(sorted_by_id(&batches), sorted_by_id(&[expected]));
        plan.assignments.len()
    }

    // At 40 rows the fragments of 80, 20 and 120 rows split into
    // [0, 40) and [40, 80) of fragment 0, all of fragment 1, and three
    // 40-row ranges of fragment 2.
    #[rstest]
    #[case::per_fragment(false, None, 3)]
    #[case::per_fragment_stable_row_ids(true, None, 3)]
    #[case::max_rows(false, Some(40), 6)]
    #[case::max_rows_stable_row_ids(true, Some(40), 6)]
    #[tokio::test]
    async fn tasks_return_the_unsplit_scan(
        #[case] stable_row_ids: bool,
        #[case] max_rows: Option<u64>,
        #[case] task_count: usize,
    ) {
        let dataset = split_fixture(stable_row_ids).await;
        let mut columns = vec![
            "id".into(),
            "_rowid".into(),
            "_rowaddr".into(),
            "_rowoffset".into(),
        ];
        if stable_row_ids {
            columns.extend([
                "_row_created_at_version".into(),
                "_row_last_updated_at_version".into(),
            ]);
        }
        let options = TaskPlanOptions {
            columns,
            predicates: vec![ExprFilter::Sql("id % 2 = 0".into())],
            split: SplitOptions {
                max_rows,
                max_bytes: None,
            },
            ..Default::default()
        };
        assert_eq!(
            check_tasks_match_unsplit_scan(&dataset, options).await,
            task_count
        );
    }

    // Substrait cannot type the `vec` column, which predicates are encoded without.
    #[rstest]
    #[case::named(vec!["id".into(), "vec".into()])]
    #[case::wildcard(vec!["*".into()])]
    #[tokio::test]
    async fn plans_filters_on_a_table_with_a_fixed_size_list(#[case] columns: Vec<String>) {
        let dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(4)))
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(20))
            .await
            .unwrap();
        let options = TaskPlanOptions {
            columns,
            predicates: vec![ExprFilter::Sql("id >= 15".into())],
            ..Default::default()
        };
        assert_eq!(check_tasks_match_unsplit_scan(&dataset, options).await, 2);
    }

    // Predicates bound to different instants would encode different bytes. The
    // literal travels in UTC and returns to the zone of `ts` on the readers.
    #[tokio::test]
    async fn binds_now_once_for_every_predicate() {
        let dataset = gen_batch()
            .col(
                "ts",
                array::rand_type(&DataType::Timestamp(
                    TimeUnit::Nanosecond,
                    Some("+08:00".into()),
                )),
            )
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(2))
            .await
            .unwrap();
        let options = TaskPlanOptions {
            columns: vec!["ts".into()],
            predicates: vec![ExprFilter::Sql("ts <= now()".into()); 2],
            ..Default::default()
        };
        let plan = plan_scan_tasks(&dataset, &options).await.unwrap();
        let predicates = ScanDescriptor::decode(&plan.descriptor).unwrap().predicates;
        assert_eq!(predicates[0], predicates[1]);
    }

    #[rstest]
    #[case::volatile(
        ExprFilter::Sql("random() < 0.5".into()),
        |err: &Error| matches!(err, Error::NotSupported { .. }),
        "calls a volatile function"
    )]
    #[case::system_column(
        ExprFilter::Sql("_rowid = 1".into()),
        |err: &Error| matches!(err, Error::NotSupported { .. }),
        "references `_rowid`"
    )]
    #[case::non_boolean(
        ExprFilter::Datafusion(col("id") + lit(1u64)),
        |err: &Error| matches!(err, Error::InvalidInput { .. }),
        "returns UInt64, not Boolean"
    )]
    #[case::zoned_cast(
        ExprFilter::Sql(
            "date_part('hour', arrow_cast(id, 'Timestamp(Second, Some(\"+08:00\"))')) = 8".into()
        ),
        |err: &Error| matches!(err, Error::NotSupported { .. }),
        "Substrait carries no time zone but UTC"
    )]
    #[tokio::test]
    async fn refuses_predicates_readers_cannot_run(
        #[case] predicate: ExprFilter,
        #[case] is_expected: fn(&Error) -> bool,
        #[case] message: &str,
    ) {
        let dataset = split_fixture(false).await;
        let options = TaskPlanOptions {
            predicates: vec![ExprFilter::Sql("id > 0".into()), predicate],
            ..id_scan()
        };
        let err = plan_scan_tasks(&dataset, &options).await.unwrap_err();
        assert!(
            is_expected(&err)
                && err.to_string().contains("predicate 1")
                && err.to_string().contains(message)
                && err
                    .to_string()
                    .contains(&format!("version 4 of dataset {}", dataset.uri())),
            "{err}"
        );
    }

    /// Four 30-row fragments of `id` with a zone map.
    async fn zone_mapped() -> Dataset {
        let mut dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(4), FragmentRowCount::from(30))
            .await
            .unwrap();
        dataset
            .create_index(
                &["id"],
                IndexType::ZoneMap,
                None,
                &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
                false,
            )
            .await
            .unwrap();
        dataset
    }

    // Fragments 0 and 1 hold `id` below 60.
    #[rstest]
    #[case::zone_map_excludes_fragments(Some("id >= 75"), FragmentScope::All, &[2, 3])]
    #[case::scope(None, FragmentScope::Fragments(vec![2, 0]), &[0, 2])]
    #[case::scope_and_zone_map(Some("id >= 75"), FragmentScope::Fragments(vec![0, 3]), &[3])]
    #[case::empty_scope(None, FragmentScope::Fragments(vec![]), &[])]
    #[tokio::test]
    async fn plans_tasks_for_candidate_fragments(
        #[case] filter: Option<&str>,
        #[case] scope: FragmentScope,
        #[case] fragment_ids: &[u32],
    ) {
        let dataset = zone_mapped().await;
        let options = TaskPlanOptions {
            predicates: filter
                .map(|sql| ExprFilter::Sql(sql.into()))
                .into_iter()
                .collect(),
            scope,
            ..id_scan()
        };
        let plan = plan_scan_tasks(&dataset, &options).await.unwrap();
        let descriptor = ScanDescriptor::decode(&plan.descriptor).unwrap();
        let mut planned = Vec::new();
        for assignment in &plan.assignments {
            let slices = descriptor.decode_assignment(assignment).unwrap();
            planned.extend(slices.iter().map(|slice| slice.fragment_id));
        }
        assert_eq!(planned, fragment_ids);
    }

    #[rstest]
    #[case::missing_column(&["id", "missing"], FragmentScope::All, "No field named missing")]
    #[case::duplicate_after_expansion(&["*", "id"], FragmentScope::All, "Duplicate column name: id")]
    #[case::search_score(&["id", "_distance"], FragmentScope::All, "No field named _distance")]
    #[case::absent_fragment(&["id"], FragmentScope::Fragments(vec![0, 9]), "fragment_id=9")]
    #[case::repeated_fragment(
        &["id"],
        FragmentScope::Fragments(vec![0, 0]),
        "fragment_id=0 more than once"
    )]
    #[case::missing_parent(&["missing.child"], FragmentScope::All, "[\"missing.child\"]")]
    #[case::row_created_at_version(
        &["id", "_row_created_at_version"],
        FragmentScope::All,
        "`_row_created_at_version` needs stable row IDs"
    )]
    #[case::row_last_updated_at_version(
        &["id", "_row_last_updated_at_version"],
        FragmentScope::All,
        "`_row_last_updated_at_version` needs stable row IDs"
    )]
    #[case::quoted_row_version(
        &["id", "`_row_created_at_version`"],
        FragmentScope::All,
        "`_row_created_at_version` needs stable row IDs"
    )]
    #[tokio::test]
    async fn refuses_options_outside_the_version(
        #[case] columns: &[&str],
        #[case] scope: FragmentScope,
        #[case] message: &str,
    ) {
        let dataset = split_fixture(false).await;
        let options = TaskPlanOptions {
            columns: columns.iter().map(|column| column.to_string()).collect(),
            scope,
            ..Default::default()
        };
        let err = plan_scan_tasks(&dataset, &options).await.unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains(message)
                && err
                    .to_string()
                    .contains(&format!("version 4 of dataset {}", dataset.uri())),
            "{err}"
        );
    }

    // A branch has its own URI, which tells its version 1 from the root's.
    #[tokio::test]
    async fn runs_branch_tasks_on_the_branch_alone() {
        MockClock::set_system_time(Duration::from_secs(1));
        let dir = TempStdDir::default();
        let mut root = Dataset::write(ids(0, 10), dir.to_str().unwrap(), None)
            .await
            .unwrap();
        let branch = root.create_branch("dev", 1, None).await.unwrap();
        let plan = plan_scan_tasks(&branch, &id_scan()).await.unwrap();
        let [assignment] = plan.assignments.as_slice() else {
            panic!("expected one task, got {}", plan.assignments.len());
        };

        let reader = DatasetBuilder::from_uri(root.uri())
            .with_branch("dev", Some(1))
            .load()
            .await
            .unwrap();
        assert_eq!(branch.snapshot_identity(), reader.snapshot_identity());
        let rows = sorted_by_id(&execute(&reader, &plan.descriptor, assignment).await);
        assert_eq!(rows.num_rows(), 10);

        let err = execute_err(&root, &plan.descriptor, assignment).await;
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err
                    .to_string()
                    .contains(&format!("version 1 of dataset {}", branch.uri()))
                && err
                    .to_string()
                    .contains(&format!("it is version 1 of dataset {}", root.uri())),
            "{err}"
        );
    }

    #[rstest]
    #[case::sidecar(false)]
    #[case::inline(true)]
    #[tokio::test]
    async fn identity_on_reopen(#[case] disable_transaction_file: bool) {
        MockClock::set_system_time(Duration::from_secs(1));
        let dir = TempStdDir::default();
        let uri = dir.to_str().unwrap();
        let params = WriteParams {
            disable_transaction_file,
            ..Default::default()
        };
        let original = Dataset::write(ids(0, 3), uri, Some(params)).await.unwrap();
        let expected = original.snapshot_identity();
        assert_eq!(expected.is_some(), !disable_transaction_file);
        let plan = plan_scan_tasks(&original, &id_scan()).await.unwrap();
        for builder in [
            DatasetBuilder::from_uri(uri),
            DatasetBuilder::from_uri(uri).with_version(1),
            DatasetBuilder::from_uri(uri)
                .with_serialized_manifest(&original.manifest().serialized())
                .unwrap(),
        ] {
            let reader = builder.load().await.unwrap();
            assert_eq!(reader.snapshot_identity(), expected);
            let rows = execute(&reader, &plan.descriptor, &plan.assignments[0]).await;
            assert_eq!(sorted_by_id(&rows).num_rows(), 3);
        }
    }

    #[tokio::test]
    async fn refuses_other_tables_and_versions() {
        let dir = TempStdDir::default();
        let target = dir.join("table");
        let original = Dataset::write(ids(0, 40), target.to_str().unwrap(), None)
            .await
            .unwrap();
        let plan = plan_scan_tasks(&original, &id_scan()).await.unwrap();
        let [assignment] = plan.assignments.as_slice() else {
            panic!("expected one task, got {}", plan.assignments.len());
        };
        let planned = format!("version 1 of dataset {}", original.uri());

        let mut appended = original.clone();
        appended.append(ids(40, 40), None).await.unwrap();
        let err = execute_err(&appended, &plan.descriptor, assignment).await;
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains(&planned)
                && err.to_string().contains("it is version 2"),
            "{err}"
        );

        // A reader opened at the planned version after a later commit.
        let reader = DatasetBuilder::from_uri(original.uri())
            .with_version(1)
            .load()
            .await
            .unwrap();
        let rows = sorted_by_id(&execute(&reader, &plan.descriptor, assignment).await);
        assert_eq!(
            rows,
            sorted_by_id(&[original.scan().try_into_batch().await.unwrap()])
        );

        std::fs::rename(&target, dir.join("retired")).unwrap();
        let recreated = Dataset::write(ids(1000, 40), target.to_str().unwrap(), None)
            .await
            .unwrap();
        assert_eq!(
            (recreated.uri(), recreated.version_id()),
            (original.uri(), 1)
        );
        let err = execute_err(&recreated, &plan.descriptor, assignment).await;
        assert!(
            matches!(err, Error::InvalidInput { .. })
                && err.to_string().contains(&planned)
                && err.to_string().contains("its manifest ETag is"),
            "{err}"
        );
    }

    // Independent in-memory stores can repeat the URI, version and ETag.
    #[rstest]
    #[case::different_snapshots(false, false, [1, 1], "its snapshot identity is")]
    #[case::missing_snapshot(false, false, [1, 0], "its snapshot identity is")]
    #[case::unexpected_snapshot(false, false, [0, 1], "its snapshot identity is")]
    #[case::different_uuids(true, true, [1, 1], "its table UUID is")]
    #[case::missing_uuid(true, false, [1, 1], "its table UUID is")]
    #[case::unexpected_uuid(false, true, [1, 1], "its table UUID is")]
    #[tokio::test]
    async fn refuses_another_table_with_the_same_etag(
        #[case] planned_has_uuid: bool,
        #[case] supplied_has_uuid: bool,
        #[case] commit_times: [u64; 2],
        #[case] message: &str,
    ) {
        // Inline transactions have no snapshot identity, isolating the UUID check.
        let inline_only = planned_has_uuid || supplied_has_uuid;
        let params = |enable_table_uuid| WriteParams {
            disable_transaction_file: inline_only,
            enable_table_uuid,
            ..Default::default()
        };
        // A zero timestamp removes the snapshot identity without changing the
        // number of writes that determines the in-memory manifest ETag.
        let [planned_time, supplied_time] = commit_times;
        MockClock::set_system_time(Duration::from_secs(planned_time));
        let first = Dataset::write(ids(0, 40), "memory://", Some(params(planned_has_uuid)))
            .await
            .unwrap();
        MockClock::set_system_time(Duration::from_secs(supplied_time));
        let second = Dataset::write(ids(1000, 40), "memory://", Some(params(supplied_has_uuid)))
            .await
            .unwrap();
        if inline_only {
            assert!(first.snapshot_identity().is_none());
            assert_ne!(first.uuid(), second.uuid());
        } else {
            assert_eq!(first.snapshot_identity().is_some(), planned_time != 0);
            assert_eq!(second.snapshot_identity().is_some(), supplied_time != 0);
        }
        assert_eq!(
            first.manifest_location().e_tag,
            second.manifest_location().e_tag
        );
        let plan = plan_scan_tasks(&first, &id_scan()).await.unwrap();
        let assignment = &plan.assignments[0];
        let rows = execute(&first, &plan.descriptor, assignment).await;
        assert_eq!(sorted_by_id(&rows).num_rows(), 40);
        let err = execute_err(&second, &plan.descriptor, assignment).await;
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
            "{err}"
        );
    }

    #[tokio::test]
    async fn refuses_handles_without_a_manifest_etag() {
        let dataset = split_fixture(false).await;
        let plan = plan_scan_tasks(&dataset, &id_scan()).await.unwrap();
        let mut untagged = dataset.clone();
        let location = ManifestLocation {
            e_tag: None,
            ..dataset.manifest_location().clone()
        };
        untagged.set_manifest(dataset.manifest.clone(), location);

        let err = plan_scan_tasks(&untagged, &id_scan()).await.unwrap_err();
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("its manifest has no ETag"),
            "{err}"
        );
        let err = execute_err(&untagged, &plan.descriptor, &plan.assignments[0]).await;
        assert!(
            matches!(err, Error::NotSupported { .. })
                && err.to_string().contains("the supplied one is None"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn plans_carry_no_storage_options() {
        let dir = TempStdDir::default();
        let uri = dir.to_str().unwrap();
        Dataset::write(ids(0, 10), uri, None).await.unwrap();
        let secret = "scan-task-storage-option-value";
        let dataset = DatasetBuilder::from_uri(uri)
            .with_storage_options(HashMap::from([(
                "access_key_id".to_string(),
                secret.to_string(),
            )]))
            .load()
            .await
            .unwrap();
        let options = dataset.latest_storage_options().await.unwrap().unwrap();
        assert!(options.0.values().any(|value| value == secret));

        let plan = plan_scan_tasks(&dataset, &id_scan()).await.unwrap();
        for payload in std::iter::once(&plan.descriptor).chain(&plan.assignments) {
            assert!(
                !payload
                    .windows(secret.len())
                    .any(|window| window == secret.as_bytes())
            );
        }
    }

    /// An assignment of `plan` holding its tasks with `task_ids`.
    fn reassign(plan: &ScanTaskPlan, task_ids: &[usize]) -> Vec<u8> {
        let decode =
            |task_id: usize| Assignment::decode(plan.assignments[task_id].as_slice()).unwrap();
        let mut assignment = decode(0);
        assignment.tasks = task_ids
            .iter()
            .flat_map(|&task_id| decode(task_id).tasks)
            .collect();
        assignment.encode_to_vec()
    }

    /// `bytes` decoded as `M`, changed by `alter` and encoded again.
    fn altered<M: Message + Default>(bytes: &[u8], alter: impl FnOnce(&mut M)) -> Vec<u8> {
        let mut message = M::decode(bytes).unwrap();
        alter(&mut message);
        message.encode_to_vec()
    }

    /// The descriptor and assignment a reader receives, from a plan with one
    /// task per fragment and a plan of the same scan with `max_rows = 40`.
    type Payloads = fn(&ScanTaskPlan, &ScanTaskPlan) -> (Vec<u8>, Vec<u8>);

    #[rstest]
    #[case::task_of_another_plan(
        |plan: &ScanTaskPlan, other: &ScanTaskPlan| {
            (plan.descriptor.clone(), other.assignments[0].clone())
        },
        "belongs to task set"
    )]
    // The same tasks paired with the request of a scan with other columns.
    #[case::request_of_another_scan(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| {
            let descriptor = altered(&plan.descriptor, |d: &mut Descriptor| {
                d.request = altered(&d.request, |r: &mut pb::ScanRequestProto| {
                    r.columns.push("_rowid".into())
                });
            });
            (descriptor, plan.assignments[0].clone())
        },
        "belongs to task set"
    )]
    #[case::no_task(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| (plan.descriptor.clone(), reassign(plan, &[])),
        "holds 0 tasks"
    )]
    #[case::two_tasks(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| {
            (plan.descriptor.clone(), reassign(plan, &[0, 1]))
        },
        "holds 2 tasks"
    )]
    #[case::descriptor_protocol_version(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| {
            let descriptor = altered(&plan.descriptor, |d: &mut Descriptor| d.protocol_version = 2);
            (descriptor, plan.assignments[0].clone())
        },
        "scan descriptor uses protocol_version=2"
    )]
    #[case::assignment_protocol_version(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| {
            let assignment =
                altered(&plan.assignments[0], |a: &mut Assignment| a.protocol_version = 2);
            (plan.descriptor.clone(), assignment)
        },
        "scan assignment uses protocol_version=2"
    )]
    #[case::altered_task(
        |plan: &ScanTaskPlan, _: &ScanTaskPlan| {
            let assignment = altered(&plan.assignments[0], |a: &mut Assignment| {
                let task = &mut a.tasks[0].task;
                *task = altered(task, |t: &mut pb::ScanTaskProto| t.slices[0].row_count -= 1);
            });
            (plan.descriptor.clone(), assignment)
        },
        "scan task_id=0 differs from the task with that ID"
    )]
    #[tokio::test]
    async fn refuses_foreign_payloads_before_reading(
        #[case] payloads: Payloads,
        #[case] message: &str,
    ) {
        let dataset = split_fixture(false).await;
        let plan = plan_scan_tasks(&dataset, &id_scan()).await.unwrap();
        let options = TaskPlanOptions {
            split: SplitOptions {
                max_rows: Some(40),
                max_bytes: None,
            },
            ..id_scan()
        };
        let other = plan_scan_tasks(&dataset, &options).await.unwrap();
        let (descriptor, assignment) = payloads(&plan, &other);

        let object_store = dataset.object_store(None).await.unwrap();
        object_store.io_stats_incremental();
        let err = execute_err(&dataset, &descriptor, &assignment).await;
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
            "{err}"
        );
        assert_eq!(object_store.io_stats_incremental().read_iops, 0);
        execute(&dataset, &plan.descriptor, &plan.assignments[0]).await;
        assert!(object_store.io_stats_incremental().read_iops > 0);
    }

    #[rstest]
    #[case::empty_task(vec![vec![]], "scan task_id=0 has no fragment slices")]
    #[case::empty_slice(vec![vec![slice(0, 3, 0)]], "row_offset=3, row_count=0")]
    #[case::past_row_addresses(
        vec![vec![slice(0, 1, RowAddress::FRAGMENT_SIZE)]],
        "row_offset=1, row_count=4294967296"
    )]
    #[case::overlap_within_task(
        vec![vec![slice(0, 0, 10), slice(0, 9, 2)]],
        "fragment_id=0 offsets [0, 10) of scan task_id=0 overlap offsets [9, 11) of scan task_id=0"
    )]
    #[case::overlap_across_tasks(
        vec![vec![slice(0, 0, 10)], vec![slice(1, 0, 5), slice(0, 9, 2)]],
        "fragment_id=0 offsets [0, 10) of scan task_id=0 overlap offsets [9, 11) of scan task_id=1"
    )]
    fn refuses_invalid_tasks(#[case] tasks: Vec<Vec<FragmentSlice>>, #[case] message: &str) {
        let err = ScanTaskPlan::encode(&pb::ScanRequestProto::default(), &tasks).unwrap_err();
        assert!(
            matches!(err, Error::InvalidInput { .. }) && err.to_string().contains(message),
            "{err}"
        );
    }

    #[tokio::test]
    async fn dropping_the_stream_releases_the_scan() {
        let dataset = gen_batch()
            .col("id", array::step::<UInt64Type>())
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(20_000))
            .await
            .unwrap();
        let plan = plan_scan_tasks(&dataset, &id_scan()).await.unwrap();
        let held = Arc::strong_count(&dataset.manifest);
        let mut stream = execute_scan_task(&dataset, &plan.descriptor, &plan.assignments[0])
            .await
            .unwrap();
        let first = stream.try_next().await.unwrap().unwrap();
        assert!(first.num_rows() < 20_000);
        assert!(Arc::strong_count(&dataset.manifest) > held);

        drop(stream);
        // Aborted producers drop what they hold when the runtime next polls them.
        tokio::time::timeout(Duration::from_secs(10), async {
            while Arc::strong_count(&dataset.manifest) > held {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
}
