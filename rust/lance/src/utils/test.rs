// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use lance_core::utils::tempfile::{TempDir, TempStrDir};

use arrow_array::{RecordBatch, RecordBatchIterator};
use arrow_schema::Schema as ArrowSchema;
use datafusion_physical_plan::ExecutionPlan;
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::Schema;
use lance_datagen::{BatchCount, BatchGeneratorBuilder, ByteCount, RowCount};
use lance_file::version::LanceFileVersion;
use lance_table::format::pb::transaction::Operation as PbOperation;
use lance_table::format::{Fragment, Transaction as TableTransaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ConditionalPutCommitHandler, ManifestLocation,
    ManifestNamingScheme, ManifestWriter,
};
use rand::prelude::SliceRandom;
use rand::{Rng, SeedableRng};
use tokio::{sync::oneshot, task::JoinHandle};

use crate::Dataset;
use crate::dataset::fragment::write::FragmentCreateBuilder;
use crate::dataset::transaction::Operation;
use crate::dataset::{WriteDestination, WriteParams};

mod budgeted_failing_reads;
pub mod covering;
mod failing_reads;
mod failing_store;
pub mod internals;
pub mod serializing_cache;
mod throttle_store;

pub use crate::dataset::blob::test_util as blob;
pub use budgeted_failing_reads::open_with_budgeted_failing_reads;
pub use failing_reads::{FailingReadStore, open_with_failing_reads};
pub use failing_store::FailingProxyStore;
pub use throttle_store::ThrottledStoreWrapper;

impl<'a> From<&'a TempStrDir> for WriteDestination<'a> {
    fn from(value: &'a TempStrDir) -> Self {
        WriteDestination::Uri(value.as_str())
    }
}

/// Environment variable naming a directory that pauses an initial deep clone:
/// the clone writes `ready` there and waits for `release` before copying.
#[cfg(target_os = "linux")]
pub const INITIAL_CLONE_BARRIER: &str = "LANCE_INITIAL_CLONE_TEST_BARRIER";

#[cfg(target_os = "linux")]
pub async fn wait_for_clone_file(path: &std::path::Path) {
    tokio::time::timeout(std::time::Duration::from_secs(20), async {
        while !path.exists() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("Timed out waiting for {}", path.display()));
}

/// Test hook called by `Dataset::deep_clone` before it takes the initial
/// history lock. A no-op unless [`INITIAL_CLONE_BARRIER`] is set.
#[cfg(target_os = "linux")]
pub async fn pause_initial_deep_clone() {
    if let Some(path) = std::env::var_os(INITIAL_CLONE_BARRIER) {
        let path = std::path::PathBuf::from(path);
        std::fs::write(path.join("ready"), []).unwrap();
        wait_for_clone_file(&path.join("release")).await;
    }
}

/// A dataset generator that can generate random layouts. This is used to test
/// dataset operations are robust to different layouts.
///
/// "Layout" includes: How the fields are split across files within the same
/// fragment, the order of the field ids, and the order of fields across files.
pub struct TestDatasetGenerator {
    seed: Option<u64>,
    data: Vec<RecordBatch>,
    data_storage_version: LanceFileVersion,
}

impl TestDatasetGenerator {
    /// Create a new dataset generator with the given data.
    ///
    /// Each batch will become a separate fragment in the dataset.
    pub fn new(data: Vec<RecordBatch>, data_storage_version: LanceFileVersion) -> Self {
        assert!(!data.is_empty());
        Self {
            data,
            seed: None,
            data_storage_version,
        }
    }

    /// Set the seed for the random number generator.
    ///
    /// If not set, a random seed will be generated on each call to [`Self::make_hostile`].
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Make a new dataset that has a "hostile" layout.
    ///
    /// For this to be effective, there should be at least two top-level columns.
    ///
    /// By "hostile", we mean that:
    /// 1. Top-level columns are randomly split into different files. If there
    ///    are multiple fragments, they do not all have the same arrangement of
    ///    fields in data files. There is an exception for single-column data,
    ///    which will always be in a single file.
    /// 2. The field ids are not in sorted order, and have at least one hole.
    /// 3. The order of fields across the data files is random, and not
    ///    consistent across fragments.
    ///
    pub async fn make_hostile(&self, uri: &str) -> Dataset {
        let seed = self.seed.unwrap_or_else(|| rand::rng().random());
        let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
        let schema = self.make_schema(&mut rng);

        // If we only have one fragment, we should split it into two files. But
        // if we have multiple fragments, we can allow one of them to have a single
        // file. This prevents an infinite loop.
        let min_num_files = if self.data.len() > 1 { 1 } else { 2 };

        let mut fragments = Vec::with_capacity(self.data.len());
        let mut id = 0;

        for batch in &self.data {
            loop {
                let mut fragment = self
                    .make_fragment(uri, batch, &schema, &mut rng, min_num_files)
                    .await;

                let fields = field_structure(&fragment);
                let first_fields = fragments.first().map(field_structure);
                if let Some(first_fields) = first_fields
                    && fields == first_fields
                    && schema.fields.len() > 1
                {
                    // The layout is the same as the first fragment, try again
                    // If there's only one field, then we can't expect a different
                    // layout, so there's an exception for that.
                    continue;
                }

                fragment.id = id;
                id += 1;
                fragments.push(fragment);
                break;
            }
        }

        let operation = Operation::Overwrite {
            fragments,
            schema,
            config_upsert_values: None,
            initial_bases: None,
        };

        Dataset::commit(
            uri,
            operation,
            None,
            Default::default(),
            None,
            Default::default(),
            false,
        )
        .await
        .unwrap()
    }

    fn make_schema(&self, rng: &mut impl Rng) -> Schema {
        let arrow_schema = self.data[0].schema();
        let mut schema = Schema::try_from(arrow_schema.as_ref()).unwrap();

        let field_ids = schema.fields_pre_order().map(|f| f.id).collect::<Vec<_>>();
        let mut new_ids = field_ids.clone();
        // Add a hole
        if new_ids.len() > 2 {
            let hole_pos = rng.random_range(1..new_ids.len() - 1);
            for id in new_ids.iter_mut().skip(hole_pos) {
                *id += 1;
            }
        }
        // Randomize the order of ids
        loop {
            new_ids.shuffle(rng);
            // In case we accidentally shuffled to the same order
            if new_ids.len() == 1 || new_ids != field_ids {
                break;
            }
        }
        for (old_id, new_id) in field_ids.iter().zip(new_ids.iter()) {
            let field = schema.mut_field_by_id(*old_id).unwrap();
            field.id = *new_id;
        }

        schema
    }

    async fn make_fragment(
        &self,
        uri: &str,
        batch: &RecordBatch,
        schema: &Schema,
        rng: &mut impl Rng,
        min_num_files: usize,
    ) -> Fragment {
        // Choose a random number of files.
        let num_files = if batch.num_columns() == 1 {
            1
        } else {
            rng.random_range(min_num_files..=batch.num_columns())
        };

        // Randomly assign top level fields to files.
        let column_names = batch
            .schema()
            .fields
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>();
        let mut file_assignments = (0..num_files)
            .cycle()
            .take(column_names.len())
            .collect::<Vec<_>>();
        file_assignments.shuffle(rng);

        // Write each as own fragment.
        let mut sub_fragments = Vec::with_capacity(num_files);
        for file_id in 0..num_files {
            let columns = column_names
                .iter()
                .zip(file_assignments.iter())
                .filter_map(|(name, &file)| {
                    if file == file_id {
                        Some(name.clone())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            let file_schema = schema.project(&columns).unwrap();
            let file_arrow_schema = Arc::new(ArrowSchema::from(&file_schema));
            let data = batch.project_by_schema(file_arrow_schema.as_ref()).unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(data)], file_arrow_schema.clone());
            let sub_frag = FragmentCreateBuilder::new(uri)
                .schema(&file_schema)
                .write_params(&WriteParams {
                    data_storage_version: Some(self.data_storage_version),
                    ..Default::default()
                })
                .write(reader, None)
                .await
                .unwrap();

            // The sub_fragment has it's own schema, with field ids that are local to
            // it. We need to remap the field ids to the global schema.

            sub_fragments.push(sub_frag);
        }

        // Combine the fragments into a single one.
        let mut files = sub_fragments
            .into_iter()
            .flat_map(|frag| frag.files.into_iter())
            .collect::<Vec<_>>();

        // Make sure the field id order is distinct from the schema.
        let schema_field_ids = schema.fields_pre_order().map(|f| f.id).collect::<Vec<_>>();
        if files
            .iter()
            .flat_map(|file| file.fields.iter().copied())
            .collect::<Vec<_>>()
            == schema_field_ids
            && files.len() > 1
        {
            // Swap first two files
            files.swap(0, 1);
        }

        Fragment {
            id: 0,
            files,
            overlays: vec![],
            deletion_file: None,
            row_id_meta: None,
            physical_rows: Some(batch.num_rows()),
            last_updated_at_version_meta: None,
            created_at_version_meta: None,
            clustering_id: None,
            metadata: Default::default(),
        }
    }
}

#[cfg(test)]
fn get_field_structure(dataset: &Dataset) -> Vec<Vec<Vec<i32>>> {
    dataset
        .get_fragments()
        .into_iter()
        .map(|frag| field_structure(frag.metadata()))
        .collect::<Vec<_>>()
}

fn field_structure(fragment: &Fragment) -> Vec<Vec<i32>> {
    fragment
        .files
        .iter()
        .map(|file| file.fields.to_vec())
        .collect::<Vec<_>>()
}

pub struct FragmentCount(pub u32);

impl From<u32> for FragmentCount {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

pub struct FragmentRowCount(pub u32);

impl From<u32> for FragmentRowCount {
    fn from(value: u32) -> Self {
        Self(value)
    }
}

#[lance_derive::async_trait]
pub trait DatagenExt {
    async fn into_dataset(
        self,
        path: &str,
        frag_count: FragmentCount,
        rows_per_fragment: FragmentRowCount,
    ) -> crate::Result<Dataset>
    where
        Self: Sized,
    {
        let rows_per_fragment_val = rows_per_fragment.0;
        self.into_dataset_with_params(
            path,
            frag_count,
            rows_per_fragment,
            Some(WriteParams {
                max_rows_per_file: rows_per_fragment_val as usize,
                ..Default::default()
            }),
        )
        .await
    }

    async fn into_dataset_with_params(
        self,
        path: &str,
        frag_count: FragmentCount,
        rows_per_fragment: FragmentRowCount,
        write_params: Option<WriteParams>,
    ) -> crate::Result<Dataset>;

    async fn into_ram_dataset_with_params(
        self,
        frag_count: FragmentCount,
        rows_per_fragment: FragmentRowCount,
        write_params: Option<WriteParams>,
    ) -> crate::Result<Dataset>
    where
        Self: Sized,
    {
        self.into_dataset_with_params("memory://", frag_count, rows_per_fragment, write_params)
            .await
    }

    async fn into_ram_dataset(
        self,
        frag_count: FragmentCount,
        rows_per_fragment: FragmentRowCount,
    ) -> crate::Result<Dataset>
    where
        Self: Sized,
    {
        self.into_dataset("memory://", frag_count, rows_per_fragment)
            .await
    }
}

#[lance_derive::async_trait]
impl DatagenExt for BatchGeneratorBuilder {
    async fn into_dataset_with_params(
        self,
        path: &str,
        frag_count: FragmentCount,
        rows_per_fragment: FragmentRowCount,
        write_params: Option<WriteParams>,
    ) -> lance_core::Result<Dataset> {
        // Need to verify that max_rows_per_file has been set otherwise the frag_count won't be respected
        if let Some(write_params) = &write_params {
            if write_params.max_rows_per_file != rows_per_fragment.0 as usize {
                panic!(
                    "Max rows per file in write params does not match rows per fragment: {} != {}",
                    write_params.max_rows_per_file, rows_per_fragment.0 as usize
                );
            }
        } else {
            panic!("Write params are not set, will not write correct # of fragments");
        }
        let reader = self.into_reader_rows(
            RowCount::from(rows_per_fragment.0 as u64),
            BatchCount::from(frag_count.0),
        );
        Dataset::write(reader, path, write_params).await
    }
}

pub struct NoContextTestFixture {
    _tmp_dir: TempStrDir,
    pub dataset: Dataset,
}

impl Default for NoContextTestFixture {
    fn default() -> Self {
        Self::new()
    }
}

impl NoContextTestFixture {
    pub fn new() -> Self {
        // `enable_time` is required because `Dataset::write` runs the commit
        // through `tokio::time::timeout` (CommitBuilder's default timeout),
        // which panics without a timer driver.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();

        runtime.block_on(async move {
            let tempdir = TempStrDir::default();
            let dataset = lance_datagen::gen_batch()
                .col(
                    "text",
                    lance_datagen::array::rand_utf8(ByteCount::from(10), false),
                )
                .into_dataset(
                    tempdir.as_str(),
                    FragmentCount::from(4),
                    FragmentRowCount::from(100),
                )
                .await
                .unwrap();
            Self {
                dataset,
                _tmp_dir: tempdir,
            }
        })
    }
}

pub fn copy_dir_all(
    src: impl AsRef<std::path::Path>,
    dst: impl AsRef<std::path::Path>,
) -> std::io::Result<()> {
    use std::fs;
    fs::create_dir_all(&dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_dir_all(entry.path(), dst.as_ref().join(entry.file_name()))?;
        } else {
            fs::copy(entry.path(), dst.as_ref().join(entry.file_name()))?;
        }
    }
    Ok(())
}

/// Copies a test dataset into a temporary directory, returning the tmpdir.
///
/// The `table_path` should be relative to `test_data/` at the root of the
/// repo.
pub fn copy_test_data_to_tmp(table_path: &str) -> std::io::Result<TempDir> {
    use std::path::PathBuf;

    let mut src = PathBuf::new();
    src.push(env!("CARGO_MANIFEST_DIR"));
    src.push("../../test_data");
    src.push(table_path);

    let test_dir = TempDir::default();

    copy_dir_all(src.as_path(), test_dir.std_path())?;

    Ok(test_dir)
}

/// Runs the calling test again in a child process with `env` applied: `Some`
/// sets a variable and `None` removes it. Returns `true` in the parent once the
/// child has passed, and `false` in the child, where the test body runs. Call it
/// first thing in the test, on the test's own thread.
///
/// Tests use this instead of `std::env::set_var`, which is unsound while other
/// threads may read the environment outside `std::env` (C code calling
/// `getenv`, for example), as concurrent tests in the same binary can.
#[must_use = "the test must return when this returns true"]
#[track_caller]
pub fn rerun_in_child_process(env: &[(&str, Option<&str>)]) -> bool {
    const CHILD_MARKER: &str = "LANCE_TEST_CHILD_PROCESS";
    // libtest names the thread it runs a test on after the test, so the filter
    // cannot drift from the test that called this.
    let test_name = std::thread::current()
        .name()
        .expect("libtest names test threads")
        .to_owned();
    // The marker holds the test name, so one left in the caller's environment
    // cannot make a test skip its child.
    if std::env::var_os(CHILD_MARKER).is_some_and(|marker| marker == test_name.as_str()) {
        return false;
    }
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", &test_name, "--nocapture"]);
    for (name, value) in env {
        match value {
            Some(value) => command.env(name, value),
            None => command.env_remove(name),
        };
    }
    // Set after `env`, so no entry can remove it and make the child recurse.
    command.env(CHILD_MARKER, &test_name);
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "child run of {test_name} failed with {}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    // libtest also exits 0 when the filter matches no test.
    assert!(
        stdout.contains("test result: ok. 1 passed;"),
        "child run did not run {test_name}:\n{stdout}"
    );
    true
}

/// Trims whitespace from the start and end of each line in the string.
fn trim_whitespace(s: &str) -> String {
    let mut result = String::with_capacity(s.len());
    for line in s.lines() {
        let line = line.trim();
        if !line.is_empty() {
            result.push_str(line);
            result.push('\n');
        }
    }
    if !result.is_empty() {
        // Remove the last newline
        result.pop();
    }
    result
}

/// Asserts that the actual string matches the expected pattern.
/// The pattern can contain "..." to match any content between specified pieces.
/// The first piece must match from the start, middle pieces can appear anywhere,
/// and the last piece must match at the end.
pub fn assert_string_matches(actual: &str, expected_pattern: &str) -> lance_core::Result<()> {
    let actual_cleaned = trim_whitespace(actual);
    let expected = trim_whitespace(expected_pattern);

    let to_match = expected.split("...").collect::<Vec<_>>();
    let num_pieces = to_match.len();
    let mut remainder = actual_cleaned.as_str().trim_end_matches('\n');

    for (i, piece) in to_match.into_iter().enumerate() {
        let res = match i {
            0 => remainder.starts_with(piece),
            _ if i == num_pieces - 1 => remainder.ends_with(piece),
            _ => remainder.contains(piece),
        };
        if !res {
            return Err(lance_core::Error::invalid_input_source(
                format!(
                    "Expected string to match:\nExpected: {}\nActual: {}",
                    expected_pattern, actual
                )
                .into(),
            ));
        }
        let idx = remainder.find(piece).unwrap();
        remainder = &remainder[idx + piece.len()..];
    }

    if !remainder.is_empty() {
        return Err(lance_core::Error::invalid_input_source(
            format!(
                "Expected string to match:\nExpected: {}\nActual: {}",
                expected_pattern, actual
            )
            .into(),
        ));
    }

    Ok(())
}

pub async fn assert_plan_node_equals(
    plan_node: Arc<dyn ExecutionPlan>,
    raw_expected: &str,
) -> lance_core::Result<()> {
    let raw_plan_desc = format!(
        "{}",
        datafusion::physical_plan::displayable(plan_node.as_ref()).indent(true)
    );

    // Use the extracted string matching logic
    assert_string_matches(&raw_plan_desc, raw_expected)
}

/// Fragment reuse versions over fragments no dataset has, to size a stored history
/// without compacting that much data.
pub fn padding_reuse_versions(count: u64) -> Vec<lance_index::frag_reuse::FragReuseVersion> {
    use lance_index::frag_reuse::{FragDigest, FragReuseGroup, FragReuseVersion};
    let digest = |id: u64| FragDigest {
        id,
        physical_rows: 4,
        num_deleted_rows: 0,
    };
    (0..count)
        .map(|i| {
            let old_id = 1_000 + i;
            let mut changed_row_addrs = Vec::new();
            roaring::RoaringTreemap::from_iter((old_id << 32)..(old_id << 32) + 4)
                .serialize_into(&mut changed_row_addrs)
                .unwrap();
            FragReuseVersion {
                dataset_version: 1,
                groups: vec![FragReuseGroup {
                    changed_row_addrs,
                    old_frags: vec![digest(old_id)],
                    new_frags: vec![digest(100_000 + i)],
                }],
            }
        })
        .collect()
}

/// Commits `count` padding versions as the dataset's fragment reuse history.
pub async fn commit_padding_reuse_history(
    dataset: &mut Dataset,
    count: usize,
) -> lance_table::format::IndexMetadata {
    use crate::index::frag_reuse::build_frag_reuse_index_metadata;
    let details = lance_index::frag_reuse::FragReuseIndexDetails {
        versions: padding_reuse_versions(count as u64),
    };
    let new_fragments = (0..count as u32).map(|i| 100_000 + i).collect();
    let entry = build_frag_reuse_index_metadata(dataset, None, details, new_fragments)
        .await
        .unwrap();
    dataset
        .apply_commit(
            crate::dataset::transaction::Transaction::new(
                dataset.manifest.version,
                Operation::CreateIndex {
                    new_indices: vec![entry.clone()],
                    removed_indices: vec![],
                },
                None,
            ),
            &Default::default(),
            &Default::default(),
        )
        .await
        .unwrap();
    entry
}

/// The most padding versions whose details still fit inline.
pub fn inline_padding_capacity() -> usize {
    use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
    use prost::Message;
    let versions = padding_reuse_versions(5_000);
    let fits = |count: usize| {
        InlineContent::from(&lance_index::frag_reuse::FragReuseIndexDetails {
            versions: versions[..count].to_vec(),
        })
        .encoded_len()
            <= 204_800
    };
    let (mut low, mut high) = (0, versions.len());
    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    assert!(low < versions.len());
    low
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int32Array, StringArray, StructArray};
    use arrow_schema::{DataType, Field as ArrowField, Fields as ArrowFields};
    use lance_core::utils::tempfile::TempStrDir;
    use rstest::rstest;

    #[rstest]
    #[test]
    fn test_make_schema(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new(
                "b",
                DataType::Struct(
                    vec![
                        ArrowField::new("f1", DataType::Utf8, true),
                        ArrowField::new("f2", DataType::Boolean, false),
                    ]
                    .into(),
                ),
                true,
            ),
            ArrowField::new("c", DataType::Float64, false),
        ]));
        let data = vec![RecordBatch::new_empty(arrow_schema.clone())];

        let generator = TestDatasetGenerator::new(data, data_storage_version);
        let schema = generator.make_schema(&mut rand::rng());

        let roundtripped_schema = ArrowSchema::from(&schema);
        assert_eq!(&roundtripped_schema, arrow_schema.as_ref());

        let field_ids = schema.fields_pre_order().map(|f| f.id).collect::<Vec<_>>();
        let mut sorted_ids = field_ids.clone();
        sorted_ids.sort_unstable();
        assert_ne!(field_ids, sorted_ids);

        let mut num_holes = 0;
        for w in sorted_ids.windows(2) {
            let prev = w[0];
            let next = w[1];
            if next - prev > 1 {
                num_holes += 1;
            }
        }
        assert!(num_holes > 0, "Expected at least one hole in the field ids");
    }

    #[rstest]
    #[tokio::test]
    async fn test_make_fragment(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let tmp_dir = TempStrDir::default();

        let struct_fields: ArrowFields = vec![
            ArrowField::new("f1", DataType::Utf8, true),
            ArrowField::new("f2", DataType::Boolean, false),
        ]
        .into();
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Struct(struct_fields.clone()), true),
            ArrowField::new("c", DataType::Float64, false),
        ]));
        let data = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StructArray::new(
                    struct_fields,
                    vec![
                        Arc::new(StringArray::from(vec!["foo", "bar", "baz"])) as ArrayRef,
                        Arc::new(BooleanArray::from(vec![true, false, true])),
                    ],
                    None,
                )),
                Arc::new(Float64Array::from(vec![1.1, 2.2, 3.3])),
            ],
        )
        .unwrap();

        let generator = TestDatasetGenerator::new(vec![data.clone()], data_storage_version);
        let mut rng = rand::rng();
        for _ in 1..50 {
            let schema = generator.make_schema(&mut rng);
            let fragment = generator
                .make_fragment(tmp_dir.as_str(), &data, &schema, &mut rng, 2)
                .await;

            assert!(fragment.files.len() > 1, "Expected multiple files");

            let mut field_ids_frags = fragment
                .files
                .iter()
                .flat_map(|file| file.fields.iter())
                .copied()
                .collect::<Vec<_>>();
            let (mut field_ids, _) =
                lance_file::versions::data_file_columns(data_storage_version.resolve(), &schema);
            field_ids_frags.sort_unstable();
            field_ids.sort_unstable();
            assert_eq!(field_ids_frags, field_ids);
        }
    }

    #[rstest]
    #[tokio::test]
    async fn test_make_hostile(
        #[values(LanceFileVersion::Legacy, LanceFileVersion::Stable)]
        data_storage_version: LanceFileVersion,
    ) {
        let tmp_dir = TempStrDir::default();

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
            ArrowField::new("c", DataType::Float64, false),
        ]));
        let data = vec![
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![1, 2, 3])),
                    Arc::new(Int32Array::from(vec![10, 20, 30])),
                    Arc::new(Float64Array::from(vec![1.1, 2.2, 3.3])),
                ],
            )
            .unwrap(),
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![4, 5, 6])),
                    Arc::new(Int32Array::from(vec![40, 50, 60])),
                    Arc::new(Float64Array::from(vec![4.4, 5.5, 6.6])),
                ],
            )
            .unwrap(),
        ];

        let seed = 42;
        let generator = TestDatasetGenerator::new(data.clone(), data_storage_version).seed(seed);

        let path = format!("{}/ds1", tmp_dir.as_str());
        let dataset = generator.make_hostile(&path).await;

        let path2 = format!("{}/ds2", tmp_dir.as_str());
        let dataset2 = generator.make_hostile(&path2).await;

        // Given the same seed, should produce the same layout.
        assert_eq!(dataset.schema(), dataset2.schema());
        let field_structure_1 = get_field_structure(&dataset);
        let field_structure_2 = get_field_structure(&dataset2);
        assert_eq!(field_structure_1, field_structure_2);

        // Make sure we handle different numbers of columns
        for num_cols in 1..4 {
            let projection = (0..num_cols).collect::<Vec<_>>();
            let data = data
                .iter()
                .map(|rb| rb.project(&projection).unwrap())
                .collect::<Vec<RecordBatch>>();

            let generator = TestDatasetGenerator::new(data.clone(), data_storage_version);
            // Sample a few
            for i in 1..20 {
                let path = format!("{}/test_ds_{}_{}", tmp_dir.as_str(), num_cols, i);
                let dataset = generator.make_hostile(&path).await;

                let field_structure = get_field_structure(&dataset);

                // The two fragments should have different layout.
                assert_eq!(field_structure.len(), 2);
                if num_cols > 1 {
                    assert_ne!(field_structure[0], field_structure[1]);
                }
            }
        }
    }
}

/// How [`AmbiguousCommitHandler`] should treat the next commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmbiguousFailure {
    /// Apply the commit (the manifest lands), then report a conflict — the
    /// store equivalent of a successful conditional PUT whose response was
    /// lost and whose internal retry saw "already exists".
    LandAndConflict,
    /// Apply the commit, then report an I/O error.
    LandAndError,
    /// Apply the commit, then report an I/O error and make verification unavailable.
    LandAndErrorWithoutVerification,
    /// Do not apply the commit; report an I/O error.
    FailOutright,
    LandAfterError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AmbiguousFailureTarget {
    Any,
    Rewrite,
    ReserveFragments,
    External,
}

#[derive(Debug)]
struct DelayedManifestWrite {
    release: oneshot::Sender<()>,
    task: JoinHandle<std::result::Result<ManifestLocation, CommitError>>,
}

/// A commit handler for tests that can make a commit physically land while
/// reporting a failure, and can make commit-outcome verification unavailable.
///
/// Delegates real work to [`ConditionalPutCommitHandler`].
#[derive(Debug)]
pub struct AmbiguousCommitHandler {
    /// Failure to inject into the next commit; taken (reset to `None`) when
    /// the commit runs.
    fail_next_commit: Mutex<Option<(AmbiguousFailure, AmbiguousFailureTarget)>>,
    /// When set, version resolution fails, making commit-outcome verification
    /// impossible.
    pub fail_resolve: AtomicBool,
    /// Preserve a handler error even when readback proves that the commit landed.
    pub propagate_error_after_success: AtomicBool,
    /// Number of upcoming resolution calls that should return NotFound.
    resolve_not_found_remaining: AtomicUsize,
    /// Whether a persistent NotFound proves that the requested version is
    /// absent. Tests can disable this to model an eventually visible resolver.
    not_found_is_definitive: AtomicBool,
    /// Number of version resolutions requested (a proxy for how often commit
    /// verification ran).
    resolve_calls: AtomicUsize,
    delayed_write: Mutex<Option<DelayedManifestWrite>>,
}

impl Default for AmbiguousCommitHandler {
    fn default() -> Self {
        Self {
            fail_next_commit: Mutex::new(None),
            fail_resolve: AtomicBool::new(false),
            propagate_error_after_success: AtomicBool::new(false),
            resolve_not_found_remaining: AtomicUsize::new(0),
            not_found_is_definitive: AtomicBool::new(true),
            resolve_calls: AtomicUsize::new(0),
            delayed_write: Mutex::new(None),
        }
    }
}

impl AmbiguousCommitHandler {
    pub fn fail_next(&self, failure: AmbiguousFailure) {
        *self.fail_next_commit.lock().unwrap() = Some((failure, AmbiguousFailureTarget::Any));
    }

    /// Arm the failure for the next Rewrite commit only.
    pub fn fail_next_rewrite(&self, failure: AmbiguousFailure) {
        *self.fail_next_commit.lock().unwrap() = Some((failure, AmbiguousFailureTarget::Rewrite));
    }

    /// Skip small inline commits (including fragment reservations).
    pub fn fail_next_external(&self, failure: AmbiguousFailure) {
        *self.fail_next_commit.lock().unwrap() = Some((failure, AmbiguousFailureTarget::External));
    }

    /// Arm the failure for the next ReserveFragments commit only.
    pub fn fail_next_reserve(&self, failure: AmbiguousFailure) {
        *self.fail_next_commit.lock().unwrap() =
            Some((failure, AmbiguousFailureTarget::ReserveFragments));
    }

    pub fn fail_next_resolves_with_not_found(&self, count: usize) {
        self.resolve_not_found_remaining
            .store(count, Ordering::SeqCst);
        self.not_found_is_definitive.store(false, Ordering::SeqCst);
    }

    pub async fn land_delayed_write(&self) -> ManifestLocation {
        let write = self.delayed_write.lock().unwrap().take().unwrap();
        write.release.send(()).unwrap();
        write.task.await.unwrap().unwrap()
    }

    pub fn resolve_calls(&self) -> usize {
        self.resolve_calls.load(Ordering::SeqCst)
    }
}

#[lance_derive::async_trait]
impl CommitHandler for AmbiguousCommitHandler {
    fn is_manifest_write_once(&self) -> bool {
        ConditionalPutCommitHandler.is_manifest_write_once()
    }

    fn is_version_not_found_definitive(&self) -> bool {
        self.not_found_is_definitive.load(Ordering::SeqCst)
    }

    fn propagate_commit_error_after_success(&self) -> bool {
        self.propagate_error_after_success.load(Ordering::SeqCst)
    }

    async fn commit(
        &self,
        manifest: &mut lance_table::format::Manifest,
        indices: Option<Vec<lance_table::format::IndexMetadata>>,
        base_path: &object_store::path::Path,
        object_store: &lance_io::object_store::ObjectStore,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<TableTransaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        let operation = transaction
            .as_ref()
            .and_then(|t| t.as_pb().operation.as_ref())
            .map(|operation| match operation {
                PbOperation::Rewrite(_) => AmbiguousFailureTarget::Rewrite,
                PbOperation::ReserveFragments(_) => AmbiguousFailureTarget::ReserveFragments,
                _ => AmbiguousFailureTarget::Any,
            })
            .unwrap_or(AmbiguousFailureTarget::External);
        let failure = {
            let mut armed = self.fail_next_commit.lock().unwrap();
            let matches_target = armed.as_ref().is_some_and(|(_, target)| {
                *target == AmbiguousFailureTarget::Any || operation == *target
            });
            matches_target.then(|| armed.take().unwrap().0)
        };
        match failure {
            None => {
                ConditionalPutCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        object_store,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await
            }
            Some(AmbiguousFailure::LandAndConflict) => {
                ConditionalPutCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        object_store,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await?;
                Err(CommitError::CommitConflict)
            }
            Some(
                failure @ (AmbiguousFailure::LandAndError
                | AmbiguousFailure::LandAndErrorWithoutVerification),
            ) => {
                ConditionalPutCommitHandler
                    .commit(
                        manifest,
                        indices,
                        base_path,
                        object_store,
                        manifest_writer,
                        naming_scheme,
                        transaction,
                    )
                    .await?;
                if failure == AmbiguousFailure::LandAndErrorWithoutVerification {
                    self.fail_resolve.store(true, Ordering::SeqCst);
                }
                Err(CommitError::OtherError(lance_core::Error::io(
                    "simulated ambiguous commit failure",
                )))
            }
            Some(AmbiguousFailure::LandAfterError) => {
                let (release, wait) = oneshot::channel();
                let mut manifest = manifest.clone();
                let base_path = base_path.clone();
                let object_store = object_store.clone();
                let task = tokio::spawn(async move {
                    wait.await.unwrap();
                    ConditionalPutCommitHandler
                        .commit(
                            &mut manifest,
                            indices,
                            &base_path,
                            &object_store,
                            manifest_writer,
                            naming_scheme,
                            transaction,
                        )
                        .await
                });
                *self.delayed_write.lock().unwrap() = Some(DelayedManifestWrite { release, task });
                Err(CommitError::OtherError(lance_core::Error::io(
                    "simulated manifest write timeout",
                )))
            }
            Some(AmbiguousFailure::FailOutright) => Err(CommitError::OtherError(
                lance_core::Error::io("simulated outright commit failure"),
            )),
        }
    }

    async fn resolve_version_location(
        &self,
        base_path: &object_store::path::Path,
        version: u64,
        object_store: &dyn object_store::ObjectStore,
    ) -> lance_core::Result<ManifestLocation> {
        self.resolve_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_resolve.load(Ordering::SeqCst) {
            return Err(lance_core::Error::io("simulated verification outage"));
        }
        let mut remaining = self.resolve_not_found_remaining.load(Ordering::SeqCst);
        while remaining > 0 {
            match self.resolve_not_found_remaining.compare_exchange_weak(
                remaining,
                remaining - 1,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    return Err(lance_core::Error::not_found(
                        "simulated temporarily invisible manifest",
                    ));
                }
                Err(actual) => remaining = actual,
            }
        }
        ConditionalPutCommitHandler
            .resolve_version_location(base_path, version, object_store)
            .await
    }
}

/// One uncommitted scalar index segment per named fragment.
pub async fn stage_index_segments(
    dataset: &mut Dataset,
    column: &str,
    index_type: lance_index::IndexType,
    params: &lance_index::scalar::ScalarIndexParams,
    name: &str,
    fragment_ids: Vec<u32>,
) -> Vec<lance_table::format::IndexMetadata> {
    use crate::index::DatasetIndexExt;

    let mut staged = Vec::with_capacity(fragment_ids.len());
    for fragment_id in fragment_ids {
        staged.push(
            dataset
                .create_index_builder(&[column], index_type, params)
                .name(name.to_string())
                .fragments(vec![fragment_id])
                .execute_uncommitted()
                .await
                .unwrap(),
        );
    }
    staged
}

/// Rewrites the fragments `fragment_ids` names into two through one
/// distributed compaction task, deferring the index remap, so that the
/// fragment reuse history records both outputs as produced from every one of
/// them. Returns the outputs' ids.
pub async fn compact_into_two(dataset: &mut Dataset, fragment_ids: &[u64]) -> Vec<u64> {
    use crate::dataset::index::DatasetIndexRemapperOptions;
    use crate::dataset::optimize::{
        CompactionOptions, CompactionTask, TaskData, commit_compaction,
    };

    let ids_before = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .collect::<Vec<_>>();
    let fragments = dataset
        .manifest
        .fragments
        .iter()
        .filter(|fragment| fragment_ids.contains(&fragment.id))
        .cloned()
        .collect::<Vec<_>>();
    let rows = fragments
        .iter()
        .map(|fragment| fragment.physical_rows.unwrap())
        .sum::<usize>();
    let options = CompactionOptions {
        target_rows_per_fragment: rows.div_ceil(2),
        defer_index_remap: true,
        ..Default::default()
    };
    let task = CompactionTask {
        task: TaskData::rewrite_fragments(fragments),
        read_version: dataset.manifest.version,
        options: options.clone(),
    };
    let rewrite = task.execute(dataset).await.unwrap();
    assert_eq!(rewrite.new_fragments.len(), 2);
    commit_compaction(
        dataset,
        vec![rewrite],
        Arc::new(DatasetIndexRemapperOptions::default()),
        &options,
    )
    .await
    .unwrap();
    dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id)
        .filter(|id| !ids_before.contains(id))
        .collect()
}

/// Geometry fixtures shared by the RTree tests.
#[cfg(feature = "geo")]
pub mod geo {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
    use geo_types::line_string;
    use geoarrow_array::GeoArrowArray;
    use lance_index::IndexType;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_table::format::IndexMetadata;

    use crate::Dataset;
    use crate::dataset::WriteParams;
    use crate::dataset::optimize::CompactionOptions;
    use crate::index::DatasetIndexExt;
    use geoarrow_array::builder::LineStringBuilder;
    use geoarrow_schema::{Dimension, LineStringType};

    pub fn line_string_type() -> LineStringType {
        LineStringType::new(Dimension::XY, Default::default())
    }

    /// `rows` diagonal line segments starting at `first`, each one distinct.
    pub fn line_strings(first: i32, rows: i32) -> ArrayRef {
        let mut builder = LineStringBuilder::new(line_string_type());
        for row in 0..rows {
            let x = (first + row) as f64;
            builder
                .push_line_string(Some(&line_string![(x: x, y: x), (x: x + 1.0, y: x + 1.0)]))
                .unwrap();
        }
        builder.finish().to_array_ref()
    }

    /// `id` and `geometry` batches, one per fragment.
    pub fn batches(rows_per_fragment: i32, fragments: i32) -> (Arc<ArrowSchema>, Vec<RecordBatch>) {
        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            line_string_type().to_field("geometry", true),
        ]));
        let batches = (0..fragments)
            .map(|fragment| {
                let first = fragment * rows_per_fragment;
                let ids = Int32Array::from_iter_values(first..first + rows_per_fragment);
                RecordBatch::try_new(
                    schema.clone(),
                    vec![Arc::new(ids), line_strings(first, rows_per_fragment)],
                )
                .unwrap()
            })
            .collect();
        (schema, batches)
    }

    /// Geometry fragments with a committed RTree index, so a deferred
    /// compaction writes a reuse mapping.
    pub async fn dataset_with_committed_rtree_index(
        uri: &str,
        rows_per_fragment: i32,
        fragments: i32,
    ) -> (Dataset, ScalarIndexParams) {
        let (schema, batches) = batches(rows_per_fragment, fragments);
        let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema);
        let mut dataset = Dataset::write(
            reader,
            uri,
            Some(WriteParams {
                max_rows_per_file: rows_per_fragment as usize,
                enable_stable_row_ids: false,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(dataset.get_fragments().len(), fragments as usize);

        let params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
        dataset
            .create_index(
                &["geometry"],
                IndexType::RTree,
                Some("committed_idx".to_string()),
                &params,
                true,
            )
            .await
            .unwrap();
        (dataset, params)
    }

    /// One uncommitted RTree segment per named fragment over `geometry`.
    pub async fn stage_rtree_segments(
        dataset: &mut Dataset,
        params: &ScalarIndexParams,
        fragment_ids: Vec<u32>,
    ) -> Vec<IndexMetadata> {
        super::stage_index_segments(
            dataset,
            "geometry",
            IndexType::RTree,
            params,
            "geometry_idx",
            fragment_ids,
        )
        .await
    }

    /// A compaction with deferred index remap.
    pub fn deferred_compaction(
        rows_per_fragment: i32,
        fragments_per_group: i32,
    ) -> CompactionOptions {
        CompactionOptions {
            target_rows_per_fragment: (rows_per_fragment * fragments_per_group) as usize,
            defer_index_remap: true,
            ..Default::default()
        }
    }
}

/// The schema a data file stores in its footer, as its writer saw it.
pub async fn data_file_schema(dataset: &Dataset, path: &str) -> Schema {
    let file_path = dataset.data_dir().join(path);
    let scheduler = lance_io::scheduler::ScanScheduler::new(
        dataset.table_state.object_store.clone(),
        lance_io::scheduler::SchedulerConfig::max_bandwidth(&dataset.table_state.object_store),
    );
    let file = scheduler
        .open_file(&file_path, &lance_io::utils::CachedFileSize::unknown())
        .await
        .unwrap();
    let reader = lance_file::reader::FileReader::try_open(
        file,
        None,
        Arc::<lance_encoding::decoder::DecoderPlugins>::default(),
        &lance_core::cache::LanceCache::no_cache(),
        lance_file::reader::FileReaderOptions::default(),
    )
    .await
    .unwrap();
    reader.schema().as_ref().clone()
}

/// Relabel a freshly built index segment as a pre-migration, row-id-domain
/// one.
///
/// Every builtin scalar index type now trains in the row-address domain
/// unconditionally, so a row-id-domain segment -- what every segment
/// predating its type's `*_ROW_ADDR_DOMAIN_VERSION` is -- can only be
/// obtained by relabeling a fresh one's `index_version` down. That is the
/// same signal `IndexMetadata::results_are_row_addrs` reads to tell the two
/// apart, and a real legacy segment on disk differs from a fresh one only in
/// that label: each plugin's `load_index` derives the domain from the version
/// its caller passes in, never from the file itself.
///
/// **The returned segment's stored identifiers are still row addresses while
/// it claims to store row ids.** That makes it right for testing that the
/// system *detects* the domain -- a guard, a rejected commit, a forced
/// rebuild -- and wrong for testing what a query through it returns, which
/// would read addresses as ids and silently produce wrong rows. For a
/// queryable legacy segment the identities have to be remapped too, not just
/// relabeled.
pub fn as_legacy_row_id_segment(
    segment: lance_table::format::IndexMetadata,
) -> lance_table::format::IndexMetadata {
    lance_table::format::IndexMetadata {
        index_version: 0,
        ..segment
    }
}

/// Construct a two-partition fixture without letting a merge coalesce the
/// small inputs. Both inputs must be single-partition builds with the same params.
pub async fn two_partition_fts_segment(
    dataset: &Dataset,
    first: &lance_table::format::IndexMetadata,
    second: &lance_table::format::IndexMetadata,
) -> crate::Result<lance_table::format::IndexMetadata> {
    use crate::dataset::index::LanceIndexStoreExt;
    use crate::index::scalar::inverted::read_fts_partition_ids;
    use lance_index::scalar::IndexStore;
    use lance_index::scalar::inverted::METADATA_FILE;
    use lance_index::scalar::lance_format::LanceIndexStore;

    let uuid = uuid::Uuid::new_v4();
    let dest = LanceIndexStore::from_dataset_for_new(dataset, &uuid)?;
    let mut files = Vec::new();
    for (id, segment) in [first, second].into_iter().enumerate() {
        let source = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
        let partitions = read_fts_partition_ids(&source).await?.unwrap();
        assert_eq!(partitions.len(), 1);
        for suffix in ["tokens.lance", "invert.lance", "docs.lance"] {
            files.push(
                source
                    .copy_index_file_to(
                        &format!("part_{}_{suffix}", partitions[0]),
                        &format!("part_{id}_{suffix}"),
                        &dest,
                    )
                    .await?,
            );
        }
    }
    let source = LanceIndexStore::from_dataset_for_existing(dataset, first).await?;
    let reader = source.open_index_file(METADATA_FILE).await?;
    let mut metadata = reader.schema().metadata.clone();
    metadata.insert("partitions".into(), "[0,1]".into());
    let fields = reader
        .schema()
        .fields
        .iter()
        .map(arrow_schema::Field::from)
        .collect::<Vec<_>>();
    let mut writer = dest
        .new_index_file(METADATA_FILE, Arc::new(arrow_schema::Schema::new(fields)))
        .await?;
    if reader.num_rows() > 0 {
        writer
            .write_record_batch(reader.read_range(0..reader.num_rows(), None).await?)
            .await?;
    }
    files.push(writer.finish_with_metadata(metadata).await?);
    Ok(lance_table::format::IndexMetadata {
        uuid,
        fragment_bitmap: Some(
            first.fragment_bitmap.as_ref().unwrap() | second.fragment_bitmap.as_ref().unwrap(),
        ),
        files: Some(dest.enrich_table_index_files(files)),
        ..first.clone()
    })
}

/// Rewrite every `docs.lance` in `store` to name its identity column
/// [`lance_core::ROW_ID`], as a pre-`INVERTED_ROW_ADDR_DOMAIN_VERSION` writer
/// did. The values are untouched: on a dataset that turned stable row ids on
/// after the index was built, they are exactly the addresses such a writer
/// would have stored.
pub async fn rewrite_fts_docs_to_row_id_column(
    dataset: &Dataset,
    uuid: &uuid::Uuid,
) -> crate::Result<()> {
    use arrow_schema::{Field, Schema};
    use lance_core::cache::LanceCache;
    use lance_index::scalar::IndexStore;
    use lance_index::scalar::inverted::METADATA_FILE;
    use lance_index::scalar::inverted::builder::doc_file_path;
    use lance_index::scalar::lance_format::LanceIndexStore;

    // Deliberately cache-free: a store that already read these files would
    // serve their old schema back from cache after the rewrite.
    let store = LanceIndexStore::new(
        dataset.table_state.object_store.clone(),
        dataset.indices_dir().join(uuid.to_string()),
        Arc::new(LanceCache::no_cache()),
    );
    let store = &store;
    let metadata = store.open_index_file(METADATA_FILE).await?;
    let partitions: Vec<u64> = serde_json::from_str(
        metadata
            .schema()
            .metadata
            .get("partitions")
            .expect("an FTS segment records its partitions"),
    )?;
    for partition in partitions {
        let path = doc_file_path(partition);
        let reader = store.open_index_file(&path).await?;
        let batch = reader.read_range(0..reader.num_rows(), None).await?;
        let fields = batch
            .schema()
            .fields()
            .iter()
            .map(|field| {
                if field.name() == lance_core::ROW_ADDR {
                    Arc::new(Field::new(
                        lance_core::ROW_ID,
                        field.data_type().clone(),
                        field.is_nullable(),
                    ))
                } else {
                    field.clone()
                }
            })
            .collect::<Vec<_>>();
        let schema = Arc::new(Schema::new(fields));
        let renamed = arrow_array::RecordBatch::try_new(schema.clone(), batch.columns().to_vec())?;
        let mut writer = store.new_index_file(&path, schema).await?;
        writer.write_record_batch(renamed).await?;
        writer
            .finish_with_metadata(reader.schema().metadata.clone())
            .await?;
    }
    Ok(())
}

/// Relabel a freshly built Inverted segment as a pre-migration row-id-domain
/// one *and rewrite its document files to match*, so the result is a segment a
/// pre-migration writer could actually have produced.
///
/// Unlike [`as_legacy_row_id_segment`], this is safe to open and query: FTS is
/// the one migrated type whose stored layout differs between the domains (the
/// `docs.lance` identity column is named for the domain it holds, and
/// `InvertedIndex::load` rejects a segment where the two disagree), so a bare
/// relabel would produce a file no writer makes. The stored identifiers are
/// still row addresses, which is what a dataset that enabled stable row ids
/// after the index was built would have.
pub async fn as_legacy_row_id_fts_segment(
    dataset: &Dataset,
    segment: lance_table::format::IndexMetadata,
) -> crate::Result<lance_table::format::IndexMetadata> {
    use crate::dataset::index::LanceIndexStoreExt;
    use lance_index::scalar::inverted::{InvertedIndexParams, InvertedIndexPlugin, METADATA_FILE};
    use lance_index::scalar::lance_format::LanceIndexStore;
    use lance_index::scalar::{IndexStore, index_files_to_table};

    rewrite_fts_docs_to_row_id_column(dataset, &segment.uuid).await?;
    let store = LanceIndexStore::from_dataset_for_new(dataset, &segment.uuid)?;

    // The version a pre-migration writer would have stamped for these
    // parameters, so the relabelled segment is one such a writer could produce.
    let params = store
        .open_index_file(METADATA_FILE)
        .await?
        .schema()
        .metadata
        .get("params")
        .map(|params| serde_json::from_str::<InvertedIndexParams>(params))
        .transpose()?
        .unwrap_or_default();
    // The rewrite changed the files on disk, so refresh their recorded sizes.
    Ok(lance_table::format::IndexMetadata {
        index_version: InvertedIndexPlugin::legacy_index_version(&params) as i32,
        files: Some(index_files_to_table(store.list_files_with_sizes().await?)),
        ..segment
    })
}
