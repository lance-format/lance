// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::dataset::FeatureChange;
use lance_table::feature_flags::Feature;

// Lineage overview with annotated base versions:
// - branch1 is created from main@v1
// - branch4 is created from main@v2 (after main receives a second write)
// - dev/branch2 is created from branch1@latest
// - feature/nathan/branch3 is created from dev/branch2@latest
//
// ASCII lineage with versions:
//    main:v1 ──▶ branch1:v1 ──▶ dev/branch2:v2 ──▶ feature/nathan/branch3:v3
//        │
//    (main:v2) ──▶ branch4:v2
//
// Cleanup policy focus (unless explicitly overridden in a test):
// - retain_n_versions = 1: keep the latest manifest per branch
// - referenced branches: when enabled, protect parent files referenced by descendants
// - retained source versions keep their complete snapshots, including indices
// - file counts reported per branch:
//   manifest: number of manifest files under _versions
//   data: .lance files under data directory
//   tx: .txn files under _transactions, including retained source versions
//   delete: deletion files count under _deletions
//   index: index files count under _indices
// Each tiny optimized index is one consolidated partition: three partition
// files plus metadata. Retaining two or three index snapshots therefore keeps
// eight or twelve index files; cleanup must preserve every retained snapshot.
//
// Note: branch2 is stored as "dev/branch2"; comments may refer to it as branch2 for brevity.
// Important: auto_cleanup_hook uses policy derived from manifest config; it does not flip
// clean_referenced_branches unless tests call cleanup_old_versions with a custom policy.
struct LineageSetup {
    main: BranchDatasetFixture,
    branch1: BranchDatasetFixture,
    branch2: BranchDatasetFixture,
    branch3: BranchDatasetFixture,
    branch4: BranchDatasetFixture,
}

impl LineageSetup {
    /// Assert all branches and main are unchanged since last refresh.
    pub async fn assert_all_unchanged(&mut self) {
        self.main.assert_not_changed().await.unwrap();
        self.branch1.assert_not_changed().await.unwrap();
        self.branch2.assert_not_changed().await.unwrap();
        self.branch3.assert_not_changed().await.unwrap();
        self.branch4.assert_not_changed().await.unwrap();
    }

    /// Assert specified branches are unchanged.
    pub async fn assert_unchanged(&mut self, branches: &[&str]) {
        for &b in branches {
            match b {
                "main" => self.main.assert_not_changed().await.unwrap(),
                "branch1" => self.branch1.assert_not_changed().await.unwrap(),
                "branch2" => self.branch2.assert_not_changed().await.unwrap(),
                "branch3" => self.branch3.assert_not_changed().await.unwrap(),
                "branch4" => self.branch4.assert_not_changed().await.unwrap(),
                _ => panic!("unknown branch: {}", b),
            }
        }
    }

    pub async fn enable_auto_cleanup(&mut self) -> Result<()> {
        let updates = [
            ("lance.auto_cleanup.interval", "1"),
            ("lance.auto_cleanup.retain_versions", "1"),
            ("lance.auto_cleanup.referenced_branch", "true"),
        ];
        self.main.dataset.update_config(updates).await?;
        self.branch1.dataset.update_config(updates).await?;
        self.branch2.dataset.update_config(updates).await?;
        self.branch3.dataset.update_config(updates).await?;
        self.branch4.dataset.update_config(updates).await?;
        self.main.refresh().await?;
        self.branch1.refresh().await?;
        self.branch2.refresh().await?;
        self.branch3.refresh().await?;
        self.branch4.refresh().await?;
        Ok(())
    }

    pub async fn disable_auto_cleanup(&mut self) -> Result<()> {
        let updates = [
            ("lance.auto_cleanup.interval", None),
            ("lance.auto_cleanup.retain_versions", None),
            ("lance.auto_cleanup.older_than", None),
        ];
        self.main.dataset.update_config(updates).await?;
        self.branch1.dataset.update_config(updates).await?;
        self.branch2.dataset.update_config(updates).await?;
        self.branch3.dataset.update_config(updates).await?;
        self.branch4.dataset.update_config(updates).await?;
        self.main.refresh().await?;
        self.branch1.refresh().await?;
        self.branch2.refresh().await?;
        self.branch3.refresh().await?;
        self.branch4.refresh().await?;
        Ok(())
    }
}

// Build the lineage and configure per-branch auto-cleanup to retain latest version.
async fn build_lineage_datasets() -> Result<LineageSetup> {
    let fixture = Arc::new(MockDatasetFixture::try_new()?);

    MockClock::set_system_time(TimeDelta::try_seconds(1).unwrap().to_std().unwrap());

    // Create main (initial write) with id and text columns for inverted index
    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
    use arrow_schema::{DataType, Field};
    let ids = Int32Array::from_iter_values(0..50i32);
    let texts = StringArray::from_iter_values((0..50i32).map(|i| format!("text_{}", i)));
    let schema = Arc::new(arrow_schema::Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(texts)]).unwrap();
    let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

    Dataset::write(
        reader,
        &fixture.dataset_path,
        Some(WriteParams {
            mode: WriteMode::Create,
            store_params: Some(fixture.os_params()),
            ..Default::default()
        }),
    )
    .await?;
    let mut main = BranchDatasetFixture::new(fixture.clone(), fixture.load().await?);
    // Initial index creation and refresh counts
    main.create_text_index().await?;
    main.write_data().await?;

    // Create branch1 from main@v1, then do an initial append + deterministic delete
    let mut branch1 = BranchDatasetFixture::new(
        fixture.clone(),
        fixture
            .create_branch_and_load(&mut main.dataset, "branch1", (None, None))
            .await?,
    );
    branch1.write_data().await?;

    // Create branch2 from branch1@latest
    let mut branch2 = BranchDatasetFixture::new(
        fixture.clone(),
        fixture
            .create_branch_and_load(&mut branch1.dataset, "dev/branch2", ("branch1", None))
            .await?,
    );
    branch2.write_data().await?;

    // Create branch3 from branch2@latest, initial append + delete
    let mut branch3 = BranchDatasetFixture::new(
        fixture.clone(),
        fixture
            .create_branch_and_load(
                &mut branch2.dataset,
                "feature/nathan/branch3",
                ("dev/branch2", None),
            )
            .await?,
    );
    branch3.write_data().await?;

    // Create branch4 from a new version in main
    main.write_data().await?;
    let mut branch4 = BranchDatasetFixture::new(
        fixture.clone(),
        fixture
            .create_branch_and_load(&mut main.dataset, "branch4", (None, None))
            .await?,
    );
    branch4.write_data().await?;

    let mut lineage = LineageSetup {
        main,
        branch1,
        branch2,
        branch3,
        branch4,
    };

    lineage.disable_auto_cleanup().await?;
    Ok(lineage)
}

// BranchDatasetFixture combines dataset with branch-specific state and file counting.
// It provides:
// - Shared fixture for temporary directory and mock store
// - Dataset holding for stateful operations (checkout, write, etc.)
// - File counting for cleanup verification
struct BranchDatasetFixture {
    fixture: Arc<MockDatasetFixture>,
    dataset: Dataset,
    counts: FileCounts,
}

impl BranchDatasetFixture {
    fn new(fixture: Arc<MockDatasetFixture>, dataset: Dataset) -> Self {
        Self {
            fixture,
            dataset,
            counts: FileCounts {
                num_manifest_files: 0,
                num_data_files: 0,
                num_tx_files: 0,
                num_delete_files: 0,
                num_index_files: 0,
                num_bytes: 0,
            },
        }
    }

    // Create a full-text index (Inverted) on the "text" column once.
    // We only create this on main during dataset creation. Branches inherit the index configuration.
    async fn create_text_index(&mut self) -> Result<()> {
        use crate::index::DatasetIndexExt;
        use lance_index::IndexType;
        use lance_index::scalar::InvertedIndexParams;
        let params = InvertedIndexParams::default();
        self.dataset
            .create_index(&["text"], IndexType::Inverted, None, &params, true)
            .await?;
        Ok(())
    }

    // Append a batch, then read exactly one row and delete that row; finally optimize indices.
    async fn append_delete_and_optimize_index(&mut self) -> Result<()> {
        // Append a small batch with id and text columns
        self.write_batch(5).await?;
        // Delete the last row to create a deletion file
        self.delete_last_row().await?;
        // Optimize indices after write and delete
        use lance_index::optimize::OptimizeOptions;
        self.dataset
            .optimize_indices(&OptimizeOptions::merge(1))
            .await?;
        Ok(())
    }

    // Append a batch with id and text columns.
    async fn write_batch(&mut self, rows: i32) -> Result<()> {
        use crate::dataset::WriteParams;
        use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator, StringArray};
        use arrow_schema::{DataType, Field};

        let ids = Int32Array::from_iter_values(0..rows);
        let texts = StringArray::from_iter_values((0..rows).map(|i| format!("text_{}", i)));
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("text", DataType::Utf8, false),
        ]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(ids), Arc::new(texts)]).unwrap();
        let reader = RecordBatchIterator::new(vec![batch].into_iter().map(Ok), schema);

        self.dataset
            .append(
                reader,
                Some(WriteParams {
                    mode: WriteMode::Append,
                    store_params: Some(self.fixture.os_params()),
                    ..Default::default()
                }),
            )
            .await?;
        self.dataset.checkout_latest().await?;
        Ok(())
    }

    // Delete the last row to generate a deletion file.
    async fn delete_last_row(&mut self) -> Result<()> {
        let batch = self.dataset.scan().with_row_id().try_into_batch().await?;
        if batch.num_rows() > 0 {
            let row_id_col = batch.column_by_name(lance_core::ROW_ID).unwrap();
            let uint64_array = row_id_col.as_any().downcast_ref::<UInt64Array>().unwrap();
            let max_row_id = compute::max(uint64_array).unwrap_or(0);
            self.dataset
                .delete(&format!("_rowid = {}", max_row_id))
                .await?;
        }
        Ok(())
    }

    // Update counters by listing authoritative branch directories instead of reading the latest manifest.
    async fn refresh(&mut self) -> Result<()> {
        use futures::TryStreamExt;
        let branch_path = self.dataset.table_state.base.clone();

        // Count files in a directory, filtering by optional extension(s).
        async fn count_dir(os: &ObjectStore, dir: &Path, exts: Option<&[&str]>) -> Result<usize> {
            let mut count = 0usize;
            let mut s = os.read_dir_all(dir, None);
            while let Some(meta) = s.try_next().await? {
                match exts {
                    Some(exts) => {
                        if let Some(e) = meta.location.extension()
                            && exts.contains(&e)
                        {
                            count += 1;
                        }
                    }
                    None => count += 1,
                }
            }
            Ok(count)
        }

        let manifest_dir = branch_path.clone().join("_versions");
        self.counts.num_manifest_files = count_dir(
            &self.dataset.table_state.object_store,
            &manifest_dir,
            Some(&["manifest"]),
        )
        .await
        .unwrap_or(0);

        // Transactions: count files under _transactions (extension .txn)
        let txn_dir = branch_path.clone().join("_transactions");
        self.counts.num_tx_files = count_dir(
            &self.dataset.table_state.object_store,
            &txn_dir,
            Some(&["txn"]),
        )
        .await
        .unwrap_or(0);

        // Indices: count files under _indices
        let idx_dir = branch_path.clone().join(crate::dataset::INDICES_DIR);
        self.counts.num_index_files =
            count_dir(&self.dataset.table_state.object_store, &idx_dir, None)
                .await
                .unwrap_or(0);

        // Deletions: count files under _deletions (extensions .arrow / .bin)
        let del_dir = branch_path.clone().join("_deletions");
        self.counts.num_delete_files = count_dir(
            &self.dataset.table_state.object_store,
            &del_dir,
            Some(&["arrow", "bin"]),
        )
        .await
        .unwrap_or(0);

        // Data files: count .lance files under data/
        let data_dir = branch_path.clone().join(crate::dataset::DATA_DIR);
        self.counts.num_data_files = count_dir(
            &self.dataset.table_state.object_store,
            &data_dir,
            Some(&["lance"]),
        )
        .await
        .unwrap_or(0);

        Ok(())
    }

    async fn count_data(&self) -> Result<usize> {
        use futures::TryStreamExt;
        let mut count = 0usize;
        let mut s = self.dataset.scan().try_into_stream().await?;
        while let Some(_batch) = s.try_next().await? {
            count += 1;
        }
        Ok(count)
    }

    // Strict equality assertion for all counters.
    async fn assert_not_changed(&mut self) -> Result<()> {
        let pre_counts = self.counts;
        let pre_data_count = self.count_data().await?;

        self.refresh().await?;
        assert_eq!(
            self.counts.num_manifest_files,
            pre_counts.num_manifest_files
        );
        assert_eq!(self.counts.num_data_files, pre_counts.num_data_files);
        assert_eq!(self.counts.num_tx_files, pre_counts.num_tx_files);
        assert_eq!(self.counts.num_delete_files, pre_counts.num_delete_files);
        assert_eq!(self.counts.num_index_files, pre_counts.num_index_files);
        assert_eq!(self.count_data().await?, pre_data_count);
        Ok(())
    }

    // Append, delete top row, and optimize indices.
    async fn write_data(&mut self) -> Result<()> {
        self.append_delete_and_optimize_index().await?;
        self.refresh().await
    }

    // Compact files for a given branch and optimize indices to stabilize index files.
    async fn compact(&mut self) -> Result<()> {
        use crate::dataset::optimize::{CompactionOptions, compact_files};
        compact_files(&mut self.dataset, CompactionOptions::default(), None).await?;
        self.refresh().await
    }

    async fn run_cleanup(&mut self) -> Result<RemovalStats> {
        let policy = CleanupPolicyBuilder::default()
            .error_if_tagged_old_versions(false)
            .retain_n_versions(&self.dataset, 1)
            .await?
            .build();
        self.run_cleanup_inner(policy).await
    }

    async fn run_cleanup_with_referenced_branches(&mut self) -> Result<RemovalStats> {
        let policy = CleanupPolicyBuilder::default()
            .error_if_tagged_old_versions(false)
            .clean_referenced_branches(true)
            .retain_n_versions(&self.dataset, 1)
            .await?
            .build();
        self.run_cleanup_inner(policy).await
    }

    async fn explain_cleanup_with_referenced_branches(&mut self) -> Result<CleanupExplanation> {
        let policy = CleanupPolicyBuilder::default()
            .error_if_tagged_old_versions(false)
            .clean_referenced_branches(true)
            .retain_n_versions(&self.dataset, 1)
            .await?
            .build();
        self.dataset.checkout_latest().await?;
        self.dataset.cleanup(policy).explain().await
    }

    async fn run_cleanup_inner(&mut self, policy: CleanupPolicy) -> Result<RemovalStats> {
        let pre_count = self.count_data().await?;
        self.dataset.checkout_latest().await?;
        let stats = cleanup_old_versions(&self.dataset, policy).await;
        self.refresh().await?;
        // Assert data could be read again and did't change
        assert_eq!(self.count_data().await?, pre_count);
        stats
    }
}

// ===================== Tests =====================
#[tokio::test]
async fn cleanup_lineage_branch1() {
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.branch1.write_data().await.unwrap();
    setup.branch1.run_cleanup().await.unwrap();
    // Branch2 and branch3 hold references from branch1:
    // - 1 manifest file
    // - 1 data file
    // - 1 deletion file
    // - 4 index files
    // The left is the counts for the latest version of appending
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 2);
    assert_eq!(setup.branch1.counts.num_index_files, 8);
    setup.assert_all_unchanged().await;

    setup.branch1.compact().await.unwrap();
    setup.branch1.run_cleanup().await.unwrap();
    // Branch2 and branch3 hold references from branch1:
    // - 1 manifest file
    // - 1 data file
    // - 1 deletion file
    // - 4 index files
    // The left (1, 1, 1, 0, 4) is the counts for the latest version of compaction
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 1);
    assert_eq!(setup.branch1.counts.num_index_files, 8);
    setup.assert_all_unchanged().await;

    // Now we clean the referenced files of branch1 by branch2 and branch3
    setup.branch2.compact().await.unwrap();
    setup.branch3.compact().await.unwrap();
    setup.branch3.run_cleanup().await.unwrap();
    setup.branch2.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version of compaction
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version of compaction
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup.branch1.run_cleanup().await.unwrap();

    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version of compaction
    assert_eq!(setup.branch1.counts.num_manifest_files, 1);
    assert_eq!(setup.branch1.counts.num_data_files, 1);
    assert_eq!(setup.branch1.counts.num_tx_files, 1);
    assert_eq!(setup.branch1.counts.num_delete_files, 0);
    assert_eq!(setup.branch1.counts.num_index_files, 4);
    setup.assert_all_unchanged().await;
}

#[tokio::test]
async fn cleanup_lineage_branch3() {
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.branch3.write_data().await.unwrap();
    setup.branch3.run_cleanup().await.unwrap();
    // Two writes produced:
    // - 2 data files
    // - 2 deletion files
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 2);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 2);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup
        .assert_unchanged(&["branch1", "branch2", "branch4", "main"])
        .await;

    setup.branch2.compact().await.unwrap();
    setup.branch2.run_cleanup().await.unwrap();
    // Branch3 hold references from branch2:
    // - 1 manifest file
    // - 1 data file
    // - 1 deletion file
    // The left is the counts for the latest version of compaction
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 2);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 8);

    setup.branch3.compact().await.unwrap();
    setup.branch3.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup
        .assert_unchanged(&["branch1", "branch2", "branch4", "main"])
        .await;

    setup.branch2.compact().await.unwrap();
    setup.branch2.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
}

#[tokio::test]
async fn cleanup_lineage_branch4() {
    // Setup shared lineage and per-branch auto-clean config
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.branch4.write_data().await.unwrap();
    setup.branch4.run_cleanup().await.unwrap();
    // Two writes produced:
    // - 2 data files
    // - 2 deletion files
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 2);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 2);
    assert_eq!(setup.branch4.counts.num_index_files, 4);
    setup.assert_all_unchanged().await;

    setup.main.compact().await.unwrap();
    setup.main.run_cleanup().await.unwrap();
    // Branch1-branch2 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    // - 4 index files
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 1 deletion file
    // - 4 index files
    // The left(1, 1, 1, 0, 0) is the counts for the latest version of compaction
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);

    setup.branch4.compact().await.unwrap();
    setup.branch4.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts of one version
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);
    setup.assert_all_unchanged().await;

    setup.main.run_cleanup().await.unwrap();
    // Branch1-branch2 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    // - 4 index files
    // The left(1, 1, 1, 0, 4) is the counts for the latest version of compaction
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 3);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 1);
    assert_eq!(setup.main.counts.num_index_files, 8);
}

#[tokio::test]
async fn cleanup_lineage_main() {
    // Setup shared lineage and per-branch auto-clean config
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.main.write_data().await.unwrap();
    setup.main.run_cleanup().await.unwrap();
    // Branch1-branch2 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    // - 4 index files(only for branch1)
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 1 deletion file
    // - 4 index files
    // The left(1, 1, 1, 1, 4) is the counts for the latest version of compaction
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 3);
    assert_eq!(setup.main.counts.num_index_files, 12);
    setup.assert_all_unchanged().await;

    setup.main.compact().await.unwrap();
    setup.main.run_cleanup().await.unwrap();
    // Cleanup the deletion file
    // Produce 1 datafile and cleanup 1
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);
    setup.assert_all_unchanged().await;

    setup.branch1.write_data().await.unwrap();
    setup.branch1.compact().await.unwrap();
    setup.branch2.write_data().await.unwrap();
    setup.branch2.compact().await.unwrap();
    setup.branch2.run_cleanup().await.unwrap();
    // Branch3 holds references from branch2:
    // - 1 manifest file
    // - 1 data files
    // - 1 deletion file
    // Branch3 holds reference from branch1:
    // - 1 manifest file
    // - 1 data files
    // - 2 deletion files
    // - 4 index files
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 2);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 8);
    setup.branch1.run_cleanup().await.unwrap();
    // The retained branch root still keeps its own index files.
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 1);
    assert_eq!(setup.branch1.counts.num_index_files, 8);

    setup.main.run_cleanup().await.unwrap();
    // Branch3 holds references from main:
    // - 1 manifest file
    // - 1 data files
    // - 1 deletion file
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 2 deletion files
    // - 4 index files
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);

    setup.branch3.write_data().await.unwrap();
    setup.branch3.compact().await.unwrap();
    setup.branch3.run_cleanup().await.unwrap();
    // Only the counts for the latest version
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);

    setup.main.run_cleanup().await.unwrap();
    // Cleanup doesn't take effects if we don't clean branch2 and branch1 first
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);

    // Cleanup doesn't take effect if we don't clean branch2 first
    setup.branch1.run_cleanup().await.unwrap();
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 1);
    assert_eq!(setup.branch1.counts.num_index_files, 8);

    setup.branch2.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);

    setup.branch1.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.branch1.counts.num_manifest_files, 1);
    assert_eq!(setup.branch1.counts.num_data_files, 1);
    assert_eq!(setup.branch1.counts.num_tx_files, 1);
    assert_eq!(setup.branch1.counts.num_delete_files, 0);
    assert_eq!(setup.branch1.counts.num_index_files, 4);

    setup.main.run_cleanup().await.unwrap();
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 2 deletion files
    // - 4 index files
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 8);

    setup.branch4.write_data().await.unwrap();
    setup.branch4.compact().await.unwrap();
    setup.branch4.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);

    setup.main.run_cleanup().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts for the latest version
    assert_eq!(setup.main.counts.num_manifest_files, 1);
    assert_eq!(setup.main.counts.num_data_files, 1);
    assert_eq!(setup.main.counts.num_tx_files, 1);
    assert_eq!(setup.main.counts.num_delete_files, 0);
    assert_eq!(setup.main.counts.num_index_files, 4);
}

#[tokio::test]
async fn auto_clean_referenced_branches_from_branch2() {
    // Setup shared lineage and per-branch auto-clean config
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.branch3.write_data().await.unwrap();
    setup.enable_auto_cleanup().await.unwrap();
    setup
        .branch2
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch3.refresh().await.unwrap();
    // Branch3 holds references from branch2:
    // - 1 manifest file
    // - 1 data file
    // - 1 deletion file
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    // After auto-clean: branch3
    // 2 appends produced 2 data files
    // 2 deletes produced 2 deletion files
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 2);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 2);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup
        .assert_unchanged(&["branch1", "branch4", "main"])
        .await;

    setup.disable_auto_cleanup().await.unwrap();
    setup.branch2.write_data().await.unwrap();
    setup.branch2.compact().await.unwrap();
    setup.branch3.compact().await.unwrap();
    setup.enable_auto_cleanup().await.unwrap();
    setup
        .branch2
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch3.refresh().await.unwrap();
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts of one version
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    // Only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts of one version
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup
        .assert_unchanged(&["branch1", "branch4", "main"])
        .await;
}

#[tokio::test]
async fn auto_clean_referenced_branches_from_main() {
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.enable_auto_cleanup().await.unwrap();
    setup.main.write_data().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    // Branch3, branch2 and branch1 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 1 deletion file
    // - 4 index files
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 3);
    assert_eq!(setup.main.counts.num_index_files, 12);

    setup.main.compact().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    // Branch3, branch2 and branch1 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    // Branch4 holds references from main:
    // - 1 manifest file
    // - 3 data files
    // - 1 deletion file
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);

    setup.branch4.compact().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch4.refresh().await.unwrap();
    // Branch3, branch2 and branch1 hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 3);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 1);
    assert_eq!(setup.main.counts.num_index_files, 8);
    // (1, 1, 1, 0, 4) is the counts of one version
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);

    setup.branch1.write_data().await.unwrap();
    setup.branch1.compact().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch1.refresh().await.unwrap();
    // Branch3 and branch2 still hold references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 3);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 1);
    assert_eq!(setup.main.counts.num_index_files, 8);
    // Branch3 and branch2 still hold references from branch1:
    // - 1 manifest file
    // - 1 data files
    // - 1 deletion file
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 1);
    assert_eq!(setup.branch1.counts.num_index_files, 8);

    setup.branch2.write_data().await.unwrap();
    setup.branch2.compact().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch2.refresh().await.unwrap();
    // Branch3 still holds references from main:
    // - 1 manifest file
    // - 2 data files
    // - 1 deletion file
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 3);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 1);
    assert_eq!(setup.main.counts.num_index_files, 8);
    // Branch3 still holds references from branch1:
    // - 1 manifest file
    // - 1 data files
    // - 1 deletion file
    assert_eq!(setup.branch1.counts.num_manifest_files, 2);
    assert_eq!(setup.branch1.counts.num_data_files, 2);
    assert_eq!(setup.branch1.counts.num_tx_files, 2);
    assert_eq!(setup.branch1.counts.num_delete_files, 1);
    assert_eq!(setup.branch1.counts.num_index_files, 8);
    // Branch3 still holds references from branch2:
    // - 1 manifest file
    // - 1 data files
    // - 1 deletion file
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 2);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 8);

    setup.branch3.write_data().await.unwrap();
    setup.branch3.compact().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    // For all branches, only the latest manifest is retained.
    // (1, 1, 1, 0, 4) is the counts of one version
    assert_eq!(setup.main.counts.num_manifest_files, 1);
    assert_eq!(setup.main.counts.num_data_files, 1);
    assert_eq!(setup.main.counts.num_tx_files, 1);
    assert_eq!(setup.main.counts.num_delete_files, 0);
    assert_eq!(setup.main.counts.num_index_files, 4);
    assert_eq!(setup.branch1.counts.num_manifest_files, 1);
    assert_eq!(setup.branch1.counts.num_data_files, 1);
    assert_eq!(setup.branch1.counts.num_tx_files, 1);
    assert_eq!(setup.branch1.counts.num_delete_files, 0);
    assert_eq!(setup.branch1.counts.num_index_files, 4);
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    setup.assert_unchanged(&["branch4"]).await;
}

#[tokio::test]
async fn explain_cleanup_with_referenced_branches_matches_cleanup() {
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup.enable_auto_cleanup().await.unwrap();
    setup.main.write_data().await.unwrap();
    setup.main.compact().await.unwrap();
    setup.branch4.compact().await.unwrap();
    setup.branch1.write_data().await.unwrap();
    setup.branch1.compact().await.unwrap();
    setup.branch2.write_data().await.unwrap();
    setup.branch2.compact().await.unwrap();
    setup.branch3.write_data().await.unwrap();
    setup.branch3.compact().await.unwrap();

    setup.main.refresh().await.unwrap();
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    let main_counts_before = setup.main.counts;
    let branch1_counts_before = setup.branch1.counts;
    let branch2_counts_before = setup.branch2.counts;
    let branch3_counts_before = setup.branch3.counts;
    let branch4_counts_before = setup.branch4.counts;

    let explanation = setup
        .main
        .explain_cleanup_with_referenced_branches()
        .await
        .unwrap();

    setup.main.refresh().await.unwrap();
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    assert_eq!(setup.main.counts, main_counts_before);
    assert_eq!(setup.branch1.counts, branch1_counts_before);
    assert_eq!(setup.branch2.counts, branch2_counts_before);
    assert_eq!(setup.branch3.counts, branch3_counts_before);
    assert_eq!(setup.branch4.counts, branch4_counts_before);

    let removed = setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();

    assert!(!explanation.referenced_branches.is_empty());
    assert!(
        explanation
            .referenced_branches
            .iter()
            .any(|branch| branch.cleanup_candidate)
    );
    assert_eq!(explanation.stats, removed);
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    assert_eq!(setup.main.counts.num_manifest_files, 1);
    assert_eq!(setup.branch1.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
}

#[tokio::test]
async fn auto_clean_referenced_branches_with_tags() {
    let mut setup = Box::pin(build_lineage_datasets()).await.unwrap();

    setup
        .branch3
        .dataset
        .tags()
        .create("branch3-tag", setup.branch3.dataset.version().version)
        .await
        .unwrap();
    setup
        .main
        .dataset
        .tags()
        .create("main-tag", setup.main.dataset.version().version)
        .await
        .unwrap();

    setup.branch1.compact().await.unwrap();
    setup.branch2.compact().await.unwrap();
    setup.branch3.compact().await.unwrap();
    setup.branch4.compact().await.unwrap();
    setup.main.compact().await.unwrap();
    setup.enable_auto_cleanup().await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    // Two tags hold two manifest references
    // Main tag holds 1 tx file, 3 data files, 2 deletion files and 4 index files
    assert_eq!(setup.main.counts.num_manifest_files, 3);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 3);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 12);
    // Branch3 tag holds branch1 with 1 tx file, 1 data files, 1 deletion files and 4 index files
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 2);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 8);
    // Branch3 tag holds branch2 with 1 tx file, 1 data files, 1 deletion files and 4 index files
    assert_eq!(setup.branch2.counts.num_manifest_files, 2);
    assert_eq!(setup.branch2.counts.num_data_files, 2);
    assert_eq!(setup.branch2.counts.num_tx_files, 2);
    assert_eq!(setup.branch2.counts.num_delete_files, 1);
    assert_eq!(setup.branch2.counts.num_index_files, 8);
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);

    setup
        .branch3
        .dataset
        .tags()
        .delete("branch3-tag")
        .await
        .unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch1.refresh().await.unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    // 1 manifest file referenced by branch3-tag is cleaned
    assert_eq!(setup.main.counts.num_manifest_files, 2);
    assert_eq!(setup.main.counts.num_data_files, 4);
    assert_eq!(setup.main.counts.num_tx_files, 2);
    assert_eq!(setup.main.counts.num_delete_files, 2);
    assert_eq!(setup.main.counts.num_index_files, 8);
    assert_eq!(setup.branch1.counts.num_manifest_files, 1);
    assert_eq!(setup.branch1.counts.num_data_files, 1);
    assert_eq!(setup.branch1.counts.num_tx_files, 1);
    assert_eq!(setup.branch1.counts.num_delete_files, 0);
    assert_eq!(setup.branch1.counts.num_index_files, 4);
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);

    setup.main.dataset.tags().delete("main-tag").await.unwrap();
    setup
        .main
        .run_cleanup_with_referenced_branches()
        .await
        .unwrap();
    setup.branch2.refresh().await.unwrap();
    setup.branch3.refresh().await.unwrap();
    setup.branch4.refresh().await.unwrap();
    // All cleaned up
    assert_eq!(setup.main.counts.num_manifest_files, 1);
    assert_eq!(setup.main.counts.num_data_files, 1);
    assert_eq!(setup.main.counts.num_tx_files, 1);
    assert_eq!(setup.main.counts.num_delete_files, 0);
    assert_eq!(setup.main.counts.num_index_files, 4);
    assert_eq!(setup.branch2.counts.num_manifest_files, 1);
    assert_eq!(setup.branch2.counts.num_data_files, 1);
    assert_eq!(setup.branch2.counts.num_tx_files, 1);
    assert_eq!(setup.branch2.counts.num_delete_files, 0);
    assert_eq!(setup.branch2.counts.num_index_files, 4);
    assert_eq!(setup.branch3.counts.num_manifest_files, 1);
    assert_eq!(setup.branch3.counts.num_data_files, 1);
    assert_eq!(setup.branch3.counts.num_tx_files, 1);
    assert_eq!(setup.branch3.counts.num_delete_files, 0);
    assert_eq!(setup.branch3.counts.num_index_files, 4);
    assert_eq!(setup.branch4.counts.num_manifest_files, 1);
    assert_eq!(setup.branch4.counts.num_data_files, 1);
    assert_eq!(setup.branch4.counts.num_tx_files, 1);
    assert_eq!(setup.branch4.counts.num_delete_files, 0);
    assert_eq!(setup.branch4.counts.num_index_files, 4);
}

/// A branch reaches its parent's files through `base_id`, and
/// `retain_branch_lineage_files` promotes those into the parent's keep set. An
/// overlay inherited that way must be promoted too, or the parent deletes a
/// file the branch still reads.
#[tokio::test]
async fn lineage_retention_covers_inherited_overlay_files() {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use roaring::RoaringBitmap;

    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    // Give the parent an overlay, then branch from it: `shallow_clone` stamps
    // the overlay's `base_id` so the branch resolves it against the parent.
    let mut dataset = fixture.open().await.unwrap();
    let mut fragments: Vec<_> = dataset
        .get_fragments()
        .iter()
        .map(|f| f.metadata().clone())
        .collect();
    let mut overlay_file = fragments[0].files[0].clone();
    overlay_file.path = "overlay.lance".to_string();
    fragments[0].overlays = vec![DataOverlayFile {
        data_file: overlay_file,
        coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
        committed_version: dataset.manifest.version,
    }];
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::Overwrite {
            fragments,
            schema: dataset.schema().clone(),
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let root_version = dataset.manifest.version;
    let mut root_location = dataset.table_state.manifest_location.clone();
    root_location.identity = Some("root-identity".to_string());
    let branch = fixture
        .create_branch_and_load(&mut dataset, "child", (None, None))
        .await
        .unwrap();
    let branch_fragments = branch.get_fragments();
    let inherited = &branch_fragments[0].metadata().overlays[0].data_file;
    assert!(
        inherited.base_id.is_some(),
        "the branch must reach the parent's overlay through base_id"
    );
    dataset.update_config([("after", "branch")]).await.unwrap();
    MockClock::advance_system_time(Duration::from_secs(1));

    // Discovering the inherited overlay must retain its source version before
    // the parent's manifests and store records are classified for deletion.
    let task = CleanupTask::new(
        &dataset.cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                .build(),
        ),
        CleanupAction::Execute,
    )
    .unwrap();
    let referenced_branches = task.find_referenced_branches().await.unwrap();
    let expiring_sources = task
        .expiring_branch_sources(&referenced_branches, &legacy_expiry(&task), None)
        .await
        .unwrap();
    let inspection = task
        .retain_branch_lineage_files(
            CleanupInspection::default(),
            &referenced_branches,
            &expiring_sources,
            &HashSet::new(),
        )
        .await
        .unwrap();
    assert!(
        inspection
            .branch_referenced_versions
            .contains(&root_version)
    );
    let branch_versions = inspection.branch_referenced_versions.clone();
    let inspection = Mutex::new(inspection);
    task.process_manifest_file(
        root_location,
        &inspection,
        &legacy_expiry(&task).with_branch_held(branch_versions),
        false,
    )
    .await
    .unwrap();
    let inspection = inspection.into_inner().unwrap();
    assert!(
        !inspection
            .old_manifests
            .values()
            .any(|expired| expired.version == root_version)
    );
    assert!(
        !inspection.retired_records.contains_key(&root_version),
        "a retained branch root must not be retired from authoritative history"
    );
    let overlay_path = Path::from("data/overlay.lance");
    assert!(
        inspection
            .referenced_files
            .data_paths
            .contains_key(&overlay_path),
        "the inherited overlay must be promoted into the parent's keep set"
    );
}

#[rstest]
#[case::child_inherits_base(false)]
#[case::grandchild_registers_base(true)]
#[tokio::test]
async fn cleanup_keeps_descendant_compaction_output_with_retained_source(
    #[case] grandchild_registers_base: bool,
) {
    let directory = TempStrDir::default();
    let uri = format!("{directory}/events.lance");
    let rows = arrow_array::record_batch!(("id", Int32, [10, 20, 30, 40])).unwrap();
    let mut main = Dataset::write(
        RecordBatchIterator::new([Ok(rows.clone())], rows.schema()),
        uri.as_str(),
        Some(WriteParams {
            data_storage_version: Some(lance_file::version::LanceFileVersion::V2_2),
            max_rows_per_file: 2,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    let mut parent = if grandchild_registers_base {
        main.create_branch("parent", main.version_id(), None)
            .await
            .unwrap()
    } else {
        main
    };

    let archive = object_store::local::LocalFileSystem::new()
        .path_to_filesystem(&parent.data_dir().join("archive"))
        .unwrap();
    let archive_id = 7;
    let base = BasePath::new(
        archive_id,
        archive.to_str().unwrap().to_owned(),
        Some("archive_data".into()),
        false,
    );
    if !grandchild_registers_base {
        parent = Arc::new(parent)
            .add_bases(vec![base.clone()], None)
            .await
            .unwrap();
    }
    let source_version = parent.version_id();
    let mut child = parent
        .create_branch("child", source_version, None)
        .await
        .unwrap();
    let (mut writer, writer_name) = if grandchild_registers_base {
        let grandchild = child
            .create_branch("grandchild", child.version_id(), None)
            .await
            .unwrap();
        (
            Arc::new(grandchild)
                .add_bases(vec![base], None)
                .await
                .unwrap(),
            "grandchild",
        )
    } else {
        (child, "child")
    };

    let group = CompactionGroup {
        fragments: writer.fragments().to_vec(),
        output_clustering_id: None,
        output_metadata: HashMap::new(),
    };
    let planner = DefaultCompactionPlanner::new(CompactionOptions {
        target_rows_per_fragment: 4,
        ..Default::default()
    })
    .unwrap();
    let result = planner
        .plan_groups_with_output_bases(&writer, vec![(group, Some(archive_id))])
        .await
        .unwrap();
    execute_compaction_plan_with_output_bases(&mut writer, result.plan, None)
        .await
        .unwrap();
    assert_eq!(writer.fragments().len(), 1);
    let output = &writer.fragments()[0].files[0];
    assert_eq!(output.base_id, Some(archive_id));
    let live = archive.join(&output.path);
    assert!(live.is_file());
    let orphan = archive.join("unused.lance");
    std::fs::write(&orphan, b"unreferenced").unwrap();

    let operation = parent.cleanup(CleanupPolicy {
        clean_referenced_branches: true,
        ..expire_below(source_version, true)
    });
    let explanation = operation.explain().await.unwrap();
    assert!(explanation.referenced_branches.is_empty());
    assert_eq!(operation.execute().await.unwrap().data_files_removed, 1);
    assert!(!orphan.exists());
    assert!(live.is_file());

    let reopened = parent.checkout_branch(writer_name).await.unwrap();
    assert_eq!(reopened.scan().try_into_batch().await.unwrap(), rows);
    assert_eq!(
        parent
            .checkout_version(source_version)
            .await
            .unwrap()
            .scan()
            .try_into_batch()
            .await
            .unwrap(),
        rows
    );
}

#[tokio::test]
async fn lineage_retention_skips_inline_deletion_paths() {
    use lance_table::format::{DeletionFile, DeletionFileType};
    use lance_table::transaction::{Operation, Transaction};
    use roaring::RoaringBitmap;

    MockClock::set_system_time(Duration::ZERO);
    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    let mut dataset = fixture.open().await.unwrap();
    dataset
        .update_features(&FeatureChange::enabling([Feature::InlineDeletions]))
        .await
        .unwrap();
    let mut fragments = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.metadata().clone())
        .collect::<Vec<_>>();
    let mut encoded = Vec::new();
    RoaringBitmap::from_iter([0_u32])
        .serialize_into(&mut encoded)
        .unwrap();
    fragments[0].deletion_file = Some(DeletionFile {
        read_version: dataset.manifest.version,
        id: 7,
        file_type: DeletionFileType::Bitmap,
        num_deleted_rows: Some(1),
        base_id: None,
        path: None,
        inline: Some(encoded.into()),
    });
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::Delete {
            updated_fragments: fragments,
            deleted_fragment_ids: vec![],
            predicate: "inline deletion".to_string(),
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let branch = fixture
        .create_branch_and_load(&mut dataset, "child", (None, None))
        .await
        .unwrap();
    let inherited = branch
        .manifest
        .fragments
        .iter()
        .find_map(|fragment| fragment.deletion_file.as_ref())
        .expect("branch should inherit the inline deletion");
    assert!(inherited.is_inline());
    assert!(
        inherited.base_id.is_some(),
        "the branch should resolve the inherited metadata through base_id"
    );

    dataset.update_config([("after", "branch")]).await.unwrap();
    MockClock::advance_system_time(Duration::from_secs(1));
    let operation = dataset.cleanup(
        CleanupPolicyBuilder::default()
            .before_timestamp(utc_now())
            .build(),
    );
    let task = CleanupTask::new(&operation, CleanupAction::Execute).unwrap();
    let referenced_branches = task.find_referenced_branches().await.unwrap();
    assert!(referenced_branches.iter().any(|(name, _)| name == "child"));
    let expiring_sources = task
        .expiring_branch_sources(&referenced_branches, &legacy_expiry(&task), None)
        .await
        .unwrap();
    let inspection = task
        .retain_branch_lineage_files(
            CleanupInspection::default(),
            &referenced_branches,
            &expiring_sources,
            &HashSet::new(),
        )
        .await
        .unwrap();

    assert!(
        !inspection.referenced_files.data_paths.is_empty(),
        "the inherited data files should remain referenced"
    );
    assert!(
        inspection.referenced_files.delete_paths.is_empty(),
        "an inline deletion must not create a referenced _deletions path: {:?}",
        inspection.referenced_files.delete_paths
    );
}

/// A keep set built from `fragment.files` alone omits overlay data files, so
/// cleanup would delete live data.
#[tokio::test]
async fn keep_set_covers_referenced_overlay_files() {
    use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
    use roaring::RoaringBitmap;

    let fixture = MockDatasetFixture::try_new().unwrap();
    fixture.create_some_data().await.unwrap();

    // The overlay file need not exist: the keep set comes from manifest
    // metadata alone.
    let mut dataset = fixture.open().await.unwrap();
    let mut fragments: Vec<_> = dataset
        .get_fragments()
        .iter()
        .map(|f| f.metadata().clone())
        .collect();
    let mut overlay_file = fragments[0].files[0].clone();
    overlay_file.path = "overlay.lance".to_string();
    fragments[0].overlays = vec![DataOverlayFile {
        data_file: overlay_file,
        coverage: OverlayCoverage::Shared(Arc::new(RoaringBitmap::from_iter([0_u32]))),
        committed_version: dataset.manifest.version,
    }];
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::Overwrite {
            fragments,
            schema: dataset.schema().clone(),
            config_upsert_values: None,
            initial_bases: None,
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    let task = CleanupTask::new(
        &dataset.cleanup(
            CleanupPolicyBuilder::default()
                .before_timestamp(utc_now())
                .build(),
        ),
        CleanupAction::Execute,
    )
    .unwrap();
    let inspection = task
        .process_manifests(&legacy_expiry(&task), CleanupInspection::default())
        .await
        .unwrap();
    let kept: HashSet<&Path> = inspection
        .referenced_files
        .data_paths
        .keys()
        .chain(inspection.verified_files.data_paths.keys())
        .collect();

    let overlay_path = Path::from("data/overlay.lance");
    assert!(
        kept.contains(&overlay_path),
        "the overlay's data file must be in the keep set, got {kept:?}"
    );
}
