// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use arrow_array::record_batch;
use lance::dataset::transaction::{Operation, Transaction, UpdateMap};
use lance::dataset::{
    CommitBuilder, DatasetRuntimeConfig, InsertBuilder, WriteDestination, WriteMode, WriteParams,
};
use lance::session::Session;
use lance::{Dataset, Error, Result};
use lance_core::datatypes::Schema;
use lance_core::utils::tempfile::TempStrDir;
use lance_io::storage::Storage;
use lance_io::utils::tracking_store::IoStats;
use lance_table::feature_flags::{Feature, INDEX_MINOR_VERSIONS_KEY, ZONE_WRITE_SEEDS_VERSION_KEY};
use lance_table::format::{IndexMetadata, Manifest, Transaction as TableTransaction};
use lance_table::io::commit::{
    CommitError, CommitHandler, ManifestLocation, ManifestNamingScheme, ManifestWriter,
    write_manifest_file_to_path,
};
use lance_table::io::manifest::read_manifest_proto;
use lance_table::transaction::action::{Action, CompositeOperation, ConfigUpdate, UserStep};

// Pause a losing clone either before its destination probe or before
// publication, leaving the real manifest resolution and commit intact.
#[derive(Debug)]
struct GatedCloneCommitHandler {
    inner: Arc<dyn CommitHandler>,
    before_commit: bool,
    paused: std::sync::atomic::AtomicBool,
    reached: tokio::sync::Notify,
    resume: tokio::sync::Notify,
}

impl GatedCloneCommitHandler {
    async fn pause(&self) {
        if !self.paused.swap(true, std::sync::atomic::Ordering::SeqCst) {
            self.reached.notify_one();
            self.resume.notified().await;
        }
    }
}

#[lance_derive::async_trait]
impl CommitHandler for GatedCloneCommitHandler {
    fn is_version_not_found_definitive(&self) -> bool {
        self.inner.is_version_not_found_definitive()
    }

    async fn resolve_latest_location(
        &self,
        base_path: &lance_io::storage::Path,
        storage: &Storage,
    ) -> Result<ManifestLocation> {
        if !self.before_commit {
            self.pause().await;
        }
        self.inner.resolve_latest_location(base_path, storage).await
    }

    async fn commit(
        &self,
        manifest: &mut Manifest,
        indices: Option<Vec<IndexMetadata>>,
        base_path: &lance_io::storage::Path,
        storage: &Storage,
        manifest_writer: ManifestWriter,
        naming_scheme: ManifestNamingScheme,
        transaction: Option<TableTransaction>,
    ) -> std::result::Result<ManifestLocation, CommitError> {
        if self.before_commit {
            self.pause().await;
        }
        self.inner
            .commit(
                manifest,
                indices,
                base_path,
                storage,
                manifest_writer,
                naming_scheme,
                transaction,
            )
            .await
    }
}

fn clone_transaction(source: &Dataset) -> Transaction {
    Transaction::new(
        source.version().version,
        Operation::Clone {
            is_shallow: true,
            ref_name: None,
            ref_version: source.version().version,
            ref_path: source.uri().to_string(),
            branch_name: None,
        },
        None,
    )
}

#[rstest::rstest]
#[case::destination_probe(false)]
#[case::publication(true)]
#[tokio::test]
async fn clone_commit_preserves_concurrent_winner(#[case] before_commit: bool) {
    let winner_dir = TempStrDir::default();
    let loser_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let winner_batch = record_batch!(
        ("id", Int32, [1, 2]),
        ("payload", Utf8, ["winner-a", "winner-b"])
    )
    .unwrap();
    let loser_batch = record_batch!(
        ("id", Int32, [3, 4]),
        ("payload", Utf8, ["loser-a", "loser-b"])
    )
    .unwrap();
    let winner_source = InsertBuilder::new(winner_dir.as_str())
        .execute(vec![winner_batch.clone()])
        .await
        .unwrap();
    let loser_source = InsertBuilder::new(loser_dir.as_str())
        .execute(vec![loser_batch.clone()])
        .await
        .unwrap();
    let gate = Arc::new(GatedCloneCommitHandler {
        inner: winner_source.commit_handler(),
        before_commit,
        paused: std::sync::atomic::AtomicBool::new(false),
        reached: Default::default(),
        resume: Default::default(),
    });
    let (winner, loser) = tokio::join!(
        async {
            gate.reached.notified().await;
            let result = CommitBuilder::new(target_dir.as_str())
                .execute(clone_transaction(&winner_source))
                .await;
            gate.resume.notify_one();
            result
        },
        CommitBuilder::new(target_dir.as_str())
            .with_commit_handler(gate.clone())
            .execute(clone_transaction(&loser_source)),
    );
    let winner = winner.unwrap();
    let error = loser.unwrap_err();
    assert!(
        matches!(&error, Error::DatasetAlreadyExists { .. }),
        "{error:?}"
    );
    let target_name = std::path::Path::new(target_dir.as_str())
        .file_name()
        .unwrap()
        .to_str()
        .unwrap();
    assert!(error.to_string().contains(target_name));
    let reopened = Dataset::open(target_dir.as_str()).await.unwrap();
    assert_eq!(winner.uri(), reopened.uri());
    assert_eq!(reopened.versions().await.unwrap().len(), 1);
    assert_eq!(winner.scan().try_into_batch().await.unwrap(), winner_batch);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap(),
        winner_batch
    );
    assert_eq!(
        loser_source.scan().try_into_batch().await.unwrap(),
        loser_batch
    );
}

#[rstest::rstest]
#[tokio::test]
async fn clone_commit_rejects_existing_destination(
    #[values(false, true)] dataset_destination: bool,
) {
    let source_dir = TempStrDir::default();
    let target_dir = TempStrDir::default();
    let source_batch = record_batch!(("id", Int32, [1, 2])).unwrap();
    let target_batch = record_batch!(("id", Int32, [3, 4])).unwrap();
    InsertBuilder::new(source_dir.as_str())
        .execute(vec![source_batch.clone()])
        .await
        .unwrap();
    // A clone's read version belongs to its source, not the target.
    let source = InsertBuilder::new(source_dir.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        })
        .execute(vec![source_batch])
        .await
        .unwrap();
    assert_eq!(source.version().version, 2);
    let target = Arc::new(
        InsertBuilder::new(target_dir.as_str())
            .execute(vec![target_batch.clone()])
            .await
            .unwrap(),
    );
    let destination = if dataset_destination {
        WriteDestination::Dataset(target)
    } else {
        WriteDestination::Uri(target_dir.as_str())
    };
    let error = CommitBuilder::new(destination)
        .execute(clone_transaction(&source))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, Error::DatasetAlreadyExists { .. }),
        "{error:?}"
    );
    let target_name = std::path::Path::new(target_dir.as_str())
        .file_name()
        .unwrap()
        .to_str()
        .unwrap();
    assert!(error.to_string().contains(target_name));
    let reopened = Dataset::open(target_dir.as_str()).await.unwrap();
    assert_eq!(reopened.versions().await.unwrap().len(), 1);
    assert_eq!(
        reopened.scan().try_into_batch().await.unwrap(),
        target_batch
    );
}

#[tokio::test]
async fn shallow_clone_io_stats_include_base_reads() -> Result<()> {
    let source = TempStrDir::default();
    let target = TempStrDir::default();
    let batch = record_batch!(("id", Int32, [1, 2, 3, 4]))?;
    let mut ds = InsertBuilder::new(source.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![batch])
        .await?;
    ds.shallow_clone(target.as_str(), ds.version_id(), None)
        .await?;
    drop(ds);
    let clone = Dataset::open(target.as_str()).await?;
    clone.io_stats_incremental();
    let rows = clone.take(&[0, 3], clone.schema().clone()).await?;
    assert_eq!(rows.num_rows(), 2);
    let snapshot = clone.io_stats_snapshot();
    let delta = clone.io_stats_incremental();
    assert!(snapshot.read_iops > 0 && snapshot.read_bytes > 0);
    assert_eq!(delta.read_iops, snapshot.read_iops);
    assert_eq!(delta.read_bytes, snapshot.read_bytes);
    let reset = clone.io_stats_incremental();
    assert_eq!((reset.read_iops, reset.read_bytes), (0, 0));
    Ok(())
}

#[tokio::test]
async fn shallow_clone_counts_shared_tracker_once() -> Result<()> {
    let source = TempStrDir::default();
    let target = TempStrDir::default();
    let mut ds = InsertBuilder::new(source.as_str())
        .with_params(&WriteParams {
            session: Some(Arc::new(Session::new(0, 0, Default::default()))),
            ..Default::default()
        })
        .execute(vec![record_batch!(("id", Int32, [1, 2]))?])
        .await?;
    let clone = ds
        .shallow_clone(target.as_str(), ds.version_id(), None)
        .await?
        .reconfigure(DatasetRuntimeConfig {
            block_size: Some(8192),
            ..Default::default()
        })
        .await?;
    clone.io_stats_incremental();
    clone.take(&[0], clone.schema().clone()).await?;
    let single = ds.io_stats_snapshot();
    let snapshot = clone.io_stats_snapshot();
    let delta = clone.io_stats_incremental();
    let reads = |stats: &IoStats| (stats.read_iops, stats.read_bytes);
    assert!(single.read_bytes > 0);
    assert_eq!(reads(&snapshot), reads(&single));
    assert_eq!(reads(&delta), reads(&snapshot));
    Ok(())
}

async fn published_flags(dataset: &Dataset) -> Result<(u64, u64)> {
    let store = dataset.storage(None).await?;
    let location = dataset.manifest_location();
    let manifest = read_manifest_proto(&store, &location.path, location.size).await?;
    assert_eq!(manifest.version, dataset.version_id());
    Ok((manifest.reader_feature_flags, manifest.writer_feature_flags))
}

#[rstest::rstest]
#[case::plain(false, 0, 0)]
#[case::stable_row_ids(
    true,
    Feature::StableRowIds.test_mask(),
    // Stable row IDs bring two features that only writers must understand.
    Feature::StableRowIds.test_mask()
        | Feature::RowAddrIndices.test_mask()
        | Feature::IndexMinorVersions.test_mask()
)]
#[tokio::test]
async fn published_flags_on_clone_and_restore(
    #[case] enable_stable_row_ids: bool,
    #[case] row_id_reader: u64,
    #[case] row_id_writer: u64,
) -> Result<()> {
    let source = TempStrDir::default();
    let target = TempStrDir::default();
    let mut ds = InsertBuilder::new(source.as_str())
        .with_params(&WriteParams {
            max_rows_per_file: 2,
            enable_stable_row_ids,
            disable_transaction_file: true,
            ..Default::default()
        })
        .execute(vec![record_batch!(("id", Int32, [1, 2, 3, 4]))?])
        .await?;
    assert_eq!(ds.get_fragments().len(), 2);
    assert_eq!(
        published_flags(&ds).await?,
        (
            row_id_reader,
            row_id_writer | Feature::DisableTransactionFile.test_mask()
        )
    );

    ds.delete("id = 1").await?;
    assert_eq!(
        published_flags(&ds).await?,
        (
            row_id_reader | Feature::DeletionFiles.test_mask(),
            row_id_writer | Feature::DeletionFiles.test_mask()
        )
    );
    let deleted_version = ds.version_id();
    ds.update_config([
        (ZONE_WRITE_SEEDS_VERSION_KEY, "1"),
        (INDEX_MINOR_VERSIONS_KEY, "true"),
    ])
    .await?;
    let reader = row_id_reader | Feature::ZoneWriteSeeds.test_mask();
    let writer = row_id_writer
        | Feature::ZoneWriteSeeds.test_mask()
        | Feature::IndexMinorVersions.test_mask();
    assert_eq!(
        published_flags(&ds).await?,
        (
            reader | Feature::DeletionFiles.test_mask(),
            writer | Feature::TableConfig.test_mask() | Feature::DeletionFiles.test_mask()
        )
    );

    // No fragment remains to signal stable row IDs to the clone.
    ds.delete("true").await?;
    assert!(ds.get_fragments().is_empty());
    assert_eq!(
        published_flags(&ds).await?,
        (reader, writer | Feature::TableConfig.test_mask())
    );
    let clone = ds
        .shallow_clone(target.as_str(), ds.version_id(), None)
        .await?;
    assert_eq!(
        published_flags(&clone).await?,
        (
            reader | Feature::BasePaths.test_mask(),
            writer | Feature::TableConfig.test_mask() | Feature::BasePaths.test_mask()
        )
    );

    // Restore brings back the deletion file and drops the config, but the
    // capabilities activated after the target version remain in force.
    let mut restored = ds.checkout_version(deleted_version).await?;
    restored.restore().await?;
    assert_eq!(
        published_flags(&restored).await?,
        (
            reader | Feature::DeletionFiles.test_mask(),
            writer | Feature::DeletionFiles.test_mask()
        )
    );
    Ok(())
}

#[rstest::rstest]
#[case::zone_seeds(
    ZONE_WRITE_SEEDS_VERSION_KEY,
    "1",
    Feature::ZoneWriteSeeds.test_mask(),
    Feature::TableConfig.test_mask() | Feature::ZoneWriteSeeds.test_mask()
)]
#[case::index_minor_versions(
    INDEX_MINOR_VERSIONS_KEY,
    "true",
    0,
    Feature::TableConfig.test_mask() | Feature::IndexMinorVersions.test_mask()
)]
#[tokio::test]
async fn published_flags_distinguish_written_and_inherited_config(
    #[case] key: &str,
    #[case] value: &str,
    #[case] reader: u64,
    #[case] writer: u64,
) -> Result<()> {
    let dir = TempStrDir::default();
    let (store, root) = Storage::from_uri(dir.as_str()).await?;
    let batch = record_batch!(("id", Int32, [1, 2, 3, 4]))?;
    // An earlier writer could store both keys without opting in to either feature.
    let mut manifest = Manifest::new(
        Schema::try_from(batch.schema_ref().as_ref())?,
        Arc::new(vec![]),
        Default::default(),
        Default::default(),
    );
    manifest.config = [
        (ZONE_WRITE_SEEDS_VERSION_KEY.into(), "1".into()),
        (INDEX_MINOR_VERSIONS_KEY.into(), "true".into()),
    ]
    .into();
    *manifest.writer_feature_word_mut() = Feature::TableConfig.test_mask();
    let path = ManifestNamingScheme::V2.manifest_path(&root, manifest.version);
    write_manifest_file_to_path(&store, &mut manifest, None, &path, None).await?;

    let mut ds = InsertBuilder::new(dir.as_str())
        .with_params(&WriteParams {
            mode: WriteMode::Append,
            max_rows_per_file: 2,
            ..Default::default()
        })
        .execute(vec![batch])
        .await?;
    assert_eq!(ds.get_fragments().len(), 2);
    assert_eq!(
        published_flags(&ds).await?,
        (0, Feature::TableConfig.test_mask())
    );

    let target = TempStrDir::default();
    let clone = ds
        .shallow_clone(target.as_str(), ds.version_id(), None)
        .await?;
    assert_eq!(clone.manifest().config, manifest.config);
    assert_eq!(
        published_flags(&clone).await?,
        (
            Feature::BasePaths.test_mask(),
            Feature::BasePaths.test_mask() | Feature::TableConfig.test_mask()
        )
    );

    // Rewriting just one key opts in to that feature even though neither value changes.
    let update = ConfigUpdate::default().with_config(UpdateMap {
        update_entries: vec![(key, value).into()],
        replace: false,
    });
    let step = UserStep::new("opt in", vec![Action::ConfigUpdate(update)]);
    let transaction = Transaction::new(
        ds.version_id(),
        Operation::CompositeOperation(CompositeOperation::new(vec![step])),
        None,
    );
    let activated = CommitBuilder::new(Arc::new(ds))
        .with_experimental_composite_operations(true)
        .execute(transaction)
        .await?;
    assert_eq!(activated.manifest().config, manifest.config);
    assert_eq!(published_flags(&activated).await?, (reader, writer));
    Ok(())
}
