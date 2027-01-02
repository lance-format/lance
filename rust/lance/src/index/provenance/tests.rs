// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use crate::index::tests::support::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::datatypes::{Float32Type, Int32Type};
use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
use arrow_schema::{DataType, Field, Schema};
use lance_core::utils::tempfile::TempStrDir;
use lance_datagen::{array, gen_batch};
use lance_index::IndexType;
use lance_index::frag_reuse::{FragDigest, FragReuseGroup, FragReuseIndexDetails};
use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
use lance_table::feature_flags::FLAG_STABLE_ROW_IDS;
use lance_table::format::overlay::{DataOverlayFile, OverlayCoverage};
use lance_table::format::{DataStorageFormat, DeletionFileType};
use lance_table::transaction::RewriteGroup;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::dataset::cleanup::CleanupPolicyBuilder;
use crate::dataset::optimize::{CompactionOptions, compact_files};
use crate::dataset::transaction::TransactionBuilder;
use crate::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, UpdateBuilder, WhenMatched, WhenNotMatched,
    WriteMode, WriteParams,
};
use crate::index::DatasetIndexExt;
use crate::index::api::IntoIndexSegment;
use crate::index::frag_reuse_with_stable_row_ids::history::tests::{
    assert_answers_through, catch_up_i_idx, coverage_of, create_zone_map, history,
};
use crate::index::lifecycle::build_index_metadata_from_segments;
use crate::index::loading::load_all_indices;
use crate::index::vector::ivf::v2::tests::create_row_id_domain_vector_index;
use crate::io::commit::LanceCommitHook;
use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount, compact_into_two};
use lance_table_runtime::commit::CommitIndexHook;

/// A compaction's commit is the version after its reuse record, and only if
/// that commit is the rewrite that produced the fragments.
#[tokio::test]
async fn test_a_compaction_is_dated_by_its_own_commit_record() {
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batch = |values: std::ops::Range<i32>| {
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from_iter_values(values))],
        )
        .unwrap()
    };
    let params = WriteParams {
        max_rows_per_file: 2,
        ..Default::default()
    };
    let reader = RecordBatchIterator::new(vec![Ok(batch(0..4))], schema.clone());
    let mut dataset = Dataset::write(reader, &test_dir, Some(params))
        .await
        .unwrap();
    // An index, so the deferred compaction writes a reuse record.
    dataset
        .create_index(
            &["id"],
            IndexType::BTree,
            None,
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 1_000,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let committed = dataset.manifest.version;
    let reuse = dataset
        .open_frag_reuse_index(&NoOpMetricsCollector)
        .await
        .unwrap()
        .expect("a deferred compaction records itself");
    let version = &reuse.details.versions[0];
    let recorded = version.dataset_version;
    let produced = version.groups.iter().collect::<Vec<_>>();
    let mut reversed = version.groups[0].clone();
    std::mem::swap(&mut reversed.old_frags, &mut reversed.new_frags);
    let reader = RecordBatchIterator::new(vec![Ok(batch(4..6))], schema);
    dataset.append(reader, None).await.unwrap();

    let mut history = History::new(&dataset).await.unwrap();
    assert_eq!(
        history.rewrite_commit(recorded, &produced).await.unwrap(),
        Some(committed)
    );
    assert_eq!(
        history
            .rewrite_commit(recorded, &[&reversed])
            .await
            .unwrap(),
        None,
        "the commit is a rewrite, but not the one that produced these fragments"
    );
    assert_eq!(
        history.rewrite_commit(committed, &produced).await.unwrap(),
        None,
        "the commit after this version is an append, not a rewrite"
    );
}

/// A segment's carried columns can go stale independently of its keyed column,
/// so the staleness check has to walk every entry of `fields`, not just the
/// keyed subtree. Here the carried column did not exist when the segment was
/// built, so the segment cannot be carrying its values and its coverage of that
/// fragment must be pruned. Walking only the keyed subtree sees no change and
/// leaves the fragment covered, which is the bug.
#[tokio::test]
async fn test_prune_stale_coverage_notices_a_changed_carried_column() {
    use crate::dataset::NewColumnTransform;
    use lance_datagen::{BatchCount, RowCount, array};

    let test_dir = tempfile::tempdir().unwrap();
    let reader = lance_datagen::gen_batch()
        .col("id", array::step::<arrow_array::types::Int32Type>())
        .col(
            "vector",
            array::rand_vec::<arrow_array::types::Float32Type>(8.into()),
        )
        .into_reader_rows(RowCount::from(10), BatchCount::from(1));
    let mut dataset = Dataset::write(reader, test_dir.path().to_str().unwrap(), None)
        .await
        .unwrap();

    let vector_field_id = dataset.schema().field("vector").unwrap().id;
    // Built against the schema as it stands now, before `payload` exists.
    let metadata = write_vector_segment_metadata(
        &dataset,
        "vector_idx",
        vector_field_id,
        Uuid::new_v4(),
        [0_u32],
        b"segment",
    )
    .await;

    // `payload` lands in a new data file on the same fragment, so the fragment's
    // file layout changes for `payload` while `vector`'s file is untouched.
    dataset
        .add_columns(
            NewColumnTransform::SqlExpressions(vec![("payload".into(), "id * 2".into())]),
            None,
            None,
        )
        .await
        .unwrap();
    let payload_field_id = dataset.schema().field("payload").unwrap().id;

    let mut covered = metadata.clone();
    covered.fields = vec![vector_field_id, payload_field_id];
    covered.covering_fields = vec![payload_field_id];

    let new_indices = build_index_metadata_from_segments(
        &dataset,
        "vector_idx",
        vector_field_id,
        vec![segment_from_metadata(&covered)],
    )
    .await
    .unwrap();

    assert_eq!(new_indices.len(), 1);
    assert!(
        new_indices[0].fragment_bitmap.as_ref().unwrap().is_empty(),
        "coverage of a fragment whose carried column changed must be pruned, got {:?}",
        new_indices[0].fragment_bitmap
    );

    // Control: with nothing carried, the same segment over the same fragment
    // keeps its coverage -- so the assertion above is about the carried column,
    // not about `add_columns` invalidating everything.
    let plain_indices = build_index_metadata_from_segments(
        &dataset,
        "vector_idx",
        vector_field_id,
        vec![segment_from_metadata(&metadata)],
    )
    .await
    .unwrap();
    assert!(
        !plain_indices[0]
            .fragment_bitmap
            .as_ref()
            .unwrap()
            .is_empty(),
        "a non-covering segment must keep its coverage across the same add_columns"
    );
}

/// An index old enough to predate the fragment bitmap has its coverage
/// reconstructed from the version it was written against, so it arrives in
/// that version's fragment-id space. `load_all_indices` moves a *stored*
/// bitmap into the current space through the fragment-reuse index and leaves
/// a `None` one alone, so the reconstruction has to make that move itself.
///
/// Without it, coverage still names the fragments the rows moved out of:
/// deferred planning loses the boundary between indexed and unindexed rows,
/// and the unreadable-index commit guard cannot detect a covered rewrite.
#[tokio::test]
async fn test_reconstructed_coverage_follows_a_deferred_compaction() {
    use crate::dataset::index::DatasetIndexRemapperOptions;
    use crate::dataset::optimize::{CompactionPlan, TaskData, commit_compaction};

    let test_dir = tempfile::tempdir().unwrap();
    let test_uri = test_dir.path().to_str().unwrap();

    let write_params = WriteParams {
        enable_stable_row_ids: false,
        max_rows_per_file: 5,
        ..Default::default()
    };
    let mut dataset = Dataset::write(two_column_reader(), test_uri, Some(write_params.clone()))
        .await
        .unwrap();
    assert_eq!(dataset.get_fragments().len(), 2);

    let btree_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BTree);
    dataset
        .create_index_builder(&["id"], IndexType::BTree, &btree_params)
        .name("id_idx".to_string())
        .train(false)
        .await
        .unwrap();
    hide_index_from_this_build(&mut dataset, "id_idx").await;

    // Drop the bitmap, which is what an index written before it existed
    // looks like: coverage has to be reconstructed from `dataset_version`.
    let hidden = manifest_index(&dataset, "id_idx").await;
    let legacy = IndexMetadata {
        fragment_bitmap: None,
        ..hidden.clone()
    };
    let transaction = Transaction::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![legacy],
            removed_indices: vec![hidden],
        },
        None,
    );
    dataset
        .apply_commit(transaction, &Default::default(), &Default::default())
        .await
        .unwrap();

    // Deferred remap is the one compaction a build that cannot read the
    // index may run: it hands the repair on through a fragment-reuse index.
    // Fragments 0 and 1 become fragment 2, and the index still covers those
    // rows - now under a different id.
    compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let after_defer = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    assert_eq!(after_defer, vec![2]);

    // The commit-boundary half, taken first: the planner half below rewrites
    // fragment 2 when the remap is missing, which would leave this nothing
    // to ask about and hide whether the guard is sensitive on its own.
    let plan = CompactionPlan {
        tasks: vec![TaskData::rewrite_fragments(
            dataset.fragments().as_ref().clone(),
        )],
        read_version: dataset.version().version,
        options: CompactionOptions::default(),
    };
    let mut rewrites = Vec::new();
    for task in plan.compaction_tasks() {
        rewrites.push(task.execute(&dataset).await.unwrap());
    }
    let err = commit_compaction(
        &mut dataset,
        rewrites,
        Arc::new(DatasetIndexRemapperOptions::default()),
        &plan.options,
    )
    .await
    .unwrap_err();
    let message = err.to_string();
    assert!(
        message.contains("id_idx") && message.contains("[2]"),
        "the refusal has to name the index and the fragment in current ids: {message}"
    );

    // Two fragments the index never covered, so the planner half has
    // something to compact and cannot pass by finding nothing to do.
    let mut dataset = Dataset::write(
        two_column_reader(),
        test_uri,
        Some(WriteParams {
            mode: WriteMode::Append,
            ..write_params
        }),
    )
    .await
    .unwrap();
    assert_eq!(dataset.get_fragments().len(), 3);

    // Eager planning refuses pending FRI moves before considering coverage.
    let version = dataset.version().version;
    let err = compact_files(&mut dataset, CompactionOptions::default(), None)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotSupported { .. }), "{err}");
    assert!(err.to_string().contains("pending remaps"), "{err}");
    dataset.checkout_latest().await.unwrap();
    assert_eq!(dataset.version().version, version);
    assert_eq!(dataset.get_fragments().len(), 3);

    // Deferred planning still honors the reconstructed boundary: the
    // appended pair coalesces and the indexed fragment 2 is left alone.
    let metrics = compact_files(
        &mut dataset,
        CompactionOptions {
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert_eq!(metrics.fragments_removed, 2);
    assert_eq!(metrics.fragments_added, 1);
    assert!(
        dataset
            .get_fragments()
            .iter()
            .any(|fragment| fragment.id() == 2),
        "the fragment the reconstructed coverage maps to was rewritten"
    );
}

/// `fragments` fragments of 10 rows of `i`, with a BTree index on it so
/// that deferred compactions record their groups. Returns the table and
/// the fragments the index was built over.
async fn recording_btree_table(uri: &str, fragments: u32) -> (Dataset, RoaringBitmap) {
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_dataset_with_params(
            uri,
            FragmentCount::from(fragments),
            FragmentRowCount::from(10),
            Some(WriteParams {
                max_rows_per_file: 10,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["i"],
            IndexType::BTree,
            Some("i_idx".into()),
            &ScalarIndexParams::default(),
            false,
        )
        .await
        .unwrap();
    let built = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect();
    (dataset, built)
}

/// Twelve compactions each rewrite both fragments into two, so both
/// outputs come from both inputs and a current fragment reaches every
/// earlier one along many paths. Traced back to the index's build, each
/// fragment is followed once: the work stays within the fragments the
/// history names, and the build's two fragments come back once each.
#[tokio::test]
async fn test_sources_at_build_follows_each_shared_ancestor_once() {
    let dir = TempStrDir::default();
    let (mut dataset, built) = recording_btree_table(dir.as_str(), 2).await;
    let version = dataset.manifest.version;
    for _ in 0..12 {
        let current = dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>();
        compact_into_two(&mut dataset, &current).await;
    }
    let history = dataset.frag_reuse_index().await.unwrap().unwrap();
    let versions = &history.details.versions;
    let named = versions
        .iter()
        .flat_map(|reuse| reuse.old_frag_ids().into_iter().chain(reuse.new_frag_ids()))
        .map(|id| id as u32)
        .collect::<RoaringBitmap>();
    assert_eq!((versions.len(), named.len()), (12, 26));

    for fragment in dataset.manifest.fragments.iter() {
        let visits = std::cell::Cell::new(0);
        let mut sources = sources_at_build(versions, version, fragment.id as u32, |id| {
            visits.set(visits.get() + 1);
            built.contains(id)
        })
        .unwrap();
        assert!(
            visits.get() <= named.len(),
            "tracing fragment {} took {} visits and returned {} sources",
            fragment.id,
            visits.get(),
            sources.len()
        );
        sources.sort_unstable();
        assert_eq!(sources, [0, 1]);
    }
}

/// Compactions rewrite fragments 0 and 1 into 4 and 5, 2 and 3 into 6 and
/// 7, then 5 and 6 into 8 and 9. The index is caught up past the first
/// one, so a cleanup trims its record: 4 and 5 no longer trace to the
/// build, and neither do 8 and 9, though their other source, 6, does, as 7
/// still does.
#[tokio::test]
async fn test_sources_at_build_fails_on_a_missing_link_beside_a_traced_one() {
    let dir = TempStrDir::default();
    let (mut dataset, built) = recording_btree_table(dir.as_str(), 4).await;
    let version = dataset.manifest.version;
    let first = compact_into_two(&mut dataset, &[0, 1]).await;
    crate::dataset::optimize::remapping::remap_column_index(
        &mut dataset,
        &["i"],
        Some("i_idx".into()),
    )
    .await
    .unwrap();
    let second = compact_into_two(&mut dataset, &[2, 3]).await;
    let third = compact_into_two(&mut dataset, &[first[1], second[0]]).await;
    let trace = |versions: &[FragReuseVersion], fragment: u64| {
        sources_at_build(versions, version, fragment as u32, |id| built.contains(id)).map(
            |mut sources| {
                sources.sort_unstable();
                sources
            },
        )
    };
    let recorded = dataset.frag_reuse_index().await.unwrap().unwrap();
    assert_eq!(
        trace(&recorded.details.versions, third[0]),
        Some(vec![0, 1, 2, 3])
    );

    crate::dataset::index::frag_reuse::cleanup_frag_reuse_index(&mut dataset)
        .await
        .unwrap();
    let kept = dataset.frag_reuse_index().await.unwrap().unwrap();
    assert_eq!(kept.details.versions.len(), 2);
    for fragment in [first[0], third[0], third[1]] {
        assert_eq!(
            trace(&kept.details.versions, fragment),
            None,
            "fragment {fragment}"
        );
    }
    assert_eq!(trace(&kept.details.versions, second[1]), Some(vec![2, 3]));
}

/// Twelve recorded compactions each rewrite both fragments into two, so
/// both outputs come from both inputs. Traced back to the zone map's
/// build, each fragment is followed once and the build's two fragments
/// come back once each; caught up past every compaction, the zone map
/// covers both current fragments and answers through them.
#[tokio::test]
async fn test_tracing_a_zone_map_follows_each_shared_ancestor_once() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("i", array::step::<Int32Type>())
        .into_dataset_with_params(
            dir.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(50),
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 50,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
    create_zone_map(&mut dataset).await;
    let version = dataset.manifest.version;
    let built = RoaringBitmap::from_iter([0, 1]);
    for _ in 0..12 {
        let current = dataset
            .manifest
            .fragments
            .iter()
            .map(|fragment| fragment.id)
            .collect::<Vec<_>>();
        compact_into_two(&mut dataset, &current).await;
    }
    let versions = history(&dataset).await;
    let named = versions
        .iter()
        .flat_map(|reuse| reuse.old_frag_ids().into_iter().chain(reuse.new_frag_ids()))
        .map(|id| id as u32)
        .collect::<RoaringBitmap>();
    assert_eq!((versions.len(), named.len()), (12, 26));

    let current = dataset
        .manifest
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<RoaringBitmap>();
    for fragment in current.iter() {
        let visits = std::cell::Cell::new(0);
        let mut sources = sources_at_build(&versions, version, fragment, |id| {
            visits.set(visits.get() + 1);
            built.contains(id)
        })
        .unwrap();
        assert!(
            visits.get() <= named.len(),
            "tracing fragment {fragment} took {} visits and returned {} sources",
            visits.get(),
            sources.len()
        );
        sources.sort_unstable();
        assert_eq!(sources, [0, 1]);
    }
    catch_up_i_idx(&mut dataset).await;
    assert_eq!(
        coverage_of(&load_all_indices(&dataset).await.unwrap(), "i_idx"),
        current
    );
    assert_answers_through(&dataset, "i_idx", "i < 50").await;
}

/// A table's history held in memory: a manifest per retained version, the
/// fragments each rewrite commit wrote, and each deletion file's rows.
#[derive(Default)]
struct MemoryHistory {
    manifests: BTreeMap<u64, Manifest>,
    rewrites: HashMap<u64, HashSet<u32>>,
    operations: HashMap<u64, Operation>,
    deletions: HashMap<(u64, u64), RoaringBitmap>,
    checkout_calls: AtomicUsize,
    move_op_calls: AtomicUsize,
}

#[derive(Clone)]
struct MemoryTable {
    history: Arc<MemoryHistory>,
    version: u64,
}

impl TableVersion for MemoryTable {
    fn manifest(&self) -> &Manifest {
        &self.history.manifests[&self.version]
    }

    async fn retained_versions(&self) -> Result<Vec<u64>> {
        Ok(self.history.manifests.keys().copied().collect())
    }

    async fn checkout(&self, version: u64) -> Result<Self> {
        self.history.checkout_calls.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            history: self.history.clone(),
            version,
        })
    }

    async fn rewrite_outputs(&self, version: u64) -> Result<Option<HashSet<u32>>> {
        Ok(self.history.rewrites.get(&version).cloned())
    }

    async fn deleted_rows(
        &self,
        fragment: &Fragment,
        deletion_file: &DeletionFile,
    ) -> Result<Arc<DeletionVector>> {
        let rows = self.history.deletions[&(fragment.id, deletion_file.id)].clone();
        Ok(Arc::new(DeletionVector::Bitmap(rows)))
    }

    async fn row_id_move_operation(&self, version: u64) -> Result<Option<Operation>> {
        self.history.move_op_calls.fetch_add(1, Ordering::Relaxed);
        Ok(self
            .history
            .operations
            .get(&version)
            .filter(|op| operation_can_produce_row_id_moves(op))
            .cloned())
    }
}

/// A row as the model tracks it: `token` follows the row wherever compaction
/// moves it.
#[derive(Clone, Copy, Debug)]
struct ModelRow {
    token: u32,
    val: u32,
}

#[derive(Clone, Debug)]
struct ModelOverlay {
    committed_version: u64,
    path: String,
    offset: u32,
    val: u32,
}

#[derive(Clone, Debug)]
struct ModelFragment {
    id: u64,
    rows: Vec<ModelRow>,
    val_file: String,
    spare_file: String,
    deleted: RoaringBitmap,
    /// The deletion file's (id, read version).
    deletion_file: Option<(u64, u64)>,
    overlays: Vec<ModelOverlay>,
}

impl ModelFragment {
    /// Live rows with their values as a reader sees them, through overlays.
    fn live_rows(&self) -> impl Iterator<Item = ModelRow> + '_ {
        self.rows
            .iter()
            .enumerate()
            .filter(|(offset, _)| !self.deleted.contains(*offset as u32))
            .map(|(offset, row)| {
                let val = self
                    .overlays
                    .iter()
                    .rfind(|overlay| overlay.offset == offset as u32)
                    .map_or(row.val, |overlay| overlay.val);
                ModelRow { val, ..*row }
            })
    }

    fn digest(&self) -> FragDigest {
        FragDigest {
            id: self.id,
            physical_rows: self.rows.len(),
            num_deleted_rows: self.deleted.len() as usize,
        }
    }

    fn to_fragment(&self, schema: &LanceSchema) -> Fragment {
        let val = schema.field("val").unwrap().id;
        let spare = schema.field("spare").unwrap().id;
        let mut fragment = Fragment::new(self.id).with_physical_rows(self.rows.len());
        fragment.files = vec![
            DataFile::new_legacy_from_fields(&self.val_file, vec![val], None),
            DataFile::new_legacy_from_fields(&self.spare_file, vec![spare], None),
        ];
        fragment.deletion_file = self.deletion_file.map(|(id, read_version)| DeletionFile {
            read_version,
            id,
            file_type: DeletionFileType::Bitmap,
            num_deleted_rows: Some(self.deleted.len() as usize),
            base_id: None,
            path: None,
            inline: None,
        });
        fragment.overlays = self
            .overlays
            .iter()
            .map(|overlay| DataOverlayFile {
                data_file: DataFile::new_legacy_from_fields(&overlay.path, vec![val], None),
                coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([overlay.offset])),
                committed_version: overlay.committed_version,
            })
            .collect();
        fragment
    }
}

#[derive(Clone, Default)]
struct ModelVersion {
    fragments: Vec<ModelFragment>,
    reuse: Vec<FragReuseVersion>,
}

#[derive(Clone, Copy, Debug)]
enum ModelOp {
    Append,
    Delete,
    UpdateVal,
    UpdateSpare,
    Overlay,
    /// A deferred compaction, recorded in the fragment reuse index.
    Compact,
    /// The remap job dropping the oldest reuse record.
    Trim,
    Restore,
    CleanUp,
    Config,
}

/// A table with `val` and `spare` columns, its history kept as both the
/// manifests the coverage check reads and the rows each version holds.
struct ModelTable {
    rng: u64,
    schema: LanceSchema,
    versions: BTreeMap<u64, ModelVersion>,
    history: MemoryHistory,
    version: u64,
    next_fragment: u64,
    next_token: u32,
    next_val: u32,
    next_file: u64,
    ops: Vec<ModelOp>,
}

impl ModelTable {
    fn new(seed: u64, fragments: usize) -> Self {
        let schema = LanceSchema::try_from(&Schema::new(vec![
            Field::new("val", DataType::Int32, true),
            Field::new("spare", DataType::Int32, true),
        ]))
        .unwrap();
        let mut table = Self {
            rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            schema,
            versions: BTreeMap::new(),
            history: MemoryHistory::default(),
            version: 0,
            next_fragment: 0,
            next_token: 0,
            next_val: 0,
            next_file: 0,
            ops: Vec::new(),
        };
        let fragments = (0..fragments).map(|_| table.new_fragment(3)).collect();
        table.commit(
            ModelVersion {
                fragments,
                reuse: Vec::new(),
            },
            None,
        );
        table
    }

    fn next(&mut self, bound: usize) -> usize {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng % bound as u64) as usize
    }

    fn file(&mut self) -> String {
        self.next_file += 1;
        format!("{}.lance", self.next_file)
    }

    fn new_val(&mut self) -> u32 {
        self.next_val += 1;
        self.next_val
    }

    fn new_fragment(&mut self, rows: usize) -> ModelFragment {
        let rows = (0..rows)
            .map(|_| {
                self.next_token += 1;
                ModelRow {
                    token: self.next_token,
                    val: self.new_val(),
                }
            })
            .collect();
        self.fragment_of(rows)
    }

    fn fragment_of(&mut self, rows: Vec<ModelRow>) -> ModelFragment {
        self.next_fragment += 1;
        ModelFragment {
            id: self.next_fragment - 1,
            rows,
            val_file: self.file(),
            spare_file: self.file(),
            deleted: RoaringBitmap::new(),
            deletion_file: None,
            overlays: Vec::new(),
        }
    }

    fn current(&self) -> &ModelVersion {
        &self.versions[&self.version]
    }

    fn commit(&mut self, state: ModelVersion, rewrite: Option<HashSet<u32>>) {
        self.version += 1;
        let fragments = state
            .fragments
            .iter()
            .map(|fragment| fragment.to_fragment(&self.schema))
            .collect();
        let mut manifest = Manifest::new(
            self.schema.clone(),
            Arc::new(fragments),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.version = self.version;
        self.history.manifests.insert(self.version, manifest);
        if let Some(rewrite) = rewrite {
            self.history.rewrites.insert(self.version, rewrite);
        }
        self.versions.insert(self.version, state);
    }

    fn run(&mut self, len: usize) {
        use ModelOp::*;
        const KINDS: [ModelOp; 12] = [
            Append,
            Delete,
            UpdateVal,
            UpdateSpare,
            Overlay,
            Compact,
            Compact,
            Compact,
            Trim,
            Restore,
            CleanUp,
            Config,
        ];
        for _ in 0..len {
            let op = KINDS[self.next(KINDS.len())];
            self.ops.push(op);
            self.apply(op);
        }
    }

    fn apply(&mut self, op: ModelOp) {
        let mut state = self.current().clone();
        let picked = self.next(state.fragments.len().max(1));
        let mut rewrite = None;
        match op {
            ModelOp::Append => {
                let fragment = self.new_fragment(3);
                state.fragments.push(fragment);
            }
            ModelOp::Delete => {
                let Some(fragment) = state.fragments.get_mut(picked) else {
                    return;
                };
                let offset = self.next(fragment.rows.len()) as u32;
                fragment.deleted.insert(offset);
                self.next_file += 1;
                fragment.deletion_file = Some((self.next_file, self.version));
                self.history
                    .deletions
                    .insert((fragment.id, self.next_file), fragment.deleted.clone());
            }
            ModelOp::UpdateVal => {
                let Some(fragment) = state.fragments.get(picked) else {
                    return;
                };
                // Rewriting the column in place folds the overlays on it.
                let mut rows = fragment.rows.clone();
                let mut live = fragment.live_rows().collect::<Vec<_>>().into_iter();
                for (offset, row) in rows.iter_mut().enumerate() {
                    if !fragment.deleted.contains(offset as u32) {
                        *row = live.next().unwrap();
                    }
                }
                let offset = self.next(rows.len());
                rows[offset].val = self.new_val();
                let val_file = self.file();
                let fragment = &mut state.fragments[picked];
                fragment.rows = rows;
                fragment.val_file = val_file;
                fragment.overlays.clear();
            }
            ModelOp::UpdateSpare => {
                let spare_file = self.file();
                let Some(fragment) = state.fragments.get_mut(picked) else {
                    return;
                };
                fragment.spare_file = spare_file;
            }
            ModelOp::Overlay => {
                let path = self.file();
                let val = self.new_val();
                let committed_version = self.version + 1;
                let Some(fragment) = state.fragments.get_mut(picked) else {
                    return;
                };
                let offset = self.next(fragment.rows.len()) as u32;
                fragment.overlays.push(ModelOverlay {
                    committed_version,
                    path,
                    offset,
                    val,
                });
            }
            ModelOp::Compact => {
                let len = 2 + self.next(2);
                if state.fragments.len() < len {
                    return;
                }
                let start = self.next(state.fragments.len() - len + 1);
                let old = state
                    .fragments
                    .drain(start..start + len)
                    .collect::<Vec<_>>();
                let rows = old
                    .iter()
                    .flat_map(ModelFragment::live_rows)
                    .collect::<Vec<_>>();
                let outputs = 1 + self.next(2);
                let new = rows
                    .chunks(rows.len().div_ceil(outputs).max(1))
                    .map(|rows| self.fragment_of(rows.to_vec()))
                    .collect::<Vec<_>>();
                state.reuse.push(FragReuseVersion {
                    dataset_version: self.version,
                    groups: vec![FragReuseGroup {
                        changed_row_addrs: Vec::new(),
                        old_frags: old.iter().map(ModelFragment::digest).collect(),
                        new_frags: new.iter().map(ModelFragment::digest).collect(),
                    }],
                });
                rewrite = Some(new.iter().map(|fragment| fragment.id as u32).collect());
                state.fragments.splice(start..start, new);
            }
            ModelOp::Trim => {
                if state.reuse.is_empty() {
                    return;
                }
                state.reuse.remove(0);
            }
            ModelOp::Restore => {
                let retained = self.versions.keys().copied().collect::<Vec<_>>();
                let version = retained[self.next(retained.len())];
                state = self.versions[&version].clone();
            }
            ModelOp::CleanUp => {
                let retained = self.versions.keys().copied().collect::<Vec<_>>();
                let version = retained[self.next(retained.len())];
                if version != self.version {
                    self.versions.remove(&version);
                    self.history.manifests.remove(&version);
                    self.history.rewrites.remove(&version);
                }
                return;
            }
            ModelOp::Config => {}
        }
        self.commit(state, rewrite);
    }

    /// A `val` segment over `fragments` built at the current version, and the
    /// build version and value it indexed for each row.
    fn stage(&self, fragments: &RoaringBitmap) -> (IndexMetadata, HashMap<u32, (u64, u32)>) {
        let indexed = self
            .current()
            .fragments
            .iter()
            .filter(|fragment| fragments.contains(fragment.id as u32))
            .flat_map(ModelFragment::live_rows)
            .map(|row| (row.token, (self.version, row.val)))
            .collect();
        let segment = IndexMetadata {
            uuid: Uuid::new_v4(),
            name: "val_idx".to_string(),
            fields: vec![self.schema.field("val").unwrap().id],
            covering_fields: vec![],
            dataset_version: self.version,
            fragment_bitmap: Some(fragments.clone()),
            index_details: None,
            index_version: 0,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        (segment, indexed)
    }
}

/// Stages `val` segments at two versions while a seeded workload runs, then
/// carries their coverage to the latest version. Every row of a fragment that
/// stays covered must be indexed, with the value it holds now. Returns how many
/// fragments stayed covered.
async fn carry_under_workload(seed: u64) -> u64 {
    let mut table = ModelTable::new(seed, 6);
    let len = table.next(3);
    table.run(len);
    let live = table
        .current()
        .fragments
        .iter()
        .map(|fragment| fragment.id as u32)
        .collect::<Vec<_>>();
    let first = live
        .into_iter()
        .filter(|_| table.next(3) != 0)
        .collect::<RoaringBitmap>();
    let (first, mut indexed) = table.stage(&first);
    let len = table.next(4);
    table.run(len);
    // Include outputs reached from the first segment through compaction. Keep
    // the indexed row sets disjoint so the oracle preserves each build's values.
    let second = table
        .current()
        .fragments
        .iter()
        .filter(|fragment| {
            fragment
                .live_rows()
                .all(|row| !indexed.contains_key(&row.token))
        })
        .map(|fragment| fragment.id as u32)
        .collect::<RoaringBitmap>();
    let (second, more) = table.stage(&second);
    indexed.extend(more);
    let len = table.next(6);
    table.run(len);

    let mut segments = [first, second];
    let staged_coverage = segments
        .iter()
        .filter_map(|segment| segment.fragment_bitmap.clone())
        .fold(RoaringBitmap::new(), |coverage, bitmap| coverage | bitmap);
    let frag_reuse_index = CompactFragReuseIndex::from_row_id_maps(
        Uuid::nil(),
        vec![],
        FragReuseIndexDetails {
            versions: table.current().reuse.clone(),
        },
    );
    let version = table.version;
    let fragments = table.current().fragments.clone();
    let ops = std::mem::take(&mut table.ops);
    let latest = MemoryTable {
        history: Arc::new(table.history),
        version,
    };
    let sources = segments.clone();
    let remap = remap_and_verify_coverage(
        &mut History::new(&latest).await.unwrap(),
        "val_idx",
        &frag_reuse_index,
        &mut segments,
        &sources,
        &staged_coverage,
    )
    .await
    .unwrap();

    let carried = segments
        .iter()
        .filter_map(|s| s.fragment_bitmap.as_ref())
        .fold(remap.rescan_fragments, |acc, coverage| acc | coverage);
    for fragment in fragments
        .iter()
        .filter(|fragment| carried.contains(fragment.id as u32))
    {
        // Model the replacements from this fragment's surviving overlays. Each
        // row may only be refreshed from an overlay newer than its own source.
        for overlay in &fragment.overlays {
            let token = fragment.rows[overlay.offset as usize].token;
            if let Some((built_at, indexed_value)) = indexed.get_mut(&token)
                && overlay.committed_version > *built_at
            {
                *indexed_value = overlay.val;
            }
        }
        for row in fragment.live_rows() {
            assert_eq!(
                indexed.get(&row.token).map(|(_, val)| val),
                Some(&row.val),
                "seed {seed} {ops:?}: fragment {} stayed covered, but its row {} changed",
                fragment.id,
                row.token,
            );
        }
    }
    carried.len()
}

/// Many short workloads of writes, overlays, restores, cleanups and recorded
/// compactions: after applying live overlays, every covered row must match the snapshot.
#[tokio::test]
async fn test_carried_coverage_matches_the_snapshot_after_overlay_refresh() {
    let mut covered = 0;
    for seed in 0..1000 {
        covered += carry_under_workload(seed).await;
    }
    assert!(covered >= 1000, "only {covered} fragments stayed covered");
}

async fn write_stable_row_id_vector_fixture(uri: &str) -> (Dataset, u64) {
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("other", array::step_custom::<Int32Type>(100, 1))
        .col("vec", array::rand_vec::<Float32Type>(8.into()))
        .into_reader_rows(
            lance_datagen::RowCount::from(32),
            lance_datagen::BatchCount::from(1),
        );
    let mut dataset = Dataset::write(
        reader,
        uri,
        Some(WriteParams {
            enable_stable_row_ids: true,
            max_rows_per_file: 16,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    // The tests below are about a row-id-domain segment following its rows
    // through a fragment move, which a fresh build no longer produces: since
    // the row-address migration only a build fed row ids from elsewhere stays
    // in that domain.
    create_row_id_domain_vector_index(&mut dataset, "vec", "vec_idx").await;
    let build_version = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap()
        .dataset_version;
    (dataset, build_version)
}

fn empty_frag_reuse_index() -> CompactFragReuseIndex {
    CompactFragReuseIndex::try_new(Uuid::new_v4(), FragReuseIndexDetails { versions: vec![] })
        .unwrap()
}

#[tokio::test]
async fn test_row_id_index_fresh_after_non_deferred_compaction() {
    let dir = TempStrDir::default();
    let (mut dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let compacted_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(compacted_fragments.len(), 1);
    let idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);
    assert_eq!(idx.fragment_bitmap.as_ref(), Some(&compacted_fragments));

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert_eq!(fresh, compacted_fragments);

    let mut segments = [idx.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(segments[0].fragment_bitmap(), &compacted_fragments);
}

#[tokio::test]
async fn test_row_id_index_fresh_after_pure_rewrite_rows_update() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 4")
        .unwrap()
        .set("other", "999")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::unwrap_or_clone(updated.new_dataset);

    let live_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(live_fragments.len(), 3);
    let idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);
    assert_eq!(idx.fragment_bitmap.as_ref(), Some(&live_fragments));

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert_eq!(fresh, live_fragments);

    let mut segments = [idx.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(segments[0].fragment_bitmap(), &live_fragments);
}

#[tokio::test]
async fn test_row_id_index_fresh_after_whole_fragment_rewrite_rows_update() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Update all rows in fragment 0 so fragment 0 is removed and its rows move
    // into a brand-new fragment 2.
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 16")
        .unwrap()
        .set("other", "777")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::unwrap_or_clone(updated.new_dataset);

    let live_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(live_fragments, RoaringBitmap::from_iter([1, 2]));
    let idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);
    // Update registers the new pure-update fragment without removing the
    // deleted source fragment from the bitmap; freshness and pruning drop the
    // retired fragment 0 while keeping live fragments [1, 2].
    assert_eq!(
        idx.fragment_bitmap.as_ref(),
        Some(&RoaringBitmap::from_iter([0, 1, 2]))
    );

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert_eq!(fresh, live_fragments);

    let mut segments = [idx.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(segments[0].fragment_bitmap(), &live_fragments);
}

#[tokio::test]
async fn test_row_id_index_fresh_after_chained_update_and_compaction() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Hop 1: pure RewriteRows update on unindexed column adds fragment 2.
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 4")
        .unwrap()
        .set("other", "888")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = Arc::unwrap_or_clone(updated.new_dataset);

    // Hop 2: non-deferred compaction merges {0, 1, 2} -> {3}.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    let compacted_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(compacted_fragments.len(), 1);
    let idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);
    assert_eq!(idx.fragment_bitmap.as_ref(), Some(&compacted_fragments));

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert_eq!(fresh, compacted_fragments);

    let mut segments = [idx.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(segments[0].fragment_bitmap(), &compacted_fragments);
}

#[tokio::test]
async fn test_row_id_index_rejects_update_modifying_indexed_column() {
    let dir = TempStrDir::default();
    let (mut dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Update the indexed column (`other`) via RewriteRows on a row-id-domain
    // vector index that carries `other`? Simpler: update `vec` itself via
    // RewriteRows so `vec` is in `fields_for_preserving_frag_bitmap`.
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0")
        .unwrap()
        .set("vec", "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    dataset = Arc::unwrap_or_clone(updated.new_dataset);

    let live_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(live_fragments, RoaringBitmap::from_iter([0, 1, 2]));

    // Even if a segment bitmap claims the newly produced fragment 2, freshness
    // must reject it because the Update modified the indexed `vec` column.
    let mut claimed = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.dataset_version, build_version);
    claimed.fragment_bitmap = Some(live_fragments);

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&claimed),
    )
    .await
    .unwrap();
    assert_eq!(fresh, RoaringBitmap::from_iter([0, 1]));

    let mut segments = [claimed.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(
        segments[0].fragment_bitmap(),
        &RoaringBitmap::from_iter([0, 1])
    );
}

#[tokio::test]
async fn test_row_id_index_rejects_in_place_rewrite_before_or_after_compaction() {
    // Use `RewriteColumns` merge_insert on `other` with a legacy row-id-domain
    // BTree index on `other`, or a vector index carrying `other`. Here we
    // test in-place RewriteColumns on `vec` directly with `vec_idx`.
    for rewrite_before in [true, false] {
        let dir = TempStrDir::default();
        let (mut dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;
        let pre_idx = dataset
            .load_index_by_name("vec_idx")
            .await
            .unwrap()
            .unwrap();

        let rewrite_vec = |ds: Dataset| async move {
            let schema = Arc::new(arrow_schema::Schema::from(
                &ds.schema().project(&["id", "vec"]).unwrap(),
            ));
            // Touch one row in each initial fragment (id 0 in frag 0, id 16 in
            // frag 1) so both fragments become unindexed when rewriting before
            // compaction, allowing compaction to merge them into one fragment.
            let vec_values = arrow_array::Float32Array::from(vec![9.0_f32; 16]);
            let vec_field = Arc::new(arrow_schema::Field::new("item", DataType::Float32, true));
            let vec_col =
                arrow_array::FixedSizeListArray::try_new(vec_field, 8, Arc::new(vec_values), None)
                    .unwrap();
            let source = RecordBatch::try_new(
                schema,
                vec![Arc::new(Int32Array::from(vec![0, 16])), Arc::new(vec_col)],
            )
            .unwrap();
            let (new_ds, _) = MergeInsertBuilder::try_new(Arc::new(ds), vec!["id".into()])
                .unwrap()
                .when_matched(WhenMatched::UpdateAll)
                .when_not_matched(WhenNotMatched::DoNothing)
                .write_mode(MergeInsertWriteMode::RewriteColumns)
                .try_build()
                .unwrap()
                .execute_batches(vec![source])
                .await
                .unwrap();
            Arc::unwrap_or_clone(new_ds)
        };

        if rewrite_before {
            dataset = rewrite_vec(dataset).await;
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap: false,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
        } else {
            compact_files(
                &mut dataset,
                CompactionOptions {
                    target_rows_per_fragment: 100,
                    defer_index_remap: false,
                    ..Default::default()
                },
                None,
            )
            .await
            .unwrap();
            dataset = rewrite_vec(dataset).await;
        }

        let compacted = dataset.fragment_bitmap().as_ref().clone();
        assert_eq!(compacted.len(), 1);
        let mut claimed = pre_idx;
        assert_eq!(claimed.dataset_version, build_version);
        claimed.fragment_bitmap = Some(compacted);

        let fresh = fresh_fragments(
            &dataset,
            &empty_frag_reuse_index(),
            std::slice::from_ref(&claimed),
        )
        .await
        .unwrap();
        assert!(
            fresh.is_empty(),
            "rewrite_before={rewrite_before}: {fresh:?}"
        );

        let mut segments = [claimed.into_index_segment().unwrap()];
        prune_stale_segment_coverage(
            &dataset,
            &mut segments,
            &RoaringBitmap::new(),
            StagedCoverageMode::Merge,
        )
        .await
        .unwrap();
        assert!(
            segments[0].fragment_bitmap().is_empty(),
            "rewrite_before={rewrite_before}: {:?}",
            segments[0].fragment_bitmap()
        );
    }
}

#[tokio::test]
async fn test_row_id_index_rejects_inserted_rows_fragment_from_merge_insert() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Merge-insert inserts brand-new rows (fragment 2 does not hold pre-existing
    // row IDs), so claiming fragment 2 must be rejected.
    let source = gen_batch()
        .col("id", array::step_custom::<Int32Type>(100, 1))
        .col("other", array::step_custom::<Int32Type>(200, 1))
        .col("vec", array::rand_vec::<Float32Type>(8.into()))
        .into_batch_rows(lance_datagen::RowCount::from(4))
        .unwrap();
    let (new_ds, _) = MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()])
        .unwrap()
        .when_matched(WhenMatched::DoNothing)
        .when_not_matched(WhenNotMatched::InsertAll)
        .try_build()
        .unwrap()
        .execute_batches(vec![source])
        .await
        .unwrap();
    let dataset = Arc::unwrap_or_clone(new_ds);

    let live = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(live, RoaringBitmap::from_iter([0, 1, 2]));
    let mut claimed = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(claimed.dataset_version, build_version);
    claimed.fragment_bitmap = Some(live);

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&claimed),
    )
    .await
    .unwrap();
    assert_eq!(fresh, RoaringBitmap::from_iter([0, 1]));

    let mut segments = [claimed.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert_eq!(
        segments[0].fragment_bitmap(),
        &RoaringBitmap::from_iter([0, 1])
    );
}

#[tokio::test]
async fn test_address_domain_index_does_not_follow_row_id_compaction_moves() {
    let dir = TempStrDir::default();
    let (mut dataset, _) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // A modern BTree stores physical row addresses (`can_follow_stable_row_ids == false`).
    dataset
        .create_index(
            &["other"],
            IndexType::BTree,
            Some("other_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::BTree),
            false,
        )
        .await
        .unwrap();
    let btree = dataset
        .load_index_by_name("other_idx")
        .await
        .unwrap()
        .unwrap();
    assert!(!btree.can_follow_stable_row_ids());

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let compacted = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(compacted.len(), 1);

    // Claiming the new compacted fragment at the old build version must NOT be
    // treated as fresh for an address-domain index without an FRI record.
    let mut claimed = btree;
    claimed.fragment_bitmap = Some(compacted);
    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&claimed),
    )
    .await
    .unwrap();
    assert!(fresh.is_empty());

    let mut segments = [claimed.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert!(segments[0].fragment_bitmap().is_empty());
}

#[tokio::test]
async fn test_row_id_index_update_does_not_leak_unlisted_surviving_source() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Update rows in BOTH fragment 0 (id=0) and fragment 1 (id=20), leaving
    // both surviving while adding fragment 2.
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0 OR id = 20")
        .unwrap()
        .set("other", "555")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::unwrap_or_clone(updated.new_dataset);

    let mut idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);
    // Suppose fragment 1 was withdrawn from the segment's bitmap after the move.
    // `fresh_fragments` may validate fragment 2 through {0, 1}, but must not
    // emit the unlisted surviving fragment 1 as fresh.
    idx.fragment_bitmap = Some(RoaringBitmap::from_iter([0, 2]));

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert_eq!(fresh, RoaringBitmap::from_iter([0, 2]));
}

#[tokio::test]
async fn test_row_id_index_cleaned_up_intermediate_version_breaks_chain() {
    let dir = TempStrDir::default();
    let (dataset, build_version) = write_stable_row_id_vector_fixture(dir.as_str()).await;

    // Hop 1: pure RewriteRows update creates fragment 2.
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id < 4")
        .unwrap()
        .set("other", "888")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let mut dataset = Arc::unwrap_or_clone(updated.new_dataset);
    let update_version = dataset.manifest.version;

    // Hop 2: non-deferred compaction merges {0, 1, 2} -> {3}.
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 100,
            defer_index_remap: false,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();

    // Removing the intermediate manifest breaks the contiguous chain so
    // provenance cannot skip unverified history.
    let policy = CleanupPolicyBuilder::default()
        .versions(vec![update_version])
        .unwrap()
        .build();
    dataset.cleanup_with_policy(policy).await.unwrap();

    let idx = dataset
        .load_index_by_name("vec_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(idx.dataset_version, build_version);

    let fresh = fresh_fragments(
        &dataset,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&idx),
    )
    .await
    .unwrap();
    assert!(fresh.is_empty(), "expected empty fresh set, got {fresh:?}");

    let mut segments = [idx.into_index_segment().unwrap()];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();
    assert!(
        segments[0].fragment_bitmap().is_empty(),
        "expected unverified compacted fragment to be pruned, got {:?}",
        segments[0].fragment_bitmap()
    );
}

#[tokio::test]
async fn test_row_id_move_scan_bounds_snapshot_retention_without_moves() {
    let fragments = Arc::new(
        (0..100)
            .map(|id| Fragment::new(id).with_physical_rows(1))
            .collect(),
    );
    let base = Manifest::new(
        Default::default(),
        fragments,
        DataStorageFormat::default(),
        HashMap::new(),
    );
    let manifests = (1..=1_001)
        .map(|version| {
            let mut manifest = base.clone();
            manifest.version = version;
            (version, manifest)
        })
        .collect();
    let table = MemoryTable {
        history: Arc::new(MemoryHistory {
            manifests,
            ..Default::default()
        }),
        version: 1_001,
    };
    let mut history = History::new(&table).await.unwrap();
    let moves = collect_row_id_moves_by_version(&mut history, 1, &[])
        .await
        .unwrap();
    assert!(moves.is_empty());
    assert!(
        history.snapshots.len() <= 2,
        "retained {} snapshots without any moves",
        history.snapshots.len()
    );
    assert_eq!(
        table.history.checkout_calls.load(Ordering::Relaxed),
        0,
        "non-move commits must not open predecessor manifests"
    );

    // A second scan over the same `History` hits the cached version entries
    // without re-querying transaction operations.
    let calls_after_first = table.history.move_op_calls.load(Ordering::Relaxed);
    let moves_again = collect_row_id_moves_by_version(&mut history, 1, &[])
        .await
        .unwrap();
    assert!(moves_again.is_empty());
    assert_eq!(
        table.history.move_op_calls.load(Ordering::Relaxed),
        calls_after_first
    );
}

#[tokio::test]
async fn test_row_id_move_scan_and_replay_bound_snapshots_across_long_move_chain() {
    let arrow_schema = Schema::new(vec![Field::new("val", DataType::Int32, false)]);
    let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
    let val_field_id = lance_schema.field("val").unwrap().id;

    let mut manifests = BTreeMap::new();
    let mut operations = HashMap::new();
    let total_versions: u64 = 200;

    for version in 1..=total_versions {
        let frag_id = version - 1;
        let frag = Fragment::with_file_legacy(
            frag_id,
            &format!("frag_{frag_id}.lance"),
            &lance_schema,
            Some(1),
        );
        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(vec![frag.clone()]),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.version = version;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifests.insert(version, manifest);

        if version > 1 {
            let prev_frag_id = version - 2;
            let old_frag = Fragment::with_file_legacy(
                prev_frag_id,
                &format!("frag_{prev_frag_id}.lance"),
                &lance_schema,
                Some(1),
            );
            // Provisional id = 0 mirrors persisted Rewrite transactions.
            let provisional_new = Fragment::with_file_legacy(
                0,
                &format!("frag_{frag_id}.lance"),
                &lance_schema,
                Some(1),
            );
            operations.insert(
                version,
                Operation::Rewrite {
                    groups: vec![RewriteGroup {
                        old_fragments: vec![old_frag],
                        new_fragments: vec![provisional_new],
                    }],
                    rewritten_indices: Vec::new(),
                    frag_reuse_index: None,
                },
            );
        }
    }

    let table = MemoryTable {
        history: Arc::new(MemoryHistory {
            manifests,
            operations,
            ..Default::default()
        }),
        version: total_versions,
    };
    let mut history = History::new(&table).await.unwrap();

    // Missing `index_details` preserves row-id-domain behavior
    // (`can_follow_stable_row_ids() == true`).
    let segment = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "row_id_idx".to_string(),
        fields: vec![val_field_id],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter([(total_versions - 1) as u32])),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        covering_fields: Vec::new(),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let fresh = fresh_fragments_in_history(
        &mut history,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&segment),
    )
    .await
    .unwrap();
    assert_eq!(
        fresh,
        RoaringBitmap::from_iter([(total_versions - 1) as u32])
    );
    assert_eq!(
        history.snapshots.len(),
        1,
        "replay must evict temporary snapshots and keep only pinned ones"
    );
    assert!(
        history.peak_snapshots <= 3,
        "expected bounded peak snapshot retention across 199-hop chain, got {}",
        history.peak_snapshots
    );

    // Reusing `history` for a second segment avoids rescanning move operations.
    let op_calls_after_first = table.history.move_op_calls.load(Ordering::Relaxed);
    let fresh_second = fresh_fragments_in_history(
        &mut history,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&segment),
    )
    .await
    .unwrap();
    assert_eq!(fresh_second, fresh);
    assert_eq!(
        table.history.move_op_calls.load(Ordering::Relaxed),
        op_calls_after_first
    );
    assert_eq!(history.snapshots.len(), 1);
}

#[tokio::test]
async fn test_prune_stale_segment_coverage_shared_history_isolates_multiple_segments() {
    let dir = TempStrDir::default();
    let mut dataset = gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vec_a", array::rand_vec::<Float32Type>(8.into()))
        .col("vec_b", array::rand_vec::<Float32Type>(8.into()))
        .into_dataset_with_params(
            dir.as_str(),
            FragmentCount::from(2),
            FragmentRowCount::from(16),
            Some(WriteParams {
                max_rows_per_file: 16,
                enable_stable_row_ids: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

    // Both segments must be row-id-domain: the shared `History` path they
    // exercise is what traces such a segment's rows across a fragment move.
    create_row_id_domain_vector_index(&mut dataset, "vec_a", "vec_a_idx").await;
    create_row_id_domain_vector_index(&mut dataset, "vec_b", "vec_b_idx").await;

    // Update `vec_a` via RewriteRows: produces pure-update fragment 2 where
    // `vec_a` changed (stale for `vec_a_idx`) while `vec_b` is unchanged
    // (fresh for `vec_b_idx`).
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where("id = 0")
        .unwrap()
        .set("vec_a", "[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
    let dataset = Arc::unwrap_or_clone(updated.new_dataset);
    let live_fragments = dataset.fragment_bitmap().as_ref().clone();
    assert_eq!(live_fragments, RoaringBitmap::from_iter([0, 1, 2]));

    let mut vec_a_idx = dataset
        .load_index_by_name("vec_a_idx")
        .await
        .unwrap()
        .unwrap();
    // Claim fragment 2 on `vec_a_idx` as well so both segments exercise the
    // shared `History` path in one `prune_stale_segment_coverage` call.
    vec_a_idx.fragment_bitmap = Some(live_fragments.clone());
    let vec_b_idx = dataset
        .load_index_by_name("vec_b_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(vec_b_idx.fragment_bitmap.as_ref(), Some(&live_fragments));

    let mut segments = [
        vec_a_idx.into_index_segment().unwrap(),
        vec_b_idx.into_index_segment().unwrap(),
    ];
    prune_stale_segment_coverage(
        &dataset,
        &mut segments,
        &RoaringBitmap::new(),
        StagedCoverageMode::Merge,
    )
    .await
    .unwrap();

    assert_eq!(
        segments[0].fragment_bitmap(),
        &RoaringBitmap::from_iter([0, 1]),
        "vec_a segment must reject fragment 2 whose indexed column changed"
    );
    assert_eq!(
        segments[1].fragment_bitmap(),
        &live_fragments,
        "vec_b segment must keep fragment 2 when sharing History with vec_a"
    );
}

#[tokio::test]
async fn test_fresh_fragments_bounds_peak_snapshots_across_independent_rewrites_and_appends() {
    let arrow_schema = Schema::new(vec![Field::new("val", DataType::Int32, false)]);
    let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();
    let val_field_id = lance_schema.field("val").unwrap().id;

    let initial_count: u64 = 100;
    let mut manifests = BTreeMap::new();
    let mut operations = HashMap::new();

    let mut live_frags: BTreeMap<u64, Fragment> = (0..initial_count)
        .map(|id| {
            (
                id,
                Fragment::with_file_legacy(id, &format!("frag_{id}.lance"), &lance_schema, Some(1)),
            )
        })
        .collect();

    let make_manifest = |version: u64, frags: &BTreeMap<u64, Fragment>| {
        let mut manifest = Manifest::new(
            lance_schema.clone(),
            Arc::new(frags.values().cloned().collect()),
            DataStorageFormat::default(),
            HashMap::new(),
        );
        manifest.version = version;
        manifest.writer_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest.reader_feature_flags |= FLAG_STABLE_ROW_IDS;
        manifest
    };

    manifests.insert(1, make_manifest(1, &live_frags));
    let mut next_frag_id = initial_count;
    let mut version = 1_u64;
    let mut rewritten_ids = Vec::with_capacity(initial_count as usize);

    // Alternate independent rewrites (each moving one initial fragment into a
    // surviving output fragment at a distinct version) with appends (non-move
    // commits), so final validation must check 100 distinct output versions.
    for old_id in 0..initial_count {
        // Rewrite commit
        version += 1;
        let old_frag = live_frags.remove(&old_id).unwrap();
        let new_id = next_frag_id;
        next_frag_id += 1;
        let new_frag = Fragment::with_file_legacy(
            new_id,
            &format!("frag_{new_id}.lance"),
            &lance_schema,
            Some(1),
        );
        let provisional_new =
            Fragment::with_file_legacy(0, &format!("frag_{new_id}.lance"), &lance_schema, Some(1));
        live_frags.insert(new_id, new_frag);
        rewritten_ids.push(new_id as u32);
        manifests.insert(version, make_manifest(version, &live_frags));
        operations.insert(
            version,
            Operation::Rewrite {
                groups: vec![RewriteGroup {
                    old_fragments: vec![old_frag],
                    new_fragments: vec![provisional_new],
                }],
                rewritten_indices: Vec::new(),
                frag_reuse_index: None,
            },
        );

        // Interleaved append commit (not in `operations`)
        version += 1;
        let append_id = next_frag_id;
        next_frag_id += 1;
        live_frags.insert(
            append_id,
            Fragment::with_file_legacy(
                append_id,
                &format!("frag_{append_id}.lance"),
                &lance_schema,
                Some(1),
            ),
        );
        manifests.insert(version, make_manifest(version, &live_frags));
    }

    // Mutate one surviving rewritten fragment in place at the final version so
    // grouped final validation also proves per-fragment staleness detection.
    version += 1;
    let mutated_id = rewritten_ids[50] as u64;
    live_frags.insert(
        mutated_id,
        Fragment::with_file_legacy(
            mutated_id,
            "frag_mutated_in_place.lance",
            &lance_schema,
            Some(1),
        ),
    );
    manifests.insert(version, make_manifest(version, &live_frags));

    let table = MemoryTable {
        history: Arc::new(MemoryHistory {
            manifests,
            rewrites: rewritten_ids
                .iter()
                .enumerate()
                .map(|(i, &id)| (2 * i as u64 + 2, HashSet::from([id])))
                .collect(),
            operations,
            ..Default::default()
        }),
        version,
    };
    let mut history = History::new(&table).await.unwrap();

    let segment = IndexMetadata {
        uuid: Uuid::new_v4(),
        name: "row_id_idx".to_string(),
        fields: vec![val_field_id],
        dataset_version: 1,
        fragment_bitmap: Some(RoaringBitmap::from_iter(rewritten_ids.iter().copied())),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        covering_fields: Vec::new(),
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
    };

    let fresh = fresh_fragments_in_history(
        &mut history,
        &empty_frag_reuse_index(),
        std::slice::from_ref(&segment),
    )
    .await
    .unwrap();

    let mut expected = RoaringBitmap::from_iter(rewritten_ids.iter().copied());
    expected.remove(mutated_id as u32);
    assert_eq!(fresh, expected);
    assert_eq!(history.snapshots.len(), 1);
    // Peak snapshots stay bounded during both replay AND grouped final
    // validation (at most current + build + one active validation/before
    // snapshot), rather than accumulating all 100 distinct output versions.
    assert!(
        history.peak_snapshots <= 3,
        "expected bounded peak snapshots during replay and final validation, got {}",
        history.peak_snapshots
    );

    // Replay the same moves through deferred compaction, both with the
    // physical input IDs and with an already projected manifest bitmap.
    let digest = |id| FragDigest {
        id,
        physical_rows: 1,
        num_deleted_rows: 0,
    };
    let versions = rewritten_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| FragReuseVersion {
            dataset_version: 2 * i as u64 + 1,
            groups: vec![FragReuseGroup {
                changed_row_addrs: Vec::new(),
                old_frags: vec![digest(i as u64)],
                new_frags: vec![digest(u64::from(id))],
            }],
        })
        .collect();
    let reuse = CompactFragReuseIndex::from_row_id_maps(
        Uuid::nil(),
        vec![],
        FragReuseIndexDetails { versions },
    );
    let outputs = RoaringBitmap::from_iter(rewritten_ids);
    for bitmap in [(0..initial_count as u32).collect(), outputs.clone()] {
        let mut history = History::new(&table).await.unwrap();
        let sources = [IndexMetadata {
            fragment_bitmap: Some(bitmap),
            ..segment.clone()
        }];
        let before = table.history.checkout_calls.load(Ordering::Relaxed);
        let (retained, rescan) =
            merge_fragment_claims(&mut history, &reuse, &sources, &sources, &outputs)
                .await
                .unwrap();
        // Each rewrite needs its input and output snapshot. The common
        // build must not be reloaded for each independent rewrite.
        let reads = table.history.checkout_calls.load(Ordering::Relaxed) - before;
        assert!(
            reads <= 2 * initial_count as usize + 2,
            "{reads} snapshot reads"
        );
        assert_eq!(retained, [expected.clone()]);
        assert!(rescan.is_empty());
        assert!(
            history.peak_snapshots <= 3,
            "merge retained {} snapshots",
            history.peak_snapshots
        );
        assert_eq!(history.snapshots.len(), 1);
    }

    // With a missing build and no registered sources, looking up each
    // pre-rewrite listing must not keep a full manifest per attempt.
    let mut history = History::new(&table).await.unwrap();
    history.retained.retain(|&version| version != 1);
    let sources = (0..initial_count as u32)
        .map(|id| IndexMetadata {
            uuid: Uuid::new_v4(),
            fragment_bitmap: Some(RoaringBitmap::from_iter([id])),
            ..segment.clone()
        })
        .collect::<Vec<_>>();
    let (retained, rescan) =
        merge_fragment_claims(&mut history, &reuse, &sources, &sources, &outputs)
            .await
            .unwrap();
    assert!(retained.iter().all(RoaringBitmap::is_empty));
    assert!(rescan.is_empty());
    assert!(history.peak_snapshots <= 3, "{}", history.peak_snapshots);
    assert_eq!(history.snapshots.len(), 1);
}

#[rstest::rstest]
#[case::row_addrs(false)]
#[case::stable_row_ids(true)]
#[tokio::test]
async fn test_restamped_staged_btree_rejects_stale_coverage_after_overlay(
    #[case] stable_row_ids: bool,
) {
    use arrow_array::cast::AsArray;
    use lance_file::writer::FileWriterOptions;
    use lance_io::utils::CachedFileSize;

    use crate::dataset::WriteDestination;
    use crate::dataset::transaction::DataOverlayGroup;
    use crate::index::CreateIndexBuilder;

    let build_fixture = || async {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("age", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from_iter_values(0..12)),
                Arc::new(Int32Array::from_iter_values((0..12).map(|v| v * 10))),
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema.clone());
        let mut dataset = Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 6,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap();

        let staged = CreateIndexBuilder::new(
            &mut dataset,
            &["age"],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name("age_idx".to_string())
        .execute_uncommitted()
        .await
        .unwrap();
        assert_eq!(staged.dataset_version, 1);
        assert_eq!(
            staged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1]))
        );

        // Commit an overlay at V+1 changing fragment 0 offset 1 (`id = 1`) from `10` to `999`.
        let read_version = dataset.version().version;
        let overlay_schema = dataset.schema().project_by_ids(&[1], true);
        let filename = "overlay_age_999.lance".to_string();
        let path = dataset
            .table_state
            .base
            .clone()
            .join("data")
            .join(filename.as_str());
        let obj_writer = dataset.table_state.storage.create(&path).await.unwrap();
        let file_version = dataset.manifest.data_storage_format.lance_file_format();
        let mut writer = lance_file::versions::create_writer(
            file_version,
            obj_writer,
            overlay_schema,
            FileWriterOptions::default(),
        )
        .unwrap();
        writer
            .write_column(0, Arc::new(Int32Array::from(vec![Some(999)])))
            .await
            .unwrap();
        let summary = writer.finish().await.unwrap();
        let mut data_file = DataFile::new_unstarted(filename, file_version);
        data_file.fields = writer
            .field_id_to_column_indices()
            .iter()
            .map(|(field_id, _)| *field_id as i32)
            .collect::<Vec<_>>()
            .into();
        data_file.column_indices = writer
            .field_id_to_column_indices()
            .iter()
            .map(|(_, column_index)| *column_index as i32)
            .collect::<Vec<_>>()
            .into();
        data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
        let overlay = DataOverlayFile {
            data_file,
            coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([1])),
            committed_version: 0,
        };
        let dataset = Dataset::commit(
            WriteDestination::Dataset(Arc::new(dataset)),
            Operation::DataOverlay {
                groups: vec![DataOverlayGroup {
                    fragment_id: 0,
                    overlays: vec![overlay],
                }],
            },
            Some(read_version),
            None,
            None,
            Arc::new(Default::default()),
            false,
        )
        .await
        .unwrap();
        assert_eq!(dataset.manifest.version, 2);

        // Reconstruct/restamp the staged BTree at the refreshed dataset version (V+1 = 2).
        let mut restamped = staged;
        restamped.dataset_version = dataset.manifest.version;
        (dataset, restamped)
    };

    let (dataset, restamped) = build_fixture().await;

    // Raw CreateIndex publication must compare the V receipt against V+1 and reject fragment 0.
    let raw_err = Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset.clone())),
        Operation::CreateIndex {
            new_indices: vec![restamped.clone()],
            removed_indices: Vec::new(),
        },
        Some(dataset.version_id()),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&raw_err, Error::InvalidInput { source, .. } if source.to_string().contains("unverified coverage")),
        "expected raw CreateIndex to reject stale restamped BTree coverage, got: {raw_err:?}"
    );

    let scan_ids = |ds: &Dataset, age: i32, use_index: bool| {
        let ds = ds.clone();
        async move {
            let batches = ds
                .scan()
                .filter(&format!("age = {age}"))
                .unwrap()
                .project(&["id"])
                .unwrap()
                .use_scalar_index(use_index)
                .try_into_stream()
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let mut ids: Vec<i32> = batches
                .iter()
                .flat_map(|batch| {
                    batch["id"]
                        .as_primitive::<Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            ids.sort_unstable();
            ids
        }
    };

    // Public staged publication withdraws fragment 0 and keeps verified fragment 1.
    let mut published_ds = dataset;
    published_ds
        .commit_existing_index_segments("age_idx", "age", vec![restamped])
        .await
        .unwrap();
    let published = published_ds
        .load_index_by_name("age_idx")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        published.fragment_bitmap,
        Some(RoaringBitmap::from_iter([1])),
        "staged publication must withdraw overlaid fragment 0 and retain verified fragment 1"
    );
    for (age, expected) in [(999, vec![1]), (10, vec![]), (60, vec![6])] {
        let indexed = scan_ids(&published_ds, age, true).await;
        let flat = scan_ids(&published_ds, age, false).await;
        assert_eq!(
            indexed, flat,
            "published indexed vs flat mismatch for {age}"
        );
        assert_eq!(indexed, expected, "unexpected rows for {age}");
    }

    // A second source at its true version must not let a restamped file
    // carry stale entries into a new merge-snapshot receipt.
    let (mut mixed, mut first) = build_fixture().await;
    first.fragment_bitmap = Some(RoaringBitmap::from([0]));
    let mut original = mixed.checkout_version(1).await.unwrap();
    let second = CreateIndexBuilder::new(
        &mut original,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".into())
    .fragments(vec![1])
    .execute_uncommitted()
    .await
    .unwrap();
    let merged = mixed
        .merge_existing_index_segments(vec![first, second])
        .await
        .unwrap();
    assert_eq!(merged.fragment_bitmap, Some(RoaringBitmap::from([1])));
    mixed
        .commit_existing_index_segments("age_idx", "age", vec![merged])
        .await
        .unwrap();
    for age in [10, 999, 60] {
        assert_eq!(
            scan_ids(&mixed, age, true).await,
            scan_ids(&mixed, age, false).await
        );
    }

    // Merging the restamped BTree on a fresh V+1 snapshot must also withdraw fragment 0.
    let (mut merged_ds, restamped) = build_fixture().await;
    let merged = merged_ds
        .merge_existing_index_segments(vec![restamped])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([1])),
        "merge must withdraw overlaid fragment 0 and retain verified fragment 1"
    );
    merged_ds
        .commit_existing_index_segments("age_idx", "age", vec![merged])
        .await
        .unwrap();
    for (age, expected) in [(999, vec![1]), (10, vec![]), (60, vec![6])] {
        let indexed = scan_ids(&merged_ds, age, true).await;
        let flat = scan_ids(&merged_ds, age, false).await;
        assert_eq!(indexed, flat, "merged indexed vs flat mismatch for {age}");
        assert_eq!(indexed, expected, "unexpected rows for {age}");
    }
}

async fn commit_single_int32_overlay(
    dataset: Dataset,
    fragment_id: u64,
    row_offset: u32,
    field_id: i32,
    new_value: i32,
    filename: &str,
) -> Dataset {
    use lance_file::writer::FileWriterOptions;
    use lance_io::utils::CachedFileSize;

    use crate::dataset::WriteDestination;
    use crate::dataset::transaction::DataOverlayGroup;

    let read_version = dataset.version().version;
    let overlay_schema = dataset.schema().project_by_ids(&[field_id], true);
    let path = dataset.table_state.base.clone().join("data").join(filename);
    let obj_writer = dataset.table_state.storage.create(&path).await.unwrap();
    let file_version = dataset.manifest.data_storage_format.lance_file_format();
    let mut writer = lance_file::versions::create_writer(
        file_version,
        obj_writer,
        overlay_schema,
        FileWriterOptions::default(),
    )
    .unwrap();
    writer
        .write_column(0, Arc::new(Int32Array::from(vec![Some(new_value)])))
        .await
        .unwrap();
    let summary = writer.finish().await.unwrap();
    let mut data_file = DataFile::new_unstarted(filename.to_string(), file_version);
    data_file.fields = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(id, _)| *id as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.column_indices = writer
        .field_id_to_column_indices()
        .iter()
        .map(|(_, col)| *col as i32)
        .collect::<Vec<_>>()
        .into();
    data_file.file_size_bytes = CachedFileSize::new(summary.size_bytes);
    let overlay = DataOverlayFile {
        data_file,
        coverage: OverlayCoverage::dense(RoaringBitmap::from_iter([row_offset])),
        committed_version: 0,
    };
    Dataset::commit(
        WriteDestination::Dataset(Arc::new(dataset)),
        Operation::DataOverlay {
            groups: vec![DataOverlayGroup {
                fragment_id,
                overlays: vec![overlay],
            }],
        },
        Some(read_version),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap()
}

async fn scan_age_ids(dataset: &Dataset, age: i32, use_index: bool) -> Vec<i32> {
    use arrow_array::cast::AsArray;

    let batches = dataset
        .scan()
        .filter(&format!("age = {age}"))
        .unwrap()
        .project(&["id"])
        .unwrap()
        .use_scalar_index(use_index)
        .try_into_stream()
        .await
        .unwrap()
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    let mut ids: Vec<i32> = batches
        .iter()
        .flat_map(|batch| {
            batch["id"]
                .as_primitive::<Int32Type>()
                .values()
                .iter()
                .copied()
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[rstest::rstest]
#[case::listed_v0_plus_live_restamp(true, false)]
#[case::uncommitted_v0_plus_live_restamp(false, false)]
#[case::retired_after_restamp(false, true)]
#[tokio::test]
async fn test_mixed_v0_merge_rejects_restamped_overlay_on_row_addr_btree(
    #[case] use_listed_v0_segment: bool,
    #[case] compact_after_restamp: bool,
) {
    use crate::index::CreateIndexBuilder;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("age", DataType::Int32, true),
        Field::new("other", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..24)),
            Arc::new(Int32Array::from_iter_values((0..24).map(|v| v * 10))),
            Arc::new(Int32Array::from_iter_values(0..24)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: 6,
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Ensure an index exists so deferred compaction records v0 fragment reuse.
    CreateIndexBuilder::new(
        &mut dataset,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".to_string())
    .fragments(vec![2, 3])
    .await
    .unwrap();

    if compact_after_restamp {
        let staged_retired = CreateIndexBuilder::new(
            &mut dataset,
            &["age"],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name("age_idx".to_string())
        .replace(true)
        .fragments(vec![2, 3])
        .execute_uncommitted()
        .await
        .unwrap();
        let mut dataset =
            commit_single_int32_overlay(dataset, 2, 0, 1, 888, "overlay_frag2_888.lance").await;
        let mut restamped_retired = staged_retired;
        restamped_retired.dataset_version = dataset.manifest.version;

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 12,
                excluded_fragment_ids: vec![0, 1],
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert!(
            dataset
                .open_frag_reuse_index(&NoOpMetricsCollector)
                .await
                .unwrap()
                .is_some()
        );

        let live_seg = CreateIndexBuilder::new(
            &mut dataset,
            &["age"],
            IndexType::BTree,
            &ScalarIndexParams::default(),
        )
        .name("age_idx".to_string())
        .replace(true)
        .fragments(vec![0, 1])
        .execute_uncommitted()
        .await
        .unwrap();

        let merged = dataset
            .merge_existing_index_segments(vec![restamped_retired, live_seg])
            .await
            .unwrap();
        assert_eq!(
            merged.fragment_bitmap,
            Some(RoaringBitmap::from_iter([0, 1])),
            "compacted group containing overlaid fragment 2 must be dropped despite restamp"
        );
        dataset
            .commit_existing_index_segments("age_idx", "age", vec![merged])
            .await
            .unwrap();
        for (age, expected) in [
            (888, vec![12]),
            (120, vec![]),
            (10, vec![1]),
            (180, vec![18]),
        ] {
            let indexed = scan_age_ids(&dataset, age, true).await;
            let flat = scan_age_ids(&dataset, age, false).await;
            assert_eq!(indexed, flat, "indexed vs flat mismatch for age={age}");
            assert_eq!(indexed, expected, "unexpected rows for age={age}");
        }
        return;
    }

    let uncommitted_v0 = if !use_listed_v0_segment {
        Some(
            CreateIndexBuilder::new(
                &mut dataset,
                &["age"],
                IndexType::BTree,
                &ScalarIndexParams::default(),
            )
            .name("age_idx".to_string())
            .replace(true)
            .fragments(vec![2, 3])
            .execute_uncommitted()
            .await
            .unwrap(),
        )
    } else {
        None
    };

    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            excluded_fragment_ids: vec![0, 1],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some()
    );

    let v0_seg = match uncommitted_v0 {
        Some(seg) => seg,
        None => {
            let listed = dataset
                .load_indices_by_name("age_idx")
                .await
                .unwrap()
                .pop()
                .unwrap();
            assert_eq!(listed.fragment_bitmap, Some(RoaringBitmap::from_iter([4])));
            listed
        }
    };

    let staged_live = CreateIndexBuilder::new(
        &mut dataset,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".to_string())
    .replace(true)
    .fragments(vec![0, 1])
    .execute_uncommitted()
    .await
    .unwrap();

    // Commit V+1 overlay on fragment 1 offset 0 (id = 6: age 60 -> 999) and restamp to V+1.
    let mut dataset =
        commit_single_int32_overlay(dataset, 1, 0, 1, 999, "overlay_frag1_999.lance").await;
    let mut restamped_live = staged_live;
    restamped_live.dataset_version = dataset.manifest.version;

    let merged = dataset
        .merge_existing_index_segments(vec![v0_seg, restamped_live])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 4])),
        "mixed v0 merge must keep fresh fragment 0 + remapped fragment 4 and withdraw overlaid fragment 1"
    );
    dataset
        .commit_existing_index_segments("age_idx", "age", vec![merged])
        .await
        .unwrap();

    for (age, expected) in [(999, vec![6]), (60, vec![]), (10, vec![1]), (180, vec![18])] {
        let indexed = scan_age_ids(&dataset, age, true).await;
        let flat = scan_age_ids(&dataset, age, false).await;
        assert_eq!(indexed, flat, "indexed vs flat mismatch for age={age}");
        assert_eq!(indexed, expected, "unexpected rows for age={age}");
    }
}

#[tokio::test]
async fn test_srid_mixed_v0_merge_rejects_restamped_overlay_on_bloomfilter() {
    use crate::dataset::WriteDestination;
    use crate::index::CreateIndexBuilder;

    let bf_params = ScalarIndexParams::for_builtin(BuiltinIndexType::BloomFilter);
    let setup_srid_bf_dataset = |dir: &str| {
        let bf_params = bf_params.clone();
        let dir = dir.to_string();
        async move {
            let schema = Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, true),
                Field::new("age", DataType::Int32, true),
            ]));
            let batch = RecordBatch::try_new(
                schema.clone(),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..24)),
                    Arc::new(Int32Array::from_iter_values((0..24).map(|v| v * 10))),
                ],
            )
            .unwrap();
            let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
            let mut dataset = Dataset::write(
                reader,
                &dir,
                Some(WriteParams {
                    max_rows_per_file: 6,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::BloomFilter, &bf_params)
                .name("age_bf".to_string())
                .fragments(vec![2, 3])
                .await
                .unwrap();
            dataset
        }
    };

    // 1. Raw CreateIndex rejects a restamped SRID BloomFilter whose retired [2, 3] sources were overlaid before compaction.
    let retired_dir = TempStrDir::default();
    let mut retired_ds = setup_srid_bf_dataset(&retired_dir).await;
    let staged_retired = CreateIndexBuilder::new(
        &mut retired_ds,
        &["age"],
        IndexType::BloomFilter,
        &bf_params,
    )
    .name("age_bf".to_string())
    .replace(true)
    .fragments(vec![2, 3])
    .execute_uncommitted()
    .await
    .unwrap();
    let mut retired_ds =
        commit_single_int32_overlay(retired_ds, 2, 0, 1, 888, "overlay_bf_frag2_888.lance").await;
    let mut restamped_retired = staged_retired;
    restamped_retired.dataset_version = retired_ds.manifest.version;
    compact_files(
        &mut retired_ds,
        CompactionOptions {
            target_rows_per_fragment: 12,
            excluded_fragment_ids: vec![0, 1],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let raw_err = Dataset::commit(
        WriteDestination::Dataset(Arc::new(retired_ds.clone())),
        Operation::CreateIndex {
            new_indices: vec![restamped_retired],
            removed_indices: Vec::new(),
        },
        Some(retired_ds.version_id()),
        None,
        None,
        Arc::new(Default::default()),
        false,
    )
    .await
    .unwrap_err();
    assert!(
        matches!(&raw_err, Error::InvalidInput { source, .. } if source.to_string().contains("unverified fragments")),
        "expected raw CreateIndex to reject restamped retired SRID BloomFilter after overlay, got: {raw_err:?}"
    );

    // 2. Mixed v0 merge: committed BloomFilter over [2, 3] compacted to [4] + restamped live BloomFilter over [0, 1] after V+1 overlay.
    let merge_dir = TempStrDir::default();
    let mut dataset = setup_srid_bf_dataset(&merge_dir).await;
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            excluded_fragment_ids: vec![0, 1],
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    let v0_seg = dataset
        .load_indices_by_name("age_bf")
        .await
        .unwrap()
        .pop()
        .unwrap();
    let staged_live =
        CreateIndexBuilder::new(&mut dataset, &["age"], IndexType::BloomFilter, &bf_params)
            .name("age_bf".to_string())
            .replace(true)
            .fragments(vec![0, 1])
            .execute_uncommitted()
            .await
            .unwrap();
    let mut dataset =
        commit_single_int32_overlay(dataset, 1, 0, 1, 999, "overlay_bf_frag1_999.lance").await;
    let mut restamped_live = staged_live;
    restamped_live.dataset_version = dataset.manifest.version;

    let merged = dataset
        .merge_existing_index_segments(vec![v0_seg, restamped_live])
        .await
        .unwrap();
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 4])),
        "SRID BloomFilter mixed v0 merge must withdraw overlaid fragment 1 and keep [0, 4]"
    );
    dataset
        .commit_existing_index_segments("age_bf", "age", vec![merged])
        .await
        .unwrap();

    for (age, expected) in [(999, vec![6]), (60, vec![]), (10, vec![1]), (180, vec![18])] {
        let indexed = scan_age_ids(&dataset, age, true).await;
        let flat = scan_age_ids(&dataset, age, false).await;
        assert_eq!(indexed, flat, "SRID BloomFilter mismatch for age={age}");
        assert_eq!(indexed, expected, "unexpected rows for age={age}");
    }
}

#[rstest::rstest]
#[case::live_intermediate(false, false)]
#[case::live_intermediate_pre_published(false, true)]
#[case::compacted_intermediate(true, false)]
#[case::compacted_intermediate_pre_published(true, true)]
#[tokio::test]
async fn test_mixed_v0_merge_rejects_intermediate_merge_after_restore(
    #[case] compact_intermediate_fragments: bool,
    #[case] pre_publish_merged_01: bool,
) {
    use crate::index::CreateIndexBuilder;

    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("age", DataType::Int32, true),
        Field::new("other", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..24)),
            Arc::new(Int32Array::from_iter_values((0..24).map(|v| v * 10))),
            Arc::new(Int32Array::from_iter_values(0..24)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let mut dataset = Dataset::write(
        reader,
        &test_dir,
        Some(WriteParams {
            max_rows_per_file: 6,
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    // Commit an unrelated index so deferred compaction records v0 fragment reuse.
    CreateIndexBuilder::new(
        &mut dataset,
        &["id"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("id_idx".to_string())
    .await
    .unwrap();
    let v_before_update = dataset.manifest.version;

    // Build initial BTree at V_before_update (contiguous [2, 3] when pre-publishing before compacting
    // so deferred compaction rewrites the two registered fragments [2, 3] -> [4] without straddling).
    let seg_0_frags = if compact_intermediate_fragments && pre_publish_merged_01 {
        vec![2, 3]
    } else {
        vec![0]
    };
    let seg_0 = CreateIndexBuilder::new(
        &mut dataset,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".to_string())
    .fragments(seg_0_frags.clone())
    .execute_uncommitted()
    .await
    .unwrap();

    // Rewrite fragment 1 row id=6 (age: 60 -> 999) in place, build fragment 1 BTree, and merge [seg_0, seg_1].
    let patch = arrow_array::record_batch!(("id", Int32, [6]), ("age", Int32, [999])).unwrap();
    let patch_schema = patch.schema();
    let mut merge_insert =
        MergeInsertBuilder::try_new(Arc::new(dataset), vec!["id".into()]).unwrap();
    merge_insert
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns);
    let (updated, _) = merge_insert
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(patch)], patch_schema))
        .await
        .unwrap();
    let mut updated = Arc::unwrap_or_clone(updated);
    let seg_1 = CreateIndexBuilder::new(
        &mut updated,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".to_string())
    .fragments(vec![1])
    .execute_uncommitted()
    .await
    .unwrap();
    let merged_01 = updated
        .merge_existing_index_segments(vec![seg_0, seg_1])
        .await
        .unwrap();
    assert_eq!(merged_01.dataset_version, updated.version_id());
    let mut expected_merged_01 = RoaringBitmap::from_iter(seg_0_frags);
    expected_merged_01.insert(1);
    assert_eq!(merged_01.fragment_bitmap, Some(expected_merged_01));

    // Restore back to V_before_update (id=6 reverts from 999 back to 60).
    let mut dataset = updated.checkout_version(v_before_update).await.unwrap();
    dataset.restore().await.unwrap();

    if pre_publish_merged_01 {
        // Publication withdraws stale fragment 1, registering only [0] (or [2, 3]) for merged_01's UUID
        // while the saved merged_01 handle still claims fragment 1 as well.
        dataset
            .commit_existing_index_segments("age_idx", "age", vec![merged_01.clone()])
            .await
            .unwrap();
    }

    let other_frags = if compact_intermediate_fragments && pre_publish_merged_01 {
        vec![0]
    } else {
        vec![2, 3]
    };
    let seg_other = CreateIndexBuilder::new(
        &mut dataset,
        &["age"],
        IndexType::BTree,
        &ScalarIndexParams::default(),
    )
    .name("age_idx".to_string())
    .replace(true)
    .fragments(other_frags)
    .execute_uncommitted()
    .await
    .unwrap();

    let excluded_fragment_ids = match (compact_intermediate_fragments, pre_publish_merged_01) {
        (true, false) => vec![2, 3],
        _ => vec![0, 1],
    };
    compact_files(
        &mut dataset,
        CompactionOptions {
            target_rows_per_fragment: 12,
            excluded_fragment_ids,
            defer_index_remap: true,
            ..Default::default()
        },
        None,
    )
    .await
    .unwrap();
    assert!(
        dataset
            .open_frag_reuse_index(&NoOpMetricsCollector)
            .await
            .unwrap()
            .is_some()
    );

    let final_merged = dataset
        .merge_existing_index_segments(vec![merged_01, seg_other])
        .await
        .unwrap();
    let expected_coverage = match (compact_intermediate_fragments, pre_publish_merged_01) {
        (true, false) => RoaringBitmap::from_iter([2, 3]),
        _ => RoaringBitmap::from_iter([0, 4]),
    };
    assert_eq!(
        final_merged.fragment_bitmap,
        Some(expected_coverage),
        "intermediate merge carrying post-update fragment 1 postings must drop fragment 1/group after restore"
    );
    dataset
        .commit_existing_index_segments("age_idx", "age", vec![final_merged])
        .await
        .unwrap();

    for (age, expected) in [(60, vec![6]), (999, vec![]), (10, vec![1]), (180, vec![18])] {
        let indexed = scan_age_ids(&dataset, age, true).await;
        let flat = scan_age_ids(&dataset, age, false).await;
        assert_eq!(
            indexed, flat,
            "indexed vs flat mismatch after restore for age={age}"
        );
        assert_eq!(indexed, expected, "unexpected rows for age={age}");
    }
}

/// Two BTree segments staged on one snapshot and merged on it, then
/// `later` concurrent commits. Returns the table at the merge and the merge.
async fn merged_at_build(uri: &str, later: impl AsyncFnOnce(Dataset)) -> (Dataset, IndexMetadata) {
    let (dataset, staged) = staged_at_build(uri).await;
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(merged.dataset_version, dataset.manifest.version);
    later(Dataset::open(uri).await.unwrap()).await;
    (dataset, merged)
}

/// Two BTree segments staged on a two-fragment table's current snapshot.
async fn staged_at_build(uri: &str) -> (Dataset, Vec<IndexMetadata>) {
    let params = WriteParams {
        max_rows_per_file: 10,
        ..Default::default()
    };
    let reader = gen_batch()
        .col("id", array::step::<Int32Type>())
        .into_reader_rows(
            lance_datagen::RowCount::from(20),
            lance_datagen::BatchCount::from(1),
        );
    let mut dataset = Dataset::write(reader, uri, Some(params)).await.unwrap();
    let staged = crate::utils::test::stage_index_segments(
        &mut dataset,
        "id",
        IndexType::BTree,
        &ScalarIndexParams::default(),
        "id_idx",
        vec![0, 1],
    )
    .await;
    (dataset, staged)
}

async fn append_rows(mut dataset: Dataset) {
    for start in [100, 200, 300] {
        let reader = gen_batch()
            .col("id", array::step_custom::<Int32Type>(start, 1))
            .into_reader_rows(
                lance_datagen::RowCount::from(5),
                lance_datagen::BatchCount::from(1),
            );
        dataset.append(reader, None).await.unwrap();
    }
}

/// Optimize merges keep to written coverage, even with every input built
/// on the merge snapshot.
#[tokio::test]
async fn test_a_merge_inside_optimize_writes_no_coverage_record() {
    let test_dir = TempStrDir::default();
    let (dataset, staged) = staged_at_build(&test_dir).await;
    let recorded = with_local_optimize_coverage(async {
        let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
        assert_eq!(merged.dataset_version, dataset.manifest.version);
        read_staged_coverage_record(&dataset, &merged)
            .await
            .unwrap()
            .is_some()
    })
    .await;
    assert!(!recorded);
}

/// A scalar merge can refresh a proven older input, but the version stamp
/// alone cannot establish where its copied rows came from.
#[cfg(feature = "geo")]
#[rstest::rstest]
#[case::proven(true)]
#[case::missing_older_proof(false)]
#[tokio::test]
async fn test_mixed_snapshot_merge_requires_build_proof(#[case] proven: bool) {
    use crate::utils::test::geo;

    let test_dir = TempStrDir::default();
    let (schema, mut batches) = geo::batches(10, 3);
    let appended = batches.pop().unwrap();
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema.clone());
    let params = WriteParams {
        max_rows_per_file: 10,
        ..Default::default()
    };
    let mut dataset = Dataset::write(reader, &test_dir, Some(params))
        .await
        .unwrap();
    let index_params = ScalarIndexParams::for_builtin(BuiltinIndexType::RTree);
    let mut staged = geo::stage_rtree_segments(&mut dataset, &index_params, vec![0]).await;
    dataset
        .append(RecordBatchIterator::new([Ok(appended)], schema), None)
        .await
        .unwrap();
    staged.extend(geo::stage_rtree_segments(&mut dataset, &index_params, vec![1]).await);
    assert_eq!(staged[0].dataset_version + 1, staged[1].dataset_version);
    if !proven {
        let path = dataset
            .indice_files_dir(&staged[0])
            .unwrap()
            .join(staged[0].uuid.to_string())
            .join(STAGED_COVERAGE_FILE);
        dataset.table_state.storage.delete(&path).await.unwrap();
    }

    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(merged.dataset_version, dataset.manifest.version);
    assert_eq!(
        read_staged_coverage_record(&dataset, &merged)
            .await
            .unwrap()
            .is_some(),
        proven
    );
}

/// A merge on its inputs' own snapshot leaves a coverage record, so its
/// rebased commit check reads no table history.
#[tokio::test]
async fn test_a_merge_at_its_build_version_commits_without_reading_history() {
    let test_dir = TempStrDir::default();
    let (read, merged) = merged_at_build(&test_dir, append_rows).await;
    assert_rebased_merge_skips_history(&read, &merged).await;
}

#[tokio::test]
async fn test_fts_merge_after_append_commits_without_reading_history() {
    let dir = TempStrDir::default();
    let batch = arrow_array::record_batch!(("text", Utf8, ["apple", "pear"])).unwrap();
    let rows = || RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
    let params = WriteParams {
        max_rows_per_file: 1,
        ..Default::default()
    };
    let mut read = Dataset::write(rows(), &dir, Some(params)).await.unwrap();
    let staged = crate::utils::test::stage_index_segments(
        &mut read,
        "text",
        IndexType::Inverted,
        &ScalarIndexParams::for_builtin(BuiltinIndexType::Inverted),
        "text_idx",
        vec![0, 1],
    )
    .await;
    read.append(rows(), None).await.unwrap();
    let merged = read.merge_existing_index_segments(staged).await.unwrap();
    assert_eq!(merged.dataset_version, read.version_id());
    assert_eq!(
        merged.fragment_bitmap,
        Some(RoaringBitmap::from_iter([0, 1]))
    );

    let mut writer = Dataset::open(&dir).await.unwrap();
    for _ in 0..3 {
        writer.append(rows(), None).await.unwrap();
    }
    assert_rebased_merge_skips_history(&read, &merged).await;
}

async fn assert_rebased_merge_skips_history(read: &Dataset, merged: &IndexMetadata) {
    let latest = Dataset::open(read.uri()).await.unwrap();
    assert_eq!(latest.manifest.version, read.manifest.version + 3);

    latest.table_state.storage.io_stats_incremental();
    let unverified = unverified_coverage_at_commit(
        &latest,
        merged,
        Some(read),
        Some(read.manifest.version),
        &[],
        None,
    )
    .await
    .unwrap();
    assert!(unverified.is_empty(), "{unverified:?}");
    assert_eq!(history_reads(&latest), 0);
}

/// Committing the merge keeps the coverage decisions: appended fragments
/// stay unindexed, and rows a concurrent update moved are not served stale.
#[tokio::test]
async fn test_a_merge_at_its_build_version_commits_the_same_coverage() {
    let test_dir = TempStrDir::default();
    let (mut read, merged) = merged_at_build(&test_dir, append_rows).await;
    read.commit_existing_index_segments("id_idx", "id", vec![merged])
        .await
        .unwrap();
    let covered = read.load_indices_by_name("id_idx").await.unwrap()[0]
        .fragment_bitmap
        .clone()
        .unwrap();
    assert_eq!(covered, RoaringBitmap::from_iter([0, 1]));

    let test_dir = TempStrDir::default();
    let (mut read, merged) = merged_at_build(&test_dir, async |dataset| {
        UpdateBuilder::new(Arc::new(dataset))
            .update_where("id < 5")
            .unwrap()
            .set("id", "id + 1000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap();
    })
    .await;
    read.commit_existing_index_segments("id_idx", "id", vec![merged])
        .await
        .unwrap();
    let latest = Dataset::open(&test_dir).await.unwrap();
    // The update deleted the moved rows from fragment 0, which stays covered.
    let covered = latest.load_indices_by_name("id_idx").await.unwrap()[0]
        .fragment_bitmap
        .clone()
        .unwrap();
    assert_eq!(covered, RoaringBitmap::from_iter([0, 1]));
    for (filter, expected) in [("id < 5", 0), ("id >= 1000", 5), ("id < 20", 15)] {
        let rows = latest
            .scan()
            .filter(filter)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap()
            .num_rows();
        assert_eq!(rows, expected, "{filter}");
    }
}

/// Counts the HEAD requests made under `_indices/`, and the most in flight at once.
#[derive(Debug, Default)]
struct IndexHeadProbe {
    heads: AtomicUsize,
    in_flight: AtomicUsize,
    peak: AtomicUsize,
}

impl IndexHeadProbe {
    fn take(&self) -> (usize, usize) {
        (
            self.heads.swap(0, Ordering::SeqCst),
            self.peak.swap(0, Ordering::SeqCst),
        )
    }
}

#[derive(Debug)]
struct IndexHeadProbeWrapper(Arc<IndexHeadProbe>);

impl lance_io::storage::BackendWrapper for IndexHeadProbeWrapper {
    fn wrap(
        &self,
        _prefix: &str,
        inner: Arc<dyn lance_io::storage::StorageBackend>,
    ) -> Arc<dyn lance_io::storage::StorageBackend> {
        Arc::new(IndexHeadProbeStore {
            inner,
            probe: self.0.clone(),
        })
    }
}

#[derive(Debug)]
struct IndexHeadProbeStore {
    inner: Arc<dyn lance_io::storage::StorageBackend>,
    probe: Arc<IndexHeadProbe>,
}

impl std::fmt::Display for IndexHeadProbeStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "IndexHeadProbeStore")
    }
}

#[lance_derive::async_trait]
impl lance_io::storage::StorageBackend for IndexHeadProbeStore {
    async fn put_opts(
        &self,
        path: &lance_io::storage::Path,
        payload: lance_io::storage::PutPayload,
        options: lance_io::storage::PutOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PutResult> {
        self.inner.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &lance_io::storage::Path,
        options: lance_io::storage::PutMultipartOptions,
    ) -> lance_io::storage::Result<Box<dyn lance_io::storage::MultipartUpload>> {
        self.inner.put_multipart_opts(path, options).await
    }

    async fn get_opts(
        &self,
        path: &lance_io::storage::Path,
        options: lance_io::storage::GetOptions,
    ) -> lance_io::storage::Result<lance_io::storage::GetResult> {
        if !options.head || !path.as_ref().contains("_indices/") {
            return self.inner.get_opts(path, options).await;
        }
        let probe = &self.probe;
        probe.heads.fetch_add(1, Ordering::SeqCst);
        let in_flight = probe.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        probe.peak.fetch_max(in_flight, Ordering::SeqCst);
        // Long enough for concurrent requests to overlap.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let result = self.inner.get_opts(path, options).await;
        probe.in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }

    async fn get_ranges(
        &self,
        path: &lance_io::storage::Path,
        ranges: &[std::ops::Range<u64>],
    ) -> lance_io::storage::Result<Vec<bytes::Bytes>> {
        self.inner.get_ranges(path, ranges).await
    }

    fn delete_stream(
        &self,
        paths: futures::stream::BoxStream<
            'static,
            lance_io::storage::Result<lance_io::storage::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::Path>>
    {
        self.inner.delete_stream(paths)
    }

    fn list(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&lance_io::storage::Path>,
        offset: &lance_io::storage::Path,
    ) -> futures::stream::BoxStream<'static, lance_io::storage::Result<lance_io::storage::ObjectMeta>>
    {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&lance_io::storage::Path>,
    ) -> lance_io::storage::Result<lance_io::storage::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn list_paginated(
        &self,
        prefix: Option<&str>,
        options: lance_io::storage::PaginatedListOptions,
    ) -> lance_io::storage::Result<lance_io::storage::PaginatedListResult> {
        self.inner.list_paginated(prefix, options).await
    }

    async fn copy_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        options: lance_io::storage::CopyOptions,
    ) -> lance_io::storage::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &lance_io::storage::Path,
        to: &lance_io::storage::Path,
        options: lance_io::storage::RenameOptions,
    ) -> lance_io::storage::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

/// Checking a coverage record makes one HEAD per index file, a bounded number
/// at a time, and still refuses a file changed since the build.
#[tokio::test]
async fn test_coverage_record_file_checks_are_bounded() {
    use arrow_array::StringArray;
    use lance_index::scalar::InvertedIndexParams;

    const ROWS: i32 = 2000;
    let test_dir = TempStrDir::default();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("text", DataType::Utf8, false),
    ]));
    // Unique tokens per row, so a small memory limit spills many partitions.
    let text = (0..ROWS).map(|id| {
        (0..64)
            .map(|word| format!("t{id}w{word}"))
            .collect::<Vec<_>>()
            .join(" ")
    });
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from_iter_values(0..ROWS)),
            Arc::new(StringArray::from_iter_values(text)),
        ],
    )
    .unwrap();
    let reader = RecordBatchIterator::new([Ok(batch)], schema);
    let probe = Arc::new(IndexHeadProbe::default());
    let mut dataset = Dataset::write(reader, &test_dir, None)
        .await
        .unwrap()
        .with_backend_wrappers([Arc::new(IndexHeadProbeWrapper(probe.clone()))
            as Arc<dyn lance_io::storage::BackendWrapper>]);
    let params = InvertedIndexParams::default()
        .num_workers(1)
        .memory_limit_mb(1);
    let segment = dataset
        .create_index_builder(&["text"], IndexType::Inverted, &params)
        .name("fts".into())
        .execute_uncommitted()
        .await
        .unwrap();
    let files = segment
        .files
        .iter()
        .flatten()
        .filter(|file| file.path != STAGED_COVERAGE_FILE)
        .collect::<Vec<_>>();
    assert!(
        files.len() > receipt::FILE_IDENTITY_CONCURRENCY,
        "{files:?}"
    );

    let (record, snapshot) = read_staged_coverage_record(&dataset, &segment)
        .await
        .unwrap()
        .unwrap();
    probe.take();
    let validated = receipt::validate_staged_coverage_record(
        &dataset,
        &segment,
        &record,
        snapshot.clone(),
        None,
        None,
    )
    .await
    .unwrap();
    assert!(validated.is_some());
    let (heads, peak) = probe.take();
    assert_eq!(heads, files.len());
    assert!(
        peak > 1 && peak <= receipt::FILE_IDENTITY_CONCURRENCY,
        "peak {peak}"
    );

    let changed = dataset
        .indices_dir()
        .join(segment.uuid.to_string())
        .join(files[0].path.as_str());
    dataset
        .table_state
        .storage
        .put(&changed, b"changed".as_slice())
        .await
        .unwrap();
    let after_change =
        receipt::validate_staged_coverage_record(&dataset, &segment, &record, snapshot, None, None)
            .await;
    assert!(!matches!(after_change, Ok(Some(_))));
}

const RQ_TEST_DIM: i32 = 16;

/// The tables a distributed IVF_RQ build is merged on.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RqTable {
    Plain,
    StableRowIds,
    /// A deferred compaction rewrote every fragment into fragment 5, leaving a
    /// reuse index behind, and an append then added fragment 6.
    LegacyFragmentReuse,
    /// A tagged reuse index records fragments 3 and 4 rewritten into 10 and 11.
    TaggedFragmentReuse,
}

impl RqTable {
    fn shard_fragments(self) -> Vec<u32> {
        match self {
            Self::LegacyFragmentReuse => vec![5],
            _ => vec![0, 1, 2],
        }
    }
}

/// Distributed IVF_RQ shards over `groups`, staged on one snapshot of a
/// table of five 80-row fragments.
async fn staged_rq_shards(
    uri: &str,
    table: RqTable,
    groups: &[Vec<u32>],
    num_bits: u8,
) -> (Dataset, Vec<IndexMetadata>) {
    use lance_arrow::FixedSizeListArrayExt;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::bq::{RQBuildParams, RQRotationType};
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_linalg::distance::MetricType;
    use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
    use prost::Message;

    use crate::index::frag_reuse_reader::tests::{install, persist_fixture, prepare_partition};
    use crate::index::vector::VectorIndexParams;

    let mut dataset =
        write_fragmented_vector_dataset_with(uri, RQ_TEST_DIM, table == RqTable::StableRowIds)
            .await;
    if table == RqTable::LegacyFragmentReuse {
        // An index, so the deferred compaction writes a reuse record.
        dataset
            .create_index(
                &["id"],
                IndexType::BTree,
                None,
                &ScalarIndexParams::default(),
                false,
            )
            .await
            .unwrap();
        let options = CompactionOptions {
            target_rows_per_fragment: 1_000,
            defer_index_remap: true,
            ..Default::default()
        };
        compact_files(&mut dataset, options, None).await.unwrap();
        append_vector_rows(dataset, 1).await;
        dataset = Dataset::open(uri).await.unwrap();
    } else if table == RqTable::TaggedFragmentReuse {
        let (transition, rewritten) = prepare_partition(&dataset, &[3, 4], 10).await;
        let live = dataset
            .fragments()
            .iter()
            .take(3)
            .cloned()
            .chain(rewritten)
            .collect();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        };
        install(&mut dataset, content.encode_to_vec(), live, false).await;
        let stored = load_all_indices(&dataset).await.unwrap();
        persist_fixture(&mut dataset, stored.as_ref().clone()).await;
    }
    let centroids = (0..RQ_TEST_DIM)
        .map(|value| value as f32)
        .chain((0..RQ_TEST_DIM).map(|value| value as f32 + 3000.0))
        .collect::<arrow_array::Float32Array>();
    let centroids = Arc::new(
        arrow_array::FixedSizeListArray::try_new_from_values(centroids, RQ_TEST_DIM).unwrap(),
    );
    let mut rq = RQBuildParams::with_rotation_type(num_bits, RQRotationType::Fast);
    rq.rotation = Some(
        RabitQuantizer::new::<Float32Type>(num_bits, RQ_TEST_DIM)
            .metadata_ref()
            .clone(),
    );
    let params = VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        IvfBuildParams::try_with_centroids(2, centroids).unwrap(),
        rq,
    );
    let mut staged = Vec::with_capacity(groups.len());
    for group in groups {
        let shard = dataset
            .create_index_builder(&["vector"], IndexType::Vector, &params)
            .name("vector_idx".into())
            .fragments(group.clone())
            .execute_uncommitted()
            .await
            .unwrap();
        assert!(stores_row_major_rq_codes(&dataset, &shard).await);
        staged.push(shard);
    }
    (dataset, staged)
}

async fn stores_row_major_rq_codes(dataset: &Dataset, segment: &IndexMetadata) -> bool {
    let aux_path = dataset
        .indices_dir()
        .join(segment.uuid.to_string())
        .join(lance_index::INDEX_AUXILIARY_FILE_NAME);
    lance_index::vector::distributed::index_merger::rq_shard_stores_row_major_codes(
        &dataset.table_state.storage,
        &aux_path,
        0,
    )
    .await
    .unwrap()
}

async fn append_vector_rows(mut dataset: Dataset, appends: i32) {
    use lance_arrow::FixedSizeListArrayExt;

    for append in 0..appends {
        let values = (0..RQ_TEST_DIM).map(|value| (value + append) as f32);
        let vectors = arrow_array::FixedSizeListArray::try_new_from_values(
            values.collect::<arrow_array::Float32Array>(),
            RQ_TEST_DIM,
        )
        .unwrap();
        let schema = Arc::new(arrow_schema::Schema::from(dataset.schema()));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![10_000 + append])),
                Arc::new(vectors),
            ],
        )
        .unwrap();
        dataset
            .append(RecordBatchIterator::new([Ok(batch)], schema), None)
            .await
            .unwrap();
    }
}

fn history_reads(dataset: &Dataset) -> usize {
    dataset
        .table_state
        .storage
        .io_stats_incremental()
        .requests
        .into_iter()
        .filter(|request| {
            request.method.starts_with("list") || request.path.as_ref().contains("_versions")
        })
        .count()
}

/// Packs a merged segment that still holds row-major codes into a new
/// segment, as a caller must before serving it.
async fn pack_if_row_major(dataset: &Dataset, mut segment: IndexMetadata) -> IndexMetadata {
    use crate::index::DatasetIndexInternalExt;
    use lance_core::utils::row_addr_remap::RowAddrRemap;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::scalar::RowAddrTranslator;

    if !stores_row_major_rq_codes(dataset, &segment).await {
        return segment;
    }
    let index = dataset
        .open_vector_index_from_metadata("vector", &segment, &NoOpMetricsCollector)
        .await
        .unwrap();
    segment.uuid = Uuid::new_v4();
    let identity = RowAddrTranslator::sync(RowAddrRemap::empty());
    let files = crate::index::vector::ivf::remap_index_file_v3_with_budget(
        dataset,
        &segment.uuid,
        index,
        &identity,
        "vector".to_string(),
        None,
        None,
    )
    .await
    .unwrap();
    segment.files = Some(files);
    segment
}

/// The live fragments the committed `vector_idx` covers.
async fn live_coverage(dataset: &Dataset) -> RoaringBitmap {
    let index = &dataset.load_indices_by_name("vector_idx").await.unwrap()[0];
    index.fragment_bitmap.as_ref().unwrap() & dataset.fragment_bitmap().as_ref()
}

async fn vector_of(dataset: &Dataset, id: i32) -> arrow_array::ArrayRef {
    use arrow_array::cast::AsArray;

    let batch = dataset
        .scan()
        .filter(&format!("id = {id}"))
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    batch["vector"].as_fixed_size_list().value(0)
}

/// The ids nearest to `query`, found by the index alone if `indexed_only`.
async fn nearest_ids(
    dataset: &Dataset,
    query: &dyn arrow_array::Array,
    indexed_only: bool,
) -> Vec<i32> {
    let mut scan = dataset.scan();
    scan.nearest("vector", query, 3).unwrap().nprobes(2);
    if indexed_only {
        scan.fast_search();
    }
    let batch = scan.try_into_batch().await.unwrap();
    arrow_array::cast::AsArray::as_primitive::<Int32Type>(&batch["id"])
        .values()
        .to_vec()
}

/// A distributed IVF_RQ build, from one shard or several and merged on its
/// build snapshot or a later one, is recorded against the merge snapshot.
/// After many appends its commit check reads no table history, and it
/// commits while another writer keeps appending.
#[rstest::rstest]
#[case::one_shard(vec![vec![0, 1, 2]], 1, 0)]
#[case::one_shard_5_bits(vec![vec![0, 1, 2]], 5, 0)]
#[case::two_shards(vec![vec![0, 1], vec![2]], 1, 0)]
#[case::one_shard_merged_later(vec![vec![0, 1, 2]], 1, 3)]
#[tokio::test]
async fn test_a_merged_rq_build_commits_without_reading_history(
    #[case] groups: Vec<Vec<u32>>,
    #[case] num_bits: u8,
    #[case] appends_before_merge: i32,
) {
    let test_dir = TempStrDir::default();
    let (built, staged) = staged_rq_shards(&test_dir, RqTable::Plain, &groups, num_bits).await;
    append_vector_rows(built, appends_before_merge).await;
    let mut read = Dataset::open(&test_dir).await.unwrap();
    let merged = read.merge_existing_index_segments(staged).await.unwrap();
    let (record, _) = read_staged_coverage_record(&read, &merged)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(record.snapshot_version, read.manifest.version);
    let segment = pack_if_row_major(&read, merged).await;

    append_vector_rows(Dataset::open(&test_dir).await.unwrap(), 20).await;
    let latest = Dataset::open(&test_dir).await.unwrap();
    latest.table_state.storage.io_stats_incremental();
    let unverified = unverified_coverage_at_commit(
        &latest,
        &segment,
        Some(&read),
        Some(read.manifest.version),
        &[],
        None,
    )
    .await
    .unwrap();
    assert!(unverified.is_empty(), "{unverified:?}");
    assert_eq!(history_reads(&latest), 0);

    let writer = tokio::spawn(append_vector_rows(
        Dataset::open(&test_dir).await.unwrap(),
        10,
    ));
    read.commit_existing_index_segments("vector_idx", "vector", vec![segment])
        .await
        .unwrap();
    writer.await.unwrap();
    let latest = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(
        live_coverage(&latest).await,
        RoaringBitmap::from_iter([0, 1, 2])
    );
}

/// A row moved by an update and a deleted fragment, between the build and a
/// later merge or between the merge and the commit, are neither claimed nor
/// served stale, while the index still finds a retained row.
#[rstest::rstest]
#[case::before_merge(RqTable::Plain, true)]
#[case::before_merge_stable_row_ids(RqTable::StableRowIds, true)]
#[case::before_commit(RqTable::Plain, false)]
#[tokio::test]
async fn test_a_merged_rq_build_commits_the_same_coverage(
    #[case] table: RqTable,
    #[case] changes_before_merge: bool,
) {
    let test_dir = TempStrDir::default();
    let (built, staged) = staged_rq_shards(&test_dir, table, &[vec![0, 1, 2]], 1).await;
    let moved = vector_of(&built, 0).await;
    let change = || async {
        let dataset = Arc::new(Dataset::open(&test_dir).await.unwrap());
        let mut updated = UpdateBuilder::new(dataset)
            .update_where("id = 0")
            .unwrap()
            .set("id", "100000")
            .unwrap()
            .build()
            .unwrap()
            .execute()
            .await
            .unwrap()
            .new_dataset;
        // Fragment 2 holds ids 160..240.
        Arc::make_mut(&mut updated)
            .delete("id >= 160 AND id < 240")
            .await
            .unwrap();
    };
    if changes_before_merge {
        change().await;
    }
    let mut read = Dataset::open(&test_dir).await.unwrap();
    let merged = read.merge_existing_index_segments(staged).await.unwrap();
    if !changes_before_merge {
        change().await;
    }
    read.commit_existing_index_segments("vector_idx", "vector", vec![merged])
        .await
        .unwrap();

    let latest = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(
        live_coverage(&latest).await,
        RoaringBitmap::from_iter([0, 1])
    );
    let ids = nearest_ids(&latest, moved.as_ref(), false).await;
    assert_eq!(ids[0], 100000, "{ids:?}");
    assert!(!ids.contains(&0), "{ids:?}");
    let retained = vector_of(&latest, 5).await;
    assert_eq!(nearest_ids(&latest, retained.as_ref(), true).await[0], 5);
}

/// A lone shard merges into a new packed segment that commits with a record
/// and that the index alone searches, whether the remapper packs it (a
/// plain table) or the merger does (stable row ids or fragment reuse). The
/// remapper's output has the layout it writes for committed segments:
/// centroids and empty partitions in the root, codes in the auxiliary file
/// with their own pages per partition, and partition byte statistics.
#[rstest::rstest]
#[case::plain(RqTable::Plain)]
#[case::stable_row_ids(RqTable::StableRowIds)]
#[case::legacy_fragment_reuse(RqTable::LegacyFragmentReuse)]
#[case::tagged_fragment_reuse(RqTable::TaggedFragmentReuse)]
#[tokio::test]
async fn test_a_lone_rq_shard_merges_into_a_packed_segment(#[case] table: RqTable) {
    use crate::index::IndexScanStatisticsOptions;
    use crate::index::loading::DatasetIndexInternalExt;
    use crate::index::vector::ivf::v2::IVFIndex;
    use lance_index::metrics::NoOpMetricsCollector;
    use lance_index::vector::VectorIndex;
    use lance_index::vector::bq::builder::RabitQuantizer;
    use lance_index::vector::flat::index::FlatIndex;

    let test_dir = TempStrDir::default();
    let fragments = table.shard_fragments();
    let (mut dataset, staged) =
        staged_rq_shards(&test_dir, table, std::slice::from_ref(&fragments), 1).await;
    let shard = staged[0].uuid;
    let merged = dataset.merge_existing_index_segments(staged).await.unwrap();
    assert_ne!(merged.uuid, shard);
    assert!(!stores_row_major_rq_codes(&dataset, &merged).await);
    let record = read_staged_coverage_record(&dataset, &merged)
        .await
        .unwrap();
    assert!(record.is_some());
    dataset
        .commit_existing_index_segments("vector_idx", "vector", vec![merged.clone()])
        .await
        .unwrap();

    let latest = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(
        live_coverage(&latest).await,
        RoaringBitmap::from_iter(fragments)
    );
    let retained = vector_of(&latest, 5).await;
    assert_eq!(nearest_ids(&latest, retained.as_ref(), true).await[0], 5);
    if table != RqTable::Plain {
        return;
    }

    let index = latest
        .open_vector_index_from_metadata("vector", &merged, &NoOpMetricsCollector)
        .await
        .unwrap();
    let index = index
        .as_any()
        .downcast_ref::<IVFIndex<FlatIndex, RabitQuantizer>>()
        .unwrap();
    assert!(index.ivf_model().centroids.is_some());
    assert!(index.ivf_model().lengths.iter().all(|length| *length == 0));
    let storage = index.storage();
    assert!(storage.ivf().centroids.is_none());
    let filled_partitions = storage.ivf().lengths.iter().filter(|l| **l > 0).count();
    assert!(filled_partitions > 1);
    let code_pages = storage.reader().metadata().column_infos[0].page_infos.len();
    assert!(code_pages >= filled_partitions);
    let options = IndexScanStatisticsOptions::default()
        .with_segment_stats(true)
        .with_partition_bytes(true);
    let stats = latest
        .index_scan_statistics("vector_idx", options)
        .await
        .unwrap();
    assert!(
        stats.segments[0]
            .ivf
            .as_ref()
            .unwrap()
            .partition_bytes
            .is_some()
    );
}

/// A one-fragment table and a segment over fragment 0 of `column`, built on
/// its current version, with no coverage record.
async fn segment_without_record(uri: &str, column: &str) -> (Dataset, IndexMetadata) {
    let dataset = Dataset::write(id_vector_rows(), uri, None).await.unwrap();
    let field_id = dataset.schema().field(column).unwrap().id;
    let segment =
        write_vector_segment_metadata(&dataset, "idx", field_id, Uuid::new_v4(), [0], b"x").await;
    (dataset, segment)
}

/// Ten rows, one fragment, of the table [`segment_without_record`] writes.
fn id_vector_rows() -> impl arrow_array::RecordBatchReader + Send + 'static {
    gen_batch()
        .col("id", array::step::<Int32Type>())
        .col("vector", array::rand_vec::<Float32Type>(8.into()))
        .into_reader_rows(
            lance_datagen::RowCount::from(10),
            lance_datagen::BatchCount::from(1),
        )
}

async fn commit_config_changes(dataset: &mut Dataset, key: &str, commits: usize) {
    for i in 0..commits {
        dataset
            .update_config([(key, i.to_string().as_str())])
            .await
            .unwrap();
    }
}

/// The commit hook of a CreateIndex publishing `segment` read at `read`,
/// prepared as the commit loop prepares it before the first attempt.
async fn prepared_hook(
    read: &Dataset,
    segment: &IndexMetadata,
    walks: CoverageWalks,
) -> LanceCommitHook {
    let hook = LanceCommitHook::new(read.session.clone())
        .with_read_dataset(None, Some(read.manifest.version))
        .with_coverage_walks(walks);
    let transaction = TransactionBuilder::new(
        read.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![segment.clone()],
            removed_indices: vec![],
        },
    )
    .build();
    hook.prepare_new_segments(&read.table_view().to_table(), &transaction)
        .await;
    hook
}

/// `future`'s output and the table versions coverage walks compared in it.
async fn with_walked_versions<T>(future: impl std::future::Future<Output = T>) -> (T, usize) {
    WALKED_VERSIONS
        .scope(std::cell::Cell::new(0), async {
            let output = future.await;
            (output, WALKED_VERSIONS.with(std::cell::Cell::get))
        })
        .await
}

/// A segment without a coverage record is checked against the history up to
/// the latest version once, before the first attempt. Each attempt then
/// reads only the versions committed since the previous one.
#[rstest::rstest]
#[case::built_on_the_read_snapshot(0)]
#[case::built_before_the_read_snapshot(30)]
#[tokio::test]
async fn test_an_index_commit_reads_each_version_once(#[case] before_read: usize) {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before_read", before_read).await;
    let read = Dataset::open(&test_dir).await.unwrap();

    let (hook, walked) = with_walked_versions(Box::pin(prepared_hook(
        &read,
        &segment,
        CoverageWalks::default(),
    )))
    .await;
    assert_eq!(walked, before_read);
    for _attempt in 0..3 {
        commit_config_changes(&mut writer, "concurrent", 10).await;
        let current = Dataset::open(&test_dir).await.unwrap();
        let (unverified, walked) = with_walked_versions(Box::pin(hook.unverified_coverage(
            &current,
            &segment,
            Some(read.manifest.version),
        )))
        .await;
        assert!(unverified.unwrap().is_empty());
        assert_eq!(walked, 10);
    }
}

/// A change to the indexed data is found whether it was committed before
/// the first attempt or between attempts, and withholds the coverage on every
/// later attempt.
#[rstest::rstest]
#[case::before_the_first_attempt(true)]
#[case::between_attempts(false)]
#[tokio::test]
async fn test_a_resumed_coverage_walk_refuses_a_change(#[case] before_first_attempt: bool) {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "id").await;
    let field_id = writer.schema().field("id").unwrap().id;
    commit_config_changes(&mut writer, "before_read", 2).await;
    let read = Dataset::open(&test_dir).await.unwrap();
    if before_first_attempt {
        writer =
            commit_single_int32_overlay(writer, 0, 1, field_id, 999, "overlay_id_999.lance").await;
    }
    let hook = prepared_hook(&read, &segment, CoverageWalks::default()).await;
    let current = Dataset::open(&test_dir).await.unwrap();
    let first = hook
        .unverified_coverage(&current, &segment, Some(read.manifest.version))
        .await
        .unwrap();
    assert_eq!(first.is_empty(), !before_first_attempt);
    if !before_first_attempt {
        writer =
            commit_single_int32_overlay(writer, 0, 1, field_id, 999, "overlay_id_999.lance").await;
    }
    for _attempt in 0..2 {
        commit_config_changes(&mut writer, "concurrent", 2).await;
        let current = Dataset::open(&test_dir).await.unwrap();
        assert_eq!(
            hook.unverified_coverage(&current, &segment, Some(read.manifest.version))
                .await
                .unwrap(),
            RoaringBitmap::from_iter([0])
        );
    }
}

/// A commit that decides again on a newer version, as a pinned decision
/// round does, continues the walk of the round before.
#[tokio::test]
async fn test_a_later_commit_round_continues_the_coverage_walk() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before_read", 30).await;
    let walks = CoverageWalks::default();
    let first_round = Dataset::open(&test_dir).await.unwrap();
    let (_, walked) = with_walked_versions(Box::pin(prepared_hook(
        &first_round,
        &segment,
        walks.clone(),
    )))
    .await;
    assert_eq!(walked, 30);

    commit_config_changes(&mut writer, "concurrent", 10).await;
    let second_round = Dataset::open(&test_dir).await.unwrap();
    let (hook, walked) =
        with_walked_versions(Box::pin(prepared_hook(&second_round, &segment, walks))).await;
    assert_eq!(walked, 10);
    assert!(
        hook.unverified_coverage(&second_round, &segment, None)
            .await
            .unwrap()
            .is_empty()
    );
}

/// The table versions the walks of `walks` keep, counted once per allocation.
fn retained_walk_snapshots(walks: &CoverageWalks) -> usize {
    let state = walks.0.lock().unwrap();
    state
        .walks
        .values()
        .filter_map(|walk| walk.last.as_ref().map(Arc::as_ptr))
        .collect::<HashSet<_>>()
        .len()
}

/// The walks of a commit with many segments keep one table version between
/// attempts, not one per segment: each holds a lookup of every fragment.
#[tokio::test]
async fn test_coverage_walks_of_many_segments_share_the_table_version() {
    const FRAGMENTS: u64 = 128;
    const SEGMENTS: u32 = 16;
    let test_dir = TempStrDir::default();
    let (mut writer, template) = segment_without_record(&test_dir, "vector").await;
    let built = writer.clone();
    // Fragment metadata only: the walk compares manifests, never reads data.
    let with_fragments = |dataset: &Dataset| {
        let mut manifest = dataset.manifest.as_ref().clone();
        let fragment = manifest.fragments[0].clone();
        manifest.fragments = Arc::new(
            (0..FRAGMENTS)
                .map(|id| Fragment {
                    id,
                    ..fragment.clone()
                })
                .collect(),
        );
        dataset.with_manifest_view(Arc::new(manifest))
    };
    let built = with_fragments(&built);
    let walks = CoverageWalks::default();
    for _attempt in 0..2 {
        commit_config_changes(&mut writer, "concurrent", 1).await;
        let current = with_fragments(&writer);
        for id in 0..SEGMENTS {
            let segment = IndexMetadata {
                uuid: Uuid::from_u128(u128::from(id)),
                fragment_bitmap: Some(RoaringBitmap::from_iter([id])),
                ..template.clone()
            };
            let unverified = unverified_coverage_at_commit(
                &current,
                &segment,
                Some(&built),
                None,
                &[],
                Some(&walks),
            )
            .await
            .unwrap();
            assert!(unverified.is_empty());
        }
        assert_eq!(retained_walk_snapshots(&walks), 1);
    }
}

/// A version removed after the walk stopped breaks the chain a resumed walk
/// compares, so the coverage it verified is withheld, as a walk from the
/// build would withhold it.
#[tokio::test]
async fn test_a_resumed_coverage_walk_withholds_coverage_across_a_removed_version() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before_read", 2).await;
    let read = Dataset::open(&test_dir).await.unwrap();
    let hook = prepared_hook(&read, &segment, CoverageWalks::default()).await;
    commit_config_changes(&mut writer, "concurrent", 3).await;
    let policy = CleanupPolicyBuilder::default()
        .versions(vec![read.manifest.version + 2])
        .unwrap()
        .build();
    writer.cleanup_with_policy(policy).await.unwrap();

    let current = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(
        hook.unverified_coverage(&current, &segment, Some(read.manifest.version))
            .await
            .unwrap(),
        RoaringBitmap::from_iter([0])
    );
}

/// A walk continues only for coverage within what it walked. A fragment the
/// earlier walk did not cover has history it never compared.
#[tokio::test]
async fn test_a_coverage_walk_starts_again_for_coverage_it_did_not_walk() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "id").await;
    let field_id = writer.schema().field("id").unwrap().id;
    writer.append(id_vector_rows(), None).await.unwrap();
    let segment = IndexMetadata {
        dataset_version: writer.manifest.version,
        ..segment
    };
    writer = commit_single_int32_overlay(writer, 1, 1, field_id, 999, "overlay_id_999.lance").await;
    let walks = CoverageWalks::default();
    let current = Dataset::open(&test_dir).await.unwrap();
    let unverified =
        unverified_coverage_at_commit(&current, &segment, None, None, &[], Some(&walks))
            .await
            .unwrap();
    assert!(unverified.is_empty());

    // Fragment 1 joins the coverage after the walk, followed by an append.
    writer.append(id_vector_rows(), None).await.unwrap();
    let wider = IndexMetadata {
        fragment_bitmap: Some(RoaringBitmap::from_iter([0, 1])),
        ..segment
    };
    let unverified = unverified_coverage_at_commit(&writer, &wider, None, None, &[], Some(&walks))
        .await
        .unwrap();
    assert_eq!(unverified, RoaringBitmap::from_iter([1]));
}

/// A walk continues only for a segment with the same inputs: one that
/// indexes another field has to compare the history for that field.
#[tokio::test]
async fn test_a_coverage_walk_starts_again_for_other_indexed_fields() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    let field_id = writer.schema().field("id").unwrap().id;
    writer = commit_single_int32_overlay(writer, 0, 1, field_id, 999, "overlay_id_999.lance").await;
    let walks = CoverageWalks::default();
    let unverified =
        unverified_coverage_at_commit(&writer, &segment, None, None, &[], Some(&walks))
            .await
            .unwrap();
    assert!(unverified.is_empty());

    commit_config_changes(&mut writer, "concurrent", 1).await;
    let on_id = IndexMetadata {
        fields: vec![field_id],
        ..segment
    };
    let unverified = unverified_coverage_at_commit(&writer, &on_id, None, None, &[], Some(&walks))
        .await
        .unwrap();
    assert_eq!(unverified, RoaringBitmap::from_iter([0]));
}

#[tokio::test]
async fn test_a_coverage_walk_rechecks_a_new_build_receipt() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    let built = writer.clone();
    writer.append(id_vector_rows(), None).await.unwrap();
    let wider = IndexMetadata {
        fragment_bitmap: Some(RoaringBitmap::from_iter([0, 1])),
        ..segment.clone()
    };
    let walks = CoverageWalks::default();
    // Without a receipt this could be a merge stamped with the oldest input version.
    let unverified = unverified_staged_coverage(&writer, &wider, Some(&walks))
        .await
        .unwrap();
    assert!(unverified.is_empty());

    // A direct build receipt rules out the later append, even on a retry.
    record_built_coverage(&built, &segment).await.unwrap();
    let unverified = unverified_staged_coverage(&writer, &wider, Some(&walks))
        .await
        .unwrap();
    assert_eq!(unverified, RoaringBitmap::from_iter([1]));
}

/// A walk that went past a version cannot answer for it.
#[tokio::test]
async fn test_a_coverage_walk_past_a_version_does_not_answer_for_it() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before", 2).await;
    let older = Dataset::open(&test_dir).await.unwrap();
    commit_config_changes(&mut writer, "after", 2).await;
    let walks = CoverageWalks::default();
    for dataset in [&writer, &older] {
        let unverified =
            unverified_coverage_at_commit(dataset, &segment, None, None, &[], Some(&walks))
                .await
                .unwrap();
        assert!(unverified.is_empty());
    }
}

/// A table whose commit handler lands `commits` versions before each of the
/// first `attempts` commit attempts, opened at `dataset`'s version.
async fn with_concurrent_writer(dataset: &Dataset, attempts: usize, commits: usize) -> Dataset {
    let writer = Dataset::open(dataset.uri()).await.unwrap();
    crate::dataset::builder::DatasetBuilder::from_uri(dataset.uri())
        .with_commit_handler(Arc::new(
            crate::index::tests::support::ConcurrentWriter::new(writer, attempts, commits),
        ))
        .with_version(dataset.manifest.version)
        .load()
        .await
        .unwrap()
}

/// Versions a commit of a segment built at `built` compares when it reads
/// each version once: all of them up to its own, which it does not.
fn each_version_once(committed: &Dataset, built: u64) -> usize {
    (committed.manifest.version - 1 - built) as usize
}

/// A CreateIndex built before the version it read, whose first attempts lose
/// to concurrent commits, compares each version once.
#[tokio::test]
async fn test_a_create_index_commit_reads_each_version_once() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before_read", 30).await;
    let dataset = with_concurrent_writer(&writer, 2, 10).await;
    let transaction = TransactionBuilder::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![segment.clone()],
            removed_indices: vec![],
        },
    )
    .build();

    let (committed, walked) = with_walked_versions(Box::pin(
        crate::dataset::CommitBuilder::new(Arc::new(dataset)).execute(transaction),
    ))
    .await;
    let committed = committed.unwrap();
    assert_eq!(
        walked,
        each_version_once(&committed, segment.dataset_version)
    );
}

/// Committing existing segments decides again on the newer version after a
/// lost attempt, and still compares each version once across its decisions
/// and attempts.
#[tokio::test]
async fn test_committing_existing_segments_reads_each_version_once() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "vector").await;
    commit_config_changes(&mut writer, "before_read", 30).await;
    let mut dataset = with_concurrent_writer(&writer, 2, 10).await;

    let (committed, walked) = with_walked_versions(Box::pin(
        dataset.commit_existing_index_segments("idx", "vector", vec![segment.clone()]),
    ))
    .await;
    committed.unwrap();
    assert_eq!(walked, each_version_once(&dataset, segment.dataset_version));
}

/// A commit that loses coverage to a change after its read version checks
/// whether the segment was valid at that version without walking the
/// history again.
#[tokio::test]
async fn test_a_lost_coverage_proof_is_classified_without_another_walk() {
    let test_dir = TempStrDir::default();
    let (mut writer, segment) = segment_without_record(&test_dir, "id").await;
    let field_id = writer.schema().field("id").unwrap().id;
    commit_config_changes(&mut writer, "before_read", 30).await;
    let read = Dataset::open(&test_dir).await.unwrap();
    commit_single_int32_overlay(writer, 0, 1, field_id, 999, "overlay_id_999.lance").await;
    let transaction = TransactionBuilder::new(
        read.manifest.version,
        Operation::CreateIndex {
            new_indices: vec![segment.clone()],
            removed_indices: vec![],
        },
    )
    .build();

    let (error, walked) = with_walked_versions(Box::pin(
        crate::dataset::CommitBuilder::new(Arc::new(read.clone())).execute(transaction),
    ))
    .await;
    let error = error.unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error:?}"
    );
    let latest = Dataset::open(&test_dir).await.unwrap();
    assert_eq!(
        walked,
        (latest.manifest.version - segment.dataset_version) as usize
    );
}
