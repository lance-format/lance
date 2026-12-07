// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{
    ArrayRef, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator,
};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::{CompactionOptions, compact_files};
use lance::dataset::{Dataset, UpdateBuilder, WriteDestination, WriteMode, WriteParams};
use lance::index::vector::VectorIndexParams;
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance_arrow::FixedSizeListArrayExt;
use lance_index::scalar::ScalarIndexParams;
use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::bq::storage::{RabitQuantizationMetadata, RabitQueryEstimator};
use lance_index::vector::bq::{RQBuildParams, RQRotationType};
use lance_index::vector::ivf::IvfBuildParams;
use lance_index::{IndexType, metrics::NoOpMetricsCollector};
use lance_linalg::distance::MetricType;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::Result;

pub const DIM: usize = 32;
pub const PARTITIONS: usize = 64;
pub const UPDATED_BUCKET: i64 = 90;
pub const PAYLOAD: &str = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub const TEXT_SHAPES: i64 = 24;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: u64,
    pub rows: i64,
    pub deleted_percent: i64,
    pub updated: bool,
    pub stable_ids: bool,
    pub rich: bool,
    pub fragments: usize,
    pub rows_per_fragment: usize,
    pub manifest_bytes: u64,
    pub inline_id_bytes: usize,
}

impl Snapshot {
    pub fn is_live(&self, id: i64) -> bool {
        (0..self.rows).contains(&id) && id % 100 >= self.deleted_percent
    }

    pub fn live_rows(&self) -> i64 {
        self.rows - self.rows / 100 * self.deleted_percent
    }

    pub fn value(&self, id: i64) -> i64 {
        3 * id + i64::from(self.updated && id % 100 == UPDATED_BUCKET)
    }
}

pub fn manifest_bytes(dataset: &Dataset) -> u64 {
    dataset
        .manifest_location()
        .size
        .expect("local manifest size")
}

pub fn inline_id_bytes(dataset: &Dataset) -> usize {
    dataset
        .manifest
        .fragments
        .iter()
        .filter_map(|fragment| match &fragment.row_id_meta {
            Some(lance_table::format::RowIdMeta::Inline(bytes)) => Some(bytes.len()),
            _ => None,
        })
        .sum()
}

pub fn compaction_options(snapshot: &Snapshot) -> CompactionOptions {
    CompactionOptions {
        target_rows_per_fragment: 2 * snapshot.rows_per_fragment,
        materialize_deletions: true,
        materialize_deletions_threshold: 0.0,
        ..Default::default()
    }
}

pub fn payload(id: i64) -> String {
    // Wide projection with a per-row prefix to detect wrong takes.
    format!("{id:012}{}", PAYLOAD.repeat(8))
}

pub fn term_counts(id: i64) -> (usize, usize, usize) {
    let shape = (id % TEXT_SHAPES) as usize;
    (shape % 4, shape / 4 % 3, 1 + shape / 12)
}

fn text(id: i64) -> String {
    let (alpha, beta, filler) = term_counts(id);
    let mut text = "alpha ".repeat(alpha);
    text.push_str(&"beta ".repeat(beta));
    text.push_str(&"zebra ".repeat(filler));
    text
}

pub fn cluster(id: i64) -> usize {
    id as usize / 100 % PARTITIONS
}

fn centroid(partition: usize, dim: usize) -> f32 {
    if dim == 0 {
        partition as f32 * 16.0
    } else {
        0.0
    }
}

pub fn vector_value(id: i64, dim: usize) -> f32 {
    let bits = (id as u64)
        .wrapping_add((dim as u64).wrapping_mul(0x9e3779b97f4a7c15))
        .wrapping_mul(0xbf58476d1ce4e5b9);
    centroid(cluster(id), dim) + ((bits ^ (bits >> 29)) & 0xffff) as f32 / 65536.0
}

fn schema(rich: bool) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("id", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
    ];
    if rich {
        fields.extend([
            Field::new("bucket", DataType::Int64, false),
            Field::new("text", DataType::Utf8, false),
            Field::new("payload", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    DIM as i32,
                ),
                false,
            ),
        ]);
    }
    Arc::new(Schema::new(fields))
}

fn batch(schema: Arc<Schema>, start: i64, rows: usize, rich: bool) -> RecordBatch {
    let ids = start..start + rows as i64;
    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(ids.clone())),
        Arc::new(Int64Array::from_iter_values(ids.clone().map(|id| id * 3))),
    ];
    if rich {
        let mut texts = StringBuilder::new();
        let mut payloads = StringBuilder::new();
        for id in ids.clone() {
            texts.append_value(text(id));
            payloads.append_value(payload(id));
        }
        columns.extend([
            Arc::new(Int64Array::from_iter_values(ids.clone().map(|id| id % 100))) as ArrayRef,
            Arc::new(texts.finish()),
            Arc::new(payloads.finish()),
            Arc::new(
                FixedSizeListArray::try_new_from_values(
                    Float32Array::from_iter_values(
                        ids.flat_map(|id| (0..DIM).map(move |dim| vector_value(id, dim))),
                    ),
                    DIM as i32,
                )
                .unwrap(),
            ),
        ]);
    }
    RecordBatch::try_new(schema, columns).unwrap()
}

fn reader(
    start: i64,
    fragments: usize,
    rows_per_fragment: usize,
    rich: bool,
) -> RecordBatchIterator<
    impl Iterator<Item = std::result::Result<RecordBatch, arrow_schema::ArrowError>>,
> {
    let schema = schema(rich);
    let batch_schema = schema.clone();
    let batches = (0..fragments).map(move |fragment| {
        Ok(batch(
            batch_schema.clone(),
            start + (fragment * rows_per_fragment) as i64,
            rows_per_fragment,
            rich,
        ))
    });
    RecordBatchIterator::new(batches, schema)
}

fn write_params(rows_per_fragment: usize, stable_ids: bool, mode: WriteMode) -> WriteParams {
    WriteParams {
        mode,
        max_rows_per_file: rows_per_fragment,
        max_rows_per_group: rows_per_fragment,
        enable_stable_row_ids: stable_ids,
        skip_auto_cleanup: true,
        ..Default::default()
    }
}

pub async fn append(dataset: Dataset, snapshot: &Snapshot, count: usize) -> Result<Dataset> {
    write_append(dataset, snapshot, prepare_append(snapshot, count)?).await
}

pub fn prepare_append(snapshot: &Snapshot, count: usize) -> Result<Vec<RecordBatch>> {
    Ok(reader(
        snapshot.rows,
        count,
        snapshot.rows_per_fragment,
        snapshot.rich,
    )
    .collect::<std::result::Result<_, _>>()?)
}

pub async fn write_append(
    dataset: Dataset,
    snapshot: &Snapshot,
    batches: Vec<RecordBatch>,
) -> Result<Dataset> {
    let reader = RecordBatchIterator::new(batches.into_iter().map(Ok), schema(snapshot.rich));
    let params = write_params(
        snapshot.rows_per_fragment,
        snapshot.stable_ids,
        WriteMode::Append,
    );
    Ok(Dataset::write(
        reader,
        WriteDestination::Dataset(Arc::new(dataset)),
        Some(params),
    )
    .await?)
}

pub async fn update(dataset: Dataset) -> Result<(Dataset, u64)> {
    let updated = UpdateBuilder::new(Arc::new(dataset))
        .update_where(&format!("id % 100 = {UPDATED_BUCKET}"))?
        .set("value", "value + 1")?
        .build()?
        .execute()
        .await?;
    Ok(((*updated.new_dataset).clone(), updated.rows_updated))
}

fn record(dataset: &Dataset, snapshot: &Snapshot, path: &Path, name: &str) -> Result<()> {
    let mut receipt = snapshot.clone();
    receipt.version = dataset.version().version;
    receipt.fragments = dataset.get_fragments().len();
    receipt.manifest_bytes = manifest_bytes(dataset);
    receipt.inline_id_bytes = inline_id_bytes(dataset);
    assert_eq!(dataset.manifest.uses_stable_row_ids(), receipt.stable_ids);
    std::fs::write(
        path.join(format!("{name}.json")),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    Ok(())
}

async fn make_table(path: &Path, snapshot: &Snapshot) -> Result<Dataset> {
    let uri = path.join("table");
    let uri = uri.to_str().expect("UTF-8 fixture path");
    let dataset = Dataset::write(
        reader(
            0,
            snapshot.fragments,
            snapshot.rows_per_fragment,
            snapshot.rich,
        ),
        uri,
        Some(write_params(
            snapshot.rows_per_fragment,
            snapshot.stable_ids,
            WriteMode::Create,
        )),
    )
    .await?;
    assert_eq!(dataset.get_fragments().len(), snapshot.fragments);
    record(&dataset, snapshot, path, "clean")?;
    Ok(dataset)
}

fn vector_params() -> Result<VectorIndexParams> {
    let centroids = FixedSizeListArray::try_new_from_values(
        Float32Array::from_iter_values(
            (0..PARTITIONS).flat_map(|p| (0..DIM).map(move |dim| centroid(p, dim))),
        ),
        DIM as i32,
    )?;
    let ivf = IvfBuildParams::try_with_centroids(PARTITIONS, Arc::new(centroids))?;
    let mut rq = RQBuildParams::with_rotation_type(5, RQRotationType::Fast);
    // Four rounds of 32 sign bits. Keep the same rotation across machines and
    // fixture builds, including builds made with different versions of rand.
    let rotation = RabitQuantizationMetadata {
        rotate_mat: None,
        rotate_mat_position: None,
        fast_rotation_signs: Some(vec![
            0xc0, 0x56, 0x0f, 0x45, 0xf2, 0x6a, 0x3a, 0x7c, 0xb5, 0x2b, 0x18, 0x89, 0x9e, 0xe6,
            0x34, 0xd7,
        ]),
        rotation_type: rq.rotation_type,
        code_dim: DIM as u32,
        num_bits: rq.num_bits,
        packed: false,
        query_estimator: RabitQueryEstimator::RawQuery,
    };
    rotation.validate_for_build()?;
    rq.rotation = Some(rotation);
    Ok(VectorIndexParams::with_ivf_rq_params(
        MetricType::L2,
        ivf,
        rq,
    ))
}

async fn index_search(dataset: &mut Dataset, vector: &VectorIndexParams) -> Result<()> {
    let fts = InvertedIndexParams::default()
        .base_tokenizer("simple".to_owned())
        .remove_stop_words(false);
    let groups = dataset
        .get_fragments()
        .iter()
        .map(|fragment| fragment.id() as u32)
        .collect::<Vec<_>>();
    let mut vectors = Vec::new();
    let mut texts = Vec::new();
    for fragments in groups.chunks(groups.len().div_ceil(2)) {
        vectors.push(
            dataset
                .create_index_builder(&["vector"], IndexType::IvfRq, vector)
                .name("vectors".into())
                .fragments(fragments.to_vec())
                .execute_uncommitted()
                .await?,
        );
        texts.push(
            dataset
                .create_index_builder(&["text"], IndexType::Inverted, &fts)
                .name("texts".into())
                .fragments(fragments.to_vec())
                .execute_uncommitted()
                .await?,
        );
    }
    dataset
        .commit_existing_index_segments("vectors", "vector", vectors)
        .await?;
    dataset
        .commit_existing_index_segments("texts", "text", texts)
        .await?;
    dataset
        .create_index(
            &["bucket"],
            IndexType::BTree,
            Some("buckets".into()),
            &ScalarIndexParams::default(),
            true,
        )
        .await?;
    Ok(())
}

async fn model_digests(path: &Path, version: u64) -> Result<Vec<(Vec<u32>, i32, String)>> {
    let reopened = DatasetBuilder::from_uri(path.join("table").to_str().unwrap())
        .with_version(version)
        .load()
        .await?;
    let mut digests = Vec::new();
    for segment in reopened.load_indices_by_name("vectors").await? {
        let index = reopened
            .open_vector_index("vector", &segment.metadata.uuid, &NoOpMetricsCollector)
            .await?;
        let quantizer: RabitQuantizer = index.quantizer().try_into()?;
        let metadata = quantizer.metadata_ref();
        let mut digest = Sha256::new();
        digest.update(
            metadata
                .fast_rotation_signs
                .as_ref()
                .expect("fast rotation signs"),
        );
        digest.update([metadata.num_bits]);
        for value in index
            .ivf_model()
            .centroids_array()
            .unwrap()
            .values()
            .as_primitive::<Float32Type>()
            .values()
        {
            digest.update(value.to_bits().to_le_bytes());
        }
        digests.push((
            segment
                .metadata
                .fragment_bitmap
                .as_ref()
                .unwrap()
                .iter()
                .collect(),
            segment.metadata.index_version,
            format!("{:x}", digest.finalize()),
        ));
    }
    digests.sort_unstable();
    assert_eq!(digests.len(), 2);
    Ok(digests)
}

pub async fn prepare(
    root: &Path,
    fragments: usize,
    rows_per_fragment: usize,
    rich: bool,
) -> Result<()> {
    assert!(fragments >= 2 && rows_per_fragment >= 100 && rows_per_fragment.is_multiple_of(100));
    let vector_params = rich.then(vector_params).transpose()?;
    let mut models = Vec::new();
    for (mode, stable_ids) in [("off", false), ("on", true)] {
        let path = root.join(mode);
        std::fs::create_dir_all(&path)?;
        println!("preparing {} ({mode})", path.display());
        let mut snapshot = Snapshot {
            version: 0,
            rows: (fragments * rows_per_fragment) as i64,
            deleted_percent: 0,
            updated: false,
            stable_ids,
            rich,
            fragments,
            rows_per_fragment,
            manifest_bytes: 0,
            inline_id_bytes: 0,
        };
        let mut dataset = make_table(&path, &snapshot).await?;
        snapshot.deleted_percent = 10;
        dataset.delete("id % 100 < 10").await?;
        record(&dataset, &snapshot, &path, "deleted")?;
        assert_eq!(dataset.count_rows(None).await? as i64, snapshot.live_rows());
        if let Some(params) = &vector_params {
            index_search(&mut dataset, params).await?;
            record(&dataset, &snapshot, &path, "indexed")?;
            models.push(model_digests(&path, dataset.version().version).await?);
            dataset = append(dataset, &snapshot, 1).await?;
            // Use the same deletion rule in the tail as in the indexed corpus.
            dataset.delete("id % 100 < 10").await?;
            snapshot.rows += rows_per_fragment as i64;
            record(&dataset, &snapshot, &path, "tail")?;
        } else {
            dataset.delete("id % 100 < 50").await?;
            snapshot.deleted_percent = 50;
            record(&dataset, &snapshot, &path, "half")?;
            // Recover the 10% snapshot for a separate update/compaction history.
            let deleted: Snapshot =
                serde_json::from_slice(&std::fs::read(path.join("deleted.json"))?)?;
            dataset = dataset.checkout_version(deleted.version).await?;
            dataset.restore().await?;
            snapshot.deleted_percent = 10;
            let (churn, changed) = update(dataset).await?;
            assert_eq!(changed, (snapshot.rows / 100) as u64);
            snapshot.updated = true;
            record(&churn, &snapshot, &path, "churn")?;
            dataset = churn;
            dataset
                .create_index(
                    &["id"],
                    IndexType::BTree,
                    Some("ids".into()),
                    &ScalarIndexParams::default(),
                    true,
                )
                .await?;
            record(&dataset, &snapshot, &path, "indexed")?;
            let metrics = compact_files(&mut dataset, compaction_options(&snapshot), None).await?;
            assert!(
                metrics.fragments_removed > 0,
                "compacted fixture must rewrite"
            );
            record(&dataset, &snapshot, &path, "compacted")?;
        }
    }
    if rich {
        assert_eq!(
            models[0], models[1],
            "persisted ANN models or index coverage differ"
        );
        std::fs::write(
            root.join("models.json"),
            serde_json::to_vec_pretty(&models)?,
        )?;
    }
    Ok(())
}
