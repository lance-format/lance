// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow_array::types::{Float32Type, Int64Type, UInt64Type};
use arrow_array::{Float32Array, RecordBatch, cast::AsArray};
use clap::ValueEnum;
use futures::TryStreamExt;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::optimize::compact_files;
use lance::dataset::rowids::get_row_id_index;
use lance::dataset::{Dataset, ProjectionRequest, scanner::Scanner};
use lance::index::{DatasetIndexExt, DatasetIndexInternalExt};
use lance_core::ROW_ID;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::scalar::inverted::query::{MatchQuery, Operator};
use roaring::RoaringBitmap;
use serde_json::{Value, json};

use super::Result;
use super::fixture::{
    self, DIM, Snapshot, TEXT_SHAPES, cluster, payload, term_counts, vector_value,
};

const K: usize = 10;
const SLICE_ROWS: i64 = 64;

struct Timer(Instant);

impl Timer {
    fn start() -> Result<Self> {
        // Linux clear_refs=5 resets the process RSS high-water mark. The V1
        // cgroup peak remains intact and covers the separate setup/drain work.
        #[cfg(target_os = "linux")]
        std::fs::write("/proc/self/clear_refs", "5")?;
        Ok(Self(Instant::now()))
    }

    fn finish(self) -> Result<(u64, Option<u64>)> {
        let elapsed_ns = self.0.elapsed().as_nanos() as u64;
        #[cfg(target_os = "linux")]
        let peak = {
            let status = std::fs::read_to_string("/proc/self/status")?;
            let kib: u64 = status
                .lines()
                .find_map(|line| line.strip_prefix("VmHWM:"))
                .and_then(|value| value.split_whitespace().next())
                .ok_or("process RSS high-water mark unavailable")?
                .parse()?;
            Some(kib * 1024)
        };
        #[cfg(not(target_os = "linux"))]
        let peak = None;
        Ok((elapsed_ns, peak))
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum Operation {
    Scan,
    ScanRowId,
    Limit,
    Scalar,
    Take,
    AfterAppendTake,
    AfterAppendIndex,
    Append,
    Update,
    Compact,
    Vector,
    Fts,
    FtsAnd,
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub operation: Operation,
    pub batch_size: usize,
    pub selectivity: i64,
    pub nprobes: usize,
    pub refine: Option<u32>,
}

impl Shape {
    fn is_write(self) -> bool {
        matches!(
            self.operation,
            Operation::Append | Operation::Update | Operation::Compact
        )
    }

    fn after_append(self) -> bool {
        matches!(
            self.operation,
            Operation::AfterAppendTake | Operation::AfterAppendIndex
        )
    }

    fn uses_take(self) -> bool {
        matches!(self.operation, Operation::Take | Operation::AfterAppendTake)
    }

    fn upper_bound(self, snapshot: &Snapshot) -> i64 {
        if matches!(self.operation, Operation::Scalar) {
            snapshot.rows * self.selectivity / 100
        } else {
            snapshot.rows
        }
    }

    fn scanner(self, dataset: &Dataset, snapshot: &Snapshot) -> Result<Scanner> {
        let mut scan = dataset.scan();
        match self.operation {
            Operation::ScanRowId => {
                scan.project(&["id", "value"])?.with_row_id();
            }
            Operation::Limit => {
                scan.project(&["id", "value"])?
                    .limit(Some(SLICE_ROWS), Some(snapshot.live_rows() * 7 / 8))?;
            }
            Operation::Scalar => {
                scan.project(&["id", "value"])?
                    .filter(&format!("id < {}", self.upper_bound(snapshot)))?;
            }
            Operation::Vector => {
                let query = Float32Array::from_iter_values(
                    (0..DIM).map(|dim| vector_value(query_key(), dim)),
                );
                scan.project(&["id", "payload"])?
                    .nearest("vector", &query, K)?
                    .nprobes(self.nprobes);
                if let Some(refine) = self.refine {
                    scan.refine(refine);
                }
                if self.selectivity != 100 {
                    scan.filter(&format!("bucket < {}", self.selectivity))?
                        .prefilter(true);
                }
            }
            Operation::Fts | Operation::FtsAnd => {
                let (terms, operator) = match self.operation {
                    Operation::Fts => ("alpha", Operator::Or),
                    _ => ("alpha beta", Operator::And),
                };
                let query = MatchQuery::new(terms.to_string()).with_operator(operator);
                scan.project(&["id", "text", "payload"])?
                    .full_text_search(FullTextSearchQuery::new_query(query.into()))?
                    .limit(Some(K as i64), None)?;
                if self.selectivity != 100 {
                    scan.filter(&format!("bucket < {}", self.selectivity))?
                        .prefilter(true);
                }
            }
            _ => {
                scan.project(&["id", "value"])?;
            }
        }
        Ok(scan)
    }
}

pub async fn open(path: &Path, version: u64) -> Result<Dataset> {
    Ok(
        DatasetBuilder::from_uri(path.to_str().expect("UTF-8 dataset path"))
            .with_version(version)
            .load()
            .await?,
    )
}

async fn resolve_takes(
    dataset: &Dataset,
    snapshot: &Snapshot,
    count: usize,
) -> Result<Vec<(i64, u64)>> {
    let mut targets = Vec::with_capacity(count);
    assert!(count > 0 && count <= snapshot.live_rows() as usize);
    // Even spread across fragments, reversed to cover non-monotonic request order.
    let live_per_hundred = 100 - snapshot.deleted_percent;
    for index in (0..count).rev() {
        let ordinal = index as i64 * snapshot.live_rows() / count as i64;
        let id = ordinal / live_per_hundred * 100
            + snapshot.deleted_percent
            + ordinal % live_per_hundred;
        targets.push(id);
    }
    let mut wanted: BTreeMap<i64, Option<u64>> = targets.iter().map(|id| (*id, None)).collect();
    let mut scan = dataset.scan();
    scan.project(&["id"])?.with_row_id();
    let mut stream = scan.try_into_stream().await?;
    while let Some(batch) = stream.try_next().await? {
        let keys = batch["id"].as_primitive::<Int64Type>();
        let ids = batch[ROW_ID].as_primitive::<UInt64Type>();
        for (&key, &row_id) in keys.values().iter().zip(ids.values()) {
            if let Some(target) = wanted.get_mut(&key) {
                assert!(
                    target.replace(row_id).is_none(),
                    "duplicate application id {key}"
                );
            }
        }
    }
    Ok(targets
        .into_iter()
        .map(|key| (key, wanted[&key].expect("live key has a native row id")))
        .collect())
}

fn validate_rows(batch: &RecordBatch, snapshot: &Snapshot, upper: i64, check_ids: bool) {
    let ids = batch["id"].as_primitive::<Int64Type>();
    let vals = batch["value"].as_primitive::<Int64Type>();
    let mut seen = RoaringBitmap::new();
    let expected = (upper / 100) * (100 - snapshot.deleted_percent)
        + (upper % 100 - snapshot.deleted_percent).max(0);
    assert_eq!(ids.len(), expected as usize);
    for (index, (&id, &value)) in ids.values().iter().zip(vals.values()).enumerate() {
        assert!(snapshot.is_live(id) && id < upper);
        assert_eq!(snapshot.value(id), value);
        assert!(seen.insert(id.try_into().expect("benchmark uses at most u32::MAX rows")));
        if check_ids && snapshot.stable_ids {
            assert_eq!(
                batch[ROW_ID].as_primitive::<UInt64Type>().value(index),
                id as u64
            );
        }
    }
}

fn validate_take(batch: &RecordBatch, snapshot: &Snapshot, targets: &[(i64, u64)]) {
    let ids = batch["id"].as_primitive::<Int64Type>();
    let values = batch["value"].as_primitive::<Int64Type>();
    assert_eq!(ids.len(), targets.len());
    for (i, &(key, _)) in targets.iter().enumerate() {
        assert_eq!(ids.value(i), key);
        assert_eq!(values.value(i), snapshot.value(key));
    }
}

fn query_key() -> i64 {
    253
}

fn ground_truth(snapshot: &Snapshot, selectivity: i64) -> HashSet<i64> {
    let query = (0..DIM)
        .map(|dim| vector_value(query_key(), dim))
        .collect::<Vec<_>>();
    let mut nearest = Vec::<(i64, f32)>::with_capacity(K + 1);
    for id in (0..snapshot.rows).filter(|&id| snapshot.is_live(id) && id % 100 < selectivity) {
        // Other centroids are separated by at least 15 in dimension zero.
        // Points in the query cluster have squared distance at most DIM.
        if cluster(id) != cluster(query_key()) {
            continue;
        }
        let distance = query
            .iter()
            .enumerate()
            .map(|(dim, &value)| (value - vector_value(id, dim)).powi(2))
            .sum();
        nearest.push((id, distance));
        nearest.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        nearest.truncate(K);
    }
    assert_eq!(nearest.len(), K);
    nearest.into_iter().map(|(id, _)| id).collect()
}

struct FtsOracle {
    scores: [f32; TEXT_SHAPES as usize],
    cutoff: f32,
    ordered_ids: Option<Vec<i64>>,
}

fn expected_bm25(
    snapshot: &Snapshot,
    selectivity: i64,
    require_both: bool,
    check_exact_order: bool,
) -> FtsOracle {
    // The generated corpus repeats every lcm(100, TEXT_SHAPES) rows. The scalar
    // filter constrains candidates only, so the corpus counts all live docs.
    const PERIOD: i64 = 1200;
    let mut corpus = [0_u64; TEXT_SHAPES as usize];
    let mut candidates = [0_u64; TEXT_SHAPES as usize];
    for id in 0..PERIOD.min(snapshot.rows) {
        if snapshot.is_live(id) {
            let repetitions = (snapshot.rows - 1 - id) / PERIOD + 1;
            corpus[(id % TEXT_SHAPES) as usize] += repetitions as u64;
            if id % 100 < selectivity {
                candidates[(id % TEXT_SHAPES) as usize] += repetitions as u64;
            }
        }
    }
    let mut tokens = 0_u64;
    let mut df_a = 0_u64;
    let mut df_b = 0_u64;
    let docs = corpus.iter().sum::<u64>();
    for (shape, &count) in corpus.iter().enumerate() {
        let (alpha, beta, filler) = term_counts(shape as i64);
        tokens += (alpha + beta + filler) as u64 * count;
        df_a += u64::from(alpha > 0) * count;
        df_b += u64::from(beta > 0) * count;
    }
    let idf = |df: u64| ((docs as f32 - df as f32 + 0.5) / (df as f32 + 0.5)).ln_1p();
    let scores = std::array::from_fn(|shape| {
        let (alpha, beta, filler) = term_counts(shape as i64);
        if alpha == 0 || (require_both && beta == 0) {
            return 0.0;
        }
        let length = (alpha + beta + filler) as f32;
        let norm = 1.2 * (0.25 + 0.75 * length / (tokens as f32 / docs as f32));
        let contribution = |tf: usize, df: u64| idf(df) * (2.2 * tf as f32 / (tf as f32 + norm));
        contribution(alpha, df_a)
            + if require_both {
                contribution(beta, df_b)
            } else {
                0.0
            }
    });
    let mut ranked = (0..scores.len()).collect::<Vec<_>>();
    ranked.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut remaining = K as u64;
    for shape in ranked {
        if candidates[shape] >= remaining {
            let cutoff = scores[shape];
            assert!(cutoff > 0.0);
            let ordered_ids = check_exact_order.then(|| {
                // In this indexed fixture the insertion order gives stable ID
                // equal to application ID. The first K periods contain the K
                // lowest IDs of every eligible score and filter residue.
                let mut ids: Vec<_> = (0..snapshot.rows.min(PERIOD * K as i64))
                    .filter(|&id| {
                        snapshot.is_live(id)
                            && id % 100 < selectivity
                            && scores[(id % TEXT_SHAPES) as usize] >= cutoff
                    })
                    .collect();
                ids.sort_unstable_by(|&a, &b| {
                    scores[(b % TEXT_SHAPES) as usize]
                        .total_cmp(&scores[(a % TEXT_SHAPES) as usize])
                        .then(a.cmp(&b))
                });
                assert!(ids.len() >= K);
                ids.truncate(K);
                ids
            });
            return FtsOracle {
                scores,
                cutoff,
                ordered_ids,
            };
        }
        remaining -= candidates[shape];
    }
    panic!("too few eligible FTS matches");
}

pub struct Workload {
    snapshot: Snapshot,
    shape: Shape,
    path: PathBuf,
    hot: Option<Dataset>,
    targets: Vec<(i64, u64)>,
    take_ids: Vec<u64>,
    exact: HashSet<i64>,
    bm25: Option<FtsOracle>,
    seed: Option<Dataset>,
    plan: Option<String>,
    index_segments: Vec<Value>,
}

impl Workload {
    pub async fn new(
        path: PathBuf,
        snapshot: Snapshot,
        shape: Shape,
        hot: bool,
        reuse_snapshot: bool,
    ) -> Result<Self> {
        let mut observed = open(&path, snapshot.version).await?;
        assert_eq!(observed.manifest.uses_stable_row_ids(), snapshot.stable_ids);
        assert_eq!(observed.get_fragments().len(), snapshot.fragments);
        assert_eq!(fixture::manifest_bytes(&observed), snapshot.manifest_bytes);
        assert_eq!(
            fixture::inline_id_bytes(&observed),
            snapshot.inline_id_bytes
        );

        // Use separate sessions for setup/verification and measured queries.
        let targets = if shape.uses_take() {
            resolve_takes(&observed, &snapshot, shape.batch_size).await?
        } else {
            Vec::new()
        };
        let take_ids = targets.iter().map(|&(_, native)| native).collect();
        let exact = if matches!(shape.operation, Operation::Vector) {
            ground_truth(&snapshot, shape.selectivity)
        } else {
            HashSet::new()
        };
        let bm25 = if matches!(shape.operation, Operation::Fts | Operation::FtsAnd) {
            let check_exact_order =
                snapshot.stable_ids && observed.unindexed_fragments("texts").await?.is_empty();
            Some(expected_bm25(
                &snapshot,
                shape.selectivity,
                matches!(shape.operation, Operation::FtsAnd),
                check_exact_order,
            ))
        } else {
            None
        };
        let query = !shape.is_write() && !shape.after_append() && !shape.uses_take();
        let plan = if query {
            Some(
                shape
                    .scanner(&observed, &snapshot)?
                    .explain_plan(false)
                    .await?,
            )
        } else {
            None
        };
        let mut index_segments = Vec::new();
        for index in observed.load_indices().await?.iter() {
            index_segments.push(json!({
                "name": index.metadata.name, "version": index.metadata.index_version,
                "row_address_domain": index.metadata.results_are_row_addrs(),
                "covered_fragments": index.derived_coverage.fragment_bitmap().as_ref().map(RoaringBitmap::len),
            }));
        }
        let hot = if hot && !shape.is_write() && !shape.after_append() {
            Some(open(&path, snapshot.version).await?)
        } else {
            None
        };
        let seed = if shape.is_write() || shape.after_append() {
            assert!(!reuse_snapshot, "writes require a disposable copy");
            // Writes against checked-out historical snapshots must first make
            // the selected state current, outside the operation timer.
            observed.restore().await?;
            Some(open(&path, observed.version().version).await?)
        } else {
            None
        };
        Ok(Self {
            snapshot,
            shape,
            path,
            hot,
            targets,
            take_ids,
            exact,
            bm25,
            seed,
            plan,
            index_segments,
        })
    }

    pub fn status(&self) -> Value {
        json!({
            "stable_ids": self.snapshot.stable_ids,
            "version": self.snapshot.version,
            "manifest_bytes": self.snapshot.manifest_bytes,
            "inline_id_bytes": self.snapshot.inline_id_bytes,
            "fragments": self.snapshot.fragments,
            "plan": self.plan,
            "index_segments": self.index_segments,
        })
    }

    pub async fn run(&mut self) -> Result<Value> {
        if self.shape.is_write() {
            return self.run_write().await;
        }
        if self.shape.after_append() {
            return self.run_after_append().await;
        }

        let started = Timer::start()?;
        let opened;
        let dataset = match &self.hot {
            Some(dataset) => dataset,
            None => {
                opened = open(&self.path, self.snapshot.version).await?;
                &opened
            }
        };
        let open_ns = started.0.elapsed().as_nanos() as u64;
        let batch = if self.shape.uses_take() {
            self.take(dataset).await?
        } else {
            self.shape
                .scanner(dataset, &self.snapshot)?
                .try_into_batch()
                .await?
        };
        let (elapsed_ns, peak_rss_bytes) = started.finish()?;
        let recall = self.validate_read(&batch);
        let mut result = json!({"elapsed_ns": elapsed_ns, "open_ns": open_ns, "rows": batch.num_rows(),
                   "recall": recall, "operation_peak_rss_bytes": peak_rss_bytes});
        if let Some(oracle) = &self.bm25 {
            result["fts_top_k"] = json!(batch["id"].as_primitive::<Int64Type>().values().as_ref());
            result["fts_checked_exact_order"] = json!(oracle.ordered_ids.is_some());
        }
        Ok(result)
    }

    async fn take(&self, dataset: &Dataset) -> Result<RecordBatch> {
        let projection = ProjectionRequest::from_columns(["id", "value"], dataset.schema());
        Ok(dataset.take_rows(&self.take_ids, projection).await?)
    }

    fn validate_read(&self, batch: &RecordBatch) -> Option<f64> {
        let snapshot = &self.snapshot;
        match self.shape.operation {
            Operation::Take => validate_take(batch, snapshot, &self.targets),
            Operation::Limit => {
                let ids = batch["id"].as_primitive::<Int64Type>();
                let values = batch["value"].as_primitive::<Int64Type>();
                let live_per_hundred = 100 - snapshot.deleted_percent;
                assert_eq!(ids.len(), SLICE_ROWS as usize);
                for (i, (&id, &value)) in ids.values().iter().zip(values.values()).enumerate() {
                    let ordinal = snapshot.live_rows() * 7 / 8 + i as i64;
                    assert_eq!(
                        id,
                        ordinal / live_per_hundred * 100
                            + snapshot.deleted_percent
                            + ordinal % live_per_hundred
                    );
                    assert_eq!(value, snapshot.value(id));
                }
            }
            Operation::Vector | Operation::Fts | Operation::FtsAnd => {
                assert_eq!(batch.num_rows(), K);
                let ids = batch["id"].as_primitive::<Int64Type>();
                let values = batch["payload"].as_string::<i32>();
                let mut seen = BTreeSet::new();
                for (i, &id) in ids.values().iter().enumerate() {
                    assert!(
                        snapshot.is_live(id) && id % 100 < self.shape.selectivity,
                        "ineligible search response {id}"
                    );
                    assert!(seen.insert(id));
                    assert_eq!(values.value(i), payload(id));
                }
                if let Some(oracle) = &self.bm25 {
                    if let Some(expected_ids) = &oracle.ordered_ids {
                        assert_eq!(
                            ids.values().as_ref(),
                            expected_ids.as_slice(),
                            "FTS top-k order"
                        );
                    }
                    let scores_column = batch["_score"].as_primitive::<Float32Type>();
                    let mut previous = f32::INFINITY;
                    for (&id, &score) in ids.values().iter().zip(scores_column.values()) {
                        let expected = oracle.scores[(id % TEXT_SHAPES) as usize];
                        assert!(
                            (expected - score).abs() < 1e-5 && expected + 1e-5 >= oracle.cutoff,
                            "BM25 score {score} for {id}, expected {expected}, cutoff {}",
                            oracle.cutoff
                        );
                        assert!(score <= previous + 1e-6);
                        previous = score;
                    }
                } else {
                    let distances = batch["_distance"].as_primitive::<Float32Type>();
                    assert!(
                        distances
                            .values()
                            .windows(2)
                            .all(|pair| pair[0].is_finite() && pair[0] <= pair[1])
                    );
                    return Some(
                        seen.iter().filter(|id| self.exact.contains(*id)).count() as f64 / K as f64,
                    );
                }
            }
            _ => validate_rows(
                batch,
                snapshot,
                self.shape.upper_bound(snapshot),
                matches!(self.shape.operation, Operation::ScanRowId),
            ),
        }
        None
    }

    async fn run_write(&mut self) -> Result<Value> {
        let mut dataset = self.seed.take().expect("one write per disposable snapshot");
        let before = fixture::manifest_bytes(&dataset);
        let version = dataset.version().version;
        let mut after = self.snapshot.clone();
        let measured;
        let mut compaction = None;
        let rows = match self.shape.operation {
            Operation::Append => {
                let batches = fixture::prepare_append(&after, self.shape.batch_size)?;
                let started = Timer::start()?;
                dataset = fixture::write_append(dataset, &after, batches).await?;
                measured = started.finish()?;
                let added = (self.shape.batch_size * after.rows_per_fragment) as i64;
                assert_eq!(
                    after.deleted_percent, 0,
                    "append oracle uses a clean snapshot"
                );
                after.rows += added;
                added
            }
            Operation::Update => {
                let started = Timer::start()?;
                let (updated, count) = fixture::update(dataset).await?;
                measured = started.finish()?;
                assert_eq!(count, (after.rows / 100) as u64);
                after.updated = true;
                dataset = updated;
                count as i64
            }
            Operation::Compact => {
                let opts = fixture::compaction_options(&after);
                let index_before = dataset.load_indices_by_name("ids").await?;
                let defer = opts.defer_index_remap;
                let started = Timer::start()?;
                let metrics = compact_files(&mut dataset, opts, None).await?;
                measured = started.finish()?;
                assert!(
                    metrics.fragments_removed > 0 && metrics.fragments_added > 0,
                    "{metrics:?}"
                );
                let index_after = dataset.load_indices_by_name("ids").await?;
                assert_eq!(index_before.is_empty(), index_after.is_empty());
                if !index_after.is_empty() {
                    let upper = after.rows / 100;
                    let mut scan = dataset.scan();
                    scan.project(&["id", "value"])?
                        .filter(&format!("id < {upper}"))?;
                    let selected = scan.try_into_batch().await?;
                    validate_rows(&selected, &after, upper, false);
                }
                compaction = Some(json!({
                    "metrics": metrics,
                    "requested_deferred_remap": defer,
                    "before_index_uuids": index_before.iter().map(|i| i.metadata.uuid).collect::<Vec<_>>(),
                    "after_index_uuids": index_after.iter().map(|i| i.metadata.uuid).collect::<Vec<_>>(),
                }));
                after.live_rows()
            }
            _ => unreachable!(),
        };
        assert!(dataset.version().version > version);
        assert_eq!(dataset.manifest.uses_stable_row_ids(), after.stable_ids);
        let mut scan = dataset.scan();
        scan.project(&["id", "value"])?.with_row_id();
        let batch = scan.try_into_batch().await?;
        validate_rows(&batch, &after, after.rows, true);
        let (elapsed_ns, peak_rss_bytes) = measured;
        Ok(json!({
            "elapsed_ns": elapsed_ns, "rows": rows, "version": dataset.version().version,
            "operation_peak_rss_bytes": peak_rss_bytes,
            "compaction": compaction,
            "before_bytes": before, "manifest_bytes": fixture::manifest_bytes(&dataset),
            "inline_id_bytes": fixture::inline_id_bytes(&dataset), "fragments": dataset.get_fragments().len(),
        }))
    }

    async fn run_after_append(&mut self) -> Result<Value> {
        let before = self
            .seed
            .take()
            .expect("one append per disposable snapshot");
        let old_session = before.session();
        let old_version = before.version().version;
        let full_index = matches!(self.shape.operation, Operation::AfterAppendIndex);
        if full_index {
            assert!(self.snapshot.stable_ids);
            assert!(get_row_id_index(&before).await?.unwrap().get(10)?.is_some());
        } else {
            validate_take(&self.take(&before).await?, &self.snapshot, &self.targets);
        }
        let after = fixture::append(before, &self.snapshot, 1).await?;
        assert!(Arc::ptr_eq(&old_session, &after.session()));
        assert!(after.version().version > old_version);
        let started = Timer::start()?;
        let value = if full_index {
            let index = get_row_id_index(&after).await?.unwrap();
            let address = index
                .get(self.snapshot.rows as u64)?
                .expect("new row was indexed");
            let (elapsed_ns, peak_rss_bytes) = started.finish()?;
            assert_eq!(
                u64::from(address.fragment_id()),
                after.manifest.fragments.last().unwrap().id
            );
            assert_eq!(address.row_offset(), 0);
            json!({"elapsed_ns": elapsed_ns, "rows": 1, "operation_peak_rss_bytes": peak_rss_bytes})
        } else {
            let batch = self.take(&after).await?;
            let (elapsed_ns, peak_rss_bytes) = started.finish()?;
            validate_take(&batch, &self.snapshot, &self.targets);
            json!({"elapsed_ns": elapsed_ns, "rows": batch.num_rows(), "operation_peak_rss_bytes": peak_rss_bytes})
        };
        Ok(value)
    }
}
