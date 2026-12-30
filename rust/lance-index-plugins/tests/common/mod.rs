// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(dead_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int64Type};
use arrow_array::{
    ArrayRef, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use geoarrow_array::GeoArrowArray;
use geoarrow_array::builder::PointBuilder;
use geoarrow_schema::{Dimension, PointType};
use lance::Dataset;
use lance::dataset::builder::DatasetBuilder;
use lance::dataset::{
    MergeInsertBuilder, MergeInsertWriteMode, UpdateBuilder, WhenMatched, WhenNotMatched,
    WriteMode, WriteParams,
};
use lance::index::DatasetIndexExt;
use lance::index::plugin::IndexPluginRegistry;
use lance::session::Session;
use lance_index::optimize::OptimizeOptions;
use lance_index::scalar::FullTextSearchQuery;
use lance_index::{IndexParams, IndexType};
use lance_index_api::{
    BatchStream, BuildIndex, ColumnSegment, FilterPlan, FilterResult, Hints, IndexDescriptor,
    IndexPlugin, IndexSegment, IndexStorage, OpenContext, OrderedRequest, Predicate, QueryIndex,
    RankPlan, RankQuery, RankRequest, Result, SegmentMeta,
};
use lance_linalg::distance::DistanceType;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

pub const ROWS_PER_FRAGMENT: usize = 25;
pub const DIMENSION: usize = 32;

/// A plugin that counts the searches its segments run, so a test can tell that
/// Lance did not quietly answer some other way.
pub struct Counted {
    inner: Arc<dyn IndexPlugin>,
    searches: Arc<AtomicUsize>,
}

impl Counted {
    pub fn new(inner: impl IndexPlugin + 'static) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(inner),
            searches: Arc::default(),
        })
    }

    /// The number of searches since the last call.
    pub fn take_searches(&self) -> usize {
        self.searches.swap(0, Ordering::SeqCst)
    }

    fn query(&self) -> &dyn QueryIndex {
        self.inner.as_query().expect("the plugin answers queries")
    }
}

impl IndexStorage for Counted {
    fn descriptor(&self) -> IndexDescriptor {
        self.inner.descriptor()
    }
}

impl IndexPlugin for Counted {
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        Some(self)
    }

    fn as_build(&self) -> Option<&dyn BuildIndex> {
        self.inner.as_build()
    }
}

#[async_trait]
impl QueryIndex for Counted {
    fn functions(&self, segment: &SegmentMeta) -> Result<Vec<String>> {
        self.query().functions(segment)
    }

    fn plan_filter(
        &self,
        segment: &SegmentMeta,
        predicate: &Predicate,
    ) -> Result<Option<FilterPlan>> {
        self.query().plan_filter(segment, predicate)
    }

    fn plan_ordered(&self, segment: &SegmentMeta) -> Result<bool> {
        self.query().plan_ordered(segment)
    }

    fn plan_rank(
        &self,
        segments: &[ColumnSegment],
        query: &RankQuery,
        hints: &Hints,
    ) -> Result<Option<RankPlan>> {
        self.query().plan_rank(segments, query, hints)
    }

    async fn open(
        &self,
        segment: &SegmentMeta,
        context: OpenContext,
    ) -> Result<Arc<dyn IndexSegment>> {
        Ok(Arc::new(CountedSegment {
            inner: self.query().open(segment, context).await?,
            searches: self.searches.clone(),
        }))
    }

    async fn open_group(
        &self,
        segments: &[ColumnSegment],
        contexts: Vec<OpenContext>,
    ) -> Result<Arc<dyn IndexSegment>> {
        Ok(Arc::new(CountedSegment {
            inner: self.query().open_group(segments, contexts).await?,
            searches: self.searches.clone(),
        }))
    }
}

struct CountedSegment {
    inner: Arc<dyn IndexSegment>,
    searches: Arc<AtomicUsize>,
}

#[async_trait]
impl IndexSegment for CountedSegment {
    async fn filter(&self, query: Bytes) -> Result<FilterResult> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        self.inner.filter(query).await
    }

    async fn ordered(&self, request: OrderedRequest) -> Result<BatchStream> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        self.inner.ordered(request).await
    }

    async fn rank_state(&self, query: Bytes) -> Result<Bytes> {
        self.inner.rank_state(query).await
    }

    async fn rank(&self, request: RankRequest) -> Result<BatchStream> {
        self.searches.fetch_add(1, Ordering::SeqCst);
        self.inner.rank(request).await
    }
}

pub fn registry(plugin: Arc<dyn IndexPlugin>) -> Arc<IndexPluginRegistry> {
    Arc::new(
        IndexPluginRegistry::default()
            .with_plugin(plugin)
            .expect("one plugin cannot conflict"),
    )
}

/// Open the dataset with a fresh session that may only use `plugin`.
pub async fn open_with(uri: &str, plugin: Arc<dyn IndexPlugin>) -> Dataset {
    let session = Session::default().with_index_plugins(registry(plugin));
    DatasetBuilder::from_uri(uri)
        .with_session(Arc::new(session))
        .load()
        .await
        .unwrap()
}

/// Append `batch` in fragments of [`ROWS_PER_FRAGMENT`] rows, creating the
/// dataset if there is none.
pub async fn write(uri: &str, batch: RecordBatch, stable_row_ids: bool) -> Dataset {
    let params = WriteParams {
        mode: if std::path::Path::new(uri).join("_versions").exists() {
            WriteMode::Append
        } else {
            WriteMode::Create
        },
        max_rows_per_file: ROWS_PER_FRAGMENT,
        max_rows_per_group: ROWS_PER_FRAGMENT,
        enable_stable_row_ids: stable_row_ids,
        ..Default::default()
    };
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(params),
    )
    .await
    .unwrap()
}

/// A vector near one of eight centers.
pub fn vector(seed: u64) -> Vec<f32> {
    let mut center = SmallRng::seed_from_u64(1000 + seed % 8);
    let mut noise = SmallRng::seed_from_u64(seed);
    (0..DIMENSION)
        .map(|_| center.random_range(-1.0..1.0) + noise.random_range(-0.5..0.5))
        .collect()
}

/// A column for each index: `key` and its `text` for BTREE, `body` for FTS,
/// `geom` for RTREE and `vector` for IVF_RQ. All of them have nulls.
pub fn rows(ids: std::ops::Range<i64>) -> RecordBatch {
    let key = |id: i64| (id % 7 != 3).then_some(id * 37 % 50);
    let body = |id: i64| {
        let words = ["apple", "banana", "cherry", "date"];
        let mut body = vec![words[id as usize % 4]; 1 + id as usize % 3];
        body.push(words[id as usize * 7 % 3]);
        body.extend(std::iter::repeat_n("filler", id as usize % 9));
        (id % 13 != 6).then(|| body.join(" "))
    };
    let point_type = PointType::new(Dimension::XY, Default::default());
    let mut points = PointBuilder::new(point_type.clone());
    let mut vectors = FixedSizeListBuilder::new(Float32Builder::new(), DIMENSION as i32);
    for id in ids.clone() {
        let point =
            (id % 11 != 5).then(|| geo_types::point!(x: (id % 10) as f64, y: (id % 13) as f64));
        points.push_point(point.as_ref());
        vectors.values().append_slice(&vector(id as u64));
        vectors.append(id % 19 != 7);
    }
    let vectors = vectors.finish();
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("key", DataType::Int64, true),
        Field::new("text", DataType::Utf8, true),
        Field::new("body", DataType::Utf8, true),
        point_type.to_field("geom", true),
        Field::new(
            "vector",
            arrow_array::Array::data_type(&vectors).clone(),
            true,
        ),
    ]);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int64Array::from_iter_values(ids.clone())),
        Arc::new(ids.clone().map(key).collect::<Int64Array>()),
        Arc::new(
            ids.clone()
                .map(|id| key(id).map(|key| format!("k{key:02}")))
                .collect::<StringArray>(),
        ),
        Arc::new(ids.map(body).collect::<StringArray>()),
        points.finish().to_array_ref(),
        Arc::new(vectors),
    ];
    RecordBatch::try_new(Arc::new(schema), columns).unwrap()
}

/// Delete some rows and change others. A row that moves keeps its `id`.
pub async fn delete_and_update(mut dataset: Dataset) {
    dataset.delete("id % 10 = 4").await.unwrap();
    UpdateBuilder::new(Arc::new(dataset))
        .update_where("id % 17 = 0")
        .unwrap()
        .set("key", "key + 1")
        .unwrap()
        .set("text", "'moved'")
        .unwrap()
        .set("body", "'moved banana'")
        .unwrap()
        .build()
        .unwrap()
        .execute()
        .await
        .unwrap();
}

/// Give the rows named by `id` new values in some columns without moving them, then
/// index the new values in a second segment. The first keeps its old entries.
pub async fn rewrite_and_append(uri: &str, columns: RecordBatch) -> Dataset {
    let dataset = Arc::new(Dataset::open(uri).await.unwrap());
    let schema = columns.schema();
    let (dataset, _) = MergeInsertBuilder::try_new(dataset, vec!["id".to_string()])
        .unwrap()
        .when_matched(WhenMatched::UpdateAll)
        .when_not_matched(WhenNotMatched::DoNothing)
        .write_mode(MergeInsertWriteMode::RewriteColumns)
        .try_build()
        .unwrap()
        .execute_reader(RecordBatchIterator::new([Ok(columns)], schema))
        .await
        .unwrap();
    let mut dataset = Arc::unwrap_or_clone(dataset);
    dataset
        .optimize_indices(&OptimizeOptions::append())
        .await
        .unwrap();
    dataset
}

/// Indexed rows, then unindexed ones, with deletions and updates across both.
pub async fn table(
    uri: &str,
    column: &str,
    index_type: IndexType,
    params: &dyn IndexParams,
    stable_row_ids: bool,
) {
    let mut dataset = write(uri, rows(0..100), stable_row_ids).await;
    dataset
        .create_index(&[column], index_type, None, params, true)
        .await
        .unwrap();
    delete_and_update(write(uri, rows(100..150), stable_row_ids).await).await;
}

async fn matching(dataset: &Dataset, filter: &str, use_index: bool) -> Vec<i64> {
    let batch = dataset
        .scan()
        .filter(filter)
        .unwrap()
        .use_scalar_index(use_index)
        .project(&["id"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let mut ids = batch["id"].as_primitive::<Int64Type>().values().to_vec();
    ids.sort_unstable();
    ids
}

/// Check that `plugin` answers `filter` as a scan does, and return how many
/// searches that took.
pub async fn assert_filter(dataset: &Dataset, plugin: &Counted, filter: &str) -> usize {
    let expected = matching(dataset, filter, false).await;
    assert!(!expected.is_empty(), "{filter} selects nothing");
    assert_eq!(plugin.take_searches(), 0);
    assert_eq!(matching(dataset, filter, true).await, expected, "{filter}");
    let searches = plugin.take_searches();
    assert!(searches > 0, "{filter} did not use the plugin");
    searches
}

/// `id` and score, best first, with ties in order of `id`.
fn hits(batch: &RecordBatch, score: &str, ascending: bool) -> Vec<(i64, f32)> {
    let ids = batch["id"].as_primitive::<Int64Type>().values();
    let scores = batch[score].as_primitive::<Float32Type>().values();
    let mut hits: Vec<_> = ids.iter().copied().zip(scores.iter().copied()).collect();
    hits.sort_by(|(a_id, a), (b_id, b)| {
        let order = if ascending {
            a.total_cmp(b)
        } else {
            b.total_cmp(a)
        };
        order.then(a_id.cmp(b_id))
    });
    hits
}

pub fn assert_hits(actual: &[(i64, f32)], expected: &[(i64, f32)], context: &str) {
    let ids = |hits: &[(i64, f32)]| hits.iter().map(|(id, _)| *id).collect::<Vec<_>>();
    assert_eq!(ids(actual), ids(expected), "{context}");
    for ((id, actual), (_, expected)) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= 1e-5 * expected.abs().max(1.0),
            "{context}: row {id} scored {actual}, expected {expected}"
        );
    }
}

/// How to run a vector search.
#[derive(Clone, Copy)]
pub struct Search<'a> {
    pub metric: DistanceType,
    pub k: usize,
    pub filter: Option<&'a str>,
    pub refine: Option<u32>,
    pub effort: Option<f64>,
    pub use_index: bool,
}

impl Search<'_> {
    pub async fn run(&self, dataset: &Dataset, query: &[f32]) -> Vec<(i64, f32)> {
        let mut scan = dataset.scan();
        scan.nearest("vector", &Float32Array::from(query.to_vec()), self.k)
            .unwrap()
            .distance_metric(self.metric)
            .use_index(self.use_index)
            // Lance's sequential loop scores 1-bit codes slightly differently
            // from its parallel one, which is the one the plugin uses.
            .query_parallelism(2)
            .prefilter(true)
            .project(&["id"])
            .unwrap();
        if let Some(filter) = self.filter {
            scan.filter(filter).unwrap();
        }
        if let Some(refine) = self.refine {
            scan.refine(refine);
        }
        if let Some(effort) = self.effort {
            scan.search_effort(effort).unwrap();
        }
        hits(&scan.try_into_batch().await.unwrap(), "_distance", true)
    }

    /// The mean share of the true nearest rows that the index finds.
    pub async fn recall(&self, dataset: &Dataset) -> f32 {
        let mut found = 0;
        for seed in 0..5 {
            let query = vector(5000 + seed);
            let truth = Self {
                use_index: false,
                ..*self
            };
            let truth = truth.run(dataset, &query).await;
            assert_eq!(truth.len(), self.k);
            let actual = self.run(dataset, &query).await;
            found += truth
                .iter()
                .filter(|(id, _)| actual.iter().any(|(other, _)| other == id))
                .count();
        }
        found as f32 / (5 * self.k) as f32
    }
}

/// Every row that matches `terms`, with its BM25 score.
pub async fn match_all(
    dataset: &Dataset,
    terms: &str,
    filter: Option<&str>,
    limit: Option<i64>,
) -> Vec<(i64, f32)> {
    let query = FullTextSearchQuery::new(terms.to_string())
        .with_column("body".to_string())
        .unwrap();
    full_text(dataset, query, filter, limit).await
}

/// The ids and scores of the rows matching `query`, best first.
pub async fn full_text(
    dataset: &Dataset,
    query: FullTextSearchQuery,
    filter: Option<&str>,
    limit: Option<i64>,
) -> Vec<(i64, f32)> {
    let mut scan = dataset.scan();
    scan.full_text_search(query)
        .unwrap()
        .prefilter(true)
        .project(&["id"])
        .unwrap()
        .limit(limit, None)
        .unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
    }
    hits(&scan.try_into_batch().await.unwrap(), "_score", false)
}
