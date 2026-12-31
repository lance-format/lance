// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow_schema::DataType;
use async_recursion::async_recursion;
use datafusion::common::DFSchema;
use datafusion_expr::{Expr, ExprSchemable, Operator};
use futures::{StreamExt, TryStreamExt, future::BoxFuture, stream};
use lance_core::utils::address::RowAddress;
use lance_core::{Error, ROW_ADDR, Result};
use lance_datafusion::planner::Planner;
use lance_file::version::ConcreteFileVersion;
use lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::expression::{ScalarIndexExpr, ScalarIndexSearch, create_filter_plan};
use lance_io::scheduler::SchedulerConfig;
use lance_table::format::IndexMetadata;
use lance_table::format::overlay::staleness::{overlaid_fragments, overlay_affects_index};
use roaring::RoaringBitmap;
use tokio::sync::OnceCell;

use super::Dataset;
use super::index::IndexReadSchedulers;
use super::scanner::{ExprFilter, TakeOperation};
use crate::index::frag_reuse::{
    ScopedPruningIndices, SegmentRemappingPlan, resolve_query_segment_coverages_from_metadata,
    tagged_segment_coverages,
};
use crate::index::loading::{ScalarIndexInfo, load_all_indices};
use crate::index::scalar::{
    IndexDetails, fragment_pruning_has_file_size, open_scalar_index_for_pruning,
};
use crate::index::scalar_logical::OpenedScalarIndexCache;
use crate::index::{DatasetIndexExt, DatasetIndexInternalExt};

struct PruningIndices {
    listing: Arc<Vec<IndexMetadata>>,
    pruning: Vec<IndexMetadata>,
    info: ScalarIndexInfo,
    scoped: Option<ScopedPruningIndices>,
    opened_segments: Option<OpenedScalarIndexCache>,
}

pub struct CachedPruningIndices {
    all_columns_loaded: bool,
    columns: HashSet<String>,
    indices: PruningIndices,
}

enum PruningIndexSource<'a> {
    Lazy(&'a LazyPruningIndices<'a>),
    Loaded(&'a PruningIndices),
}

struct LazyPruningIndices<'a> {
    filter: &'a Expr,
    ignored_names: &'a HashSet<String>,
    loaded: OnceCell<PruningIndices>,
}

impl Dataset {
    /// Return the physical fragment IDs that may contain rows matching `filter`
    /// in this dataset snapshot.
    ///
    /// This reads index and dataset metadata without scanning data files. It
    /// retains fragments that lack usable index coverage or cannot be ruled out.
    /// Apply the same resolved predicate to the candidates using the same
    /// snapshot. Bind query-scoped values such as `now()` once before passing
    /// the predicate to this method and to any workers that will evaluate it.
    /// Equality and IN predicates on `_rowaddr` can also prune using physical
    /// fragment IDs without accessing an index.
    /// Segments that require row-level address translation retain their
    /// covered fragments for the worker to filter.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance::dataset::scanner::ExprFilter;
    /// # async fn example(dataset: &Dataset) -> Result<()> {
    /// let filter = ExprFilter::Sql("price > 100".into());
    /// let candidates = dataset.candidate_fragment_ids(filter).await?;
    /// for id in candidates {
    ///     // Schedule a scan of this fragment in the current dataset version.
    ///     let _ = id;
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub async fn candidate_fragment_ids(&self, filter: ExprFilter) -> Result<RoaringBitmap> {
        Ok(self
            .candidates_and_indices(filter, true, &HashSet::new())
            .await?
            .0)
    }

    // Split sizing can reuse the snapshot listing if pruning needed it.
    // Address-only filters still avoid loading indices altogether.
    pub(super) async fn candidates_and_indices(
        &self,
        filter: ExprFilter,
        use_scalar_index: bool,
        ignored_names: &HashSet<String>,
    ) -> Result<(RoaringBitmap, Option<Arc<Vec<IndexMetadata>>>)> {
        let schema = self.scan().filterable_schema()?;
        let expr = filter.to_datafusion_with_arrow(
            self.schema(),
            || Ok(schema.clone()),
            &HashMap::new(),
        )?;
        let df_schema = DFSchema::try_from(schema.clone())?;
        if expr.get_type(&df_schema)? != DataType::Boolean {
            return Err(Error::invalid_input(format!(
                "The filter {expr} does not return a boolean"
            )));
        }
        let all_fragments = self.load_fragment_bitmap().await?;
        if all_fragments.is_empty()
            || self.manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1
        {
            return Ok((all_fragments.into_owned(), None));
        }

        let expr = Planner::new(schema).optimize_expr(expr)?;
        let indices = LazyPruningIndices {
            filter: &expr,
            ignored_names,
            loaded: OnceCell::new(),
        };
        let candidates = self
            .evaluate_fragment_filter(
                &expr,
                use_scalar_index.then_some(PruningIndexSource::Lazy(&indices)),
                all_fragments.as_ref(),
            )
            .await?;
        Ok((candidates, indices.loaded.into_inner().map(|i| i.listing)))
    }

    pub(crate) async fn candidate_fragment_ids_for_expr_cached(
        &self,
        expr: &Expr,
        use_scalar_index: bool,
        ignored_names: &HashSet<String>,
        cache: &mut Option<CachedPruningIndices>,
        opened_segments: Option<&OpenedScalarIndexCache>,
    ) -> Result<RoaringBitmap> {
        let all_fragments = self.load_fragment_bitmap().await?;
        if all_fragments.is_empty()
            || self.manifest.data_storage_format.lance_file_format() == ConcreteFileVersion::V1
        {
            return Ok(all_fragments.into_owned());
        }

        let schema = self.scan().filterable_schema()?;
        let df_schema = DFSchema::try_from(schema.clone())?;
        if expr.get_type(&df_schema)? != DataType::Boolean {
            return Err(Error::invalid_input(format!(
                "The filter {expr} does not return a boolean"
            )));
        }
        let expr = Planner::new(schema).optimize_expr(expr.clone())?;

        let needs_scalar_indices = use_scalar_index
            && expr
                .column_refs()
                .iter()
                .any(|column| column.name != ROW_ADDR);
        if !needs_scalar_indices {
            return self
                .evaluate_fragment_filter(&expr, None, all_fragments.as_ref())
                .await;
        }

        let needed_columns: HashSet<String> = expr
            .column_refs()
            .into_iter()
            .map(|column| column.name.clone())
            .collect();
        let reuse_cache = cache.as_ref().is_some_and(|cached| {
            cached.all_columns_loaded || needed_columns.is_subset(&cached.columns)
        });
        if !reuse_cache {
            let shared_opened = opened_segments.cloned().or_else(|| {
                cache
                    .as_ref()
                    .and_then(|c| c.indices.opened_segments.clone())
            });
            let indices = self
                .fragment_pruning_index_info(&expr, ignored_names, shared_opened)
                .await?;
            *cache = Some(CachedPruningIndices {
                all_columns_loaded: ignored_names.is_empty(),
                columns: needed_columns,
                indices,
            });
        }
        let loaded = &cache
            .as_ref()
            .expect("pruning index cache populated above")
            .indices;
        self.evaluate_fragment_filter(
            &expr,
            Some(PruningIndexSource::Loaded(loaded)),
            all_fragments.as_ref(),
        )
        .await
    }

    async fn fragment_pruning_index_info(
        &self,
        filter: &Expr,
        ignored_names: &HashSet<String>,
        opened_segments: Option<OpenedScalarIndexCache>,
    ) -> Result<PruningIndices> {
        let scoped = ScopedPruningIndices::load(self, filter, ignored_names).await?;
        let indices = match &scoped {
            Some(scoped) => scoped.indices.clone(),
            None => self.load_indices().await?,
        };
        let pruning_indices: Vec<_> = indices
            .iter()
            .filter(|index| {
                index.fragment_bitmap.is_some()
                    && index.index_details.as_ref().is_some_and(|details| {
                        IndexDetails(details.clone())
                            .get_plugin()
                            .is_ok_and(|plugin| plugin.supports_fragment_pruning())
                    })
            })
            .cloned()
            .collect();
        let index_info = self
            .scalar_index_info_for_segments(&pruning_indices)
            .await?;
        Ok(PruningIndices {
            listing: indices,
            pruning: pruning_indices,
            info: index_info,
            scoped,
            opened_segments,
        })
    }

    // Boxed by hand: the lifetime bounds `#[async_recursion]` adds stop rustc from caching
    // the `Send` proof, which made this slow to compile. See `lance_derive::async_trait`.
    fn evaluate_fragment_filter<'a>(
        &'a self,
        expr: &'a Expr,
        indices: Option<PruningIndexSource<'a>>,
        all_fragments: &'a RoaringBitmap,
    ) -> BoxFuture<'a, Result<RoaringBitmap>> {
        Box::pin(self.evaluate_fragment_filter_impl(expr, indices, all_fragments))
    }

    async fn evaluate_fragment_filter_impl(
        &self,
        expr: &Expr,
        indices: Option<PruningIndexSource<'_>>,
        all_fragments: &RoaringBitmap,
    ) -> Result<RoaringBitmap> {
        let columns = expr.column_refs();
        if columns.iter().any(|column| column.name == ROW_ADDR) {
            // Keep address and scalar predicates in the same boolean tree so a
            // mixed OR can use the candidates from both sides.
            if let Expr::BinaryExpr(binary) = expr {
                match binary.op {
                    Operator::And => {
                        let left = self
                            .evaluate_fragment_filter(
                                &binary.left,
                                indices.as_ref().map(|src| match src {
                                    PruningIndexSource::Lazy(l) => PruningIndexSource::Lazy(l),
                                    PruningIndexSource::Loaded(l) => PruningIndexSource::Loaded(l),
                                }),
                                all_fragments,
                            )
                            .await?;
                        if left.is_empty() {
                            return Ok(left);
                        }
                        return Ok(left
                            & self
                                .evaluate_fragment_filter(&binary.right, indices, all_fragments)
                                .await?);
                    }
                    Operator::Or => {
                        let left = self
                            .evaluate_fragment_filter(
                                &binary.left,
                                indices.as_ref().map(|src| match src {
                                    PruningIndexSource::Lazy(l) => PruningIndexSource::Lazy(l),
                                    PruningIndexSource::Loaded(l) => PruningIndexSource::Loaded(l),
                                }),
                                all_fragments,
                            )
                            .await?;
                        if &left == all_fragments {
                            return Ok(left);
                        }
                        return Ok(left
                            | self
                                .evaluate_fragment_filter(&binary.right, indices, all_fragments)
                                .await?);
                    }
                    _ => {}
                }
            }
            if let Some((TakeOperation::RowAddrs(addresses), None)) =
                TakeOperation::try_from_expr(expr)
            {
                return Ok(addresses
                    .into_iter()
                    .map(|address| RowAddress::from(address).fragment_id())
                    .filter(|id| all_fragments.contains(*id))
                    .collect());
            }
            return Ok(all_fragments.clone());
        }

        let Some(indices) = indices else {
            return Ok(all_fragments.clone());
        };
        let indices = match indices {
            PruningIndexSource::Lazy(lazy) => {
                lazy.loaded
                    .get_or_try_init(|| {
                        self.fragment_pruning_index_info(lazy.filter, lazy.ignored_names, None)
                    })
                    .await?
            }
            PruningIndexSource::Loaded(loaded) => loaded,
        };
        let Some(query) = create_filter_plan(expr.clone(), &indices.info, true)?.index_query else {
            return Ok(all_fragments.clone());
        };
        self.evaluate_fragment_query(&query, indices, all_fragments)
            .await
    }

    #[async_recursion]
    async fn evaluate_fragment_query(
        &self,
        query: &ScalarIndexExpr,
        indices: &PruningIndices,
        all_fragments: &RoaringBitmap,
    ) -> Result<RoaringBitmap> {
        Ok(match query {
            ScalarIndexExpr::Query(search) => {
                self.fragment_candidates_for_search(search, indices, all_fragments)
                    .await?
            }
            ScalarIndexExpr::And(left, right) => {
                let left = self
                    .evaluate_fragment_query(left, indices, all_fragments)
                    .await?;
                if left.is_empty() {
                    return Ok(left);
                }
                left & self
                    .evaluate_fragment_query(right, indices, all_fragments)
                    .await?
            }
            ScalarIndexExpr::Or(left, right) => {
                let left = self
                    .evaluate_fragment_query(left, indices, all_fragments)
                    .await?;
                if &left == all_fragments {
                    return Ok(left);
                }
                left | self
                    .evaluate_fragment_query(right, indices, all_fragments)
                    .await?
            }
            // A fragment may contain both matching and nonmatching rows.
            ScalarIndexExpr::Not(_) => all_fragments.clone(),
        })
    }

    async fn fragment_candidates_for_search(
        &self,
        search: &ScalarIndexSearch,
        indices: &PruningIndices,
        all_fragments: &RoaringBitmap,
    ) -> Result<RoaringBitmap> {
        // Four in-flight segments overlap index I/O while bounding per-predicate work.
        const MAX_CONCURRENT_SEGMENT_READS: usize = 4;

        let segments: Vec<_> = indices
            .pruning
            .iter()
            .filter(|index| index.name == search.index_name)
            .collect();
        let fragments = self.load_all_fragments().await?;
        let overlaid = overlaid_fragments(&fragments);
        let mut unknown = RoaringBitmap::new();
        // Segment remapping must reuse this listing because a manifest without
        // an ETag can require a storage read on every metadata lookup.
        let full;
        let (stored, plan) = match &indices.scoped {
            Some(scoped) => (
                scoped.stored.as_slice(),
                scoped.tagged_plan(self, &segments).await?,
            ),
            None => {
                full = load_all_indices(self).await?;
                (full.as_slice(), None)
            }
        };
        let coverages = match plan {
            Some(plan) => tagged_segment_coverages(self, &segments, stored, plan).await?,
            None => resolve_query_segment_coverages_from_metadata(self, &segments, stored).await?,
        };
        let mut fresh_segments = Vec::with_capacity(segments.len());
        for (segment_idx, (segment, coverage)) in segments.iter().zip(coverages).enumerate() {
            let mut fresh_coverage = coverage & all_fragments;
            let fields = segment.dependency_fields();
            for (&id, fragment) in &overlaid {
                if fresh_coverage.contains(id)
                    && fragment.overlays.iter().any(|overlay| {
                        overlay_affects_index(
                            overlay,
                            &fields,
                            segment.dataset_version,
                            self.schema(),
                        )
                    })
                {
                    fresh_coverage.remove(id);
                    unknown.insert(id);
                }
            }
            if !fresh_coverage.is_empty() {
                fresh_segments.push((segment_idx, fresh_coverage));
            }
        }

        // Size probes and fragment-reuse reads run outside the range-read
        // scheduler. The lite queue also has no request-count limit.
        let schedulers = IndexReadSchedulers::default();
        let scheduler_override = SchedulerConfig::new(0).use_lite_scheduler;
        let table = self.table_view();
        let has_frag_reuse = stored
            .iter()
            .any(|index| index.name == FRAG_REUSE_INDEX_NAME);
        let shared = (fresh_segments.len() > 1
            && !has_frag_reuse
            && fresh_segments.iter().all(|(segment_idx, _)| {
                let segment = segments[*segment_idx];
                fragment_pruning_has_file_size(segment)
                    // An unresolved base must be opened in traversal order.
                    && table.resolved_storage(segment.base_id).is_some_and(|store| {
                        !scheduler_override.unwrap_or_else(|| store.prefers_lite_scheduler())
                    })
            }))
        .then_some(&schedulers);
        let segments = segments.as_slice();
        let opened_segments = &indices.opened_segments;
        let probe = |(segment_idx, coverage)| async move {
            let segment: &IndexMetadata = segments[segment_idx];
            let segment_plan = match plan {
                Some(plan) => Some(plan.segments.get(&segment.uuid).ok_or_else(|| {
                    Error::internal(format!(
                        "No tagged pruning plan for selected segment {}",
                        segment.uuid
                    ))
                })?),
                None => None,
            };
            // Never retain handles that may pin fragment-reuse or local-fragment remappers
            // whose decoded history is not accounted for in the plugin's DeepSizeOf budget.
            let can_cache = opened_segments.is_some()
                && segment.local_fragment_aliases.is_empty()
                && (!has_frag_reuse
                    || matches!(segment_plan, Some(SegmentRemappingPlan::Identity)));
            let cached = if can_cache {
                opened_segments
                    .as_ref()
                    .and_then(|cache| cache.get(&search.column, &segment.uuid))
            } else {
                None
            };
            let (index, was_cached) = match cached {
                Some(index) => (index, true),
                None => (
                    open_scalar_index_for_pruning(
                        self,
                        &search.column,
                        segment,
                        stored,
                        segment_plan,
                        shared,
                    )
                    .await?,
                    false,
                ),
            };
            let matches = index
                .candidate_fragment_ids(search.query.as_ref(), &NoOpMetricsCollector)
                .await?;
            if !was_cached
                && can_cache
                && matches.is_some()
                && let Some(cache) = opened_segments
            {
                cache.insert(search.column.clone(), segment.uuid, index);
            }
            Ok::<_, Error>((coverage, matches))
        };
        let mut covered = RoaringBitmap::new();
        let mut hits = RoaringBitmap::new();
        let mut merge = |(coverage, matches): (RoaringBitmap, Option<RoaringBitmap>)| {
            if let Some(matches) = matches {
                hits |= matches & &coverage;
                covered |= coverage;
            } else {
                unknown |= coverage;
            }
        };

        if shared.is_none() {
            for segment in fresh_segments {
                merge(probe(segment).await?);
            }
        } else {
            // Yield in segment order so the first error matches serial traversal.
            let mut results = stream::iter(fresh_segments.into_iter().map(probe))
                .buffered(MAX_CONCURRENT_SEGMENT_READS);
            while let Some(result) = results.try_next().await? {
                merge(result);
            }
        }
        Ok((all_fragments - &covered) | hits | unknown)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use arrow_array::{
        ArrayRef, Int32Array, RecordBatch, RecordBatchIterator, StructArray,
        TimestampMillisecondArray, UInt64Array, record_batch,
    };
    use arrow_schema::Field;
    use lance_core::utils::tempfile::TempStrDir;
    use lance_index::IndexType;
    use lance_index::scalar::bloomfilter::BLOOMFILTER_FILENAME;
    use lance_index::scalar::inverted::tokenizer::InvertedIndexParams;
    use lance_index::scalar::zonemap::ZONEMAP_INDEX_FILENAME;
    use lance_index::scalar::{BuiltinIndexType, ScalarIndexParams};
    use lance_io::storage::StorageParams;
    use lance_io::storage::{
        BackendWrapper, CopyOptions, Error as StorageError, GetOptions, GetResult, ListResult,
        MultipartUpload, ObjectMeta, PaginatedListOptions, PaginatedListResult, Path,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
        Result as StoreResult, StorageBackend,
    };
    use lance_io::utils::testing::{ProxyBackend, ProxyBackendPolicy, TestBackendWrapper};

    use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
    use lance_table::io::commit::ManifestNamingScheme;
    use lance_table::system_index::frag_reuse::FRAG_REUSE_DETAILS_FILE_NAME;
    use prost::Message;
    use rstest::rstest;
    use tokio::sync::watch;

    use super::*;
    use crate::dataset::WriteParams;
    use crate::dataset::builder::DatasetBuilder;
    use crate::dataset::optimize::{CompactionOptions, compact_files};
    use crate::dataset::scanner::{AggregateExpr, IndexSplitPolicy, Scanner, SplitOptions};
    use crate::index::frag_reuse_reader::tests::{install, persist_fixture, prepare_partition};
    use crate::index::vector::details::derive_vector_index_type;
    use crate::session::Session;
    use crate::utils::test::copy_test_data_to_tmp;

    #[derive(Default)]
    struct IndexReads {
        paths: Vec<Path>,
        fail_dir: Option<Path>,
    }

    impl IndexReads {
        fn attempted(&self, dir: &Path) -> bool {
            self.paths.iter().any(|path| path.prefix_matches(dir))
        }
    }

    // Record before forwarding, including failed GETs, HEADs and multi-range reads.
    async fn cold_index_reads(
        uri: &str,
        version: u64,
        index_dirs: &[Path],
    ) -> (Dataset, Arc<Mutex<IndexReads>>) {
        let attempts = Arc::new(Mutex::new(IndexReads::default()));
        let mut policy = ProxyBackendPolicy::new();
        let observed = attempts.clone();
        let dirs = index_dirs.to_vec();
        policy.set_before_policy(
            "index reads",
            Arc::new(move |method, path| {
                if matches!(method, "get_opts" | "get_ranges")
                    && dirs.iter().any(|dir| path.prefix_matches(dir))
                {
                    let mut reads = observed.lock().unwrap();
                    reads.paths.push(path.clone());
                    if reads
                        .fail_dir
                        .as_ref()
                        .is_some_and(|dir| path.prefix_matches(dir))
                    {
                        return Err(Error::io(format!("injected {method} failure for {path}")));
                    }
                }
                Ok(())
            }),
        );
        let policy = Arc::new(Mutex::new(policy));
        let dataset = DatasetBuilder::from_uri(uri)
            .with_version(version)
            .with_session(Arc::new(Session::default()))
            .with_store_params(StorageParams {
                backend_wrappers: vec![Arc::new(TestBackendWrapper::new(move |store| {
                    Arc::new(ProxyBackend::new(store, policy.clone()))
                }))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert!(attempts.lock().unwrap().paths.is_empty());
        (dataset, attempts)
    }

    async fn split_fragment_ids(mut scan: Scanner, aggregate: bool) -> Result<Vec<u32>> {
        let options = SplitOptions::default();
        let policy = IndexSplitPolicy::default().with_indexed_max_fragments(2);
        let splits = if aggregate {
            scan.aggregate(AggregateExpr::builder().count_star().build())?;
            scan.plan_aggregate_splits_by_index(&options, &policy)
                .await?
                .splits()
                .to_vec()
        } else {
            scan.plan_splits_by_index(&options, &policy).await?
        };
        Ok(splits
            .into_iter()
            .flatten()
            .map(|s| s.fragment_id)
            .collect())
    }

    #[derive(Debug, Default)]
    struct IndexReadProbe {
        in_flight: AtomicUsize,
        peak: AtomicUsize,
        manifest_reads: AtomicUsize,
        index_reads: AtomicUsize,
        ledger_reads: AtomicUsize,
        out_of_order_reads: Option<OutOfOrderIndexReads>,
    }

    #[derive(Debug)]
    struct OutOfOrderIndexReads {
        first: Path,
        second: Path,
        second_failed: watch::Sender<bool>,
    }

    #[derive(Debug)]
    struct IndexReadStoreWrapper(Arc<IndexReadProbe>);

    impl BackendWrapper for IndexReadStoreWrapper {
        fn wrap(&self, _: &str, store: Arc<dyn StorageBackend>) -> Arc<dyn StorageBackend> {
            Arc::new(ObservedIndexStore {
                store,
                probe: self.0.clone(),
            })
        }
    }

    #[derive(Debug)]
    struct ObservedIndexStore {
        store: Arc<dyn StorageBackend>,
        probe: Arc<IndexReadProbe>,
    }

    impl std::fmt::Display for ObservedIndexStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ObservedIndexStore({})", self.store)
        }
    }

    #[lance_derive::async_trait]
    impl StorageBackend for ObservedIndexStore {
        async fn get_opts(&self, path: &Path, options: GetOptions) -> StoreResult<GetResult> {
            let reads = match path.filename() {
                Some(FRAG_REUSE_DETAILS_FILE_NAME) => &self.probe.ledger_reads,
                Some(ZONEMAP_INDEX_FILENAME | BLOOMFILTER_FILENAME) => &self.probe.index_reads,
                Some(name) if name.ends_with(".manifest") => &self.probe.manifest_reads,
                _ => return self.store.get_opts(path, options).await,
            };
            if let Some(reads) = &self.probe.out_of_order_reads {
                if path == &reads.second {
                    // Complete the later read and its retries without yielding to
                    // the first reader, which is waiting for this signal.
                    reads.second_failed.send_replace(true);
                    return Err(StorageError::NotFound {
                        path: path.to_string(),
                        source: "injected missing index file".into(),
                    });
                }
                if path == &reads.first {
                    reads
                        .second_failed
                        .subscribe()
                        .wait_for(|failed| *failed)
                        .await
                        .unwrap();
                }
                return self.store.get_opts(path, options).await;
            }

            let in_flight = self.probe.in_flight.fetch_add(1, Ordering::Relaxed) + 1;
            self.probe.peak.fetch_max(in_flight, Ordering::Relaxed);
            if !options.head {
                reads.fetch_add(1, Ordering::Relaxed);
            }
            // Keep each request pending long enough for the other cold opens to run.
            tokio::time::sleep(Duration::from_millis(20)).await;
            let result = self.store.get_opts(path, options).await;
            self.probe.in_flight.fetch_sub(1, Ordering::Relaxed);
            result
        }

        async fn get_ranges(
            &self,
            path: &Path,
            ranges: &[std::ops::Range<u64>],
        ) -> StoreResult<Vec<bytes::Bytes>> {
            self.store.get_ranges(path, ranges).await
        }

        async fn put_opts(
            &self,
            path: &Path,
            payload: PutPayload,
            opts: PutOptions,
        ) -> StoreResult<PutResult> {
            self.store.put_opts(path, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            path: &Path,
            opts: PutMultipartOptions,
        ) -> StoreResult<Box<dyn MultipartUpload>> {
            self.store.put_multipart_opts(path, opts).await
        }

        fn delete_stream(
            &self,
            paths: stream::BoxStream<'static, StoreResult<Path>>,
        ) -> stream::BoxStream<'static, StoreResult<Path>> {
            self.store.delete_stream(paths)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> stream::BoxStream<'static, StoreResult<ObjectMeta>> {
            self.store.list(prefix)
        }

        fn list_with_offset(
            &self,
            prefix: Option<&Path>,
            offset: &Path,
        ) -> stream::BoxStream<'static, StoreResult<ObjectMeta>> {
            self.store.list_with_offset(prefix, offset)
        }

        async fn list_with_delimiter(&self, prefix: Option<&Path>) -> StoreResult<ListResult> {
            self.store.list_with_delimiter(prefix).await
        }

        async fn list_paginated(
            &self,
            prefix: Option<&str>,
            options: PaginatedListOptions,
        ) -> StoreResult<PaginatedListResult> {
            self.store.list_paginated(prefix, options).await
        }

        async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> StoreResult<()> {
            self.store.copy_opts(from, to, options).await
        }

        async fn rename_opts(
            &self,
            from: &Path,
            to: &Path,
            options: RenameOptions,
        ) -> StoreResult<()> {
            self.store.rename_opts(from, to, options).await
        }
    }

    async fn write_dataset(stable_row_ids: bool) -> Dataset {
        let batch = record_batch!(
            (
                "price",
                Int32,
                [Some(0), None, Some(10), Some(11), Some(20), Some(21)]
            ),
            ("user_id", Int32, [1, 1, 1, 1, 2, 2])
        )
        .unwrap();
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        Dataset::write(
            reader,
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 2,
                max_rows_per_group: 2,
                enable_stable_row_ids: stable_row_ids,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn build_segments(
        dataset: &mut Dataset,
        column: &str,
        kind: BuiltinIndexType,
        fragment_groups: &[&[u32]],
    ) {
        let name = format!("{column}_index");
        let force_multiple_zones = kind == BuiltinIndexType::ZoneMap;
        let mut params = ScalarIndexParams::for_builtin(kind);
        if force_multiple_zones {
            params = params.with_params(&serde_json::json!({"rows_per_zone": 1}));
        }
        let mut segments = Vec::new();
        for group in fragment_groups {
            segments.push(
                dataset
                    .create_index_builder(&[column], IndexType::Scalar, &params)
                    .name(name.clone())
                    .fragments(group.to_vec())
                    .execute_uncommitted()
                    .await
                    .unwrap(),
            );
        }
        dataset
            .commit_existing_index_segments(&name, column, segments)
            .await
            .unwrap();
    }

    async fn assert_candidates(dataset: &Dataset, filter: &str, expected: &[u32]) {
        let candidates = dataset
            .candidate_fragment_ids(ExprFilter::Sql(filter.into()))
            .await
            .unwrap();
        assert_eq!(candidates, expected.iter().copied().collect(), "{filter}");

        let matching_addresses = |scanner: &mut super::super::scanner::Scanner| {
            scanner
                .use_scalar_index(false)
                .with_row_address()
                .filter(filter)
                .unwrap();
        };
        let mut full_scan = dataset.scan();
        matching_addresses(&mut full_scan);
        let full = full_scan.try_into_batch().await.unwrap();
        let full_addrs = full[ROW_ADDR]
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert!(
            full_addrs
                .values()
                .iter()
                .all(|&addr| { candidates.contains(RowAddress::from(addr).fragment_id()) })
        );
        let mut candidate_scan = dataset.scan();
        matching_addresses(&mut candidate_scan);
        candidate_scan.with_fragments(
            dataset
                .fragments()
                .iter()
                .filter(|fragment| candidates.contains(fragment.id as u32))
                .cloned()
                .collect(),
        );
        let candidate_count = candidate_scan.count_rows().await.unwrap();
        assert_eq!(candidate_count as usize, full.num_rows());
    }

    #[rstest]
    #[tokio::test]
    async fn test_fragment_pruning_partial_coverage(#[values(false, true)] stable_row_ids: bool) {
        let mut dataset = write_dataset(stable_row_ids).await;
        assert_candidates(&dataset, "price >= 10", &[0, 1, 2]).await;
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0], &[1]],
        )
        .await;
        build_segments(
            &mut dataset,
            "user_id",
            BuiltinIndexType::BloomFilter,
            &[&[1], &[2]],
        )
        .await;

        assert_candidates(&dataset, "price >= 10 AND user_id = 2", &[2]).await;
        assert_candidates(&dataset, "price >= 10 OR user_id = 2", &[0, 1, 2]).await;
        assert_candidates(&dataset, "price > 100 OR user_id = 2", &[0, 2]).await;
        assert_candidates(&dataset, "price >= 10 AND price + user_id > 10", &[1, 2]).await;
        assert_candidates(&dataset, "price >= 10 OR price + user_id > 10", &[0, 1, 2]).await;
        assert_candidates(&dataset, "price IS NULL", &[0, 2]).await;
        assert_candidates(&dataset, "NOT (price IS NULL)", &[0, 1, 2]).await;
    }

    #[tokio::test]
    async fn test_fragment_pruning_after_append_only_reads_index_files() {
        let mut dataset = write_dataset(false).await;
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0], &[1, 2]],
        )
        .await;
        let batch = record_batch!(("price", Int32, [Some(100)]), ("user_id", Int32, [3])).unwrap();
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();

        let storage = dataset.storage(None).await.unwrap();
        storage.io_stats_incremental();
        let candidates = dataset
            .candidate_fragment_ids(ExprFilter::Sql("price > 90".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([3]));
        let stats = storage.io_stats_incremental();
        assert!(
            stats.requests.iter().any(|request| {
                request.range.is_some() && request.path.filename() == Some(ZONEMAP_INDEX_FILENAME)
            }),
            "fragment pruning did not read a zone map: {:?}",
            stats.requests
        );
        for request in &stats.requests {
            assert!(
                !request.path.parts().any(|part| part.as_ref() == "data"),
                "fragment pruning opened data: {request:?}"
            );
        }
        assert_candidates(&dataset, "price > 90", &[3]).await;

        let error = dataset
            .candidate_fragment_ids(ExprFilter::Sql("price".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("does not return a boolean"));
    }

    async fn write_budget_fixture(
        uri: &str,
        kind: BuiltinIndexType,
        params: WriteParams,
    ) -> Dataset {
        let batch = record_batch!(("price", Int32, [10, 20, 30, 40, 50, 60])).unwrap();
        let batch = if params.enable_v2_manifest_paths {
            batch
        } else {
            // Keep the index section outside the manifest tail used for checkout.
            let schema = batch
                .schema()
                .as_ref()
                .clone()
                .with_metadata(HashMap::from([(
                    "padding".to_owned(),
                    "x".repeat(8 * 1024),
                )]));
            batch.with_schema(Arc::new(schema)).unwrap()
        };
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri,
            Some(WriteParams {
                max_rows_per_file: 1,
                ..params
            }),
        )
        .await
        .unwrap();
        build_segments(
            &mut dataset,
            "price",
            kind,
            &[&[0], &[1], &[2], &[3], &[4], &[5]],
        )
        .await;
        dataset
    }

    #[rstest]
    #[case::limited(1, 1, false)]
    #[case::overlapping(8, 4, false)]
    #[case::lite(1, 1, true)]
    #[tokio::test]
    async fn test_fragment_pruning_shares_index_io_budget(
        #[case] io_parallelism: usize,
        #[case] expected_peak: usize,
        #[case] use_lite: bool,
        #[values(BuiltinIndexType::ZoneMap, BuiltinIndexType::BloomFilter)] kind: BuiltinIndexType,
    ) {
        let uri = TempStrDir::default();
        // Shared memory keeps the lite scheduler when wrapped. A wrapped file+uring
        // store must use the standard scheduler to avoid bypassing the probe.
        let read_uri = if use_lite {
            format!(
                "shared-memory://pruning-budget/{}",
                uri.as_str().trim_start_matches('/')
            )
        } else {
            uri.as_str().to_owned()
        };
        let dataset = write_budget_fixture(&read_uri, kind, WriteParams::default()).await;
        let probe = Arc::new(IndexReadProbe::default());
        let reopened = DatasetBuilder::from_uri(&read_uri)
            .with_session(Arc::new(Session::default()))
            .with_version(dataset.version_id())
            .with_store_params(StorageParams {
                io_parallelism: Some(io_parallelism),
                backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe.clone()))],
                block_size: use_lite.then_some(1024 * 1024),
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        assert_eq!(
            reopened.table_state.storage.prefers_lite_scheduler(),
            use_lite
        );
        probe.peak.store(0, Ordering::Relaxed);
        let candidates = reopened
            .candidate_fragment_ids(ExprFilter::Sql("price = 30".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([2]));
        assert_eq!(probe.peak.load(Ordering::Relaxed), expected_peak);
    }

    #[tokio::test]
    async fn test_fragment_pruning_bloomfilter_after_index_statistics_shares_io_budget() {
        let uri = TempStrDir::default();
        let dataset = write_budget_fixture(
            uri.as_str(),
            BuiltinIndexType::BloomFilter,
            WriteParams::default(),
        )
        .await;
        let probe = Arc::new(IndexReadProbe::default());
        let reopened = DatasetBuilder::from_uri(uri.as_str())
            .with_session(Arc::new(Session::default()))
            .with_version(dataset.version_id())
            .with_store_params(StorageParams {
                io_parallelism: Some(1),
                backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe.clone()))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();

        // Populate ScalarIndexCacheKey with lightweight lazy BloomFilter handles opened
        // independently (without the fragment-pruning shared scheduler).
        let idx_name = reopened.load_indices().await.unwrap()[0].name.clone();
        let stats = reopened.index_statistics(&idx_name).await.unwrap();
        assert!(stats.contains("BloomFilter"));

        // Subsequent fragment pruning must rebind deferred BloomFilter reads to its
        // shared scheduler and stay strictly within `io_parallelism = 1`.
        probe.peak.store(0, Ordering::Relaxed);
        let candidates = reopened
            .candidate_fragment_ids(ExprFilter::Sql("price = 30".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([2]));
        assert_eq!(probe.peak.load(Ordering::Relaxed), 1);
    }

    #[rstest]
    #[case::limited(1, 1)]
    #[case::overlapping(8, 4)]
    #[tokio::test]
    async fn test_fragment_pruning_shares_io_budget_without_manifest_etag(
        #[case] io_parallelism: usize,
        #[case] expected_peak: usize,
        #[values(BuiltinIndexType::ZoneMap, BuiltinIndexType::BloomFilter)] kind: BuiltinIndexType,
    ) {
        const BLOCK_SIZE: usize = 4 * 1024;
        let uri = TempStrDir::default();
        let dataset = write_budget_fixture(
            uri.as_str(),
            kind,
            WriteParams {
                enable_v2_manifest_paths: false,
                ..Default::default()
            },
        )
        .await;
        let probe = Arc::new(IndexReadProbe::default());
        let reopened = DatasetBuilder::from_uri(uri.as_str())
            .with_session(Arc::new(Session::default()))
            .with_version(dataset.version_id())
            .with_store_params(StorageParams {
                block_size: Some(BLOCK_SIZE),
                io_parallelism: Some(io_parallelism),
                backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe.clone()))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let location = reopened.manifest_location();
        assert_eq!(location.naming_scheme, ManifestNamingScheme::V1);
        assert!(location.e_tag.is_none());
        let manifest_size = dataset
            .table_state
            .storage
            .size(&location.path)
            .await
            .unwrap();
        let index_section = reopened.manifest.index_section.unwrap() as u64;
        assert!(index_section < manifest_size.saturating_sub(BLOCK_SIZE as u64));

        probe.peak.store(0, Ordering::Relaxed);
        probe.manifest_reads.store(0, Ordering::Relaxed);
        let candidates = reopened
            .candidate_fragment_ids(ExprFilter::Sql("price = 30".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([2]));
        assert!(probe.manifest_reads.load(Ordering::Relaxed) > 0);
        assert!(probe.index_reads.load(Ordering::Relaxed) >= 6);
        assert_eq!(
            probe.peak.load(Ordering::Relaxed),
            expected_peak,
            "combined peak for manifest and index requests"
        );
    }

    #[cfg(target_os = "linux")]
    #[rstest]
    #[case::unresolved_lite(true, false, 1)]
    #[case::resolved_lite(true, true, 1)]
    #[case::resolved_standard(false, true, 4)]
    #[tokio::test]
    async fn test_fragment_pruning_shallow_clone_resolves_scheduler(
        #[case] use_lite: bool,
        #[case] resolve_base: bool,
        #[case] expected_peak: usize,
    ) {
        let source_dir = TempStrDir::default();
        let clone_dir = TempStrDir::default();
        let scheme = if use_lite { "shared-memory" } else { "file" };
        let physical_uri = format!("{scheme}://{}", source_dir.as_str());
        let dataset = write_budget_fixture(
            &physical_uri,
            BuiltinIndexType::ZoneMap,
            WriteParams::default(),
        )
        .await;
        let probe = Arc::new(IndexReadProbe::default());
        let session = Arc::new(Session::default());
        let registry = session.store_registry();
        registry.insert("pruning-alias", registry.get_provider(scheme).unwrap());
        let io_parallelism = if use_lite { 1 } else { 8 };
        let params = StorageParams {
            io_parallelism: Some(io_parallelism),
            block_size: Some(1024 * 1024),
            backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe.clone()))],
            ..Default::default()
        };
        let source_uri = format!("pruning-alias://{}", source_dir.as_str());
        let mut source = DatasetBuilder::from_uri(&source_uri)
            .with_session(session.clone())
            .with_version(dataset.version_id())
            .with_store_params(params.clone())
            .load()
            .await
            .unwrap();
        assert_eq!(
            source.table_state.storage.prefers_lite_scheduler(),
            use_lite
        );
        let source_version = source.version_id();
        source
            .shallow_clone(clone_dir.as_str(), source_version, None)
            .await
            .unwrap();
        let clone = DatasetBuilder::from_uri(clone_dir.as_str())
            .with_session(session)
            .with_base_store_params(&source_uri, params)
            .load()
            .await
            .unwrap();
        let segments = clone.load_indices_by_name("price_index").await.unwrap();
        assert_eq!(segments.len(), 6);
        let base_id = segments[0].base_id.unwrap();
        assert!(segments.iter().all(|index| index.base_id == Some(base_id)));
        assert_eq!(clone.manifest.base_paths[&base_id].path, source_uri);
        assert!(clone.table_view().resolved_storage(Some(base_id)).is_none());
        if resolve_base {
            let base_store = clone.storage(Some(base_id)).await.unwrap();
            assert_eq!(base_store.prefers_lite_scheduler(), use_lite);
            assert_eq!(base_store.io_parallelism(), io_parallelism);
        }

        probe.peak.store(0, Ordering::Relaxed);
        let candidates = clone
            .candidate_fragment_ids(ExprFilter::Sql("price = 30".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([2]));
        assert_eq!(probe.peak.load(Ordering::Relaxed), expected_peak);
    }

    #[tokio::test]
    async fn test_fragment_pruning_external_ledger_respects_io_budget() {
        let uri = TempStrDir::default();
        let batch = record_batch!(("id", Int32, [10, 20, 30, 40, 50, 61])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        build_segments(
            &mut dataset,
            "id",
            BuiltinIndexType::ZoneMap,
            &[&[0], &[1], &[2], &[3], &[4, 5]],
        )
        .await;

        let (transition, rewritten) = prepare_partition(&dataset, &[4, 5], 10).await;
        let live = dataset
            .fragments()
            .iter()
            .take(4)
            .cloned()
            .chain(rewritten)
            .collect();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        install(&mut dataset, content, live, true).await;
        let stored = load_all_indices(&dataset).await.unwrap();
        persist_fixture(&mut dataset, stored.as_ref().clone()).await;

        let probe = Arc::new(IndexReadProbe::default());
        let reopened = DatasetBuilder::from_uri(uri.as_str())
            .with_version(dataset.version_id())
            .with_index_cache_size_bytes(0)
            .with_store_params(StorageParams {
                io_parallelism: Some(1),
                backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe.clone()))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let candidates = reopened
            .candidate_fragment_ids(ExprFilter::Sql("id = 30".into()))
            .await
            .unwrap();
        assert_eq!(candidates, RoaringBitmap::from_iter([2, 10, 11]));
        assert!(probe.ledger_reads.load(Ordering::Relaxed) > 1);
        assert_eq!(probe.peak.load(Ordering::Relaxed), 1);
    }

    #[rstest]
    #[case::later_segment_only(false)]
    #[case::first_segment_fails_last(true)]
    #[tokio::test]
    async fn test_fragment_pruning_propagates_missing_index_file(#[case] both_missing: bool) {
        let uri = TempStrDir::default();
        let batch = record_batch!(("price", Int32, [10, 20])).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0], &[1]],
        )
        .await;

        let segments = dataset.load_indices_by_name("price_index").await.unwrap();
        assert_eq!(segments.len(), 2);
        let path = |segment: &IndexMetadata| {
            dataset
                .indice_files_dir(segment)
                .unwrap()
                .join(segment.uuid.to_string())
                .join(ZONEMAP_INDEX_FILENAME)
        };
        let [first, second] = [path(&segments[0]), path(&segments[1])];
        let store = dataset.storage(None).await.unwrap();
        store.delete(&second).await.unwrap();
        if both_missing {
            store.delete(&first).await.unwrap();
        }
        let probe = Arc::new(IndexReadProbe {
            out_of_order_reads: both_missing.then(|| OutOfOrderIndexReads {
                first: first.clone(),
                second: second.clone(),
                second_failed: watch::channel(false).0,
            }),
            ..Default::default()
        });

        let reopened = DatasetBuilder::from_uri(uri.as_str())
            .with_session(Arc::new(Session::default()))
            .with_version(dataset.version_id())
            .with_store_params(StorageParams {
                io_parallelism: Some(2),
                backend_wrappers: vec![Arc::new(IndexReadStoreWrapper(probe))],
                ..Default::default()
            })
            .load()
            .await
            .unwrap();
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            reopened.candidate_fragment_ids(ExprFilter::Sql("price = 10".into())),
        )
        .await
        .expect("segment reads did not finish")
        .unwrap_err();
        let expected = if both_missing { &first } else { &second };
        assert!(error.is_not_found(), "{error}");
        assert!(error.to_string().contains(expected.as_ref()), "{error}");

        // The error ordering above needs both cases; the bypass only needs two missing segments.
        if !both_missing {
            return;
        }
        let address = u64::from(RowAddress::first_row(1));
        let dirs = [first.parent().unwrap(), second.parent().unwrap()];
        for use_index in [false, true] {
            let (snapshot, attempts) =
                cold_index_reads(uri.as_str(), dataset.version_id(), &dirs).await;
            let mut scan = snapshot.scan();
            if use_index {
                scan.with_ignored_scalar_indices(["price_index"]);
            } else {
                scan.use_scalar_index(false);
            }
            let store = snapshot.storage(None).await.unwrap();
            store.io_stats_incremental();
            for (op, expected) in [("AND", vec![1]), ("OR", vec![0, 1])] {
                scan.filter(&format!("_rowaddr = {address} {op} price = 10"))
                    .unwrap();
                assert_eq!(
                    split_fragment_ids(scan.clone(), false).await.unwrap(),
                    expected
                );
            }
            assert!(attempts.lock().unwrap().paths.is_empty());
            if !use_index {
                assert_eq!(store.io_stats_incremental().read_iops, 0);
            }
        }
        let (snapshot, attempts) =
            cold_index_reads(uri.as_str(), dataset.version_id(), &dirs).await;
        let mut scan = snapshot.scan();
        scan.filter("price = 10").unwrap();
        let error = split_fragment_ids(scan, false).await.unwrap_err();
        assert!(
            error.is_not_found() && error.to_string().contains(first.as_ref()),
            "{error}"
        );
        assert!(attempts.lock().unwrap().paths.contains(&first));
    }

    #[derive(PartialEq)]
    enum LegacyVector {
        Marker,
        WithoutEtag,
        Omitted,
        WithoutDetailsOrFiles,
    }

    #[rstest]
    #[case::legacy_marker(LegacyVector::Marker)]
    #[case::without_etag(LegacyVector::WithoutEtag)]
    #[case::omitted_segment(LegacyVector::Omitted)]
    #[case::without_details_or_file_list(LegacyVector::WithoutDetailsOrFiles)]
    #[tokio::test]
    async fn split_pruning_skips_unrelated_vector_discovery(
        #[case] fixture: LegacyVector,
    ) -> Result<()> {
        let dir = copy_test_data_to_tmp("v0.24.1/ivf_hnsw_pq")?;
        let uri = dir.path_str();
        let mut dataset = Dataset::open(&uri).await?;
        let raw = dataset
            .table_view()
            .to_table()
            .load_index_metadata()
            .await?;
        let mut legacy = raw[0].clone();
        assert!(legacy.index_details.as_ref().unwrap().value.is_empty());
        let vector_dir = dataset
            .indice_files_dir(&legacy)?
            .join(legacy.uuid.to_string());

        build_segments(&mut dataset, "i", BuiltinIndexType::ZoneMap, &[&[0, 1]]).await;
        // Publishing the ZoneMap also migrates old vector details. Keep the released marker.
        let mut indices = dataset.load_indices_by_name("i_index").await?;
        let mut dirs = vec![vector_dir.clone()];
        match fixture {
            LegacyVector::Marker => {
                build_segments(
                    &mut dataset,
                    "vector",
                    BuiltinIndexType::ZoneMap,
                    &[&[0], &[1]],
                )
                .await;
                let zones = dataset.load_indices_by_name("vector_index").await?;
                for zone in &zones {
                    dirs.push(dataset.indice_files_dir(zone)?.join(zone.uuid.to_string()));
                }
                indices.extend(zones);
            }
            LegacyVector::WithoutDetailsOrFiles => {
                legacy.index_details = None;
                legacy.files = None;
            }
            LegacyVector::Omitted => legacy.index_version = i32::MAX,
            LegacyVector::WithoutEtag => {}
        }
        let uuid = legacy.uuid;
        indices.push(legacy);
        persist_fixture(&mut dataset, indices).await;
        if fixture != LegacyVector::WithoutEtag {
            dataset.migrate_manifest_paths_v2().await?;
        }

        let (snapshot, attempts) = cold_index_reads(&uri, dataset.version_id(), &dirs).await;
        assert_eq!(
            snapshot.manifest_location().e_tag.is_some(),
            fixture != LegacyVector::WithoutEtag
        );
        let ignored = |mut scan: Scanner, sql: &str| -> Result<Scanner> {
            scan.filter(sql)?.with_ignored_scalar_indices(["i_index"]);
            Ok(scan)
        };
        let ids = |scan| split_fragment_ids(scan, false);
        if fixture != LegacyVector::Omitted {
            assert_eq!(ids(ignored(snapshot.scan(), "i = 4")?).await?, [0, 1]);
            assert!(!attempts.lock().unwrap().attempted(&vector_dir));
        }
        if fixture == LegacyVector::WithoutDetailsOrFiles {
            return Ok(());
        }
        if fixture == LegacyVector::Marker {
            // A scalar plugin on the same FixedSizeList column must still prune.
            let addr = u64::from(RowAddress::first_row(1));
            let sql = format!("(_rowaddr = {addr} AND i >= 0) OR vector IS NULL");
            assert_eq!(ids(ignored(snapshot.scan(), &sql)?).await?, [1]);
            {
                let reads = attempts.lock().unwrap();
                assert!(!reads.attempted(&vector_dir));
                assert!(dirs[1..].iter().all(|d| reads.attempted(d)));
            }
            // Only the commit listing is warm, not the complete query listing.
            let mut tx = snapshot.begin_experimental_transaction().await?;
            attempts.lock().unwrap().paths.clear();
            assert_eq!(ids(ignored(tx.scan()?, "i = 4")?).await?, [0, 1]);
            assert_eq!(ids(ignored(snapshot.scan(), "i = 4")?).await?, [0, 1]);
            assert!(!attempts.lock().unwrap().attempted(&vector_dir));
        }
        let full = snapshot.load_indices().await?;
        let vector = full.iter().find(|idx| idx.uuid == uuid);
        assert_eq!(
            vector.map(|v| derive_vector_index_type(v.index_details.as_ref().unwrap())),
            (fixture != LegacyVector::Omitted).then(|| "IVF_HNSW_PQ".to_string())
        );
        attempts.lock().unwrap().paths.clear();
        assert_eq!(ids(ignored(snapshot.scan(), "i = 4")?).await?, [0, 1]);
        assert!(!attempts.lock().unwrap().attempted(&vector_dir));
        let mut default = snapshot.scan();
        default.filter("i = 4")?;
        assert_eq!(ids(default).await?, [0]);
        Ok(())
    }

    #[tokio::test]
    async fn split_pruning_ignores_tagged_format_probes() -> Result<()> {
        let uri = TempStrDir::default();
        let batch = record_batch!(
            ("id", Int32, [0, 1, 2, 3]),
            ("doc", Utf8, ["red", "red", "blue", "blue"])
        )?;
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            uri.as_str(),
            Some(WriteParams {
                max_rows_per_file: 1,
                ..Default::default()
            }),
        )
        .await?;
        dataset
            .create_index(
                &["doc"],
                IndexType::Inverted,
                Some("words".into()),
                &InvertedIndexParams::default(),
                false,
            )
            .await?;
        build_segments(
            &mut dataset,
            "id",
            BuiltinIndexType::ZoneMap,
            &[&[0, 1], &[2, 3]],
        )
        .await;
        let (transition, destinations) = prepare_partition(&dataset, &[0, 1], 10).await;
        let live = dataset.fragments()[2..]
            .iter()
            .cloned()
            .chain(destinations)
            .collect();
        let content = InlineContent {
            legacy_versions: vec![],
            transitions: vec![transition],
        }
        .encode_to_vec();
        install(&mut dataset, content, live, true).await;
        let stored = load_all_indices(&dataset).await?;
        persist_fixture(&mut dataset, stored.as_ref().clone()).await;
        let dir = |index: &IndexMetadata| {
            dataset
                .indice_files_dir(index)
                .unwrap()
                .join(index.uuid.to_string())
        };
        let ft = stored.iter().find(|i| i.name == "words").unwrap();
        let zones: Vec<_> = stored.iter().filter(|i| i.name == "id_index").collect();
        let dirs: Vec<_> = std::iter::once(ft)
            .chain(zones.iter().copied())
            .map(dir)
            .collect();
        let cold = || cold_index_reads(uri.as_str(), dataset.version_id(), &dirs);
        let scan = |dataset: &Dataset, ignored| -> Result<Scanner> {
            let mut scan = dataset.scan();
            scan.filter("id >= 3")?
                .with_ignored_scalar_indices([ignored]);
            Ok(scan)
        };
        let pruned = [3, 10, 11];
        // The untouched zone prunes 2; the translated zone conservatively keeps 10 and 11.
        for (aggregate, fail_words) in [(false, false), (true, true)] {
            let (snapshot, attempts) = cold().await;
            attempts.lock().unwrap().fail_dir = fail_words.then(|| dir(ft));
            assert_eq!(
                split_fragment_ids(scan(&snapshot, "words")?, aggregate).await?,
                pruned
            );
            {
                let reads = attempts.lock().unwrap();
                assert!(!reads.attempted(&dir(ft)));
                assert!(zones.iter().all(|z| reads.attempted(&dir(z))));
            }
            if !fail_words {
                continue;
            }
            // Changing the ignored name changes the candidates, not the public snapshot listing.
            assert_eq!(
                split_fragment_ids(scan(&snapshot, "id_index")?, aggregate).await?,
                [2, 3, 10, 11]
            );
            attempts.lock().unwrap().paths.clear();
            assert!(
                snapshot
                    .load_indices()
                    .await?
                    .iter()
                    .all(|i| i.uuid != ft.uuid)
            );
            assert!(attempts.lock().unwrap().attempted(&dir(ft)));
            attempts.lock().unwrap().fail_dir = None;
            assert!(
                snapshot
                    .load_indices()
                    .await?
                    .iter()
                    .any(|i| i.uuid == ft.uuid)
            );
            assert_eq!(
                snapshot
                    .candidate_fragment_ids(ExprFilter::Sql("id >= 3".into()))
                    .await?,
                RoaringBitmap::from_iter(pruned)
            );
        }
        let (broken, attempts) = cold().await;
        let kept = zones
            .iter()
            .find(|i| i.fragment_bitmap.as_ref().unwrap().contains(3))
            .unwrap();
        attempts.lock().unwrap().fail_dir = Some(dir(kept));
        let error = split_fragment_ids(scan(&broken, "words")?, false)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains(&kept.uuid.to_string()),
            "{error}"
        );
        assert!(error.to_string().contains("injected"), "{error}");
        let reads = attempts.lock().unwrap();
        assert!(reads.attempted(&dir(kept)) && !reads.attempted(&dir(ft)));
        Ok(())
    }

    #[tokio::test]
    async fn test_fragment_pruning_by_row_address_without_index() {
        let dataset = write_dataset(true).await;
        let middle = u64::from(RowAddress::new_from_parts(1, 0));
        let last = u64::from(RowAddress::new_from_parts(2, 1));
        assert_candidates(&dataset, &format!("_rowaddr = {middle}"), &[1]).await;
        assert_candidates(
            &dataset,
            &format!("_rowaddr IN ({last}, 0, {last})"),
            &[0, 2],
        )
        .await;

        let storage = dataset.storage(None).await.unwrap();
        storage.io_stats_incremental();
        let absent = u64::from(RowAddress::first_row(99));
        let candidates = dataset
            .candidate_fragment_ids(ExprFilter::Sql(format!("_rowaddr = {absent}")))
            .await
            .unwrap();
        assert!(candidates.is_empty());
        assert!(storage.io_stats_incremental().requests.is_empty());
    }

    #[rstest]
    #[case::and("price >= 10 AND _rowaddr = {address}", &[1])]
    #[case::and_disjoint("price < 10 AND _rowaddr = {address}", &[])]
    #[case::or("_rowaddr = {address} OR price > 20", &[1, 2])]
    #[case::or_with_in("_rowaddr IN ({address}, {address} + 1) OR price > 20", &[1, 2])]
    #[case::or_unindexed("_rowaddr = {address} OR user_id = 1", &[0, 1, 2])]
    #[tokio::test]
    async fn test_fragment_pruning_combines_row_address_and_zonemap(
        #[case] predicate: &str,
        #[case] expected: &[u32],
    ) {
        let mut dataset = write_dataset(false).await;
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0, 1, 2]],
        )
        .await;
        let address = u64::from(RowAddress::new_from_parts(1, 0));
        assert_candidates(
            &dataset,
            &predicate.replace("{address}", &address.to_string()),
            expected,
        )
        .await;
    }

    #[tokio::test]
    async fn test_fragment_pruning_matches_nested_field_path() {
        let values: ArrayRef = Arc::new(Int32Array::from(vec![None, Some(5)]));
        let structs: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int32, true)),
            values,
        )]));
        let batch = RecordBatch::try_from_iter_with_nullable([("s", structs, true)]).unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1,
                max_rows_per_group: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        build_segments(&mut dataset, "s", BuiltinIndexType::ZoneMap, &[&[0, 1]]).await;

        assert_candidates(&dataset, "s.x IS NULL", &[0, 1]).await;
        assert_candidates(&dataset, "s IS NULL", &[]).await;

        for (predicate, expected_row) in [("s.x IS NULL", 0), ("s.x IS NOT NULL", 1)] {
            let indexed = dataset
                .scan()
                .filter(predicate)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let full = dataset
                .scan()
                .use_scalar_index(false)
                .filter(predicate)
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            assert_eq!(indexed, full, "{predicate}");
            assert_eq!(
                full["s"].as_ref(),
                batch["s"].slice(expected_row, 1).as_ref(),
                "{predicate}"
            );
        }

        build_segments(&mut dataset, "s.x", BuiltinIndexType::ZoneMap, &[&[0, 1]]).await;
        assert_candidates(&dataset, "s.x IS NULL", &[0]).await;
    }

    #[tokio::test]
    async fn test_fragment_pruning_uses_bound_timestamp() {
        let batch = RecordBatch::try_from_iter([(
            "event_ts",
            Arc::new(TimestampMillisecondArray::from(vec![
                4_102_444_800_000,
                4_102_531_200_000,
            ])) as ArrayRef,
        )])
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                max_rows_per_file: 1,
                max_rows_per_group: 1,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        build_segments(
            &mut dataset,
            "event_ts",
            BuiltinIndexType::ZoneMap,
            &[&[0, 1]],
        )
        .await;

        assert_candidates(&dataset, "event_ts <= TIMESTAMP '2099-12-31 00:00:00'", &[]).await;
        assert_candidates(
            &dataset,
            "event_ts <= TIMESTAMP '2100-01-01 00:00:00'",
            &[0],
        )
        .await;
    }

    #[rstest]
    #[tokio::test]
    async fn test_bloomfilter_scan_and_pruning_after_compaction(
        #[values(false, true)] stable_row_ids: bool,
    ) {
        let mut dataset = write_dataset(stable_row_ids).await;
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::BloomFilter,
            &[&[0, 1]],
        )
        .await;

        let before = dataset.clone();
        dataset.delete("price = 11").await.unwrap();
        compact_files(
            &mut dataset,
            CompactionOptions {
                defer_index_remap: true,
                target_rows_per_fragment: 6,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        // Compaction keeps the separately covered unindexed fragment in place.
        let fragment_ids = dataset
            .fragments()
            .iter()
            .map(|fragment| fragment.id as u32)
            .collect::<RoaringBitmap>();
        assert_eq!(fragment_ids.len(), 2);
        assert!(fragment_ids.contains(2));
        let compacted_fragment = fragment_ids.iter().find(|&id| id != 2).unwrap();
        assert!(compacted_fragment > 2);

        for (snapshot, expected_counts, is_compacted) in
            [(&before, [1, 3, 1], false), (&dataset, [1, 2, 1], true)]
        {
            for (filter, expected, indexed_fragment) in [
                ("price = 10", expected_counts[0], 1),
                ("price IN (10, 11, 20)", expected_counts[1], 1),
                ("price IS NULL", expected_counts[2], 0),
            ] {
                let mut row_ids = Vec::new();
                for use_index in [false, true] {
                    let batch = snapshot
                        .scan()
                        .use_scalar_index(use_index)
                        .with_row_id()
                        .filter(filter)
                        .unwrap()
                        .try_into_batch()
                        .await
                        .unwrap();
                    let mut rows = batch[lance_core::ROW_ID]
                        .as_any()
                        .downcast_ref::<UInt64Array>()
                        .unwrap()
                        .values()
                        .to_vec();
                    rows.sort_unstable();
                    row_ids.push(rows);
                }
                assert_eq!(row_ids[0].len(), expected, "{filter}");
                assert_eq!(row_ids[1], row_ids[0], "{filter}");

                let fragments = snapshot
                    .candidate_fragment_ids(ExprFilter::Sql(filter.into()))
                    .await
                    .unwrap();
                let indexed_candidate = if is_compacted {
                    compacted_fragment
                } else {
                    indexed_fragment
                };
                let expected_fragments = [indexed_candidate, 2];
                assert_eq!(
                    fragments,
                    expected_fragments.into_iter().collect(),
                    "{filter}"
                );
            }
        }
    }

    #[tokio::test]
    async fn test_fragment_pruning_after_compaction() {
        let mut dataset = write_dataset(false).await;
        build_segments(
            &mut dataset,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0, 1, 2]],
        )
        .await;
        let snapshot = dataset.clone();

        compact_files(
            &mut dataset,
            CompactionOptions {
                target_rows_per_fragment: 6,
                defer_index_remap: true,
                ..Default::default()
            },
            None,
        )
        .await
        .unwrap();
        assert_eq!(dataset.fragments().len(), 1);
        let current_id = dataset.fragments()[0].id as u32;
        assert_ne!(current_id, 0);
        assert_candidates(&dataset, "price = 0", &[current_id]).await;
        assert_candidates(&dataset, "price > 100", &[current_id]).await;
        assert_candidates(&snapshot, "price = 0", &[0]).await;
    }

    #[tokio::test]
    async fn test_split_planning_and_pruning_after_manifest_replacement() {
        let mut old_ds = write_dataset(false).await;
        build_segments(
            &mut old_ds,
            "price",
            BuiltinIndexType::ZoneMap,
            &[&[0, 1, 2]],
        )
        .await;

        async fn plan_and_collect_rows(ds: &Dataset) -> (Vec<u32>, Vec<(i32, i32)>) {
            let mut scan = ds.scan();
            scan.project(&["price", "user_id"])
                .unwrap()
                .filter("price = 20")
                .unwrap();
            let splits = scan.plan_splits(&SplitOptions::default()).await.unwrap();
            let split_frags: Vec<u32> = splits
                .iter()
                .flatten()
                .map(|slice| slice.fragment_id)
                .collect();
            let mut rows = Vec::new();
            for split in &splits {
                let mut worker = scan.clone();
                worker.with_fragment_slices(split).await.unwrap();
                let batch = worker.try_into_batch().await.unwrap();
                let prices = batch["price"]
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                let users = batch["user_id"]
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap();
                for i in 0..batch.num_rows() {
                    rows.push((prices.value(i), users.value(i)));
                }
            }
            rows.sort_unstable();
            (split_frags, rows)
        }

        // Before replacement: only fragment 2 matches via ZoneMap.
        assert_candidates(&old_ds, "price = 20", &[2]).await;
        let (before_frags, before_rows) = plan_and_collect_rows(&old_ds).await;
        assert_eq!(before_frags, vec![2]);
        assert_eq!(before_rows, vec![(20, 2)]);

        let mut new_ds = old_ds.clone();
        let extra = record_batch!(
            ("price", Int32, [Some(20), Some(30)]),
            ("user_id", Int32, [3, 3])
        )
        .unwrap();
        new_ds
            .append(
                RecordBatchIterator::new([Ok(extra.clone())], extra.schema()),
                None,
            )
            .await
            .unwrap();
        assert_eq!(new_ds.fragments().len(), 4);

        // Direct same-table manifest replacement leaves table_state.fragment_bitmap stale,
        // yet pruning and split planning must include unindexed fragment 3 and its row.
        old_ds.manifest = new_ds.manifest.clone();
        assert_candidates(&old_ds, "price = 20", &[2, 3]).await;
        let (after_frags, after_rows) = plan_and_collect_rows(&old_ds).await;
        assert_eq!(after_frags, vec![2, 3]);
        assert_eq!(after_rows, vec![(20, 2), (20, 3)]);
    }
}
