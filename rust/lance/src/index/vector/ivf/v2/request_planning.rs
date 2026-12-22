// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Planned reads of the partitions an IVF search probes (WaRP).
//!
//! By default a search loads each probed partition with its own read, so the
//! I/O scheduler only coalesces ranges within one partition and an object
//! store sees at least one request per uncached partition. With a request
//! planner, a search that scores every partition in its range first loads all
//! of the uncached ones with one read, whose byte ranges the WaRP planner
//! ([`lance_core::utils::request_planner`]) groups into range reads. The probe
//! set, and so the results, do not change.
//!
//! The planner is chosen when an index opens: `LANCE_IVF_REQUEST_PLANNER` set
//! to `warp` or `off` decides for the process, and otherwise the session
//! does (`Session::with_ivf_request_planner`).

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use arrow_array::{ArrayRef, UInt32Array};
use futures::FutureExt;
use futures::future::BoxFuture;
use lance_core::utils::request_planner::{RequestPlanner, RequestPlannerConfig, RequestTimeModel};
use lance_core::utils::tracing::{IO_TYPE_LOAD_VECTOR_PART, TRACE_IO_EVENTS};
use lance_core::{Error, Result};
use lance_index::metrics::{IndexTimer, IndexTiming, MetricsCollector};
use lance_index::vector::Query;
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::quantizer::{Quantization, QuantizationType};
use lance_index::vector::storage::{QueryScratchPool, RabitRawQueryContext};
use lance_index::vector::v3::subindex::IvfSubIndex;
use tracing::info;

use super::partition_search::{BatchPartition, PartitionSearchSource, PreparedPartition};
use super::{IVFIndex, IVFPartitionKey, PartitionEntry, PqPartitionData, PqPartitionKey};
use crate::index::PreFilter;

/// `warp` plans the partition reads of IVF searches with WaRP, `off` reads
/// each partition on its own; unset leaves it to the session. Read once per
/// process; an invalid value fails every IVF index open.
pub const REQUEST_PLANNER_ENV: &str = "LANCE_IVF_REQUEST_PLANNER";
/// `P`, the reads of one search expected to run concurrently; defaults to
/// the object store's I/O parallelism.
pub const REQUEST_PLANNER_PARALLELISM_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_PARALLELISM";
/// `K_max`, the most reads one planned request may use; unbounded by default.
pub const REQUEST_PLANNER_MAX_REQUESTS_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_MAX_REQUESTS";
/// `ε`, the planner's approximation tolerance; 0.05 by default.
pub const REQUEST_PLANNER_EPSILON_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_EPSILON";
/// The request-time surrogate as `overhead_ms:ms_per_mib` pieces (see
/// [`RequestTimeModel::parse`]); the paper's same-region S3 fit by default.
pub const REQUEST_PLANNER_REQUEST_TIME_ENV: &str = "LANCE_IVF_REQUEST_PLANNER_REQUEST_TIME";

/// What [`REQUEST_PLANNER_ENV`] and its parameters declare.
#[derive(Debug, Clone, PartialEq)]
enum PlannerSetting {
    /// Unset: the session decides.
    Session,
    Off,
    /// The configured parameters; `None` takes the default.
    Warp {
        parallelism: Option<f64>,
        max_requests: Option<NonZeroUsize>,
        epsilon: Option<f64>,
        request_time: Option<RequestTimeModel>,
    },
}

static PLANNER_SETTING: LazyLock<std::result::Result<PlannerSetting, String>> =
    LazyLock::new(|| {
        planner_setting_from(|name| std::env::var(name).ok()).map_err(|err| err.to_string())
    });

fn planner_setting_from(lookup: impl Fn(&str) -> Option<String>) -> Result<PlannerSetting> {
    let Some(value) = lookup(REQUEST_PLANNER_ENV) else {
        return Ok(PlannerSetting::Session);
    };
    match value.trim() {
        "" => return Ok(PlannerSetting::Session),
        "off" => return Ok(PlannerSetting::Off),
        "warp" => {}
        _ => {
            return Err(Error::invalid_input(format!(
                "{REQUEST_PLANNER_ENV}={value:?} is invalid, expected off or warp"
            )));
        }
    }
    let parse_number = |name: &str| {
        lookup(name)
            .map(|value| {
                value
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| Error::invalid_input(format!("{name}={value:?} is not a number")))
            })
            .transpose()
    };
    let max_requests = lookup(REQUEST_PLANNER_MAX_REQUESTS_ENV)
        .map(|value| {
            value.trim().parse::<NonZeroUsize>().map_err(|_| {
                Error::invalid_input(format!(
                    "{REQUEST_PLANNER_MAX_REQUESTS_ENV}={value:?} is not a positive integer"
                ))
            })
        })
        .transpose()?;
    let request_time = lookup(REQUEST_PLANNER_REQUEST_TIME_ENV)
        .map(|value| RequestTimeModel::parse(&value))
        .transpose()?;
    Ok(PlannerSetting::Warp {
        parallelism: parse_number(REQUEST_PLANNER_PARALLELISM_ENV)?,
        max_requests,
        epsilon: parse_number(REQUEST_PLANNER_EPSILON_ENV)?,
        request_time,
    })
}

/// The planner of an index opened on a store with `io_parallelism` by a
/// session that declares `session`, `None` to read each partition on its
/// own.
pub(super) fn request_planner_at_open(
    io_parallelism: usize,
    session: Option<&RequestPlannerConfig>,
) -> Result<Option<Arc<RequestPlanner>>> {
    let setting = PLANNER_SETTING.clone().map_err(Error::invalid_input)?;
    request_planner_for(&setting, io_parallelism, session)
}

fn request_planner_for(
    setting: &PlannerSetting,
    io_parallelism: usize,
    session: Option<&RequestPlannerConfig>,
) -> Result<Option<Arc<RequestPlanner>>> {
    let config = match setting {
        PlannerSetting::Session => session.cloned(),
        PlannerSetting::Off => None,
        PlannerSetting::Warp {
            parallelism,
            max_requests,
            epsilon,
            request_time,
        } => {
            let defaults = RequestPlannerConfig::default();
            Some(RequestPlannerConfig {
                // The paper's default `P` is the I/O concurrency limit shared
                // evenly by concurrent queries; one query gets all of it.
                parallelism: parallelism.unwrap_or(io_parallelism.max(1) as f64),
                max_requests: *max_requests,
                epsilon: epsilon.unwrap_or(defaults.epsilon),
                request_time: request_time.clone().unwrap_or(defaults.request_time),
            })
        }
    };
    config
        .map(|config| RequestPlanner::try_new(config).map(Arc::new))
        .transpose()
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> IVFIndex<S, Q> {
    /// Whether searches preload their partitions through the request planner:
    /// a planner is set, and partitions load through the plain path, with a
    /// flat sub-index and storage that keeps nothing resident (IVF_RQ reads
    /// planes and code-only entries of its own).
    pub(super) fn preloads_partitions(&self) -> bool {
        self.request_planner.is_some()
            && S::name() == <FlatIndex as IvfSubIndex>::name()
            && Q::quantization_type() != QuantizationType::Rabit
            && !self.storage.resident_columns_enabled()
    }

    /// The partition entries of `partition_ids` a search will read, from the
    /// cache or, for two or more uncached ones, from one planned read that
    /// also adds them to the cache. A lone uncached partition is left to the
    /// search's own load. Entries are recorded in `metrics` as the search's
    /// loads would be.
    pub(super) async fn preload_partitions(
        &self,
        partition_ids: impl IntoIterator<Item = usize>,
        metrics: &dyn MetricsCollector,
    ) -> Result<HashMap<usize, Arc<PartitionEntry<S, Q>>>> {
        let mut entries = HashMap::new();
        let Some(planner) = self.request_planner.clone() else {
            return Ok(entries);
        };
        let mut seen = HashSet::new();
        let mut uncached = Vec::new();
        for partition_id in partition_ids {
            // An out-of-range id fails in the search's own load.
            if partition_id >= self.ivf.num_partitions() || !seen.insert(partition_id) {
                continue;
            }
            let entry = if Q::quantization_type() == QuantizationType::Product {
                match self
                    .index_cache
                    .get_with_key(&PqPartitionKey::<S>::new(partition_id))
                    .await
                {
                    Some(data) => self.attach_pq_partition(&data).ok(),
                    None => None,
                }
            } else {
                self.index_cache
                    .get_with_key(&IVFPartitionKey::<S, Q>::new(partition_id))
                    .await
            };
            match entry {
                Some(entry) => {
                    metrics.record_index_cache_hit();
                    entries.insert(partition_id, entry);
                }
                None => uncached.push(partition_id),
            }
        }
        if uncached.len() < 2 {
            return Ok(entries);
        }

        let _load_timer = IndexTimer::new(metrics, IndexTiming::PartitionLoad);
        let io_stats = metrics.io_stats();
        let storages = self
            .storage
            .load_partitions(&uncached, planner, io_stats.clone())
            .await?;
        for (partition_id, storage) in uncached.into_iter().zip(storages) {
            metrics.record_index_cache_miss();
            info!(target: TRACE_IO_EVENTS, r#type=IO_TYPE_LOAD_VECTOR_PART, index_type="ivf", part_id=partition_id);
            metrics.record_part_load();
            // A flat sub-index holds no rows, so this reads nothing.
            let index = self.load_sub_index(partition_id, io_stats.clone()).await?;
            let entry = PartitionEntry::new(index, storage);
            let entry = if Q::quantization_type() == QuantizationType::Product {
                let data = PqPartitionData::from_entry(entry)?;
                let entry = self.attach_pq_partition(&data)?;
                self.index_cache
                    .insert_with_key(&PqPartitionKey::<S>::new(partition_id), Arc::new(data))
                    .await;
                entry
            } else {
                let entry = Arc::new(entry);
                self.index_cache
                    .insert_with_key(&IVFPartitionKey::<S, Q>::new(partition_id), entry.clone())
                    .await;
                entry
            };
            entries.insert(partition_id, entry);
        }
        Ok(entries)
    }
}

/// An index whose search preloaded some partitions: it prepares those from
/// their entries, held here so cache eviction cannot drop them before the
/// search scores them, and any other partition as the index does.
pub(super) struct PreloadedPartitions<S: IvfSubIndex + 'static, Q: Quantization + 'static> {
    index: Arc<IVFIndex<S, Q>>,
    entries: HashMap<usize, Arc<PartitionEntry<S, Q>>>,
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PreloadedPartitions<S, Q> {
    pub(super) fn new(
        index: Arc<IVFIndex<S, Q>>,
        entries: HashMap<usize, Arc<PartitionEntry<S, Q>>>,
    ) -> Self {
        Self { index, entries }
    }
}

impl<S: IvfSubIndex + 'static, Q: Quantization + 'static> PartitionSearchSource
    for PreloadedPartitions<S, Q>
{
    fn prepare_scored_partition(
        self: Arc<Self>,
        partition_id: usize,
        query: Arc<Query>,
        dist_q_c: f32,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
        raw_query_context: Option<Arc<RabitRawQueryContext>>,
        wait_for_prefilter: bool,
    ) -> BoxFuture<'static, Result<Box<dyn PreparedPartition>>> {
        let Some(entry) = self.entries.get(&partition_id).cloned() else {
            return self.index.clone().prepare_scored_partition(
                partition_id,
                query,
                dist_q_c,
                pre_filter,
                metrics,
                raw_query_context,
                wait_for_prefilter,
            );
        };
        async move {
            let prepared = self
                .index
                .prepare_partition(
                    partition_id,
                    query,
                    dist_q_c,
                    pre_filter,
                    metrics.as_ref(),
                    raw_query_context,
                    wait_for_prefilter,
                    std::future::ready(Ok(entry)),
                )
                .await?;
            Ok(Box::new(prepared) as Box<dyn PreparedPartition>)
        }
        .boxed()
    }

    fn load_batch_partition(
        self: Arc<Self>,
        partition_id: usize,
        pre_filter: Arc<dyn PreFilter>,
        metrics: Arc<dyn MetricsCollector>,
    ) -> BoxFuture<'static, Result<Box<dyn BatchPartition>>> {
        self.index
            .clone()
            .load_batch_partition(partition_id, pre_filter, metrics)
    }

    fn validate_partition_ids(&self, partitions: &UInt32Array, range: Range<usize>) -> Result<()> {
        self.index.validate_partition_ids(partitions, range)
    }

    fn raw_query_context(&self, query: &ArrayRef) -> Result<Option<Arc<RabitRawQueryContext>>> {
        self.index.raw_query_context(query)
    }

    fn scratch_pool(&self) -> Arc<QueryScratchPool> {
        self.index.scratch_pool()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rstest::rstest;

    fn lookup<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[rstest]
    #[case::unset(&[], Some(PlannerSetting::Session))]
    #[case::empty(&[(REQUEST_PLANNER_ENV, " ")], Some(PlannerSetting::Session))]
    #[case::off(&[(REQUEST_PLANNER_ENV, "off")], Some(PlannerSetting::Off))]
    #[case::warp_defaults(
        &[(REQUEST_PLANNER_ENV, "warp")],
        Some(PlannerSetting::Warp {
            parallelism: None,
            max_requests: None,
            epsilon: None,
            request_time: None,
        })
    )]
    #[case::warp_configured(
        &[
            (REQUEST_PLANNER_ENV, "warp"),
            (REQUEST_PLANNER_PARALLELISM_ENV, "16"),
            (REQUEST_PLANNER_MAX_REQUESTS_ENV, "32"),
            (REQUEST_PLANNER_EPSILON_ENV, "0.01"),
            (REQUEST_PLANNER_REQUEST_TIME_ENV, "25:3"),
        ],
        Some(PlannerSetting::Warp {
            parallelism: Some(16.0),
            max_requests: NonZeroUsize::new(32),
            epsilon: Some(0.01),
            request_time: Some(RequestTimeModel::parse("25:3").unwrap()),
        })
    )]
    #[case::bad_mode(&[(REQUEST_PLANNER_ENV, "on")], None)]
    #[case::bad_budget(&[(REQUEST_PLANNER_ENV, "warp"), (REQUEST_PLANNER_MAX_REQUESTS_ENV, "0")], None)]
    #[case::bad_parallelism(&[(REQUEST_PLANNER_ENV, "warp"), (REQUEST_PLANNER_PARALLELISM_ENV, "x")], None)]
    fn test_planner_setting(
        #[case] vars: &[(&str, &str)],
        #[case] expected: Option<PlannerSetting>,
    ) {
        let parsed = planner_setting_from(lookup(vars));
        match expected {
            Some(expected) => assert_eq!(parsed.unwrap(), expected),
            None => {
                let err = parsed.unwrap_err();
                assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
                assert!(
                    err.to_string().contains("LANCE_IVF_REQUEST_PLANNER"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn test_request_planner_resolution() {
        let session = RequestPlannerConfig {
            parallelism: 8.0,
            ..Default::default()
        };
        // Unset defers to the session, whichever it declares.
        assert!(
            request_planner_for(&PlannerSetting::Session, 64, None)
                .unwrap()
                .is_none()
        );
        let planner = request_planner_for(&PlannerSetting::Session, 64, Some(&session))
            .unwrap()
            .unwrap();
        assert_eq!(planner.config(), &session);
        // `off` overrides the session.
        assert!(
            request_planner_for(&PlannerSetting::Off, 64, Some(&session))
                .unwrap()
                .is_none()
        );
        // `warp` overrides it too, with `P` defaulting to the store's I/O
        // parallelism.
        let warp = PlannerSetting::Warp {
            parallelism: None,
            max_requests: None,
            epsilon: None,
            request_time: None,
        };
        let planner = request_planner_for(&warp, 64, Some(&session))
            .unwrap()
            .unwrap();
        assert_eq!(planner.config().parallelism, 64.0);
        assert_eq!(planner.config().request_time, RequestTimeModel::default());
        // Invalid parameters fail the open.
        let invalid = PlannerSetting::Warp {
            parallelism: Some(0.5),
            max_requests: None,
            epsilon: None,
            request_time: None,
        };
        let err = request_planner_for(&invalid, 64, None).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    }
}
