// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Resolve a flushed primary key before reading its projected payload.

use std::fmt;
use std::pin::Pin;
use std::sync::Arc;

use arrow_array::RecordBatch;
use datafusion::common::ScalarValue;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DFResult};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::{EquivalenceProperties, Partitioning, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use futures::{Stream, TryStreamExt};
use lance_core::datatypes::Schema;
use lance_core::{Error, Result};
use lance_datafusion::projection::ProjectionPlan;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::{SargableQuery, SearchResult};

use crate::Dataset;
use crate::dataset::fragment::{FileFragment, FragReadConfig};
use crate::dataset::mem_wal::scanner::block_list::{load_pk_index, on_disk_pk_key};

/// The primary-key probe keys of a lookup arm.
#[derive(Debug, Clone)]
enum PkLookupKeys {
    /// One key, or the tuple-encoded composite key; `ScalarValue::Null` never
    /// matches.
    Single(ScalarValue),
    /// Several typed values for a single-column primary key.
    Many(Vec<ScalarValue>),
}

/// A lazy PK-sidecar probe followed by fragment takes of live matching rows.
/// Kept below the bloom guard and newest-first coalesce so skipped generations
/// perform neither index probes nor payload reads.
#[derive(Debug)]
pub(in crate::dataset::mem_wal::scanner) struct SsTablePointLookupExec {
    dataset: Arc<Dataset>,
    keys: PkLookupKeys,
    projection: Arc<ProjectionPlan>,
    properties: Arc<PlanProperties>,
}

impl SsTablePointLookupExec {
    pub fn try_new(
        dataset: Arc<Dataset>,
        values: &[ScalarValue],
        projection: Schema,
    ) -> Result<Self> {
        // SQL equality never matches a NULL, including a component of a tuple.
        let key = if values.iter().any(ScalarValue::is_null) {
            ScalarValue::Null
        } else {
            on_disk_pk_key(values)?
        };
        Self::with_keys(dataset, PkLookupKeys::Single(key), projection)
    }

    /// Probe several keys of a single-column primary key with one BTree
    /// `IsIn` query and one payload read per fragment that holds a match.
    pub fn try_new_many(
        dataset: Arc<Dataset>,
        keys: &[ScalarValue],
        projection: Schema,
    ) -> Result<Self> {
        // SQL `IN` never matches a NULL.
        let mut keys: Vec<ScalarValue> = keys.iter().filter(|k| !k.is_null()).cloned().collect();
        let keys = if keys.is_empty() {
            PkLookupKeys::Single(ScalarValue::Null)
        } else if keys.len() == 1 {
            PkLookupKeys::Single(keys.remove(0))
        } else {
            PkLookupKeys::Many(keys)
        };
        Self::with_keys(dataset, keys, projection)
    }

    fn with_keys(dataset: Arc<Dataset>, keys: PkLookupKeys, projection: Schema) -> Result<Self> {
        let projection = Arc::new(ProjectionPlan::from_schema(dataset.clone(), &projection)?);
        let schema = Arc::new(projection.output_schema()?);
        Ok(Self {
            dataset,
            keys,
            projection,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new(schema),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Incremental,
                Boundedness::Bounded,
            )),
        })
    }
}

impl DisplayAs for SsTablePointLookupExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.keys {
            PkLookupKeys::Single(key) => write!(
                f,
                "SsTablePointLookupExec: uri={}, key={}",
                self.dataset.uri(),
                key
            ),
            PkLookupKeys::Many(keys) => match t {
                DisplayFormatType::Verbose => write!(
                    f,
                    "SsTablePointLookupExec: uri={}, keys={} ({keys:?})",
                    self.dataset.uri(),
                    keys.len(),
                ),
                DisplayFormatType::Default | DisplayFormatType::TreeRender => write!(
                    f,
                    "SsTablePointLookupExec: uri={}, keys={}",
                    self.dataset.uri(),
                    keys.len(),
                ),
            },
        }
    }
}

impl ExecutionPlan for SsTablePointLookupExec {
    fn name(&self) -> &str {
        "SsTablePointLookupExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DFResult<TreeNodeRecursion>,
    ) -> DFResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return Err(DataFusionError::Internal(
                "SsTablePointLookupExec requires no children".to_string(),
            ));
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(DataFusionError::Internal(format!(
                "SsTablePointLookupExec expected partition 0, got {partition}"
            )));
        }
        let dataset = self.dataset.clone();
        let keys = self.keys.clone();
        let projection = self.projection.clone();
        let schema = self.schema();
        // Stop stream adapters' Send proofs at a trait object rather than
        // repeatedly traversing the row read's nested future types.
        let stream: Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>> = match keys {
            PkLookupKeys::Single(key) => {
                let lookup: futures::future::BoxFuture<'static, DFResult<RecordBatch>> =
                    Box::pin(async move {
                        take_matching_row(dataset, key, projection)
                            .await
                            .map_err(Into::into)
                    });
                Box::pin(futures::stream::once(lookup))
            }
            PkLookupKeys::Many(keys) => {
                let empty_schema = schema.clone();
                Box::pin(
                    futures::stream::once(async move {
                        let matched = matching_fragments(dataset, &keys)
                            .await
                            .map_err(DataFusionError::from)?;
                        let inner: Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>> =
                            if matched.is_empty() {
                                let empty = RecordBatch::new_empty(empty_schema);
                                Box::pin(futures::stream::once(async move { Ok(empty) }))
                            } else {
                                stream_matched_fragments(matched, projection)
                            };
                        Ok::<_, DataFusionError>(inner)
                    })
                    .try_flatten(),
                )
            }
        };
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }
}

async fn take_matching_row(
    dataset: Arc<Dataset>,
    key: ScalarValue,
    projection: Arc<ProjectionPlan>,
) -> Result<RecordBatch> {
    let empty = || {
        projection
            .output_schema()
            .map(|s| RecordBatch::new_empty(Arc::new(s)))
    };
    if key.is_null() {
        return empty();
    }
    let index = load_pk_index(&dataset).await?;
    let SearchResult::Exact(matches) = index
        .search(&SargableQuery::Equals(key), &NoOpMetricsCollector)
        .await?
    else {
        return Err(Error::internal(
            "SSTable PK BTree returned an inexact result",
        ));
    };
    let row_addrs = matches.true_rows();
    let mut positions = row_addrs
        .row_addrs()
        .ok_or_else(|| Error::internal("SSTable PK BTree returned unbounded row positions"))?
        .map(u64::from)
        .peekable();

    // The sidecar holds global physical positions, not logical offsets (which
    // exclude superseded versions) or dataset row IDs. Translate using physical
    // fragment lengths, and skip deleted versions before reading any payload.
    let mut fragment_start = 0u64;
    for fragment in dataset.get_fragments() {
        if positions.peek().is_none() {
            return empty();
        }
        let fragment_end = fragment_start
            .checked_add(fragment.physical_rows().await? as u64)
            .ok_or_else(|| Error::internal("SSTable physical row count overflow"))?;
        if positions.peek().is_some_and(|p| *p < fragment_end) {
            let deleted = fragment.get_deletion_vector().await?;
            while let Some(position) = positions.next_if(|p| *p < fragment_end) {
                let offset = u32::try_from(position - fragment_start)
                    .map_err(|e| Error::internal(format!("SSTable row offset: {e}")))?;
                if deleted.as_ref().is_some_and(|d| d.contains(offset)) {
                    continue;
                }
                // Dataset-level takes convert JSONB to Arrow JSON. Keep the
                // storage representation here for generation reconciliation.
                let batch = fragment
                    .take_rows(
                        &[offset],
                        &projection.physical_projection.to_bare_schema(),
                        FragReadConfig::default(),
                    )
                    .await?;
                return projection.project_batch(batch).await;
            }
        }
        fragment_start = fragment_end;
    }
    if let Some(position) = positions.next() {
        return Err(Error::corrupt_file(
            dataset.table_state.base.clone(),
            format!("SSTable PK row position {position} exceeds {fragment_start} physical rows"),
        ));
    }
    empty()
}

/// Resolve every matched key against one BTree `IsIn` query, returning the
/// live offsets per fragment in manifest (physical) order. Flush masks
/// superseded earlier offsets in the generation's deletion vector so each key
/// has at most one live row; walking fragments in physical order also matches
/// `take_matching_row` if un-deduped test data leaves multiple live copies.
async fn matching_fragments(
    dataset: Arc<Dataset>,
    keys: &[ScalarValue],
) -> Result<Vec<(FileFragment, Vec<u32>)>> {
    let index = load_pk_index(&dataset).await?;
    let needles = ScalarValue::iter_to_array(keys.iter().cloned())?;
    let SearchResult::Exact(matches) = index
        .search(&SargableQuery::IsIn(needles), &NoOpMetricsCollector)
        .await?
    else {
        return Err(Error::internal(
            "SSTable PK BTree returned an inexact result",
        ));
    };
    let row_addrs = matches.true_rows();
    let mut positions = row_addrs
        .row_addrs()
        .ok_or_else(|| Error::internal("SSTable PK BTree returned unbounded row positions"))?
        .map(u64::from)
        .peekable();

    let mut matched = Vec::new();
    let mut fragment_start = 0u64;
    for fragment in dataset.get_fragments() {
        if positions.peek().is_none() {
            break;
        }
        let fragment_end = fragment_start
            .checked_add(fragment.physical_rows().await? as u64)
            .ok_or_else(|| Error::internal("SSTable physical row count overflow"))?;
        if positions.peek().is_some_and(|p| *p < fragment_end) {
            let deleted = fragment.get_deletion_vector().await?;
            let mut offsets = Vec::new();
            while let Some(position) = positions.next_if(|p| *p < fragment_end) {
                let offset = u32::try_from(position - fragment_start)
                    .map_err(|e| Error::internal(format!("SSTable row offset: {e}")))?;
                if deleted.as_ref().is_some_and(|d| d.contains(offset)) {
                    continue;
                }
                offsets.push(offset);
            }
            if !offsets.is_empty() {
                matched.push((fragment, offsets));
            }
        }
        fragment_start = fragment_end;
    }
    if let Some(position) = positions.next() {
        return Err(Error::corrupt_file(
            dataset.table_state.base.clone(),
            format!("SSTable PK row position {position} exceeds {fragment_start} physical rows"),
        ));
    }
    Ok(matched)
}

/// Take each matched fragment's live offsets as one projected batch, in
/// manifest order.
fn stream_matched_fragments(
    matched: Vec<(FileFragment, Vec<u32>)>,
    projection: Arc<ProjectionPlan>,
) -> Pin<Box<dyn Stream<Item = DFResult<RecordBatch>> + Send>> {
    Box::pin(futures::stream::try_unfold(
        (matched.into_iter(), projection),
        |(mut remaining, projection)| async move {
            let Some((fragment, offsets)) = remaining.next() else {
                return Ok(None);
            };
            // Dataset-level takes convert JSONB to Arrow JSON. Keep the
            // storage representation here for generation reconciliation.
            let batch = fragment
                .take_rows(
                    &offsets,
                    &projection.physical_projection.to_bare_schema(),
                    FragReadConfig::default(),
                )
                .await
                .map_err(DataFusionError::from)?;
            let batch = projection
                .project_batch(batch)
                .await
                .map_err(DataFusionError::from)?;
            Ok(Some((batch, (remaining, projection))))
        },
    ))
}
