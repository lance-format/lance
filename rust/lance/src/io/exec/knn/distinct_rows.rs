// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, UInt64Type};
use arrow_array::{Float32Array, RecordBatch, UInt64Array};
use arrow_schema::SortOptions;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties, SendableRecordBatchStream,
};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{
    Distribution, EquivalenceProperties, LexOrdering, Partitioning, PhysicalExpr, PhysicalSortExpr,
};
use futures::{TryStreamExt, stream};
use lance_core::ROW_ID;
use lance_index::vector::DIST_COL;

use super::KNN_INDEX_SCHEMA;

/// One candidate entry of a row, ordered by distance (nulls last, in Arrow's float
/// order) and then by row id, as a sort on `(_distance, _rowid)` orders it.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    distance: Option<f32>,
    row_id: u64,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        let distance = match (self.distance, other.distance) {
            (Some(a), Some(b)) => a.total_cmp(&b),
            (None, Some(_)) => Ordering::Greater,
            (Some(_), None) => Ordering::Less,
            (None, None) => Ordering::Equal,
        };
        distance.then_with(|| self.row_id.cmp(&other.row_id))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Candidate {}

/// Keeps the entries that a reader of the sorted candidates sees before the
/// first entry of the row after its first `rows` distinct rows.
///
/// A row with several vectors has several entries. The kept rows are the
/// `rows` rows whose closest entries come first; every kept entry comes before
/// the closest entry of the next row (the cutoff). Entries at or past the
/// cutoff are dropped as they arrive, so at most `rows` rows are held.
struct DistinctRowPrefix {
    rows: usize,
    entries: BTreeSet<Candidate>,
    closest: HashMap<u64, Candidate>,
    closest_order: BTreeSet<Candidate>,
    cutoff: Option<Candidate>,
}

impl DistinctRowPrefix {
    fn new(rows: usize) -> Self {
        Self {
            rows,
            entries: BTreeSet::new(),
            closest: HashMap::new(),
            closest_order: BTreeSet::new(),
            cutoff: None,
        }
    }

    fn push(&mut self, entry: Candidate) {
        if self.cutoff.is_some_and(|cutoff| entry >= cutoff) {
            return;
        }
        self.entries.insert(entry);
        match self.closest.entry(entry.row_id) {
            Entry::Occupied(mut closest) => {
                if entry < *closest.get() {
                    self.closest_order.remove(closest.get());
                    self.closest_order.insert(entry);
                    closest.insert(entry);
                }
            }
            Entry::Vacant(closest) => {
                closest.insert(entry);
                self.closest_order.insert(entry);
            }
        }
        while self.closest_order.len() > self.rows {
            // The row whose closest entry comes last is the first row past the
            // limit. The other rows' closest entries come before it, so only
            // their farther entries go with it.
            let cutoff = self
                .closest_order
                .pop_last()
                .expect("more than `rows` rows");
            self.closest.remove(&cutoff.row_id);
            while self.entries.last().is_some_and(|last| *last >= cutoff) {
                self.entries.pop_last();
            }
            self.cutoff = Some(cutoff);
        }
    }

    fn into_batch(self) -> Result<RecordBatch> {
        let distances = Float32Array::from_iter(self.entries.iter().map(|e| e.distance));
        let row_ids = UInt64Array::from_iter_values(self.entries.iter().map(|e| e.row_id));
        Ok(RecordBatch::try_new(
            KNN_INDEX_SCHEMA.clone(),
            vec![Arc::new(distances), Arc::new(row_ids)],
        )?)
    }
}

fn candidate_ordering() -> LexOrdering {
    LexOrdering::new([DIST_COL, ROW_ID].into_iter().enumerate().map(|(i, name)| {
        PhysicalSortExpr::new(
            Arc::new(Column::new(name, i)),
            SortOptions {
                descending: false,
                nulls_first: false,
            },
        )
    }))
    .expect("two sort keys")
}

/// Sorts the candidates of one query vector of a multivector search by
/// `(_distance, _rowid)`, keeping only the entries the scoring reads: those
/// before the first entry of the row after the first `rows` distinct rows.
///
/// The index returns one entry per vector of a row, so a plain limit on the
/// entries could hold the vectors of only a few rows. Unlike a full sort, this
/// holds at most the entries of `rows` rows, and reserves no merge memory per
/// query vector.
#[derive(Debug)]
pub struct DistinctRowCandidatesExec {
    input: Arc<dyn ExecutionPlan>,
    rows: usize,
    properties: Arc<PlanProperties>,
}

impl DistinctRowCandidatesExec {
    pub fn try_new(input: Arc<dyn ExecutionPlan>, rows: usize) -> Result<Self> {
        let schema = input.schema();
        for name in [DIST_COL, ROW_ID] {
            let field = schema.field_with_name(name)?;
            if field.data_type() != KNN_INDEX_SCHEMA.field_with_name(name)?.data_type() {
                return Err(DataFusionError::Internal(format!(
                    "DistinctRowCandidatesExec: unexpected type {} of {name}",
                    field.data_type()
                )));
            }
        }
        Ok(Self {
            input,
            rows,
            properties: Arc::new(PlanProperties::new(
                EquivalenceProperties::new_with_orderings(
                    KNN_INDEX_SCHEMA.clone(),
                    [candidate_ordering()],
                ),
                Partitioning::UnknownPartitioning(1),
                EmissionType::Final,
                Boundedness::Bounded,
            )),
        })
    }

    async fn select(mut input: SendableRecordBatchStream, rows: usize) -> Result<RecordBatch> {
        let mut prefix = DistinctRowPrefix::new(rows);
        while let Some(batch) = input.try_next().await? {
            let distances = batch[DIST_COL].as_primitive::<Float32Type>();
            let row_ids = batch[ROW_ID].as_primitive::<UInt64Type>();
            for (distance, row_id) in distances.iter().zip(row_ids.iter()) {
                let Some(row_id) = row_id else {
                    return Err(DataFusionError::Internal(
                        "DistinctRowCandidatesExec: null row id".into(),
                    ));
                };
                prefix.push(Candidate { distance, row_id });
            }
        }
        prefix.into_batch()
    }
}

impl DisplayAs for DistinctRowCandidatesExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}: rows={}", self.name(), self.rows)
    }
}

impl ExecutionPlan for DistinctRowCandidatesExec {
    fn name(&self) -> &str {
        "DistinctRowCandidatesExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let [input]: [Arc<dyn ExecutionPlan>; 1] = children.try_into().map_err(|_| {
            DataFusionError::Internal("DistinctRowCandidatesExec requires one child".into())
        })?;
        Ok(Arc::new(Self::try_new(input, self.rows)?))
    }
    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let batch_size = context.session_config().batch_size();
        let input = self.input.execute(partition, context)?;
        let rows = self.rows;
        let batches =
            stream::once(Self::select(input, rows))
                .map_ok(move |batch| {
                    let num_rows = batch.num_rows();
                    stream::iter((0..num_rows).step_by(batch_size).map(move |offset| {
                        Ok(batch.slice(offset, batch_size.min(num_rows - offset)))
                    }))
                })
                .try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            batches,
        )))
    }
    fn supports_limit_pushdown(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(distance: f32, row_id: u64) -> Candidate {
        Candidate {
            distance: Some(distance),
            row_id,
        }
    }

    /// The scoring's own reading of a sorted input: entries up to the first
    /// entry of the row past the limit.
    fn read_prefix(mut entries: Vec<Candidate>, rows: usize) -> Vec<(u64, f32)> {
        entries.sort();
        let mut seen = std::collections::HashSet::new();
        let mut read = Vec::new();
        for e in entries {
            if !seen.contains(&e.row_id) {
                if seen.len() >= rows {
                    break;
                }
                seen.insert(e.row_id);
            }
            read.push((e.row_id, e.distance.unwrap()));
        }
        read
    }

    #[test]
    fn keeps_the_sorted_prefix_of_the_first_distinct_rows() {
        // Rows with several entries, in an order where rows evicted early come
        // back with closer entries later.
        let mut state = 7_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        for rows in [1, 2, 3, 5, 8, 50] {
            let entries = (0..400)
                .map(|_| entry((next() % 97) as f32 / 8.0, next() % 23))
                .collect::<Vec<_>>();
            let mut prefix = DistinctRowPrefix::new(rows);
            for e in &entries {
                prefix.push(*e);
            }
            let batch = prefix.into_batch().unwrap();
            let kept = batch[ROW_ID]
                .as_primitive::<UInt64Type>()
                .values()
                .iter()
                .copied()
                .zip(
                    batch[DIST_COL]
                        .as_primitive::<Float32Type>()
                        .values()
                        .iter()
                        .copied(),
                )
                .collect::<Vec<_>>();
            let mut expected = read_prefix(entries, rows);
            expected.dedup();
            assert_eq!(kept, expected, "rows={rows}");
        }
    }
}
