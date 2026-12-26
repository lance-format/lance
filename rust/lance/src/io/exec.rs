// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Execution nodes
//!
//! WARNING: Internal API with no stability guarantees.

use std::sync::Arc;

use arrow_array::{RecordBatch, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use lance_arrow::RecordBatchExt;
use lance_core::Result;

#[cfg(feature = "substrait")]
pub mod ann_proto;
pub(crate) mod column_width;
pub mod count_from_mask;
pub mod count_pushdown;
mod filter;
pub mod filtered_read;
#[cfg(feature = "substrait")]
pub mod filtered_read_proto;
pub mod fts;
#[cfg(test)]
pub(crate) mod index_join;
pub(crate) mod knn;
pub mod minhash;
mod optimizer;
pub mod ordered_index_scan;
mod prefilter_union;
mod projection;
mod pushdown_scan;
pub(crate) mod row_addr_mask;
mod rowids;
pub mod scalar_index;
mod scan;
#[cfg(feature = "substrait")]
pub mod table_identifier;
pub(crate) mod take;
#[cfg(test)]
pub mod testing;
pub mod topk_late_materialization;
pub mod utils;

pub use filter::LanceFilterExec;
pub use knn::{
    ANNIvfBatchExec, ANNIvfPartitionExec, ANNIvfSubIndexExec, BatchRefineExec,
    KNNVectorDistanceExec, MultivectorScoringExec, QUERY_INDEX_COL,
};
pub use lance_datafusion::planner::Planner;
pub use lance_index::scalar::expression::FilterPlan;
pub(crate) use lance_table_runtime::read_budget;
pub use minhash::{FlatMinHashExec, MinHashSearchExec};
pub use optimizer::get_physical_optimizer;
pub(crate) use optimizer::{WidenDictionaryKeys, optimizer_config, physical_optimizer};
pub use prefilter_union::PrefilterUnionExec;
pub use projection::project;
pub(crate) use projection::{
    arrow_descriptor_fields, export_blob_descriptors, with_field_metadata,
};
pub use pushdown_scan::{LancePushdownScanExec, ScanConfig};
pub use row_addr_mask::RowAddrMaskFilterExec;
pub use rowids::{AddRowAddrExec, AddRowIdExec, AddRowOffsetExec};
pub(crate) use scan::LanceStream;
pub use scan::{LanceScanConfig, LanceScanExec};
pub use take::TakeExec;
pub use utils::PreFilterSource;

/// The read budget's wait time, recorded into a plan's metrics.
pub(crate) fn budget_wait_time(
    time: datafusion::physical_plan::metrics::Time,
) -> read_budget::WaitTime {
    read_budget::WaitTime::new(move |waited| time.add_duration(waited))
}

/// Source provenance survives tombstone masking without changing the user's row IDs
/// or addresses. It is carried by the scan plan and dropped by the consumer.
#[derive(Clone, Debug)]
pub(crate) struct FragmentIdColumn(Arc<Field>);

impl FragmentIdColumn {
    pub(crate) fn new(name: &str) -> Self {
        Self(Arc::new(Field::new(name, DataType::UInt64, false)))
    }

    pub(crate) fn add_to_schema(&self, schema: &Schema) -> Schema {
        Schema::new_with_metadata(
            schema
                .fields()
                .iter()
                .cloned()
                .chain([self.0.clone()])
                .collect::<Vec<_>>(),
            schema.metadata().clone(),
        )
    }

    pub(crate) fn add_to_batch(
        &self,
        batch: &RecordBatch,
        fragment_id: usize,
    ) -> Result<RecordBatch> {
        let ids = UInt64Array::from_value(fragment_id as u64, batch.num_rows());
        Ok(batch.try_with_column(self.0.as_ref().clone(), Arc::new(ids))?)
    }
}

/// Declares which vesrion of the relational algebra we are producing
///
/// In order to enable plan pushdown (executing parts of the physical plan on different nodes)
/// we must treat the physical plan serialization and the inputs and outputs of phyical plan
/// nodes as part of the public API surface.
///
/// We should attempt to handle as many versions as possible on read paths.  This variable
/// controls which versions we support producing.
///
/// This includes changes to the proto serialization of physical plan nodes themselves or
/// changes to the format of the inputs or outputs of the nodes.
///
/// This does not include changes to the behavior of the nodes unless that behavior is a change
/// in semantic meaning.
///
/// Version 2 adds the mask domain to index results. Upgrade consumers before
/// allowing version 2 producers to send results across a plan boundary.
pub const LANCE_RELATIONAL_ALGEBRA_VERSION: u32 = 2;
