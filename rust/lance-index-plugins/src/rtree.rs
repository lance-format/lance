// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use async_trait::async_trait;
use datafusion_common::ScalarValue;
use lance_geo::query::{GeoQuery, RelationQuery};
use lance_geo::rtree::RTreeIndexPlugin;
use lance_index::pb::RTreeIndexDetails;
use lance_index::scalar::AnyQuery;
use lance_index_api::{
    BuildIndex, BuildJob, Clause, FilterPlan, Finished, Guarantee, IndexDescriptor, IndexPlugin,
    IndexSegment, IndexStorage, Literal, OpenContext, OperatorPattern, Order, QueryIndex, Result,
    SegmentMeta, SegmentWriter, Stage, Task, TaskInput, function,
};

use crate::{plugin_error, scalar};

/// Lance's RTREE index as a plugin: filters it answers loosely, from bounding
/// boxes, so that Lance checks each row afterwards.
#[derive(Debug, Default)]
pub struct RTreePlugin {
    inner: RTreeIndexPlugin,
}

/// Every one of these is false for geometries whose bounding boxes are apart.
const FUNCTIONS: [&str; 8] = [
    "st_intersects",
    "st_contains",
    "st_within",
    "st_touches",
    "st_crosses",
    "st_overlaps",
    "st_covers",
    "st_coveredby",
];

/// `None` asks for null geometries.
fn decode(query: &[u8]) -> Result<Box<dyn AnyQuery>> {
    let geometry: Option<Literal> = serde_json::from_slice(query)?;
    Ok(Box::new(match geometry {
        None => GeoQuery::IsNull,
        Some(geometry) => GeoQuery::IntersectQuery(RelationQuery {
            value: ScalarValue::try_from_array(&geometry.value, 0).map_err(plugin_error)?,
            field: geometry.field,
        }),
    }))
}

impl IndexStorage for RTreePlugin {
    fn descriptor(&self) -> IndexDescriptor {
        let details = prost_types::Any::from_msg(&RTreeIndexDetails::default());
        scalar::descriptor(&self.inner, &details.unwrap_or_default())
    }
}

impl IndexPlugin for RTreePlugin {
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        Some(self)
    }

    fn as_build(&self) -> Option<&dyn BuildIndex> {
        Some(self)
    }
}

#[async_trait]
impl QueryIndex for RTreePlugin {
    fn operators(&self, _: &SegmentMeta) -> Result<Vec<OperatorPattern>> {
        Ok(FUNCTIONS
            .iter()
            .flat_map(|function| [0, 1].map(|key_arg| OperatorPattern::new(*function, key_arg)))
            .chain([OperatorPattern::new(function::IS_NULL, 0)])
            .collect())
    }

    fn plan_filter(&self, _: &SegmentMeta, clauses: &[Clause]) -> Result<Option<FilterPlan>> {
        // Lance intersects the results of separate searches.
        let [clause] = clauses else {
            return Ok(None);
        };
        let geometry = match clause.args.as_slice() {
            [] => None,
            [geometry] if geometry.value.is_valid(0) => Some(geometry),
            _ => return Ok(None),
        };
        Ok(Some(FilterPlan {
            consumed: vec![0],
            guarantee: Guarantee::Superset,
            query: serde_json::to_vec(&geometry)?.into(),
        }))
    }

    async fn open(
        &self,
        segment: &SegmentMeta,
        context: OpenContext,
    ) -> Result<Arc<dyn IndexSegment>> {
        scalar::open(&self.inner, segment, context, decode).await
    }
}

#[async_trait]
impl BuildIndex for RTreePlugin {
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>> {
        scalar::single_stage(&self.inner, job, done, Order::Any)
    }

    async fn run_task(
        &self,
        task: &Task,
        input: TaskInput,
        output: Arc<dyn SegmentWriter>,
    ) -> Result<Option<SegmentMeta>> {
        scalar::build(&self.inner, task, input, output.as_ref())
            .await
            .map(Some)
    }
}
