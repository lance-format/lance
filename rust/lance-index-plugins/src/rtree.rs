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
    Arg, BuildIndex, BuildJob, FilterPlan, Finished, Guarantee, IndexDescriptor, IndexPlugin,
    IndexSegment, IndexStorage, Literal, OpenContext, Order, Predicate, QueryIndex, Result,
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
    fn functions(&self, _: &SegmentMeta) -> Result<Vec<String>> {
        let functions = FUNCTIONS.iter().chain([&function::IS_NULL]);
        Ok(functions.map(ToString::to_string).collect())
    }

    fn plan_filter(&self, _: &SegmentMeta, predicate: &Predicate) -> Result<Option<FilterPlan>> {
        // Lance combines the results of separate searches.
        let Predicate::Call(call) = predicate else {
            return Ok(None);
        };
        // Boxes overlap or not regardless of which argument is the column.
        let geometry = match call.args.as_slice() {
            [Arg::Column(_)] if call.function == function::IS_NULL => None,
            [Arg::Column(_), Arg::Literal(geometry)] | [Arg::Literal(geometry), Arg::Column(_)]
                if geometry.value.is_valid(0) =>
            {
                Some(geometry)
            }
            _ => return Ok(None),
        };
        Ok(Some(FilterPlan {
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
