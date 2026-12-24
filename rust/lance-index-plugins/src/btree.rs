// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::ops::Bound;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion_common::ScalarValue;
use lance_index::pbold;
use lance_index::scalar::btree::BTreeIndexPlugin;
use lance_index::scalar::{AnyQuery, SargableQuery};
use lance_index_api::{
    BuildIndex, BuildJob, Clause, Error, FilterPlan, Finished, Guarantee, IndexDescriptor,
    IndexPlugin, IndexSegment, IndexStorage, Literal, OpenContext, OperatorPattern, Order,
    QueryIndex, Result, SegmentMeta, SegmentWriter, Stage, Task, TaskInput, function,
};
use serde::{Deserialize, Serialize};

use crate::{plugin_error, scalar};

/// Lance's BTREE index as a plugin: filters and ordered reads.
#[derive(Debug, Default)]
pub struct BTreePlugin {
    inner: BTreeIndexPlugin,
}

/// This plugin's private encoding of a planned filter.
#[derive(Debug, Serialize, Deserialize)]
enum Query {
    Range(Bound<Literal>, Bound<Literal>),
    In(Literal),
    IsNull,
}

const FUNCTIONS: [&str; 7] = [
    function::EQ,
    function::LT,
    function::LT_EQ,
    function::GT,
    function::GT_EQ,
    function::IN,
    function::IS_NULL,
];

fn constant(value: &Literal) -> Result<ScalarValue> {
    ScalarValue::try_from_array(&value.value, 0).map_err(plugin_error)
}

fn decode(query: &[u8]) -> Result<Box<dyn AnyQuery>> {
    let bound = |bound| {
        Ok::<_, Error>(match bound {
            Bound::Included(value) => Bound::Included(constant(&value)?),
            Bound::Excluded(value) => Bound::Excluded(constant(&value)?),
            Bound::Unbounded => Bound::Unbounded,
        })
    };
    Ok(Box::new(match serde_json::from_slice(query)? {
        Query::Range(low, high) => SargableQuery::Range(bound(low)?, bound(high)?),
        Query::In(values) => SargableQuery::IsIn(values.value),
        Query::IsNull => SargableQuery::IsNull(),
    }))
}

/// One range or list. More than that is left to Lance, which intersects the
/// results of separate searches.
fn plan(clauses: &[Clause]) -> Option<Query> {
    let range = |clause: &Clause| {
        let value = clause.args.first()?.clone();
        Some(match clause.function.as_str() {
            function::EQ => (Bound::Included(value.clone()), Bound::Included(value)),
            function::GT => (Bound::Excluded(value), Bound::Unbounded),
            function::GT_EQ => (Bound::Included(value), Bound::Unbounded),
            function::LT => (Bound::Unbounded, Bound::Excluded(value)),
            function::LT_EQ => (Bound::Unbounded, Bound::Included(value)),
            _ => return None,
        })
    };
    match clauses {
        [clause] if clause.function == function::IS_NULL => Some(Query::IsNull),
        [clause] if clause.function == function::IN => {
            Some(Query::In(clause.args.first()?.clone()))
        }
        [clause] => range(clause).map(|(low, high)| Query::Range(low, high)),
        [a, b] => match (range(a)?, range(b)?) {
            ((low, Bound::Unbounded), (Bound::Unbounded, high))
            | ((Bound::Unbounded, high), (low, Bound::Unbounded)) => Some(Query::Range(low, high)),
            _ => None,
        },
        _ => None,
    }
}

impl IndexStorage for BTreePlugin {
    fn descriptor(&self) -> IndexDescriptor {
        let details = prost_types::Any::from_msg(&pbold::BTreeIndexDetails::default());
        scalar::descriptor(&self.inner, &details.unwrap_or_default())
    }
}

impl IndexPlugin for BTreePlugin {
    fn as_query(&self) -> Option<&dyn QueryIndex> {
        Some(self)
    }

    fn as_build(&self) -> Option<&dyn BuildIndex> {
        Some(self)
    }
}

#[async_trait]
impl QueryIndex for BTreePlugin {
    fn operators(&self, _: &SegmentMeta) -> Result<Vec<OperatorPattern>> {
        Ok(FUNCTIONS
            .iter()
            .map(|function| OperatorPattern::new(*function, 0))
            .collect())
    }

    fn plan_filter(&self, _: &SegmentMeta, clauses: &[Clause]) -> Result<Option<FilterPlan>> {
        let Some(query) = plan(clauses) else {
            return Ok(None);
        };
        Ok(Some(FilterPlan {
            consumed: (0..clauses.len()).collect(),
            guarantee: Guarantee::Exact,
            query: serde_json::to_vec(&query)?.into(),
        }))
    }

    fn plan_ordered(&self, _: &SegmentMeta) -> Result<bool> {
        Ok(true)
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
impl BuildIndex for BTreePlugin {
    fn next_stage(&self, job: &BuildJob, done: &[Finished]) -> Result<Option<Stage>> {
        scalar::single_stage(&self.inner, job, done, Order::Value)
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
