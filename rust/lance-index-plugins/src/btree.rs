// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::cmp::Ordering;
use std::ops::Bound;
use std::sync::Arc;

use arrow_array::Array;
use async_trait::async_trait;
use datafusion_common::ScalarValue;
use lance_index::pbold;
use lance_index::scalar::btree::BTreeIndexPlugin;
use lance_index::scalar::{AnyQuery, SargableQuery};
use lance_index_api::{
    BuildIndex, BuildJob, Call, Error, FilterPlan, Finished, Guarantee, IndexDescriptor,
    IndexPlugin, IndexSegment, IndexStorage, Literal, OpenContext, Order, Predicate, QueryIndex,
    Result, SegmentMeta, SegmentWriter, Stage, Task, TaskInput, function,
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

type Range = (Bound<Literal>, Bound<Literal>);

/// The one range or list that answers `predicate`, if there is one. Lance
/// combines the results of separate searches for the rest.
fn plan(predicate: &Predicate) -> Result<Option<Query>> {
    Ok(match predicate {
        Predicate::Call(call) if call.function == function::IS_NULL => Some(Query::IsNull),
        Predicate::Call(call) if call.function == function::IN => constants(call).map(Query::In),
        Predicate::Call(call) => range(call).map(|(low, high)| Query::Range(low, high)),
        Predicate::And(terms) => intersect(terms)?.map(|(low, high)| Query::Range(low, high)),
        Predicate::Or(terms) => union(terms)?.map(Query::In),
        _ => None,
    })
}

fn constants(call: &Call) -> Option<Literal> {
    let (_, args) = call.column_first()?;
    match args.as_slice() {
        [value] => Some((*value).clone()),
        _ => None,
    }
}

fn range(call: &Call) -> Option<Range> {
    let value = constants(call)?;
    Some(match call.function.as_str() {
        function::EQ => (Bound::Included(value.clone()), Bound::Included(value)),
        function::GT => (Bound::Excluded(value), Bound::Unbounded),
        function::GT_EQ => (Bound::Included(value), Bound::Unbounded),
        function::LT => (Bound::Unbounded, Bound::Excluded(value)),
        function::LT_EQ => (Bound::Unbounded, Bound::Included(value)),
        _ => return None,
    })
}

/// The range that satisfies every term.
fn intersect(terms: &[Predicate]) -> Result<Option<Range>> {
    let mut all = (Bound::Unbounded, Bound::Unbounded);
    for term in terms {
        let Predicate::Call(call) = term else {
            return Ok(None);
        };
        let Some((low, high)) = range(call) else {
            return Ok(None);
        };
        let (Some(low), Some(high)) = (
            tighter(all.0, low, Ordering::Greater)?,
            tighter(all.1, high, Ordering::Less)?,
        ) else {
            return Ok(None);
        };
        all = (low, high);
    }
    // A range that nothing satisfies is for Lance to answer from the terms.
    if let (
        Bound::Included(low) | Bound::Excluded(low),
        Bound::Included(high) | Bound::Excluded(high),
    ) = (&all.0, &all.1)
    {
        let both_included = matches!(all, (Bound::Included(_), Bound::Included(_)));
        match constant(low)?.partial_cmp(&constant(high)?) {
            Some(Ordering::Less) => {}
            Some(Ordering::Equal) if both_included => {}
            _ => return Ok(None),
        }
    }
    Ok(Some(all))
}

/// The bound that rules out more, where a value on the `side` of another does.
/// `None` if the two cannot be compared.
fn tighter(a: Bound<Literal>, b: Bound<Literal>, side: Ordering) -> Result<Option<Bound<Literal>>> {
    let order = match (&a, &b) {
        (Bound::Unbounded, _) => return Ok(Some(b)),
        (_, Bound::Unbounded) => return Ok(Some(a)),
        (Bound::Included(x) | Bound::Excluded(x), Bound::Included(y) | Bound::Excluded(y)) => {
            constant(x)?.partial_cmp(&constant(y)?)
        }
    };
    Ok(order.map(|order| match order {
        Ordering::Equal if matches!(a, Bound::Excluded(_)) => a,
        Ordering::Equal => b,
        order if order == side => a,
        _ => b,
    }))
}

/// The list of values that satisfy at least one term.
fn union(terms: &[Predicate]) -> Result<Option<Literal>> {
    let mut lists = Vec::with_capacity(terms.len());
    for term in terms {
        let Predicate::Call(call) = term else {
            return Ok(None);
        };
        if call.function != function::EQ && call.function != function::IN {
            return Ok(None);
        }
        let Some(values) = constants(call) else {
            return Ok(None);
        };
        lists.push(values);
    }
    let Some(first) = lists.first() else {
        return Ok(None);
    };
    if lists.iter().any(|list| list.field != first.field) {
        return Ok(None);
    }
    let values = lists
        .iter()
        .map(|list| list.value.as_ref())
        .collect::<Vec<&dyn Array>>();
    Ok(Some(Literal {
        field: first.field.clone(),
        value: arrow_select::concat::concat(&values)?,
    }))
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
    fn functions(&self, _: &SegmentMeta) -> Result<Vec<String>> {
        Ok(FUNCTIONS.map(str::to_string).to_vec())
    }

    fn plan_filter(&self, _: &SegmentMeta, predicate: &Predicate) -> Result<Option<FilterPlan>> {
        let Some(query) = plan(predicate)? else {
            return Ok(None);
        };
        Ok(Some(FilterPlan {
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
