// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A scalar index over the elements of a `list<struct>` column.
//!
//! [`ListElementIndex`] answers the per-element predicate
//!
//! ```sql
//! any_element(detections, 'label = ''car'' AND confidence > 0.9')
//! ```
//!
//! (see [`AnyElementUdf`]) from an index, keeping one row
//! per list. It holds one entry per list element: the key is a tuple of the
//! element's `keys` fields, here `(label, confidence)`, encoded with Arrow's row
//! format (ascending, nulls first), whose bytes compare like the tuples they
//! encode; the posting is the row address of the list that holds the element.
//! The entries live in an ordinary B-tree over the binary keys, which this
//! index wraps the way the JSON index wraps its target.
//!
//! # Queries
//!
//! The predicate is parsed against the element's fields and planned with the
//! tuple planner ([`plan_tuple_predicate`]) over the key fields. An equality
//! (or `IN`) prefix and a range on the next key become seeks in the B-tree's
//! key space, one per prefix tuple and range; an equality on the first key
//! alone is a prefix range. Every key tuple comes from one element, so all
//! conditions of a seek hold on the same element. Two matching elements of one
//! list give the same row address, which the row-address set keeps once.
//!
//! - Every conjunct planned: the answer is exact.
//! - Some conjunct the tuple query does not express (a non-key field such as
//!   `area`, or a key condition it cannot seek): the answer is a superset and
//!   the scan rechecks it with `any_element` itself.
//! - No conjunct fixes the first key: the index declines, and the filter is
//!   evaluated by `any_element` on every row.
//!
//! # Nulls
//!
//! `any_element` is NULL for a NULL list, and for a list with no matching
//! element but some element on which the predicate is UNKNOWN: no conjunct is
//! FALSE and at least one is UNKNOWN. Those rows matter only under `NOT`, and
//! the index reports them when asked to track nulls. A NULL list is stored as a
//! NULL key. When every conjunct is a key condition that is UNKNOWN exactly
//! when its key is NULL, the predicate is UNKNOWN on an element exactly when a
//! non-empty set of the constrained keys is NULL and the rest match, so one
//! seek per such combination finds those elements. A NULL element is stored
//! as NULL in every key. Otherwise (a residual conjunct, a NULL literal, a
//! null-sensitive test, or too many combinations) the answer is not exact, so
//! the scan rechecks and `NOT` falls back to evaluating `any_element`.
//!
//! # Maintenance
//!
//! Update, remap and fragment coverage delegate to the B-tree. New rows are
//! exploded and encoded the same way as at training. So does the fragment
//! reuse index: the B-tree translates the row addresses it returns, whether
//! the history is handed to it as a legacy remapper or a batch one.

use std::{collections::HashSet, ops::Bound, sync::Arc};

use arrow::compute::{cast, concat, nullif, take};
use arrow::row::{RowConverter, SortField};
use arrow_array::{
    Array, ArrayRef, BooleanArray, GenericListArray, OffsetSizeTrait, RecordBatch, StructArray,
    UInt32Array, UInt64Array, cast::AsArray, new_null_array,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, SortOptions};
use datafusion_common::{DataFusionError, ScalarValue, tree_node::TreeNode};
use datafusion_execution::{SendableRecordBatchStream, memory_pool::MemoryPool};
use datafusion_expr::{Expr, Operator, ScalarUDF, expr::ScalarFunction, utils::split_conjunction};
use datafusion_physical_expr::{PhysicalSortExpr, expressions::Column};
use datafusion_physical_plan::{
    ExecutionPlan, sorts::sort::SortExec, stream::RecordBatchStreamAdapter,
};
use futures::{StreamExt, TryStreamExt, future::Either, stream};
use lance_core::{
    Error, ROW_ADDR, Result,
    cache::LanceCache,
    datatypes::{FieldId, LogicalType},
    deepsize::DeepSizeOf,
    utils::row_addr_remap::RowAddrRemap,
};
use lance_datafusion_exec::exec::{
    LanceExecutionOptions, OneShotExec, execute_plan, execute_plan_with_pool, new_session_config,
};
use lance_datafusion_exec::udf::element::{ANY_ELEMENT, AnyElementUdf, any_element_predicate};
use lance_derive::async_trait;
use lance_index_core::remapping::{BatchRowIdRemapper, RowAddrTranslator};
use lance_select::{NullableRowAddrSet, RowAddrTreeMap, RowSetOps};
use prost::Message;
use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::{
    Index, IndexType,
    metrics::MetricsCollector,
    pb::{ListElementIndexDetails, ListElementKeyEncoding},
    scalar::{
        AnyQuery, CreatedIndex, IndexStore, OldIndexDataFilter, RowIdRemapper, SargableQuery,
        ScalarIndex, ScalarIndexParams, SearchOptions, SearchResult, UpdateCriteria,
        btree::{BTREE_ROW_ADDR_DOMAIN_VERSION, BTreeIndex, BTreeIndexPlugin},
        expression::{IndexedExpression, ScalarQueryParser},
        memory_pool::{default_scalar_memory_pool, pool_limit_bytes},
        registry::{
            BasicTrainer, ScalarIndexLoad, ScalarIndexPlugin, TrainingCriteria, TrainingOrdering,
            TrainingRequest, VALUE_COLUMN_NAME, single_flight_store_bound_open,
        },
        tuple::{KeyRange, KeyValues, TupleQuery, planner::plan_tuple_predicate},
    },
};

/// The format version of a list-element index segment, as recorded in
/// `IndexMetadata::index_version`. Every version stores row addresses.
pub const LIST_ELEMENT_INDEX_VERSION: u32 = 0;

/// The most seeks the NULL rows of one query may cost; beyond it the answer is
/// not exact (and `NOT` falls back to the scan).
const MAX_NULL_SEEKS: usize = 8192;

/// The plugin's display name. The registry derives the name users pass to
/// [`ScalarIndexParams`], `listelement`, from the details message instead.
const INDEX_TYPE_NAME: &str = "ListElement";

/// The namespace, within the index's cache, of the B-tree that holds its
/// entries.
const TARGET_CACHE_PREFIX: &str = "element_target";

/// Training parameters, as JSON: `{"keys": ["label", "confidence"]}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ListElementIndexParams {
    /// Fields of the list's struct elements that form the key, in key order.
    pub keys: Vec<String>,
    /// Rows per B-tree page; the B-tree's default when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zone_size: Option<u64>,
}

// ---------------------------------------------------------------------------
// Key encoding
// ---------------------------------------------------------------------------

/// The key fields of one index and their Arrow row encoding.
#[derive(Debug, Clone, PartialEq)]
struct KeyCodec {
    /// Key names and types, all nullable. The names are the ones the column
    /// has now: Lance resolves `field_ids` to them before handing the details
    /// to the plugin.
    fields: Fields,
    /// The Lance field IDs of the keys, parallel to `fields`. Empty in a
    /// segment the plugin has just trained, until Lance records them from its
    /// schema (the plugin only sees Arrow fields, which carry no IDs).
    field_ids: Vec<i32>,
}

/// One seek: values of the leading keys (NULL included), then optionally a
/// range on the next key.
#[derive(Debug, Clone)]
struct Seek {
    values: Vec<ScalarValue>,
    range: Option<KeyRange>,
}

type BinaryRange = (Bound<ScalarValue>, Bound<ScalarValue>);

/// The smallest byte string greater than every string that starts with
/// `prefix`, or `None` when no such string exists (all `0xFF`).
fn prefix_successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut out = prefix.to_vec();
    while let Some(last) = out.pop() {
        if last < u8::MAX {
            out.push(last + 1);
            return Some(out);
        }
    }
    None
}

fn binary(bytes: Vec<u8>) -> ScalarValue {
    ScalarValue::Binary(Some(bytes))
}

/// The type a key field of `data_type` is encoded as, or `None` when it cannot
/// be a key.
///
/// These are the types the `arrow_row` version 1 key encoding admits. A view
/// type encodes as its non-view counterpart, which gives the same bytes.
fn key_type(data_type: &DataType) -> Option<DataType> {
    match data_type {
        DataType::Utf8View => Some(DataType::Utf8),
        DataType::BinaryView => Some(DataType::Binary),
        DataType::Boolean
        | DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64
        | DataType::Float32
        | DataType::Float64
        | DataType::Date32
        | DataType::Date64
        | DataType::Timestamp(_, _)
        | DataType::Utf8
        | DataType::LargeUtf8
        | DataType::Binary
        | DataType::LargeBinary => Some(data_type.clone()),
        _ => None,
    }
}

impl KeyCodec {
    fn try_new(names: &[String], types: &[DataType]) -> Result<Self> {
        if names.is_empty() || names.len() != types.len() {
            return Err(Error::invalid_input(format!(
                "a list-element index needs at least one key, each with a type; got keys \
                 {names:?} with types {types:?}"
            )));
        }
        Ok(Self {
            fields: names
                .iter()
                .zip(types)
                .map(|(name, data_type)| Field::new(name, data_type.clone(), true))
                .collect(),
            field_ids: Vec::new(),
        })
    }

    fn from_details(details: &ListElementIndexDetails) -> Result<Self> {
        if details.key_encoding() != ListElementKeyEncoding::ArrowRowV1 {
            return Err(Error::not_supported(format!(
                "list-element index key encoding {} is not supported by this build",
                details.key_encoding
            )));
        }
        let types = details
            .key_types
            .iter()
            .map(|logical_type| {
                DataType::try_from(&LogicalType::from(logical_type.as_str()))
                    .ok()
                    .filter(|data_type| key_type(data_type).as_ref() == Some(data_type))
                    .ok_or_else(|| {
                        Error::corrupt_file_named(
                            "ListElementIndexDetails",
                            format!(
                                "list-element index key type '{logical_type}' is not a key type"
                            ),
                        )
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        if !details.key_field_ids.is_empty() && details.key_field_ids.len() != details.keys.len() {
            return Err(Error::corrupt_file_named(
                "ListElementIndexDetails",
                format!(
                    "list-element index has {} key field IDs for {} keys",
                    details.key_field_ids.len(),
                    details.keys.len()
                ),
            ));
        }
        Ok(Self {
            field_ids: details.key_field_ids.clone(),
            ..Self::try_new(&details.keys, &types)?
        })
    }

    /// Whether Lance has recorded the key fields' IDs, which a query needs to
    /// be sure the keys are still the fields the index encoded.
    fn has_field_ids(&self) -> bool {
        self.field_ids.len() == self.fields.len()
    }

    fn names(&self) -> Vec<String> {
        self.fields.iter().map(|f| f.name().clone()).collect()
    }

    fn key_types(&self) -> impl Iterator<Item = &DataType> {
        self.fields.iter().map(|field| field.data_type())
    }

    /// The Lance logical type of each key, as recorded in the details.
    fn logical_types(&self) -> Result<Vec<String>> {
        self.key_types()
            .map(|data_type| Ok(LogicalType::try_from(data_type)?.to_string()))
            .collect()
    }

    fn converter(&self, keys: usize) -> Result<RowConverter> {
        let sort = SortOptions {
            descending: false,
            nulls_first: true,
        };
        Ok(RowConverter::new(
            self.fields
                .iter()
                .take(keys)
                .map(|f| SortField::new_with_options(f.data_type().clone(), sort))
                .collect(),
        )?)
    }

    /// Encode the leading `columns.len()` keys of every row.
    fn encode_columns(&self, columns: &[ArrayRef]) -> Result<ArrayRef> {
        let rows = self.converter(columns.len())?.convert_columns(columns)?;
        Ok(Arc::new(rows.try_into_binary()?))
    }

    /// Encode one tuple of leading key values (typed NULLs included).
    fn encode_tuple(&self, values: &[ScalarValue]) -> Result<Vec<u8>> {
        if values.is_empty() {
            return Ok(Vec::new());
        }
        let columns = values
            .iter()
            .zip(self.fields.iter())
            .map(|(value, field)| {
                let value = if value.data_type() == *field.data_type() {
                    value.clone()
                } else {
                    value.cast_to(field.data_type())?
                };
                Ok(value.to_array_of_size(1)?)
            })
            .collect::<Result<Vec<_>>>()?;
        let rows = self.converter(values.len())?.convert_columns(&columns)?;
        Ok(rows.row(0).as_ref().to_vec())
    }

    fn null(&self, key: usize) -> Result<ScalarValue> {
        let field = self.fields.get(key).ok_or_else(|| {
            Error::internal(format!(
                "list-element query constrains key {key}, but the index has {} keys",
                self.fields.len()
            ))
        })?;
        Ok(ScalarValue::try_new_null(field.data_type())?)
    }

    /// The byte range of the keys a seek selects, or `None` when it is empty.
    fn seek_range(&self, seek: &Seek) -> Result<Option<BinaryRange>> {
        let prefix = self.encode_tuple(&seek.values)?;
        let Some((lower, upper)) = &seek.range else {
            let lower = if prefix.is_empty() {
                Bound::Unbounded
            } else {
                Bound::Included(binary(prefix.clone()))
            };
            let upper = match prefix_successor(&prefix) {
                Some(next) if !prefix.is_empty() => Bound::Excluded(binary(next)),
                _ => Bound::Unbounded,
            };
            return Ok(Some((lower, upper)));
        };
        let key = seek.values.len();
        let with = |value: ScalarValue| {
            let mut values = seek.values.clone();
            values.push(value);
            self.encode_tuple(&values)
        };
        // A range on a key never holds for its NULLs, which sort first.
        let lower = match lower {
            Bound::Included(value) => Bound::Included(binary(with(value.clone())?)),
            Bound::Excluded(value) => match prefix_successor(&with(value.clone())?) {
                Some(next) => Bound::Included(binary(next)),
                None => return Ok(None),
            },
            Bound::Unbounded => match prefix_successor(&with(self.null(key)?)?) {
                Some(next) => Bound::Included(binary(next)),
                None => return Ok(None),
            },
        };
        let upper = match upper {
            Bound::Included(value) => match prefix_successor(&with(value.clone())?) {
                Some(next) => Bound::Excluded(binary(next)),
                None => Bound::Unbounded,
            },
            Bound::Excluded(value) => Bound::Excluded(binary(with(value.clone())?)),
            Bound::Unbounded => match prefix_successor(&prefix) {
                Some(next) if !prefix.is_empty() => Bound::Excluded(binary(next)),
                _ => Bound::Unbounded,
            },
        };
        if let (
            Bound::Included(ScalarValue::Binary(Some(low))),
            Bound::Excluded(ScalarValue::Binary(Some(high))),
        ) = (&lower, &upper)
            && low >= high
        {
            return Ok(None);
        }
        Ok(Some((lower, upper)))
    }

    /// Byte ranges of the keys on which `query` is TRUE.
    fn match_ranges(&self, query: &TupleQuery) -> Result<Vec<BinaryRange>> {
        let mut slots = Vec::new();
        for (key, values) in query.prefix().iter().enumerate() {
            slots.push(match values {
                KeyValues::Null => vec![(Alt::Value(self.null(key)?), false)],
                KeyValues::In(values) => values
                    .iter()
                    .cloned()
                    .map(|v| (Alt::Value(v), false))
                    .collect(),
            });
        }
        if let Some(ranges) = query.ranges() {
            slots.push(
                ranges
                    .iter()
                    .cloned()
                    .map(|r| (Alt::Range(r), false))
                    .collect(),
            );
        }
        self.ranges_of(&slots, false)
    }

    /// Byte ranges of the keys on which `query`'s conjunction is UNKNOWN: a
    /// non-empty set of the constrained keys is NULL and every other one
    /// matches. `IS NULL` on a key is never UNKNOWN, so it only matches NULL.
    /// Holds when every conjunct has plain NULL semantics (see
    /// [`has_plain_null_semantics`]).
    fn null_ranges(&self, query: &TupleQuery) -> Result<Vec<BinaryRange>> {
        self.ranges_of(&self.null_slots(query)?, true)
    }

    fn null_slots(&self, query: &TupleQuery) -> Result<Vec<Vec<(Alt, bool)>>> {
        let mut slots = Vec::new();
        for (key, values) in query.prefix().iter().enumerate() {
            slots.push(match values {
                KeyValues::Null => vec![(Alt::Value(self.null(key)?), false)],
                KeyValues::In(values) => values
                    .iter()
                    .cloned()
                    .map(|v| (Alt::Value(v), false))
                    .chain(std::iter::once((Alt::Value(self.null(key)?), true)))
                    .collect(),
            });
        }
        if let Some(ranges) = query.ranges() {
            let key = query.prefix().len();
            slots.push(
                ranges
                    .iter()
                    .cloned()
                    .map(|r| (Alt::Range(r), false))
                    .chain(std::iter::once((Alt::Value(self.null(key)?), true)))
                    .collect(),
            );
        }
        Ok(slots)
    }

    fn null_seek_count(&self, query: &TupleQuery) -> Result<usize> {
        let slots = self.null_slots(query)?;
        let all = slots
            .iter()
            .try_fold(1_usize, |n, slot| n.checked_mul(slot.len()));
        let matching = slots.iter().try_fold(1_usize, |n, slot| {
            n.checked_mul(slot.iter().filter(|(_, is_null)| !is_null).count())
        });
        Ok(match (all, matching) {
            (Some(all), Some(matching)) => all - matching,
            _ => usize::MAX,
        })
    }

    /// Every combination of one alternative per slot, as byte ranges; with
    /// `need_null`, only combinations that pick at least one NULL alternative.
    fn ranges_of(&self, slots: &[Vec<(Alt, bool)>], need_null: bool) -> Result<Vec<BinaryRange>> {
        let mut out = Vec::new();
        let mut picks = vec![0_usize; slots.len()];
        if slots.iter().any(|slot| slot.is_empty()) {
            return Ok(out);
        }
        loop {
            let chosen = picks
                .iter()
                .zip(slots)
                .map(|(pick, slot)| &slot[*pick])
                .collect::<Vec<_>>();
            if !need_null || chosen.iter().any(|(_, is_null)| *is_null) {
                let mut seek = Seek {
                    values: Vec::new(),
                    range: None,
                };
                for (alt, _) in chosen {
                    match alt {
                        Alt::Value(value) => seek.values.push(value.clone()),
                        Alt::Range(range) => seek.range = Some(range.clone()),
                    }
                }
                if let Some(range) = self.seek_range(&seek)? {
                    out.push(range);
                }
            }
            // Advance the odometer.
            let mut slot = slots.len();
            loop {
                if slot == 0 {
                    return Ok(out);
                }
                slot -= 1;
                picks[slot] += 1;
                if picks[slot] < slots[slot].len() {
                    break;
                }
                picks[slot] = 0;
            }
        }
    }
}

/// One alternative of a seek slot: a fixed key value, or a range (last slot).
#[derive(Debug, Clone)]
enum Alt {
    Value(ScalarValue),
    Range(KeyRange),
}

// ---------------------------------------------------------------------------
// Training data: one row per element
// ---------------------------------------------------------------------------

fn training_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new(VALUE_COLUMN_NAME, DataType::Binary, true),
        Field::new(ROW_ADDR, DataType::UInt64, false),
    ]))
}

/// Encode a bounded group of list elements, with a separate NULL key for
/// each NULL list. A NULL element reads as NULL in every key field.
fn encode_chunk(
    structs: &StructArray,
    row_addrs: &ArrayRef,
    codec: &KeyCodec,
    elements: UInt64Array,
    parents: UInt32Array,
    null_rows: UInt32Array,
) -> Result<RecordBatch> {
    let element_is_null = (structs.null_count() > 0).then(|| {
        BooleanArray::from_iter(
            elements
                .values()
                .iter()
                .map(|&i| Some(structs.is_null(i as usize))),
        )
    });
    let key_columns = codec
        .fields
        .iter()
        .map(|field| {
            let child = structs.column_by_name(field.name()).ok_or_else(|| {
                Error::invalid_input(format!(
                    "list-element key '{}' is not a field of the list's elements",
                    field.name()
                ))
            })?;
            let mut child = take(child.as_ref(), &elements, None)?;
            if child.data_type() != field.data_type() {
                child = cast(&child, field.data_type())?;
            }
            if let Some(mask) = &element_is_null {
                child = nullif(&child, mask)?;
            }
            Ok(child)
        })
        .collect::<Result<Vec<_>>>()?;
    let keys = codec.encode_columns(&key_columns)?;
    let addrs = take(row_addrs.as_ref(), &parents, None)?;
    let (keys, addrs) = if null_rows.is_empty() {
        (keys, addrs)
    } else {
        (
            concat(&[
                keys.as_ref(),
                new_null_array(&DataType::Binary, null_rows.len()).as_ref(),
            ])?,
            concat(&[
                addrs.as_ref(),
                take(row_addrs.as_ref(), &null_rows, None)?.as_ref(),
            ])?,
        )
    };
    Ok(RecordBatch::try_new(training_schema(), vec![keys, addrs])?)
}

/// Bound work in *expanded* rows, even when a single list crosses a chunk
/// boundary. Keep the source list (not all of its encoded keys) across polls.
fn explode_chunks<O: OffsetSizeTrait>(
    list: GenericListArray<O>,
    row_addrs: ArrayRef,
    codec: KeyCodec,
    max_rows: usize,
) -> Result<impl Iterator<Item = datafusion_common::Result<RecordBatch>>> {
    let structs = list
        .values()
        .as_struct_opt()
        .ok_or_else(|| Error::invalid_input("a list-element index needs a list of structs"))?
        .clone();
    let mut row = 0;
    let mut child = list.value_offsets()[0].as_usize();
    Ok(std::iter::from_fn(move || {
        let offsets = list.value_offsets();
        let mut elements = Vec::new();
        let mut parents = Vec::new();
        let mut null_rows = Vec::new();
        while row < list.len() && elements.len() + null_rows.len() < max_rows {
            let end = offsets[row + 1].as_usize();
            if list.is_null(row) {
                null_rows.push(row as u32);
                child = end; // A NULL list can hold masked physical children.
            } else {
                let n = (max_rows - elements.len() - null_rows.len()).min(end - child);
                elements.extend((child as u64)..((child + n) as u64));
                parents.extend(std::iter::repeat_n(row as u32, n));
                child += n;
            }
            if child == end {
                row += 1;
            }
        }
        if elements.is_empty() && null_rows.is_empty() {
            return None;
        }
        Some(
            encode_chunk(
                &structs,
                &row_addrs,
                &codec,
                elements.into(),
                parents.into(),
                null_rows.into(),
            )
            .map_err(DataFusionError::from),
        )
    }))
}

fn explode_stream(
    data: SendableRecordBatchStream,
    codec: KeyCodec,
    max_rows: usize,
) -> SendableRecordBatchStream {
    let batches = data
        .map(move |batch| {
            let batch = batch?;
            let values = batch
                .column_by_name(VALUE_COLUMN_NAME)
                .unwrap_or_else(|| batch.column(0));
            let addrs = batch.column_by_name(ROW_ADDR).ok_or_else(|| {
                Error::internal("list-element training data has no _rowaddr column")
            })?;
            let chunks = match values.data_type() {
                DataType::List(_) => Either::Left(stream::iter(explode_chunks(
                    values.as_list::<i32>().clone(),
                    addrs.clone(),
                    codec.clone(),
                    max_rows,
                )?)),
                DataType::LargeList(_) => Either::Right(stream::iter(explode_chunks(
                    values.as_list::<i64>().clone(),
                    addrs.clone(),
                    codec.clone(),
                    max_rows,
                )?)),
                other => {
                    return Err(DataFusionError::from(Error::invalid_input(format!(
                        "a list-element index needs a list<struct> column, got {other}"
                    ))));
                }
            };
            Ok(chunks)
        })
        .try_flatten();
    Box::pin(RecordBatchStreamAdapter::new(training_schema(), batches))
}

/// Sort the exploded rows by key, nulls first, spilling as needed: the B-tree
/// trains on value-ordered input.
///
/// This uses the default spill pool, as the JSON index's sort does. A list
/// holds many elements, so this sort sees several times more rows than the
/// column has.
// TODO: size the pool for the exploded rows. A prototype build over 100M
// elements exhausted the default pool while merging spills and needed
// `LANCE_MEM_POOL_SIZE=8GiB`.
async fn sort_by_key_with_pool(
    data: SendableRecordBatchStream,
    codec: KeyCodec,
    memory_pool: Option<Arc<dyn MemoryPool>>,
) -> Result<SendableRecordBatchStream> {
    let mut options = LanceExecutionOptions {
        use_spilling: true,
        mem_pool_size: memory_pool
            .as_deref()
            .and_then(pool_limit_bytes)
            .map(|limit| limit as u64),
        ..Default::default()
    };
    let max_rows = new_session_config(&options).batch_size();
    options.batch_size = Some(max_rows);
    let input = Arc::new(OneShotExec::new(explode_stream(data, codec, max_rows)));
    let value_idx = input.schema().index_of(VALUE_COLUMN_NAME)?;
    let sort_expr = PhysicalSortExpr {
        expr: Arc::new(Column::new(VALUE_COLUMN_NAME, value_idx)),
        options: SortOptions {
            descending: false,
            nulls_first: true,
        },
    };
    let plan: Arc<dyn ExecutionPlan> = Arc::new(SortExec::new([sort_expr].into(), input));
    if let Some(pool) = memory_pool {
        execute_plan_with_pool(plan, options, pool)
    } else {
        execute_plan(plan, options)
    }
}

/// The types the key fields `keys` of the elements of `list_type` are encoded
/// as (see [`key_type`]).
fn key_fields_of(list_type: &DataType, keys: &[String]) -> Result<Vec<DataType>> {
    let element = match list_type {
        DataType::List(field) | DataType::LargeList(field) => field.data_type(),
        other => {
            return Err(Error::invalid_input(format!(
                "a list-element index needs a list<struct> column, got {other}"
            )));
        }
    };
    let DataType::Struct(fields) = element else {
        return Err(Error::invalid_input(format!(
            "a list-element index needs a list<struct> column, got a list of {element}"
        )));
    };
    keys.iter()
        .map(|key| {
            let (_, field) = fields.find(key).ok_or_else(|| {
                Error::invalid_input(format!(
                    "list-element key '{key}' is not a field of the elements ({})",
                    fields
                        .iter()
                        .map(|f| f.name().as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ))
            })?;
            key_type(field.data_type()).ok_or_else(|| {
                Error::invalid_input(format!(
                    "list-element key '{key}' has type {}, which cannot be a key; keys may be \
                     booleans, integers, floats, dates, timestamps, strings or binaries",
                    field.data_type()
                ))
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Query and parser
// ---------------------------------------------------------------------------

/// A search of a [`ListElementIndex`]: the element key tuples to find.
#[derive(Debug, Clone, PartialEq)]
pub struct ListElementQuery {
    tuple: TupleQuery,
    /// Whether the tuple query is the whole predicate.
    exact: bool,
    /// The `any_element(...)` call, used to recheck an inexact answer.
    call: Expr,
}

impl ListElementQuery {
    /// The key tuples the query seeks.
    pub fn tuple(&self) -> &TupleQuery {
        &self.tuple
    }

    /// Whether the index answer is exact (no recheck).
    pub fn is_exact(&self) -> bool {
        self.exact
    }
}

impl AnyQuery for ListElementQuery {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn format(&self, col: &str) -> String {
        format!(
            "ListElement({col}: {}{})",
            self.tuple,
            if self.exact { "" } else { ", recheck" }
        )
    }

    fn to_expr(&self, _col: String) -> Expr {
        self.call.clone()
    }

    fn dyn_eq(&self, other: &dyn AnyQuery) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other == self)
    }
}

/// Whether a planned conjunct is UNKNOWN exactly when its key is NULL.
///
/// [`KeyCodec::null_ranges`] relies on this for every conjunct: the predicate
/// is then UNKNOWN on an element exactly when a non-empty set of the
/// constrained keys is NULL and every other one matches. A NULL literal breaks
/// it (`label IN ('car', NULL)` is UNKNOWN for `'dog'`; the tuple planner keeps
/// only the non-null values), and so do `IS NOT NULL`, the
/// `IS [NOT] TRUE/FALSE/UNKNOWN` tests and `IS [NOT] DISTINCT FROM`.
fn has_plain_null_semantics(conjunct: &Expr) -> bool {
    !conjunct
        .exists(|e| {
            Ok(matches!(
                e,
                Expr::IsNotNull(_)
                    | Expr::IsTrue(_)
                    | Expr::IsFalse(_)
                    | Expr::IsUnknown(_)
                    | Expr::IsNotTrue(_)
                    | Expr::IsNotFalse(_)
                    | Expr::IsNotUnknown(_)
            ) || matches!(e, Expr::Literal(value, _) if value.is_null())
                || matches!(e, Expr::BinaryExpr(b) if b.op == Operator::IsDistinctFrom || b.op == Operator::IsNotDistinctFrom))
        })
        .unwrap_or(true)
}

/// Plan an `any_element` predicate (parsed over the element's fields) against
/// the index keys. `None` when no conjunct fixes the first key.
///
/// The answer is exact only when both the TRUE rows and the NULL rows are:
/// every conjunct is a key condition the seeks express, each is UNKNOWN exactly
/// when its key is NULL, and the NULL seeks stay within [`MAX_NULL_SEEKS`]. One
/// flag covers both, because the recheck it controls is also what makes
/// `NOT any_element(...)` fall back to a scan; an inexact NULL set must never
/// reach `NOT` as an exact answer.
fn plan_predicate(predicate: &Expr, codec: &KeyCodec, call: Expr) -> Option<ListElementQuery> {
    let conjuncts = split_conjunction(predicate)
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    let plan = plan_tuple_predicate(&conjuncts, &codec.fields)?;
    // A residual conjunct may be UNKNOWN on an element whose keys all match.
    let is_fully_planned = plan.key_residual.is_empty() && plan.row_residual.is_empty();
    let nulls_follow_keys = plan.consumed.iter().all(|c| has_plain_null_semantics(c));
    let tuple = plan.query;
    let exact = is_fully_planned
        && nulls_follow_keys
        && codec.null_seek_count(&tuple).ok()? <= MAX_NULL_SEEKS;
    Some(ListElementQuery { tuple, exact, call })
}

/// Routes `any_element(<indexed column>, '<predicate>')` to the index.
#[derive(Debug)]
pub struct ListElementQueryParser {
    index_name: String,
    codec: KeyCodec,
}

impl ListElementQueryParser {
    fn plan(
        &self,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<ListElementQuery> {
        if func.name() != ANY_ELEMENT {
            return None;
        }
        // Every session registers this type under the name, so another type is
        // a bug: the query is still right, but it scans every row.
        let Some(any_element) = func.inner().downcast_ref::<AnyElementUdf>() else {
            log::warn!(
                "index '{}' cannot answer {ANY_ELEMENT}: the function is {:?}, not AnyElementUdf",
                self.index_name,
                func.inner()
            );
            return None;
        };
        let [_, predicate] = args else {
            return None;
        };
        let predicate = any_element_predicate(predicate)?;
        // The column's key fields must be the ones the index encoded.
        let types = key_fields_of(data_type, &self.codec.names()).ok()?;
        if types
            .iter()
            .zip(self.codec.fields.iter())
            .any(|(column_type, field)| column_type != field.data_type())
        {
            return None;
        }
        // A predicate that does not parse is left to `any_element`, which
        // reports the same error.
        let predicate = any_element.plan_predicate(data_type, predicate).ok()?;
        let call = Expr::ScalarFunction(ScalarFunction::new_udf(
            Arc::new(func.clone()),
            args.to_vec(),
        ));
        plan_predicate(&predicate, &self.codec, call)
    }
}

impl ScalarQueryParser for ListElementQueryParser {
    fn visit_between(
        &self,
        _: &str,
        _: &Bound<ScalarValue>,
        _: &Bound<ScalarValue>,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_in_list(&self, _: &str, _: &[ScalarValue]) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_bool(&self, _: &str, _: bool) -> Option<IndexedExpression> {
        None
    }

    fn visit_is_null(&self, _: &str) -> Option<IndexedExpression> {
        None
    }

    fn visit_comparison(
        &self,
        _: &str,
        _: &ScalarValue,
        _: &Operator,
    ) -> Option<IndexedExpression> {
        None
    }

    fn visit_scalar_function(
        &self,
        column: &str,
        data_type: &DataType,
        func: &ScalarUDF,
        args: &[Expr],
    ) -> Option<IndexedExpression> {
        let query = self.plan(data_type, func, args)?;
        let needs_recheck = !query.exact;
        Some(IndexedExpression::index_query_with_recheck(
            column.to_string(),
            self.index_name.clone(),
            INDEX_TYPE_NAME.to_string(),
            Arc::new(query),
            needs_recheck,
        ))
    }
}

// ---------------------------------------------------------------------------
// The index
// ---------------------------------------------------------------------------

/// A list-element index segment: a B-tree over encoded element keys.
#[derive(Debug)]
pub struct ListElementIndex {
    target: Arc<dyn ScalarIndex>,
    codec: KeyCodec,
    zone_size: Option<u64>,
}

impl DeepSizeOf for ListElementIndex {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.target.deep_size_of_children(context)
            + self
                .codec
                .names()
                .iter()
                .map(|n| n.capacity())
                .sum::<usize>()
    }
}

impl ListElementIndex {
    /// Wrap a loaded target B-tree. Its zone size is read back so that
    /// [`ScalarIndex::derive_index_params`] reproduces the training parameters.
    fn over_target(target: Arc<dyn ScalarIndex>, codec: KeyCodec) -> Self {
        let zone_size = target
            .derive_index_params()
            .ok()
            .and_then(|p| p.params)
            .and_then(|p| serde_json::from_str::<serde_json::Value>(&p).ok())
            .and_then(|p| p.get("zone_size").and_then(|z| z.as_u64()));
        Self {
            target,
            codec,
            zone_size,
        }
    }

    /// The names this index reads its keys by, in key order: the names the
    /// key fields had when the index was opened.
    pub fn key_names(&self) -> Vec<String> {
        self.codec.names()
    }

    fn wrap_target(&self, target: CreatedIndex) -> Result<CreatedIndex> {
        wrap_target(&self.codec, target)
    }

    /// Merge the encoded B-trees of segments with the same recorded key field
    /// IDs and types, in order. Key names may differ after a field rename.
    pub async fn merge_segments(
        segments: &[&Self],
        dest_store: &dyn IndexStore,
        filters: &[Option<OldIndexDataFilter>],
    ) -> Result<CreatedIndex> {
        Self::merge_segments_with_new_data(
            segments,
            None,
            dest_store,
            filters,
            &crate::progress::NoopIndexBuildProgress,
        )
        .await
    }

    /// Like [`Self::merge_segments`], but also index unencoded lists and their
    /// row addresses from `new_data`. Pass `None` to merge only retained entries.
    /// The underlying B-tree merge does not report progress yet.
    ///
    /// ```
    /// # use datafusion_execution::{SendableRecordBatchStream, memory_pool::MemoryPool};
    /// # use lance_index::scalar::{IndexStore, list_element::ListElementIndex};
    /// # use lance_index::progress::NoopIndexBuildProgress;
    /// # async fn example(source: &ListElementIndex, rows: SendableRecordBatchStream,
    /// #                  dest: &dyn IndexStore) -> lance_core::Result<()> {
    /// ListElementIndex::merge_segments_with_new_data(
    ///     &[source], Some(rows), dest, &[None], &NoopIndexBuildProgress,
    /// ).await?;
    /// # Ok(())
    /// # }
    /// ```
    pub async fn merge_segments_with_new_data(
        segments: &[&Self],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        filters: &[Option<OldIndexDataFilter>],
        progress: &dyn crate::progress::IndexBuildProgress,
    ) -> Result<CreatedIndex> {
        Self::merge_segments_with_new_data_and_memory_pool(
            segments,
            new_data,
            dest_store,
            filters,
            progress,
            default_scalar_memory_pool(),
        )
        .await
    }

    #[doc(hidden)]
    pub async fn merge_segments_with_new_data_and_memory_pool(
        segments: &[&Self],
        new_data: Option<SendableRecordBatchStream>,
        dest_store: &dyn IndexStore,
        filters: &[Option<OldIndexDataFilter>],
        _progress: &dyn crate::progress::IndexBuildProgress,
        memory_pool: Arc<dyn MemoryPool>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("list element segment merge")?;
        let first = segments.first().ok_or_else(|| {
            Error::invalid_input("cannot merge a list-element index without source segments")
        })?;
        let targets = segments
            .iter()
            .enumerate()
            .map(|(i, segment)| {
                let codec = &segment.codec;
                if !codec.has_field_ids() {
                    return Err(Error::invalid_input(format!(
                        "cannot merge list-element segment {i} without recorded key field IDs"
                    )));
                }
                if codec.field_ids != first.codec.field_ids
                    || codec.key_types().ne(first.codec.key_types())
                {
                    return Err(Error::invalid_input(format!(
                        "list-element segment {i} has incompatible key field IDs and types: \
                         {:?} {:?}, expected {:?} {:?}",
                        codec.field_ids,
                        codec.key_types().collect::<Vec<_>>(),
                        first.codec.field_ids,
                        first.codec.key_types().collect::<Vec<_>>()
                    )));
                }
                let target = segment
                    .target
                    .as_any()
                    .downcast_ref::<BTreeIndex>()
                    .ok_or_else(|| {
                        Error::internal("expected a B-tree target for list-element merge")
                    })?;
                Ok(Arc::new(target.clone()))
            })
            .collect::<Result<Vec<_>>>()?;
        let new_data = match new_data {
            Some(data) => {
                sort_by_key_with_pool(data, first.codec.clone(), Some(Arc::clone(&memory_pool)))
                    .await?
            }
            None => Box::pin(RecordBatchStreamAdapter::new(
                training_schema(),
                futures::stream::empty(),
            )),
        };
        let merged = BTreeIndex::merge_segments_with_memory_pool(
            &targets,
            new_data,
            dest_store,
            filters,
            memory_pool,
        )
        .await?;
        first.wrap_target(merged)
    }

    /// TRUE rows of a B-tree search, ignoring the B-tree's own NULL tracking.
    async fn search_target(
        &self,
        query: SargableQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<(RowAddrTreeMap, bool)> {
        let result = self
            .target
            .search_with_options(
                &query,
                SearchOptions::default().with_track_nulls(false),
                metrics,
            )
            .await?;
        let exact = result.is_exact();
        Ok((result.row_addrs().true_rows(), exact))
    }

    async fn search_ranges(
        &self,
        ranges: Vec<BinaryRange>,
        metrics: &dyn MetricsCollector,
    ) -> Result<(RowAddrTreeMap, bool)> {
        let results =
            futures::future::try_join_all(ranges.into_iter().map(|(lower, upper)| {
                self.search_target(SargableQuery::Range(lower, upper), metrics)
            }))
            .await?;
        let exact = results.iter().all(|(_, exact)| *exact);
        let rows =
            RowAddrTreeMap::union_all(&results.iter().map(|(rows, _)| rows).collect::<Vec<_>>());
        Ok((rows, exact))
    }
}

fn wrap_target(codec: &KeyCodec, target: CreatedIndex) -> Result<CreatedIndex> {
    let details = ListElementIndexDetails {
        key_field_ids: codec.field_ids.clone(),
        keys: codec.names(),
        key_types: codec.logical_types()?,
        key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
        target_details: Some(target.index_details),
        target_index_version: target.index_version,
    };
    Ok(CreatedIndex {
        index_details: prost_types::Any::from_msg(&details)?,
        index_version: LIST_ELEMENT_INDEX_VERSION,
        files: target.files,
    })
}

#[async_trait]
impl Index for ListElementIndex {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_index(self: Arc<Self>) -> Arc<dyn Index> {
        self
    }

    fn index_type(&self) -> IndexType {
        IndexType::Scalar
    }

    async fn prewarm(&self) -> Result<()> {
        self.target.prewarm().await
    }

    fn statistics(&self) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "keys": self.codec.names(),
            "key_types": self.codec.logical_types()?,
            "target": self.target.statistics()?,
        }))
    }

    async fn calculate_included_frags(&self) -> Result<RoaringBitmap> {
        self.target.calculate_included_frags().await
    }
}

#[async_trait]
impl ScalarIndex for ListElementIndex {
    async fn search(
        &self,
        query: &dyn AnyQuery,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        self.search_with_options(query, SearchOptions::default(), metrics)
            .await
    }

    async fn search_with_options(
        &self,
        query: &dyn AnyQuery,
        options: SearchOptions,
        metrics: &dyn MetricsCollector,
    ) -> Result<SearchResult> {
        let query = query
            .as_any()
            .downcast_ref::<ListElementQuery>()
            .ok_or_else(|| Error::invalid_input("a list-element index needs a ListElementQuery"))?;
        let (true_rows, target_exact) = self
            .search_ranges(self.codec.match_ranges(&query.tuple)?, metrics)
            .await?;
        if !query.exact || !target_exact {
            return Ok(SearchResult::AtMost(NullableRowAddrSet::new(
                true_rows,
                RowAddrTreeMap::new(),
            )));
        }
        if !options.track_nulls() {
            return Ok(SearchResult::Exact(NullableRowAddrSet::new(
                true_rows,
                RowAddrTreeMap::new(),
            )));
        }
        // NULL rows: NULL lists, and lists with an element on which the
        // predicate is NULL, unless another element makes them TRUE.
        let (mut null_rows, _) = self.search_target(SargableQuery::IsNull(), metrics).await?;
        let (null_elements, _) = self
            .search_ranges(self.codec.null_ranges(&query.tuple)?, metrics)
            .await?;
        null_rows |= null_elements;
        null_rows -= &true_rows;
        Ok(SearchResult::Exact(NullableRowAddrSet::new(
            true_rows, null_rows,
        )))
    }

    fn results_are_row_addresses(&self) -> bool {
        self.target.results_are_row_addresses()
    }

    #[allow(deprecated)]
    fn can_remap(&self) -> bool {
        self.target.can_remap()
    }

    async fn remap(
        &self,
        mapping: &RowAddrRemap,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("ListElement remap")?;
        let target = self.target.remap(mapping, dest_store).await?;
        self.wrap_target(target)
    }

    async fn remap_streaming(
        &self,
        translator: &RowAddrTranslator,
        dest_store: &dyn IndexStore,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("ListElement remap")?;
        let target = self.target.remap_streaming(translator, dest_store).await?;
        self.wrap_target(target)
    }

    fn stored_fragments(&self) -> Option<RoaringBitmap> {
        self.target.stored_fragments()
    }

    async fn update(
        &self,
        new_data: SendableRecordBatchStream,
        dest_store: &dyn IndexStore,
        old_data_filter: Option<OldIndexDataFilter>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("list element index update")?;
        let pool = default_scalar_memory_pool();
        let new_data =
            sort_by_key_with_pool(new_data, self.codec.clone(), Some(Arc::clone(&pool))).await?;
        let target = if let Some(btree) = self.target.as_any().downcast_ref::<BTreeIndex>() {
            BTreeIndex::merge_segments_with_memory_pool(
                &[Arc::new(btree.clone())],
                new_data,
                dest_store,
                &[old_data_filter],
                pool,
            )
            .await?
        } else {
            self.target
                .update(new_data, dest_store, old_data_filter)
                .await?
        };
        self.wrap_target(target)
    }

    fn update_criteria(&self) -> UpdateCriteria {
        let target = self.target.update_criteria();
        UpdateCriteria {
            requires_old_data: target.requires_old_data,
            // The scan cannot order by the encoded key; `update` sorts.
            data_criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
        }
    }

    fn derive_index_params(&self) -> Result<ScalarIndexParams> {
        Ok(
            ScalarIndexParams::new("listelement".to_string()).with_params(
                &ListElementIndexParams {
                    keys: self.codec.names(),
                    zone_size: self.zone_size,
                },
            ),
        )
    }
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

struct ListElementTrainingRequest {
    params: ListElementIndexParams,
    codec: KeyCodec,
    criteria: TrainingCriteria,
    memory_pool: Option<Arc<dyn MemoryPool>>,
}

impl TrainingRequest for ListElementTrainingRequest {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn criteria(&self) -> &TrainingCriteria {
        &self.criteria
    }

    fn set_memory_pool(&mut self, pool: Arc<dyn MemoryPool>) {
        self.memory_pool = Some(pool);
    }
}

/// The plugin for [`ListElementIndex`], created with the index type
/// `listelement` and parameters such as `{"keys": ["label", "confidence"]}`.
///
/// ```
/// # use lance_index::scalar::ScalarIndexParams;
/// let params = ScalarIndexParams::new("listelement".to_string())
///     .with_params(&serde_json::json!({"keys": ["label", "confidence"]}));
/// ```
#[derive(Debug, Default)]
pub struct ListElementIndexPlugin;

impl ListElementIndexPlugin {
    fn btree_params(params: &ListElementIndexParams) -> String {
        match params.zone_size {
            Some(zone_size) => serde_json::json!({ "zone_size": zone_size }).to_string(),
            None => "{}".to_string(),
        }
    }
}

#[async_trait]
impl BasicTrainer for ListElementIndexPlugin {
    fn new_training_request(
        &self,
        params: &str,
        field: &Field,
    ) -> Result<Box<dyn TrainingRequest>> {
        let params = serde_json::from_str::<ListElementIndexParams>(params).map_err(|err| {
            Error::invalid_input(format!(
                "list-element index parameters must look like {{\"keys\": [\"label\", \"confidence\"]}}: {err}"
            ))
        })?;
        if params.keys.is_empty() {
            return Err(Error::invalid_input(
                "a list-element index needs at least one key",
            ));
        }
        let mut seen = HashSet::new();
        if let Some(dup) = params.keys.iter().find(|k| !seen.insert(k.as_str())) {
            return Err(Error::invalid_input(format!(
                "list-element key '{dup}' is repeated"
            )));
        }
        let types = key_fields_of(field.data_type(), &params.keys)?;
        let codec = KeyCodec::try_new(&params.keys, &types)?;
        // Validate the B-tree parameters now rather than after the scan.
        BTreeIndexPlugin.new_training_request(
            &Self::btree_params(&params),
            &Field::new(VALUE_COLUMN_NAME, DataType::Binary, true),
        )?;
        Ok(Box::new(ListElementTrainingRequest {
            params,
            codec,
            criteria: TrainingCriteria::new(TrainingOrdering::None).with_row_addr(),
            memory_pool: None,
        }))
    }

    async fn train_index(
        &self,
        data: SendableRecordBatchStream,
        index_store: &dyn IndexStore,
        request: Box<dyn TrainingRequest>,
        fragment_ids: Option<Vec<u32>>,
        progress: Arc<dyn crate::progress::IndexBuildProgress>,
    ) -> Result<CreatedIndex> {
        crate::resources::admission::check_unscoped_index_build("list element trainer")?;
        let request = (request as Box<dyn std::any::Any>)
            .downcast::<ListElementTrainingRequest>()
            .map_err(|_| Error::internal("list-element training got a foreign request"))?;
        let memory_pool = request
            .memory_pool
            .clone()
            .unwrap_or_else(default_scalar_memory_pool);
        let sorted =
            sort_by_key_with_pool(data, request.codec.clone(), Some(Arc::clone(&memory_pool)))
                .await?;
        let mut target_request = BTreeIndexPlugin.new_training_request(
            &Self::btree_params(&request.params),
            &Field::new(VALUE_COLUMN_NAME, DataType::Binary, true),
        )?;
        target_request.set_memory_pool(memory_pool);
        let target = BTreeIndexPlugin
            .train_index(sorted, index_store, target_request, fragment_ids, progress)
            .await?;
        wrap_target(&request.codec, target)
    }
}

fn corrupt_details(message: impl Into<String>) -> Error {
    Error::corrupt_file_named("ListElementIndexDetails", message)
}

fn decode_details(details: &prost_types::Any) -> Result<ListElementIndexDetails> {
    ListElementIndexDetails::decode(details.value.as_slice())
        .map_err(|err| corrupt_details(format!("cannot decode list-element index details: {err}")))
}

/// The B-tree details inside `details`, which must be present and name a B-tree.
fn target_details(details: &ListElementIndexDetails) -> Result<&prost_types::Any> {
    let target = details
        .target_details
        .as_ref()
        .ok_or_else(|| corrupt_details("list-element index details have no target details"))?;
    if !target.type_url.ends_with("BTreeIndexDetails") {
        return Err(corrupt_details(format!(
            "list-element index target must be a B-tree, got {}",
            target.type_url
        )));
    }
    Ok(target)
}

/// How the target B-tree translates row addresses when it is loaded.
enum TargetRemapper {
    /// v0 fragment reuse index, applied synchronously; None = no translation.
    Legacy(Option<Arc<dyn RowIdRemapper>>),
    /// v1 (tagged) translation, awaited as each page is read; None = no translation.
    Batch(Option<Arc<dyn BatchRowIdRemapper>>),
}

/// Loads the target B-tree named by `index_details` and wraps it. Every load
/// path goes through here, so each applies the same checks.
async fn load_over_target(
    index_store: Arc<dyn IndexStore>,
    index_details: &prost_types::Any,
    remapper: TargetRemapper,
    cache: &LanceCache,
) -> Result<Arc<dyn ScalarIndex>> {
    let details = decode_details(index_details)?;
    let codec = KeyCodec::from_details(&details)?;
    // Entries are row addresses, which the target translates as addresses. A
    // target in the row-ID domain would be translated wrongly.
    if details.target_index_version < BTREE_ROW_ADDR_DOMAIN_VERSION {
        return Err(corrupt_details(format!(
            "list-element index target B-tree version {} stores row IDs, but version {} or \
             later (row addresses) is required",
            details.target_index_version, BTREE_ROW_ADDR_DOMAIN_VERSION
        )));
    }
    let target_details = target_details(&details)?;
    let cache = cache.with_key_prefix(TARGET_CACHE_PREFIX);
    let target = match remapper {
        TargetRemapper::Legacy(remapper) => {
            BTreeIndexPlugin
                .load_index(
                    index_store,
                    target_details,
                    details.target_index_version,
                    remapper,
                    &cache,
                )
                .await?
        }
        TargetRemapper::Batch(remapper) => {
            BTreeIndexPlugin
                .load_index_with_remapping(
                    index_store,
                    target_details,
                    details.target_index_version,
                    remapper,
                    &cache,
                )
                .await?
        }
    };
    Ok(Arc::new(ListElementIndex::over_target(target, codec)))
}

/// Rebinds a cached index's target B-tree to the store, remapper and cache
/// handle of another request.
fn rebind_over_target(
    index: &dyn ScalarIndex,
    index_store: Arc<dyn IndexStore>,
    remapper: TargetRemapper,
    cache: &LanceCache,
) -> Result<Arc<dyn ScalarIndex>> {
    let unexpected = || Error::internal("cached list-element index has an unexpected type");
    let index = index
        .as_any()
        .downcast_ref::<ListElementIndex>()
        .ok_or_else(unexpected)?;
    let target = index
        .target
        .as_any()
        .downcast_ref::<BTreeIndex>()
        .ok_or_else(unexpected)?;
    let (legacy, batch) = match remapper {
        TargetRemapper::Legacy(remapper) => (remapper, None),
        TargetRemapper::Batch(remapper) => (None, remapper),
    };
    let cache = cache.with_key_prefix(TARGET_CACHE_PREFIX);
    Ok(Arc::new(ListElementIndex {
        target: Arc::new(target.rebind_for_request(index_store, legacy, batch, &cache)),
        codec: index.codec.clone(),
        zone_size: index.zone_size,
    }))
}

#[async_trait]
impl ScalarIndexPlugin for ListElementIndexPlugin {
    fn basic_trainer(&self) -> Option<&dyn BasicTrainer> {
        Some(self)
    }

    fn name(&self) -> &str {
        INDEX_TYPE_NAME
    }

    fn supports_live_cache_reuse(&self) -> bool {
        true
    }

    fn provides_exact_answer(&self) -> bool {
        // It cannot serve equality on the list column itself (merge-insert joins).
        false
    }

    fn current_minor_version(
        &self,
        _index_version: u32,
        _index_details: &prost_types::Any,
    ) -> Option<u32> {
        Some(0)
    }

    fn version(&self) -> u32 {
        LIST_ELEMENT_INDEX_VERSION
    }

    fn additional_field_ids(&self, index_details: &prost_types::Any) -> Result<Vec<FieldId>> {
        let details = decode_details(index_details)?;
        if details.keys.is_empty() || details.key_field_ids.len() != details.keys.len() {
            return Err(corrupt_details(format!(
                "list-element index has {} key field IDs for {} keys; \
                 every key must have a recorded field ID",
                details.key_field_ids.len(),
                details.keys.len(),
            )));
        }
        Ok(details
            .key_field_ids
            .into_iter()
            .map(FieldId::from)
            .collect())
    }

    fn can_remap(&self, _details: &prost_types::Any) -> Result<bool> {
        Ok(true)
    }

    fn new_query_parser(
        &self,
        index_name: String,
        index_details: &prost_types::Any,
    ) -> Option<Box<dyn ScalarQueryParser>> {
        let details = decode_details(index_details).ok()?;
        let codec = KeyCodec::from_details(&details).ok()?;
        // Without the key fields' IDs, the names could belong to other fields
        // after a rename.
        if !codec.has_field_ids() {
            return None;
        }
        Some(Box::new(ListElementQueryParser { index_name, codec }))
    }

    async fn load_index(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        _index_version: u32,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        load_over_target(
            index_store,
            index_details,
            TargetRemapper::Legacy(frag_reuse_index),
            cache,
        )
        .await
    }

    /// The entries are row addresses in the target B-tree, which translates
    /// them in batches.
    fn supports_batch_row_id_remapping(&self) -> bool {
        BTreeIndexPlugin.supports_batch_row_id_remapping()
    }

    fn row_address_version(&self) -> Option<u32> {
        Some(0)
    }

    fn supports_merge(&self) -> bool {
        true
    }

    fn supports_eager_remap(&self) -> bool {
        true
    }

    /// Loads the target through the B-tree's own batch path.
    async fn load_index_with_remapping(
        &self,
        index_store: Arc<dyn IndexStore>,
        index_details: &prost_types::Any,
        _index_version: u32,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Arc<dyn ScalarIndex>> {
        load_over_target(
            index_store,
            index_details,
            TargetRemapper::Batch(remapping),
            cache,
        )
        .await
    }

    async fn get_or_insert_in_cache(
        &self,
        index_store: Arc<dyn IndexStore>,
        frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
        cache: &LanceCache,
        load: ScalarIndexLoad<'_>,
    ) -> Result<Arc<dyn ScalarIndex>> {
        let rebind_store = index_store.clone();
        single_flight_store_bound_open(index_store, cache, load, |index| async move {
            let remapper = TargetRemapper::Legacy(frag_reuse_index);
            rebind_over_target(index.as_ref(), rebind_store, remapper, cache).map(Some)
        })
        .await
    }

    fn rebind_with_remapping_and_cache(
        &self,
        index: &dyn ScalarIndex,
        index_store: Arc<dyn IndexStore>,
        remapping: Option<Arc<dyn BatchRowIdRemapper>>,
        cache: &LanceCache,
    ) -> Result<Option<Arc<dyn ScalarIndex>>> {
        lance_index_core::remapping::check_batch_remapping_entry()?;
        rebind_over_target(index, index_store, TargetRemapper::Batch(remapping), cache).map(Some)
    }

    fn details_as_json(&self, details: &prost_types::Any) -> Result<serde_json::Value> {
        let details = decode_details(details)?;
        Ok(serde_json::json!({
            "key_field_ids": details.key_field_ids,
            "keys": details.keys,
            "key_types": details.key_types,
            "key_encoding": ListElementKeyEncoding::try_from(details.key_encoding)
                .map_or_else(|_| format!("unknown({})", details.key_encoding), |encoding| {
                    encoding.as_str_name().to_string()
                }),
        }))
    }

    /// Segments of one index must encode the same keys the same way, or a
    /// query planned against one segment's keys would misread another's.
    fn validate_new_segments_against_existing(
        &self,
        existing: &[&prost_types::Any],
        incoming: &[&prost_types::Any],
    ) -> Result<()> {
        let mut segments = existing.iter().chain(incoming);
        let Some(first) = segments.next() else {
            return Ok(());
        };
        let first = decode_details(first)?;
        for segment in segments {
            let segment = decode_details(segment)?;
            // Names may differ after a rename; the field IDs identify the keys.
            if (
                &segment.key_field_ids,
                &segment.key_types,
                segment.key_encoding,
            ) != (&first.key_field_ids, &first.key_types, first.key_encoding)
            {
                return Err(Error::invalid_input(format!(
                    "list-element index segments must share their keys: one has key fields \
                     {:?} with types {:?}, another {:?} with types {:?}",
                    first.key_field_ids, first.key_types, segment.key_field_ids, segment.key_types
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::metrics::NoOpMetricsCollector;
    use crate::progress::noop_progress;
    use crate::scalar::lance_format::LanceIndexStore;
    use crate::scalar::lookup_test_util::CompactedToFragmentOne;
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow_array::{Float32Array, ListArray, StringArray};
    use futures::stream;
    use lance_core::utils::tempfile::TempObjDir;
    use lance_datafusion::planner::Planner;
    use lance_io::storage::Storage;
    use rstest::rstest;

    /// label, confidence
    type Det = (Option<&'static str>, Option<f32>);

    fn det_fields() -> Fields {
        Fields::from(vec![
            Field::new("label", DataType::Utf8, true),
            Field::new("confidence", DataType::Float32, true),
            Field::new("area", DataType::Float32, true),
        ])
    }

    fn list_type() -> DataType {
        DataType::List(Arc::new(Field::new(
            "item",
            DataType::Struct(det_fields()),
            true,
        )))
    }

    fn codec() -> KeyCodec {
        KeyCodec::try_new(
            &["label".to_string(), "confidence".to_string()],
            &[DataType::Utf8, DataType::Float32],
        )
        .unwrap()
    }

    fn list(rows: &[Option<Vec<Option<Det>>>]) -> ArrayRef {
        let (mut labels, mut confs, mut areas, mut valid, mut lengths, mut list_valid) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        for dets in rows {
            list_valid.push(dets.is_some());
            let dets = dets.clone().unwrap_or_default();
            lengths.push(dets.len());
            for det in dets {
                valid.push(det.is_some());
                let (l, c) = det.unwrap_or((Some("car"), Some(0.99)));
                labels.push(l);
                confs.push(c);
                areas.push(Some(1.0_f32));
            }
        }
        let elements = StructArray::try_new(
            det_fields(),
            vec![
                Arc::new(StringArray::from(labels)) as ArrayRef,
                Arc::new(Float32Array::from(confs)),
                Arc::new(Float32Array::from(areas)),
            ],
            Some(NullBuffer::from(valid)),
        )
        .unwrap();
        Arc::new(
            ListArray::try_new(
                Arc::new(Field::new("item", DataType::Struct(det_fields()), true)),
                OffsetBuffer::from_lengths(lengths),
                Arc::new(elements),
                Some(NullBuffer::from(list_valid)),
            )
            .unwrap(),
        )
    }

    fn car(c: f32) -> Option<Det> {
        Some((Some("car"), Some(c)))
    }

    fn person(c: f32) -> Option<Det> {
        Some((Some("person"), Some(c)))
    }

    #[rstest]
    #[case::list(false)]
    #[case::large_list(true)]
    #[tokio::test]
    async fn test_expansion_bounds_rows_and_preserves_keys(#[case] large: bool) {
        // A sliced array, an empty list, a NULL list with masked children,
        // and one list spanning multiple output batches.
        let values = list(&[
            Some(vec![person(1.0)]),
            Some(vec![]),
            Some(vec![car(0.5), car(0.5)]),
            Some(vec![
                car(0.95),
                None,
                car(0.95),
                person(0.5),
                car(0.95),
                None,
                car(0.95),
            ]),
            None,
        ]);
        let lists = values.as_list::<i32>();
        let nulls = Some(NullBuffer::from(vec![true, true, false, true, false]));
        let item = Arc::new(Field::new("item", DataType::Struct(det_fields()), true));
        let values: ArrayRef = if large {
            Arc::new(GenericListArray::<i64>::new(
                item,
                OffsetBuffer::from_lengths([1, 0, 2, 7, 0]),
                lists.values().clone(),
                nulls,
            ))
        } else {
            Arc::new(ListArray::new(
                item,
                lists.offsets().clone(),
                lists.values().clone(),
                nulls,
            ))
        };
        let values = values.slice(1, 4);
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, values.data_type().clone(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![values, Arc::new(UInt64Array::from(vec![60, 20, 80, 40]))],
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter([Ok(batch)]),
        ));
        let mut batches = explode_stream(data, codec(), 3);
        let mut actual = vec![];
        while let Some(batch) = batches.next().await {
            let batch = batch.unwrap();
            assert!(
                (1..=3).contains(&batch.num_rows()),
                "expanded {} rows",
                batch.num_rows()
            );
            let keys = batch.column(0).as_binary::<i32>();
            let parents = batch
                .column(1)
                .as_primitive::<arrow_array::types::UInt64Type>();
            actual.extend(
                keys.iter()
                    .zip(parents.values())
                    .map(|(key, &row)| (row, key.map(|v| v.to_vec()))),
            );
        }
        let encode = |label: Option<&str>, score: Option<f32>| {
            Some(
                codec()
                    .encode_tuple(&[
                        ScalarValue::Utf8(label.map(str::to_string)),
                        ScalarValue::Float32(score),
                    ])
                    .unwrap(),
            )
        };
        let mut expected = vec![
            (20, None),
            (40, None),
            (80, encode(Some("person"), Some(0.5))),
        ];
        expected.extend(std::iter::repeat_n(
            (80, encode(Some("car"), Some(0.95))),
            4,
        ));
        expected.extend(std::iter::repeat_n((80, encode(None, None)), 2));
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected);
    }

    /// Row i has row address i.
    fn rows() -> Vec<Option<Vec<Option<Det>>>> {
        vec![
            Some(vec![car(0.30), person(0.95)]),            // 0 trap
            Some(vec![car(0.95)]),                          // 1
            Some(vec![]),                                   // 2 empty
            None,                                           // 3 null list
            Some(vec![None, car(0.95)]),                    // 4 null element + match
            Some(vec![None]),                               // 5 only a null element
            Some(vec![Some((Some("car"), None))]),          // 6 null confidence
            Some(vec![car(0.90)]),                          // 7 boundary
            Some(vec![Some((Some("carrot"), Some(0.99)))]), // 8 carrot
            Some(vec![Some((None, Some(0.99)))]),           // 9 null label
            Some(vec![car(0.95), car(0.97)]),               // 10 two matches
            Some(vec![car(0.5)]),                           // 11
            Some(vec![Some((None, None))]),                 // 12 both keys null
        ]
    }

    async fn trained() -> (Arc<dyn ScalarIndex>, TempObjDir) {
        trained_on(rows()).await
    }

    async fn trained_on(rows: Vec<Option<Vec<Option<Det>>>>) -> (Arc<dyn ScalarIndex>, TempObjDir) {
        let (store, created, tmp) = train(rows).await;
        let index = ListElementIndexPlugin
            .load_index(
                store,
                &created.index_details,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        (index, tmp)
    }

    /// Row i has row address i.
    async fn train(
        rows: Vec<Option<Vec<Option<Det>>>>,
    ) -> (Arc<dyn IndexStore>, CreatedIndex, TempObjDir) {
        train_with_keys(rows, ["label", "confidence"]).await
    }

    async fn train_with_keys(
        rows: Vec<Option<Vec<Option<Det>>>>,
        keys: [&str; 2],
    ) -> (Arc<dyn IndexStore>, CreatedIndex, TempObjDir) {
        let tmp = TempObjDir::default();
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            Arc::new(Storage::local()),
            tmp.clone(),
            Arc::new(LanceCache::no_cache()),
        ));
        let plugin = ListElementIndexPlugin;
        let request = plugin
            .new_training_request(
                &serde_json::json!({"keys": keys, "zone_size": 4}).to_string(),
                &Field::new(VALUE_COLUMN_NAME, list_type(), true),
            )
            .unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, list_type(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                list(&rows),
                Arc::new(UInt64Array::from_iter_values(0..rows.len() as u64)),
            ],
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        let created = plugin
            .train_index(data, store.as_ref(), request, None, noop_progress())
            .await
            .unwrap();
        (store, created, tmp)
    }

    #[rstest]
    #[case::reversed(["area", "confidence"], &[3, 2], Some("incompatible key field IDs and types"))]
    #[case::different_type(["label", "area"], &[2, 3], Some("incompatible key field IDs and types"))]
    #[case::missing_ids(["confidence", "area"], &[], Some("without recorded key field IDs"))]
    #[case::renamed(["confidence", "area"], &[2, 3], None)]
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_merge_segment_keys(
        #[case] keys: [&str; 2],
        #[case] ids: &[i32],
        #[case] expected_error: Option<&str>,
    ) {
        async fn open_segment(
            keys: [&str; 2],
            ids: &[i32],
            rename: bool,
        ) -> (Arc<dyn ScalarIndex>, TempObjDir) {
            let (store, created, tmp) = train_with_keys(vec![Some(vec![car(0.95)])], keys).await;
            let mut details = decode_details(&created.index_details).unwrap();
            details.key_field_ids = ids.to_vec();
            if rename {
                details.keys[0] = "score".into();
            }
            let index = ListElementIndexPlugin
                .load_index(
                    store,
                    &prost_types::Any::from_msg(&details).unwrap(),
                    created.index_version,
                    None,
                    &LanceCache::no_cache(),
                )
                .await
                .unwrap();
            (index, tmp)
        }

        let (first, _first_dir) = open_segment(["confidence", "area"], &[2, 3], false).await;
        let (second, _second_dir) = open_segment(keys, ids, expected_error.is_none()).await;
        let dest_dir = TempObjDir::default();
        let dest = LanceIndexStore::new(
            Arc::new(Storage::local()),
            dest_dir.clone(),
            Arc::new(LanceCache::no_cache()),
        );
        let segments = [first, second];
        let segments = segments
            .each_ref()
            .map(|s| s.as_any().downcast_ref::<ListElementIndex>().unwrap());
        let merged = ListElementIndex::merge_segments(&segments, &dest, &[None, None]).await;
        if let Some(expected_error) = expected_error {
            let err = merged.err().expect("incompatible key definitions merged");
            assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
            assert!(err.to_string().contains(expected_error), "{err}");
            assert!(dest.list_files_with_sizes().await.unwrap().is_empty());
        } else {
            let details = decode_details(&merged.unwrap().index_details).unwrap();
            assert_eq!(details.key_field_ids, [2, 3]);
            assert_eq!(details.keys, ["confidence", "area"]);
        }
    }

    fn parse(filter: &str) -> Option<ListElementQuery> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("width", DataType::Int32, false),
            Field::new("detections", list_type(), true),
        ]));
        let planner = Planner::new(schema);
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        let Expr::ScalarFunction(call) = &expr else {
            panic!("{filter} planned as {expr}");
        };
        let parser = ListElementQueryParser {
            index_name: "det_idx".to_string(),
            codec: codec(),
        };
        parser.plan(&list_type(), &call.func, &call.args)
    }

    async fn search(
        index: &dyn ScalarIndex,
        query: &ListElementQuery,
        track_nulls: bool,
    ) -> (Vec<u64>, Vec<u64>, bool) {
        let result = index
            .search_with_options(
                query,
                SearchOptions::default().with_track_nulls(track_nulls),
                &NoOpMetricsCollector,
            )
            .await
            .unwrap();
        let exact = result.is_exact();
        let rows = result.row_addrs();
        let mut t = rows
            .true_rows()
            .row_addrs()
            .unwrap()
            .map(u64::from)
            .collect::<Vec<_>>();
        let mut n = rows
            .null_rows()
            .row_addrs()
            .unwrap()
            .map(u64::from)
            .collect::<Vec<_>>();
        t.sort();
        n.sort();
        (t, n, exact)
    }

    fn q(pred: &str) -> String {
        format!("any_element(detections, '{}')", pred.replace('\'', "''"))
    }

    // Spill-enabled sorts share the cached DataFusion memory pool.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_same_element_and_ranges() {
        let (index, _tmp) = trained().await;
        let cases: &[(&str, &[u64], bool)] = &[
            // The trap (row 0) must not match; two matches dedupe (row 10).
            ("label = 'car' AND confidence > 0.9", &[1, 4, 10], true),
            ("label = 'car' AND confidence >= 0.9", &[1, 4, 7, 10], true),
            ("label = 'car' AND confidence < 0.9", &[0, 11], true),
            ("label = 'car' AND confidence <= 0.9", &[0, 7, 11], true),
            (
                "label = 'car' AND confidence BETWEEN 0.5 AND 0.95",
                &[1, 4, 7, 10, 11],
                true,
            ),
            // Label-only: a prefix range, including a NULL confidence.
            ("label = 'car'", &[0, 1, 4, 6, 7, 10, 11], true),
            (
                "label IN ('car', 'carrot') AND confidence > 0.98",
                &[8],
                true,
            ),
            ("label = 'person' AND confidence > 0.9", &[0], true),
            ("label IS NULL", &[4, 5, 9, 12], true),
            // A non-key condition: candidates, recheck.
            (
                "label = 'car' AND confidence > 0.9 AND area > 0",
                &[1, 4, 10],
                false,
            ),
        ];
        for (pred, want, exact) in cases {
            let filter = q(pred);
            let query = parse(&filter).unwrap_or_else(|| panic!("{filter} not planned"));
            assert_eq!(query.is_exact(), *exact, "{filter}: {query:?}");
            let (got, _, result_exact) = search(index.as_ref(), &query, false).await;
            assert_eq!(&got, want, "{filter}: {}", query.format("detections"));
            assert_eq!(result_exact, *exact, "{filter}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_null_rows_for_not() {
        let (index, _tmp) = trained().await;
        let query = parse(&q("label = 'car' AND confidence > 0.9")).unwrap();
        let (t, n, exact) = search(index.as_ref(), &query, true).await;
        assert!(exact);
        assert_eq!(t, vec![1, 4, 10]);
        // 3 null list, 5 null element, 6 car with null confidence, 9 null label
        // with a high confidence, 12 both keys null (every conjunct UNKNOWN);
        // row 4 is TRUE despite its null element.
        assert_eq!(n, vec![3, 5, 6, 9, 12]);
        let query = parse(&q("label = 'car'")).unwrap();
        let (_, n, _) = search(index.as_ref(), &query, true).await;
        assert_eq!(n, vec![3, 5, 9, 12]);
    }

    #[test]
    fn test_unanswerable_shapes_decline() {
        // No condition on the first key.
        assert!(parse(&q("confidence > 0.9")).is_none());
        // OR across keys.
        assert!(parse(&q("label = 'car' OR confidence > 0.9")).is_none());
        // Not the indexed function.
        let schema = Arc::new(Schema::new(vec![Field::new(
            "detections",
            list_type(),
            true,
        )]));
        let planner = Planner::new(schema);
        let expr = planner
            .optimize_expr(planner.parse_filter("detections IS NULL").unwrap())
            .unwrap();
        assert!(!matches!(expr, Expr::ScalarFunction(_)));
        // Shapes whose NULL rows do not follow the keys: not exact, so the
        // scan rechecks and NOT falls back to the scan.
        for pred in [
            "label = 'car' AND confidence IS NOT NULL",
            "label IN ('car', NULL)",
            "label = 'car' AND confidence > 0.9 AND area > 0",
        ] {
            let query = parse(&q(pred)).unwrap_or_else(|| panic!("{pred} not planned"));
            assert!(!query.is_exact(), "{pred}: {query:?}");
        }
    }

    /// Only the `any_element` Lance registers can plan its predicate, so another
    /// function of that name is left to the scan.
    #[test]
    fn test_unknown_any_element_implementation_declines() {
        let func = datafusion_expr::create_udf(
            ANY_ELEMENT,
            vec![list_type(), DataType::Utf8],
            DataType::Boolean,
            datafusion_expr::Volatility::Immutable,
            Arc::new(|_| unreachable!("the function is only planned")),
        );
        let args = [
            Expr::Column("detections".into()),
            datafusion_expr::lit("label = 'car'"),
        ];
        let parser = ListElementQueryParser {
            index_name: "det_idx".to_string(),
            codec: codec(),
        };
        assert!(parser.plan(&list_type(), &func, &args).is_none());
    }

    #[test]
    fn test_details_round_trip() {
        let codec = codec();
        let details = ListElementIndexDetails {
            key_field_ids: vec![2, 3],
            keys: codec.names(),
            key_types: codec.logical_types().unwrap(),
            key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
            target_details: None,
            target_index_version: 0,
        };
        assert_eq!(details.key_types, vec!["string", "float"]);
        let decoded = KeyCodec::from_details(&details).unwrap();
        assert_eq!(decoded.fields, codec.fields);
        assert_eq!(decoded.field_ids, vec![2, 3]);
        assert!(decoded.has_field_ids());
        assert!(
            !codec.has_field_ids(),
            "a freshly trained codec has no IDs yet"
        );
        assert_eq!(prefix_successor(&[1, 2, 255]), Some(vec![1, 3]));
        assert_eq!(prefix_successor(&[255, 255]), None);

        let unspecified = ListElementIndexDetails {
            key_encoding: ListElementKeyEncoding::Unspecified.into(),
            ..details.clone()
        };
        let err = KeyCodec::from_details(&unspecified).unwrap_err();
        assert!(matches!(err, Error::NotSupported { .. }), "{err:?}");

        let missing_id = ListElementIndexDetails {
            key_field_ids: vec![2],
            ..details.clone()
        };
        let err = KeyCodec::from_details(&missing_id).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");

        let not_a_key = ListElementIndexDetails {
            key_types: vec!["string".to_string(), "list".to_string()],
            ..details
        };
        let err = KeyCodec::from_details(&not_a_key).unwrap_err();
        assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
        assert!(err.to_string().contains("'list'"), "{err}");
    }

    /// A segment whose key field IDs Lance has not recorded cannot plan
    /// queries: its names alone may point at other fields after a rename.
    #[test]
    fn test_query_parser_needs_field_ids() {
        let details = |key_field_ids: Vec<i32>| {
            prost_types::Any::from_msg(&ListElementIndexDetails {
                key_field_ids,
                keys: vec!["label".to_string()],
                key_types: vec!["string".to_string()],
                key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
                target_details: None,
                target_index_version: 0,
            })
            .unwrap()
        };
        let plugin = ListElementIndexPlugin;
        assert!(
            plugin
                .new_query_parser("idx".to_string(), &details(vec![]))
                .is_none()
        );
        assert!(
            plugin
                .new_query_parser("idx".to_string(), &details(vec![2]))
                .is_some()
        );
    }

    #[test]
    fn test_additional_field_ids_follow_selected_keys_through_rename() {
        let mut details = ListElementIndexDetails {
            key_field_ids: vec![4, 2],
            keys: vec!["confidence".to_string(), "label".to_string()],
            key_types: vec!["float".to_string(), "string".to_string()],
            key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
            target_details: None,
            target_index_version: 0,
        };
        let plugin = ListElementIndexPlugin;
        assert_eq!(
            plugin
                .additional_field_ids(&prost_types::Any::from_msg(&details).unwrap())
                .unwrap(),
            [FieldId::from(4), FieldId::from(2)],
        );
        // The unindexed area field is absent, and names do not identify dependencies.
        details.keys = vec!["score".to_string(), "class".to_string()];
        assert_eq!(
            plugin
                .additional_field_ids(&prost_types::Any::from_msg(&details).unwrap())
                .unwrap(),
            [FieldId::from(4), FieldId::from(2)],
        );
    }

    #[rstest]
    #[case::missing_ids(vec![])]
    #[case::missing_second_id(vec![2])]
    #[case::extra_id(vec![2, 3, 4])]
    fn test_additional_field_ids_reject_incomplete_declaration(#[case] ids: Vec<i32>) {
        let details = prost_types::Any::from_msg(&ListElementIndexDetails {
            key_field_ids: ids,
            keys: vec!["label".to_string(), "confidence".to_string()],
            key_types: vec!["string".to_string(), "float".to_string()],
            key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
            target_details: None,
            target_index_version: 0,
        })
        .unwrap();
        let error = ListElementIndexPlugin
            .additional_field_ids(&details)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("every key must have a recorded field ID"),
            "{error}"
        );
    }

    #[test]
    fn test_additional_field_ids_reject_undecodable_details() {
        let details = prost_types::Any {
            type_url: "type.googleapis.com/lance.index.pb.ListElementIndexDetails".to_string(),
            value: vec![0xff],
        };
        let error = ListElementIndexPlugin
            .additional_field_ids(&details)
            .unwrap_err();
        assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("cannot decode list-element index details"),
            "{error}"
        );
    }

    /// The bytes the format specification gives as its example.
    #[test]
    fn test_key_encoding_matches_spec() {
        let codec = codec();
        let car_half = codec
            .encode_tuple(&[ScalarValue::from("car"), ScalarValue::Float32(Some(0.5))])
            .unwrap();
        assert_eq!(
            car_half,
            [
                0x02, 0x63, 0x61, 0x72, 0, 0, 0, 0, 0, 0x03, 0x01, 0xBF, 0, 0, 0
            ]
        );
        let null_label = codec.encode_tuple(&[ScalarValue::Utf8(None)]).unwrap();
        assert_eq!(null_label, [0x00]);
        let empty_label = codec.encode_tuple(&[ScalarValue::from("")]).unwrap();
        assert_eq!(empty_label, [0x01]);
    }

    fn training_field() -> Field {
        let mut fields = det_fields().to_vec();
        fields.push(Arc::new(Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        )));
        Field::new(
            VALUE_COLUMN_NAME,
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(Fields::from(fields)),
                true,
            ))),
            true,
        )
    }

    #[rstest::rstest]
    #[case::no_keys(r#"{"keys": []}"#, "at least one key")]
    #[case::unknown_key(r#"{"keys": ["label", "speed"]}"#, "'speed' is not a field")]
    #[case::repeated_key(r#"{"keys": ["label", "label"]}"#, "'label' is repeated")]
    #[case::nested_key(r#"{"keys": ["tags"]}"#, "cannot be a key")]
    #[case::unknown_parameter(r#"{"keys": ["label"], "key": "x"}"#, "unknown field")]
    fn test_invalid_training_parameters(#[case] params: &str, #[case] reason: &str) {
        let err = ListElementIndexPlugin
            .new_training_request(params, &training_field())
            .err()
            .unwrap_or_else(|| panic!("{params} should be rejected"));
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(reason), "{params}: {err}");
    }

    #[test]
    fn test_requires_a_list_of_structs() {
        let field = Field::new(
            VALUE_COLUMN_NAME,
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        );
        let err = ListElementIndexPlugin
            .new_training_request(r#"{"keys": ["label"]}"#, &field)
            .err()
            .unwrap();
        assert!(err.to_string().contains("list<struct>"), "{err}");
    }

    #[test]
    fn test_segments_must_share_keys() {
        let details = |ids: &[i32], keys: &[&str], key_types: &[&str]| {
            prost_types::Any::from_msg(&ListElementIndexDetails {
                key_field_ids: ids.to_vec(),
                keys: keys.iter().map(|k| k.to_string()).collect(),
                key_types: key_types.iter().map(|t| t.to_string()).collect(),
                key_encoding: ListElementKeyEncoding::ArrowRowV1.into(),
                target_details: None,
                target_index_version: 0,
            })
            .unwrap()
        };
        let label_confidence = details(&[2, 3], &["label", "confidence"], &["string", "float"]);
        // The same fields after a rename.
        let renamed = details(&[2, 3], &["class", "score"], &["string", "float"]);
        let label = details(&[2], &["label"], &["string"]);
        let other_field = details(&[4, 3], &["label", "confidence"], &["string", "float"]);
        let label_double = details(&[2, 3], &["label", "confidence"], &["string", "double"]);
        let plugin = ListElementIndexPlugin;
        for same in [&label_confidence, &renamed] {
            plugin
                .validate_new_segments_against_existing(&[&label_confidence], &[same])
                .unwrap();
        }
        plugin
            .validate_new_segments_against_existing(&[], &[&label])
            .unwrap();
        for other in [&label, &other_field, &label_double] {
            let err = plugin
                .validate_new_segments_against_existing(&[&label_confidence], &[other])
                .unwrap_err();
            assert!(err.to_string().contains("must share their keys"), "{err}");
        }
    }

    /// A column of NULL lists indexes only NULL keys: nothing matches, and
    /// every row is NULL under `NOT`.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_all_null_lists() {
        let (index, _tmp) = trained_on(vec![None, None, None]).await;
        let query = parse(&q("label = 'car' AND confidence > 0.9")).unwrap();
        let (t, n, exact) = search(index.as_ref(), &query, true).await;
        assert!(exact);
        assert!(t.is_empty(), "{t:?}");
        assert_eq!(n, vec![0, 1, 2]);
    }

    /// Loaded under a batch translation, the index answers with translated
    /// addresses, NULL rows included, and reads its keys by the names in the
    /// details it is given, which Lance binds to the current schema.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_load_with_batch_remapping() {
        let plugin = ListElementIndexPlugin;
        assert!(plugin.supports_batch_row_id_remapping());
        let (store, created, _tmp) = train(rows()).await;
        let query = parse(&q("label = 'car' AND confidence > 0.9")).unwrap();

        let untranslated = plugin
            .load_index_with_remapping(
                store.clone(),
                &created.index_details,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        assert_eq!(
            search(untranslated.as_ref(), &query, true).await,
            (vec![1, 4, 10], vec![3, 5, 6, 9, 12], true)
        );

        let renamed = ListElementIndexDetails {
            key_field_ids: vec![2, 3],
            keys: vec!["class".to_string(), "score".to_string()],
            ..decode_details(&created.index_details).unwrap()
        };
        let translated = plugin
            .load_index_with_remapping(
                store,
                &prost_types::Any::from_msg(&renamed).unwrap(),
                created.index_version,
                Some(Arc::new(CompactedToFragmentOne {
                    deleted: HashSet::from([4]),
                })),
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        assert_eq!(
            search(translated.as_ref(), &query, true).await,
            (
                [1, 10].map(CompactedToFragmentOne::moved).to_vec(),
                [3, 5, 6, 9, 12].map(CompactedToFragmentOne::moved).to_vec(),
                true
            )
        );
        let translated = translated
            .as_any()
            .downcast_ref::<ListElementIndex>()
            .unwrap();
        assert_eq!(translated.key_names(), ["class", "score"]);
        assert_eq!(
            translated.derive_index_params().unwrap().params.as_deref(),
            Some(r#"{"keys":["class","score"],"zone_size":4}"#)
        );
    }

    /// A target B-tree that stores row IDs would be translated as addresses,
    /// so both load paths refuse it.
    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_load_rejects_row_id_domain_target() {
        let plugin = ListElementIndexPlugin;
        let (store, created, _tmp) = train(rows()).await;
        let old_target = ListElementIndexDetails {
            target_index_version: 0,
            ..decode_details(&created.index_details).unwrap()
        };
        let old_target = prost_types::Any::from_msg(&old_target).unwrap();

        let legacy = plugin
            .load_index(
                store.clone(),
                &old_target,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await;
        let batch = plugin
            .load_index_with_remapping(
                store,
                &old_target,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await;
        for result in [legacy, batch] {
            let Err(err) = result else {
                panic!("a version-0 target must be rejected");
            };
            assert!(matches!(err, Error::CorruptFile { .. }), "{err:?}");
            assert!(err.to_string().contains("row addresses"), "{err}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(LANCE_DF_SPILL_POOL)]
    async fn test_list_element_prefetch_eviction_and_v1_non_retention() {
        let plugin = ListElementIndexPlugin;
        let os = Arc::new(Storage::memory().with_io_parallelism(4).unwrap());
        let dir = lance_io::storage::Path::from("list_element_prefetch_eviction");
        let store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os.clone(),
            dir.clone(),
            Arc::new(LanceCache::with_capacity(64 << 20)),
        ));
        let request = plugin
            .new_training_request(
                &serde_json::json!({"keys": ["label", "confidence"], "zone_size": 4}).to_string(),
                &Field::new(VALUE_COLUMN_NAME, list_type(), true),
            )
            .unwrap();
        let rows_data = rows();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, list_type(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                list(&rows_data),
                Arc::new(UInt64Array::from_iter_values(0..rows_data.len() as u64)),
            ],
        )
        .unwrap();
        let data = Box::pin(RecordBatchStreamAdapter::new(
            schema,
            stream::iter(vec![Ok(batch)]),
        ));
        let created = plugin
            .train_index(data, store.as_ref(), request, None, noop_progress())
            .await
            .unwrap();

        // Test BOTH `load_index` (legacy remapper) and `load_index_with_remapping` (batch remapper).
        for use_batch_remap in [false, true] {
            let cache = LanceCache::with_backend(Arc::new(
                lance_core::cache::QuickCacheBackend::with_capacity(64 << 20),
            ));
            let target_cache = cache.with_key_prefix(TARGET_CACHE_PREFIX);
            let loaded = if use_batch_remap {
                plugin
                    .load_index_with_remapping(
                        store.clone(),
                        &created.index_details,
                        created.index_version,
                        None,
                        &cache,
                    )
                    .await
                    .unwrap()
            } else {
                plugin
                    .load_index(
                        store.clone(),
                        &created.index_details,
                        created.index_version,
                        None,
                        &cache,
                    )
                    .await
                    .unwrap()
            };

            let seeded =
                crate::scalar::btree::get_cached_page_reader(&target_cache, "page_data.lance")
                    .await
                    .expect("list-element remote BTree target must seed BTreePageReaderKey");
            let weak_seeded = Arc::downgrade(&seeded);
            drop(seeded);

            // Evicting `cache` must drop the prefetched reader while `ListElementIndex` stays alive!
            cache.clear().await;
            assert!(
                weak_seeded.upgrade().is_none(),
                "evicting target BTreePageReaderKey must drop prefetched reader while ListElementIndex stays alive (batch={use_batch_remap})"
            );
            drop(loaded);
        }

        // Legacy V1 `page_data.lance` file under a ListElementIndex target must not be retained
        // in `index_cache` by either `load_index` or `load_index_with_remapping`.
        let v1_fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../test_data/v0.18.2/index_no_details.lance/_indices/f1fc279b-59f2-4617-a3e7-057af5fee009/page_data.lance",
        );
        let v1_page_bytes = std::fs::read(v1_fixture).unwrap();
        let v1_dir = lance_io::storage::Path::from("list_element_prefetch_v1");
        let lookup_bytes = os
            .read_one_all(&dir.clone().join("page_lookup.lance"))
            .await
            .unwrap();
        os.put(&v1_dir.clone().join("page_lookup.lance"), &lookup_bytes)
            .await
            .unwrap();
        os.put(&v1_dir.clone().join("page_data.lance"), &v1_page_bytes)
            .await
            .unwrap();
        let v1_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            os,
            v1_dir,
            Arc::new(LanceCache::no_cache()),
        ));
        for use_batch_remap in [false, true] {
            let v1_cache = LanceCache::with_capacity(64 << 20);
            let target_cache = v1_cache.with_key_prefix(TARGET_CACHE_PREFIX);
            let _loaded = if use_batch_remap {
                plugin
                    .load_index_with_remapping(
                        v1_store.clone(),
                        &created.index_details,
                        created.index_version,
                        None,
                        &v1_cache,
                    )
                    .await
                    .unwrap()
            } else {
                plugin
                    .load_index(
                        v1_store.clone(),
                        &created.index_details,
                        created.index_version,
                        None,
                        &v1_cache,
                    )
                    .await
                    .unwrap()
            };
            assert!(
                crate::scalar::btree::get_cached_page_reader(&target_cache, "page_data.lance")
                    .await
                    .is_none(),
                "legacy V1 page reader must never be retained in ListElement target cache (batch={use_batch_remap})"
            );
        }
    }

    #[tokio::test]
    async fn test_list_element_threads_shared_memory_pool_through_train_and_merge() {
        use datafusion_execution::memory_pool::{FairSpillPool, PeakRecordingPool};
        use lance_core::utils::tempfile::TempObjDir;
        use lance_io::storage::Storage;

        let plugin = ListElementIndexPlugin;
        let sample = rows();
        let schema = Arc::new(Schema::new(vec![
            Field::new(VALUE_COLUMN_NAME, list_type(), true),
            Field::new(ROW_ADDR, DataType::UInt64, false),
        ]));
        let make_batch = |base: u64| {
            RecordBatch::try_new(
                schema.clone(),
                vec![
                    list(&sample),
                    Arc::new(UInt64Array::from_iter_values(
                        base..(base + sample.len() as u64),
                    )),
                ],
            )
            .unwrap()
        };
        let batch = make_batch(0);
        let value_field = Field::new(VALUE_COLUMN_NAME, list_type(), true);
        let mut req = plugin
            .new_training_request(r#"{"keys":["label","confidence"]}"#, &value_field)
            .unwrap();

        let train_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        req.set_memory_pool(Arc::clone(&train_pool) as Arc<dyn MemoryPool>);

        let tmp = TempObjDir::default();
        let store: Arc<dyn IndexStore> =
            Arc::new(crate::scalar::lance_format::LanceIndexStore::new(
                Arc::new(Storage::local()),
                tmp.clone(),
                Arc::new(LanceCache::no_cache()),
            ));
        let stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            batch.schema(),
            futures::stream::iter([Ok(batch)]),
        ));
        let created = plugin
            .train_index(
                stream,
                store.as_ref(),
                req,
                None,
                Arc::new(crate::progress::NoopIndexBuildProgress),
            )
            .await
            .unwrap();
        assert!(train_pool.peak_reserved() > 0);
        assert_eq!(train_pool.reserved(), 0);

        let mut details = decode_details(&created.index_details).unwrap();
        details.key_field_ids = vec![1, 2];
        let details_any = prost_types::Any::from_msg(&details).unwrap();
        let loaded = plugin
            .load_index(
                store,
                &details_any,
                created.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let list_elem = loaded.as_any().downcast_ref::<ListElementIndex>().unwrap();

        let merge_pool = Arc::new(PeakRecordingPool::new(Arc::new(FairSpillPool::new(
            16 * 1024 * 1024,
        ))));
        let dest_tmp = TempObjDir::default();
        let dest_store: Arc<dyn IndexStore> =
            Arc::new(crate::scalar::lance_format::LanceIndexStore::new(
                Arc::new(Storage::local()),
                dest_tmp.clone(),
                Arc::new(LanceCache::no_cache()),
            ));
        let extra = make_batch(100);
        let extra_stream: SendableRecordBatchStream = Box::pin(RecordBatchStreamAdapter::new(
            extra.schema(),
            futures::stream::iter([Ok(extra)]),
        ));
        let merged = ListElementIndex::merge_segments_with_new_data_and_memory_pool(
            &[list_elem],
            Some(extra_stream),
            dest_store.as_ref(),
            &[None],
            &crate::progress::NoopIndexBuildProgress,
            Arc::clone(&merge_pool) as Arc<dyn MemoryPool>,
        )
        .await
        .unwrap();
        assert!(merge_pool.peak_reserved() > 0);
        assert_eq!(merge_pool.reserved(), 0);

        let reloaded = plugin
            .load_index(
                dest_store,
                &merged.index_details,
                merged.index_version,
                None,
                &LanceCache::no_cache(),
            )
            .await
            .unwrap();
        let query = parse(&q("label = 'car'")).unwrap();
        let (true_rows, _, exact) = search(reloaded.as_ref(), &query, false).await;
        assert!(exact);
        assert!(true_rows.contains(&0));
        assert!(true_rows.contains(&100));
    }
}
