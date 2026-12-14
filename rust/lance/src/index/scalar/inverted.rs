// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

#![allow(clippy::redundant_pub_crate)]

mod selection;
pub use selection::load_segments_with_index_name;
pub(crate) use selection::{ResolvedFtsIndex, resolve_named_fts_index};

use std::{
    any::Any,
    collections::{BTreeMap, HashMap, VecDeque, hash_map::Entry},
    ops::Range,
    sync::Arc,
};

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    Array, ArrayRef, LargeStringArray, RecordBatch, StringArray, StringViewArray, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
use datafusion::error::DataFusionError;
use datafusion::execution::SendableRecordBatchStream;
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use futures::StreamExt;
use lance_core::cache::LanceCache;
use lance_core::deepsize::DeepSizeOf;
use lance_core::{
    ROW_ADDR, ROW_ID,
    datatypes::{Field, LogicalType, Schema, format_field_path, parse_field_path},
    utils::address::RowAddress,
};
use lance_derive::async_trait;
use lance_index::metrics::{MetricsCollector, NoOpMetricsCollector};
use lance_index::pbold::InvertedIndexDetails;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::inverted::builder::{
    FinalizeOptions, doc_file_path, finalize_staged_index_to,
};
use lance_index::scalar::inverted::is_inverted_details_type;
use lance_index::scalar::inverted::{
    DELETED_FRAGMENTS_COL, DOCS_FILE, DocumentGranularity, INVERTED_ROW_ADDR_DOMAIN_VERSION,
    InvertedIndex, InvertedIndexParams, InvertedIndexPlugin, METADATA_FILE, NUM_TOKEN_COL,
    TOKENS_FILE, doc_index_storage_column,
};
use lance_index::scalar::lance_format::LanceIndexStore;
use lance_index::scalar::registry::{ScalarIndexPlugin, VALUE_COLUMN_NAME};
use lance_index::scalar::{
    BatchRowIdRemapper, IndexFile, IndexReader, IndexStore, IndexWriter, OldIndexDataFilter,
    RowIdRemapper, ScalarIndex, index_files_to_table,
};
use lance_table::format::IndexMetadata;
use lance_table_runtime::{TakeOptions, TakeProjection, TakeSelection};
use prost::Message;
use roaring::RoaringBitmap;
use uuid::Uuid;

use super::segment_merge::{SegmentMerge, open_source};
use crate::{
    Dataset, Error, Result,
    dataset::index::LanceIndexStoreExt,
    index::{
        DatasetIndexExt,
        frag_reuse::{
            OpenPurpose, ResolvedRemapping, StagedRemappingPlans, open_row_id_remapping_with_plan,
        },
        scalar::fetch_index_details,
    },
    session::index_caches::InvertedIndexParamsKey,
};

/// Resolve a persisted declaration at the pinned dataset version, also after rename.
pub(crate) fn covering_training_params(
    dataset: &Dataset,
    mut params: lance_index::scalar::ScalarIndexParams,
    ids: &[i32],
) -> Result<lance_index::scalar::ScalarIndexParams> {
    if !ids.is_empty() {
        let names = ids
            .iter()
            .map(|&id| {
                dataset
                    .schema()
                    .field_by_id(id)
                    .map(|field| &field.name)
                    .ok_or_else(|| Error::invalid_input(format!("no covering field {id}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut json: serde_json::Value =
            serde_json::from_str(params.params.as_deref().unwrap_or("{}"))?;
        json["covering_columns"] = serde_json::to_value(names)?;
        params.params = Some(serde_json::to_string(&json)?);
    }
    Ok(params)
}

#[derive(Debug)]
struct DatasetDocumentColumns {
    dataset: Dataset,
    projection: Schema,
    fields: Vec<(String, Arc<ArrowField>)>,
    field_ids: String,
    source: Option<String>,
}

pub(crate) async fn bind_document_columns(
    dataset: &Dataset,
    store: LanceIndexStore,
    ids: &[i32],
) -> Result<LanceIndexStore> {
    if ids.is_empty() {
        return Ok(store);
    }
    let mut fields = Vec::with_capacity(ids.len());
    for id in ids {
        let field = dataset
            .schema()
            .fields
            .iter()
            .find(|field| field.id == *id)
            .ok_or_else(|| Error::invalid_input(format!("no top-level covering field {id}")))?;
        // Merges can keep a tombstoned ordinal; its payload is null.
        let mut name = field.name.clone();
        if name.is_empty()
            || name.contains(['.', '`'])
            || lance_index::scalar::inverted::is_reserved_document_column(&name)
        {
            name = format!("__covering_{id}");
            // Keep valid source names, even when one already uses our alias.
            // Distinct field IDs also make generated base aliases distinct.
            while dataset
                .schema()
                .fields
                .iter()
                .any(|field| field.name == name)
            {
                name.push('_');
            }
        }
        let stored =
            lance_index::scalar::lance_format::CoveringFile::stored_field(name, field.data_type());
        fields.push((field.name.clone(), Arc::new(stored)));
    }
    Ok(
        store.with_fts_document_columns(Arc::new(DatasetDocumentColumns {
            dataset: dataset.clone(),
            fields,
            source: crate::index::fts_covering::source_snapshot(dataset).await?,
            field_ids: ids.iter().map(i32::to_string).collect::<Vec<_>>().join(","),
            projection: dataset.schema().project_by_ids(ids, true),
        })),
    )
}

#[lance_derive::async_trait]
impl lance_index::scalar::lance_format::FtsDocumentColumns for DatasetDocumentColumns {
    fn schema(&self, documents: &ArrowSchema) -> Arc<ArrowSchema> {
        let mut fields = documents.fields.iter().cloned().collect::<Vec<_>>();
        fields.extend(self.fields.iter().map(|(_, field)| field.clone()));
        let mut metadata = documents.metadata.clone();
        metadata.insert("covering_field_ids".to_owned(), self.field_ids.clone());
        if let Some(source) = &self.source {
            metadata.insert(
                lance_index::scalar::inverted::COVERING_SOURCE.into(),
                source.clone(),
            );
        }
        Arc::new(ArrowSchema::new_with_metadata(fields, metadata))
    }

    async fn append(
        &self,
        documents: RecordBatch,
        schema: Arc<ArrowSchema>,
    ) -> Result<RecordBatch> {
        let identity = if documents.column_by_name(ROW_ADDR).is_some() {
            ROW_ADDR
        } else {
            ROW_ID
        };
        let ids = documents
            .column_by_name(identity)
            .and_then(|column| column.as_primitive_opt::<UInt64Type>())
            .ok_or_else(|| {
                Error::internal(format!("FTS documents are missing a u64 {identity}"))
            })?;
        let selection = if identity == ROW_ADDR {
            TakeSelection::RowAddresses(ids.values())
        } else {
            TakeSelection::RowIds(ids.values())
        };
        let mut requested = self.projection.clone();
        requested.fields.push(Field::try_from(
            documents.schema_ref().field_with_name(identity)?,
        )?);
        let table = self.dataset.table_view().to_table();
        let projection = TakeProjection::try_new(Arc::new(table.clone()), &requested)?;
        let values = table
            .take_with_options(selection, &projection, TakeOptions::default())
            .await?;
        let positions = if values.num_rows() == ids.len() {
            None
        } else {
            // Take omits deleted rows but preserves input order. Put a null in
            // every absent slot without changing the ordinals in posting lists.
            let live = values
                .column_by_name(identity)
                .and_then(|column| column.as_primitive_opt::<UInt64Type>())
                .ok_or_else(|| Error::internal(format!("covering lookup omitted {identity}")))?;
            let indices: HashMap<u64, u32> = live
                .values()
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i as u32))
                .collect();
            Some(UInt32Array::from_iter(
                ids.values().iter().map(|id| indices.get(id).copied()),
            ))
        };
        let mut arrays = documents.columns().to_vec();
        for (name, _) in &self.fields {
            let value = values
                .column_by_name(name)
                .ok_or_else(|| Error::internal("covering projection omitted a requested column"))?;
            arrays.push(match &positions {
                Some(indices) => arrow_select::take::take(value.as_ref(), indices, None)?,
                None => value.clone(),
            });
        }
        Ok(RecordBatch::try_new(schema, arrays)?)
    }
}

#[derive(Debug, Clone)]
enum FtsTraversal {
    Text,
    Struct {
        child_index: usize,
        child: Box<Self>,
    },
    List {
        child: Box<Self>,
    },
}

impl FtsTraversal {
    fn list_depth(&self) -> usize {
        match self {
            Self::Text => 0,
            Self::Struct { child, .. } => child.list_depth(),
            Self::List { child } => 1 + child.list_depth(),
        }
    }
}

/// Schema-derived form of an FTS field path.
#[derive(Debug, Clone)]
pub(crate) struct ResolvedFtsField {
    pub final_field_id: i32,
    pub root_column: String,
    pub canonical_path: String,
    pub document_granularity: DocumentGranularity,
    traversal: FtsTraversal,
    list_depth: usize,
}

/// One logical document extracted from a dataset row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FtsDocument {
    pub row_index: usize,
    pub text: String,
    pub doc_index: Vec<u32>,
}

impl ResolvedFtsField {
    pub fn has_lists(&self) -> bool {
        self.list_depth > 0
    }

    pub fn coordinate_rank(&self) -> usize {
        if self.document_granularity.is_list_element() {
            self.list_depth
        } else {
            0
        }
    }

    pub fn documents_from_batch(&self, batch: &RecordBatch) -> Result<Vec<FtsDocument>> {
        let column = batch.column_by_name(&self.root_column).ok_or_else(|| {
            Error::invalid_input(format!(
                "FTS root column '{}' is missing from the input batch",
                self.root_column
            ))
        })?;
        self.documents_from_array(column, batch.num_rows())
    }

    fn documents_from_array(&self, column: &ArrayRef, num_rows: usize) -> Result<Vec<FtsDocument>> {
        let mut documents = Vec::new();
        match self.document_granularity {
            DocumentGranularity::Row => {
                documents.reserve(num_rows);
                for row_index in 0..num_rows {
                    let mut text = String::new();
                    append_row_text(&self.traversal, column.as_ref(), row_index, &mut text)?;
                    documents.push(FtsDocument {
                        row_index,
                        text,
                        doc_index: Vec::new(),
                    });
                }
            }
            DocumentGranularity::ListElement => {
                for row_index in 0..num_rows {
                    collect_element_documents(
                        &self.traversal,
                        column.as_ref(),
                        row_index,
                        row_index,
                        0,
                        self.list_depth,
                        &mut Vec::with_capacity(self.list_depth),
                        &mut documents,
                    )?;
                }
            }
        }
        Ok(documents)
    }
}

fn string_value(array: &dyn Array, index: usize) -> Result<Option<&str>> {
    if array.is_null(index) {
        return Ok(None);
    }
    match array.data_type() {
        DataType::Utf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("Utf8 array type")
                .value(index),
        )),
        DataType::LargeUtf8 => Ok(Some(
            array
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .expect("LargeUtf8 array type")
                .value(index),
        )),
        DataType::Utf8View => Ok(Some(
            array
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("Utf8View array type")
                .value(index),
        )),
        data_type => Err(Error::internal(format!(
            "FTS traversal expected a string array, got {data_type}"
        ))),
    }
}

fn append_text(output: &mut String, text: &str) {
    if !output.is_empty() {
        output.push(' ');
    }
    output.push_str(text);
}

fn append_row_text(
    traversal: &FtsTraversal,
    array: &dyn Array,
    index: usize,
    output: &mut String,
) -> Result<()> {
    match traversal {
        FtsTraversal::Text => {
            if let Some(text) = string_value(array, index)? {
                append_text(output, text);
            }
        }
        FtsTraversal::Struct { child_index, child } => {
            if !array.is_null(index) {
                let structs = array.as_struct();
                append_row_text(child, structs.column(*child_index).as_ref(), index, output)?;
            }
        }
        FtsTraversal::List { child } => match array.data_type() {
            DataType::List(_) => {
                let lists = array.as_list::<i32>();
                if !lists.is_null(index) {
                    let offsets = lists.value_offsets();
                    let start = offsets[index] as usize;
                    let end = offsets[index + 1] as usize;
                    for element_index in start..end {
                        append_row_text(child, lists.values().as_ref(), element_index, output)?;
                    }
                }
            }
            DataType::LargeList(_) => {
                let lists = array.as_list::<i64>();
                if !lists.is_null(index) {
                    let offsets = lists.value_offsets();
                    let start = offsets[index] as usize;
                    let end = offsets[index + 1] as usize;
                    for element_index in start..end {
                        append_row_text(child, lists.values().as_ref(), element_index, output)?;
                    }
                }
            }
            data_type => {
                return Err(Error::internal(format!(
                    "FTS traversal expected a list array, got {data_type}"
                )));
            }
        },
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn collect_element_documents(
    traversal: &FtsTraversal,
    array: &dyn Array,
    index: usize,
    row_index: usize,
    list_depth: usize,
    boundary_depth: usize,
    doc_index: &mut Vec<u32>,
    documents: &mut Vec<FtsDocument>,
) -> Result<()> {
    match traversal {
        FtsTraversal::Text => Err(Error::internal(
            "ListElement FTS traversal did not encounter its list boundary".to_string(),
        )),
        FtsTraversal::Struct { child_index, child } => {
            if !array.is_null(index) {
                let structs = array.as_struct();
                collect_element_documents(
                    child,
                    structs.column(*child_index).as_ref(),
                    index,
                    row_index,
                    list_depth,
                    boundary_depth,
                    doc_index,
                    documents,
                )?;
            }
            Ok(())
        }
        FtsTraversal::List { child } => {
            let mut visit = |values: &ArrayRef, start: usize, end: usize| -> Result<()> {
                for (ordinal, element_index) in (start..end).enumerate() {
                    let ordinal = u32::try_from(ordinal).map_err(|_| {
                        Error::invalid_input(format!(
                            "FTS element ordinal overflow for row index {row_index}"
                        ))
                    })?;
                    doc_index.push(ordinal);
                    if list_depth + 1 == boundary_depth {
                        let mut text = String::new();
                        append_row_text(child, values.as_ref(), element_index, &mut text)?;
                        documents.push(FtsDocument {
                            row_index,
                            text,
                            doc_index: doc_index.clone(),
                        });
                    } else {
                        collect_element_documents(
                            child,
                            values.as_ref(),
                            element_index,
                            row_index,
                            list_depth + 1,
                            boundary_depth,
                            doc_index,
                            documents,
                        )?;
                    }
                    doc_index.pop();
                }
                Ok(())
            };
            match array.data_type() {
                DataType::List(_) => {
                    let lists = array.as_list::<i32>();
                    if !lists.is_null(index) {
                        let offsets = lists.value_offsets();
                        visit(
                            lists.values(),
                            offsets[index] as usize,
                            offsets[index + 1] as usize,
                        )?;
                    }
                }
                DataType::LargeList(_) => {
                    let lists = array.as_list::<i64>();
                    if !lists.is_null(index) {
                        let offsets = lists.value_offsets();
                        visit(
                            lists.values(),
                            offsets[index] as usize,
                            offsets[index + 1] as usize,
                        )?;
                    }
                }
                data_type => {
                    return Err(Error::internal(format!(
                        "FTS traversal expected a list array, got {data_type}"
                    )));
                }
            }
            Ok(())
        }
    }
}

fn find_child_case_insensitive<'a>(field: &'a Field, name: &str) -> Option<(usize, &'a Field)> {
    field
        .children
        .iter()
        .enumerate()
        .find(|(_, child)| child.name == name)
        .or_else(|| {
            field
                .children
                .iter()
                .enumerate()
                .find(|(_, child)| child.name.eq_ignore_ascii_case(name))
        })
}

fn build_fts_traversal(
    field: &Field,
    remaining_names: &[String],
    canonical_names: &mut Vec<String>,
    final_field_id: &mut i32,
) -> Result<FtsTraversal> {
    match field.data_type() {
        DataType::List(_) | DataType::LargeList(_) => {
            let child = field.children.first().ok_or_else(|| {
                Error::invalid_input(format!(
                    "FTS list field '{}' does not have an item field",
                    field.name
                ))
            })?;
            Ok(FtsTraversal::List {
                child: Box::new(build_fts_traversal(
                    child,
                    remaining_names,
                    canonical_names,
                    final_field_id,
                )?),
            })
        }
        DataType::Struct(_) => {
            let Some((name, rest)) = remaining_names.split_first() else {
                return Err(Error::invalid_input(format!(
                    "FTS field path ends at struct '{}'; specify the final text field",
                    field.name
                )));
            };
            let (child_index, child) =
                find_child_case_insensitive(field, name).ok_or_else(|| {
                    Error::index(format!(
                        "FTS field '{}' does not contain child '{}'",
                        field.name, name
                    ))
                })?;
            canonical_names.push(child.name.clone());
            *final_field_id = child.id;
            Ok(FtsTraversal::Struct {
                child_index,
                child: Box::new(build_fts_traversal(
                    child,
                    rest,
                    canonical_names,
                    final_field_id,
                )?),
            })
        }
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View if remaining_names.is_empty() => {
            Ok(FtsTraversal::Text)
        }
        _ if field.logical_type == LogicalType::from("json") && remaining_names.is_empty() => {
            Ok(FtsTraversal::Text)
        }
        data_type if !remaining_names.is_empty() => Err(Error::invalid_input(format!(
            "FTS field '{}' has type {data_type} and cannot contain child '{}'",
            field.name, remaining_names[0]
        ))),
        data_type => Err(Error::invalid_input(format!(
            "FTS field '{}' must resolve to Utf8, LargeUtf8, Utf8View, or JSON, got {data_type}",
            field.name
        ))),
    }
}

/// Resolve a public FTS field path and derive all list traversal from schema.
pub(crate) fn resolve_fts_field(
    schema: &Schema,
    path: &str,
    document_granularity: DocumentGranularity,
) -> Result<ResolvedFtsField> {
    let names = parse_field_path(path)?;
    let (root_name, remaining_names) = names
        .split_first()
        .ok_or_else(|| Error::invalid_input("FTS field path cannot be empty".to_string()))?;
    let root = schema
        .fields
        .iter()
        .find(|field| field.name == *root_name)
        .or_else(|| {
            schema
                .fields
                .iter()
                .find(|field| field.name.eq_ignore_ascii_case(root_name))
        })
        .ok_or_else(|| {
            Error::index(format!(
                "FTS field path '{path}' does not exist in the dataset schema"
            ))
        })?;

    let mut canonical_names = vec![root.name.clone()];
    let mut final_field_id = root.id;
    let traversal = build_fts_traversal(
        root,
        remaining_names,
        &mut canonical_names,
        &mut final_field_id,
    )?;
    let list_depth = traversal.list_depth();
    if document_granularity.is_list_element() && list_depth == 0 {
        return Err(Error::invalid_input(format!(
            "FTS field path '{}' has no List layer and cannot use ListElement document granularity",
            format_field_path(
                &canonical_names
                    .iter()
                    .map(String::as_str)
                    .collect::<Vec<_>>()
            )
        )));
    }
    if list_depth > 0 && root.logical_type == LogicalType::from("json") {
        return Err(Error::invalid_input(
            "nested List traversal is not supported for JSON FTS sources".to_string(),
        ));
    }
    let canonical_path = format_field_path(
        &canonical_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
    );
    Ok(ResolvedFtsField {
        final_field_id,
        root_column: root.name.clone(),
        canonical_path,
        document_granularity,
        traversal,
        list_depth,
    })
}

fn find_public_path_by_id(field: &Field, field_id: i32, path: &mut Vec<String>) -> bool {
    if field.id == field_id {
        return true;
    }
    match field.data_type() {
        DataType::List(_) | DataType::LargeList(_) => field
            .children
            .first()
            .is_some_and(|child| find_physical_path_by_id(child, field_id, path)),
        DataType::Struct(_) => field.children.iter().any(|child| {
            path.push(child.name.clone());
            let found = find_public_path_by_id(child, field_id, path);
            if !found {
                path.pop();
            }
            found
        }),
        _ => false,
    }
}

fn find_physical_path_by_id(field: &Field, field_id: i32, path: &mut Vec<String>) -> bool {
    if field.id == field_id {
        return false;
    }
    match field.data_type() {
        DataType::List(_) | DataType::LargeList(_) => field
            .children
            .first()
            .is_some_and(|child| find_physical_path_by_id(child, field_id, path)),
        DataType::Struct(_) => field.children.iter().any(|child| {
            path.push(child.name.clone());
            let found = find_public_path_by_id(child, field_id, path);
            if !found {
                path.pop();
            }
            found
        }),
        _ => false,
    }
}

/// Resolve an indexed final field id against the current schema, preserving
/// routing across field renames.
pub(crate) fn resolve_fts_field_by_id(
    schema: &Schema,
    field_id: i32,
    document_granularity: DocumentGranularity,
) -> Result<ResolvedFtsField> {
    for root in &schema.fields {
        let mut path = vec![root.name.clone()];
        if find_public_path_by_id(root, field_id, &mut path) {
            let path_refs = path.iter().map(String::as_str).collect::<Vec<_>>();
            return resolve_fts_field(schema, &format_field_path(&path_refs), document_granularity);
        }
    }
    Err(Error::invalid_input(format!(
        "FTS index refers to missing or Arrow-internal field id {field_id}"
    )))
}

/// Return the persisted FTS document granularity for each logical index on a
/// public field path. Multiple physical segments with the same index name are
/// collapsed after validating that their metadata agrees.
pub(crate) async fn indexed_fts_document_granularities(
    dataset: &Dataset,
    column: &str,
) -> Result<Vec<(String, DocumentGranularity)>> {
    let resolved = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
    let mut by_name = BTreeMap::new();

    for index in dataset.load_indices().await?.iter() {
        // A covered FTS index still answers for its keyed column; only the
        // keyed prefix decides whether this index matches, not the full
        // `fields` vector including carried columns.
        if index.keyed_field() != Some(resolved.final_field_id) {
            continue;
        }
        let details_any = fetch_index_details(dataset, &resolved.canonical_path, index).await?;
        if !is_inverted_details_type(&details_any.type_url) {
            continue;
        }
        let details =
            InvertedIndexDetails::decode(details_any.value.as_slice()).map_err(|error| {
                Error::corrupt_file(
                    dataset.indices_dir().join(index.uuid.to_string()),
                    format!(
                        "failed to decode InvertedIndexDetails for FTS index '{}': {error}",
                        index.name
                    ),
                )
            })?;
        let document_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        if let Some(existing) = by_name.insert(index.name.clone(), document_granularity)
            && existing != document_granularity
        {
            return Err(Error::corrupt_file(
                dataset.indices_dir().join(index.uuid.to_string()),
                format!(
                    "FTS index '{}' has inconsistent document granularity across segments: \
                     {existing:?} and {document_granularity:?}",
                    index.name
                ),
            ));
        }
    }

    Ok(by_name.into_iter().collect())
}

/// The effective [`InvertedIndexParams`] of every persisted FTS index on
/// `column`, paired with the document granularity it was built for.
///
/// The analyzer and positional settings are part of the query contract, not an
/// implementation detail: a phrase query needs positions, and a stemming or
/// n-gram tokenizer changes which terms a document produces. Anything that
/// evaluates the same query over rows an index does not cover — an unindexed
/// fragment, or a MemWAL active memtable — has to analyze them the same way or
/// the two disagree about what matches.
///
/// Keyed by granularity rather than flattened, because row and list-element
/// indexes may coexist on one column with *different* settings, and
/// `load_segments` selects between them by the query's resolved granularity.
/// Picking the first match instead would rebuild against the wrong contract —
/// a list-element phrase query could be analyzed with the row index's
/// positionless settings and silently match nothing.
pub(crate) async fn indexed_fts_index_params(
    dataset: &Dataset,
    column: &str,
) -> Result<Vec<(DocumentGranularity, InvertedIndexParams)>> {
    let resolved = resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
    let mut found = Vec::new();
    for index in dataset.load_indices().await?.iter() {
        if index.keyed_field() != Some(resolved.final_field_id) {
            continue;
        }
        let details_any = fetch_index_details(dataset, &resolved.canonical_path, index).await?;
        if !is_inverted_details_type(&details_any.type_url) {
            continue;
        }
        let details =
            InvertedIndexDetails::decode(details_any.value.as_slice()).map_err(|error| {
                Error::corrupt_file(
                    dataset.indices_dir().join(index.uuid.to_string()),
                    format!(
                        "failed to decode InvertedIndexDetails for FTS index '{}': {error}",
                        index.name
                    ),
                )
            })?;
        let document_granularity = DocumentGranularity::try_from(details.document_granularity)?;
        let params = InvertedIndexParams::try_from(&details)?;
        found.push((document_granularity, params));
    }
    Ok(found)
}

/// Resolve an optional query granularity against persisted FTS index metadata.
///
/// A unique indexed granularity is authoritative and also controls flat search
/// over unindexed fragments. An explicit request selects between coexisting
/// row and list-element indexes, but cannot contradict the only indexed
/// granularity. With no index, the established row default is retained.
pub(crate) async fn resolve_query_document_granularity(
    dataset: &Dataset,
    column: &str,
    requested: Option<DocumentGranularity>,
) -> Result<DocumentGranularity> {
    let indices = indexed_fts_document_granularities(dataset, column).await?;
    let mut available = indices
        .iter()
        .map(|(_, document_granularity)| *document_granularity)
        .collect::<Vec<_>>();
    available.sort_by_key(|document_granularity| match document_granularity {
        DocumentGranularity::Row => 0,
        DocumentGranularity::ListElement => 1,
    });
    available.dedup();

    let resolved = match requested {
        Some(requested) if available.is_empty() || available.contains(&requested) => requested,
        Some(requested) => {
            let indexed = indices
                .iter()
                .map(|(name, document_granularity)| format!("'{name}' ({document_granularity:?})"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::invalid_input(format!(
                "FTS query for field '{column}' requested {requested:?} document granularity, \
                 but the existing FTS index uses a different granularity: {indexed}"
            )));
        }
        None if available.is_empty() => DocumentGranularity::Row,
        None if available.len() == 1 => available[0],
        None => {
            let indexed = indices
                .iter()
                .map(|(name, document_granularity)| format!("'{name}' ({document_granularity:?})"))
                .collect::<Vec<_>>()
                .join(", ");
            return Err(Error::invalid_input(format!(
                "FTS query for field '{column}' is ambiguous because Row and ListElement \
                 indexes coexist: {indexed}; specify document_granularity"
            )));
        }
    };

    resolve_fts_field(dataset.schema(), column, resolved)?;
    Ok(resolved)
}

/// Check that one `combined_fields` target column can take part in a BM25F
/// blend, and resolve its path.
///
/// Cross-field scoring joins the target columns on the row address and sums their
/// per-row term frequencies and document lengths, so it needs row documents. A
/// column indexed only at list-element granularity cannot supply them: that index
/// stores several documents per row, identified by element coordinates a
/// cross-column scan cannot pair up between columns and the combined result schema
/// cannot report. A column carrying both granularities is fine; the row index is
/// the one used.
///
/// Any field shape a row-document index accepts is allowed, list nesting included:
/// the flat sibling scan reaches such a leaf through
/// [`flatten_fts_document_column`], which uses the same traversal a single-column
/// match drives through [`FtsDocument`].
pub(crate) async fn validate_combined_fields_target_column(
    dataset: &Dataset,
    column: &str,
) -> Result<()> {
    let indices = indexed_fts_document_granularities(dataset, column).await?;
    if !indices.is_empty()
        && indices
            .iter()
            .all(|(_, granularity)| granularity.is_list_element())
    {
        let indexed = indices
            .iter()
            .map(|(name, granularity)| format!("'{name}' ({granularity:?})"))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::not_supported(format!(
            "combined_fields (BM25F) scores whole rows and needs a Row document granularity FTS \
             index on every target column, but '{column}' only has: {indexed}"
        )));
    }
    resolve_fts_field(dataset.schema(), column, DocumentGranularity::Row)?;
    Ok(())
}

/// `row_id_col` is `ROW_ADDR` when training/updating an index (the scan
/// behind it always yields physical row addresses now) and `ROW_ID` for the
/// flat/residual query-time path (`FtsDocumentExec`), which must keep
/// emitting genuine row ids. [`transform_fts_document_stream`] detects which
/// one its input actually carries and passes it straight through.
pub(crate) fn fts_document_schema(coordinate_rank: usize, row_id_col: &str) -> Arc<ArrowSchema> {
    let mut fields = vec![
        ArrowField::new(VALUE_COLUMN_NAME, DataType::Utf8, false),
        ArrowField::new(row_id_col, DataType::UInt64, false),
    ];
    fields.extend(
        (0..coordinate_rank)
            .map(|rank| ArrowField::new(doc_index_storage_column(rank), DataType::UInt32, false)),
    );
    Arc::new(ArrowSchema::new(fields))
}

/// Add (or replace) a flat `Utf8` column holding each row's document text for a
/// list-bearing FTS field path, leaving every other column and row untouched.
///
/// A Lance projection cannot address a field that continues past a `List`, so a
/// scan that needs `docs.content` has to project the `docs` root instead. This
/// walks the traversal down to the leaf per row, joining the elements exactly the
/// way the index builder does at row granularity.
///
/// Row granularity yields one document per input row, in row order, keeping several
/// such columns aligned for a cross-field blend. Not valid for list-element
/// granularity, where a row expands to several documents.
pub(crate) fn flatten_fts_document_column(
    input: SendableRecordBatchStream,
    resolved: ResolvedFtsField,
) -> Result<SendableRecordBatchStream> {
    if resolved.document_granularity.is_list_element() {
        return Err(Error::internal(
            "flatten_fts_document_column needs row documents to keep one output row per input row"
                .to_string(),
        ));
    }
    let input_schema = input.schema();
    if input_schema
        .column_with_name(&resolved.root_column)
        .is_none()
    {
        return Err(Error::internal(format!(
            "FTS document input must contain the root source column '{}'",
            resolved.root_column
        )));
    }
    let text_field = ArrowField::new(&resolved.canonical_path, DataType::Utf8, false);
    let replaced = input_schema.column_with_name(&resolved.canonical_path);
    let mut fields = input_schema.fields().to_vec();
    match replaced {
        Some((index, _)) => fields[index] = Arc::new(text_field),
        None => fields.push(Arc::new(text_field)),
    }
    let replaced = replaced.map(|(index, _)| index);
    let output_schema = Arc::new(ArrowSchema::new(fields));
    let stream_schema = output_schema.clone();
    let stream = input.map(move |batch| {
        let batch = batch?;
        let source = batch
            .column_by_name(&resolved.root_column)
            .expect("FTS document input schema was validated");
        let documents = resolved
            .documents_from_array(source, batch.num_rows())
            .map_err(DataFusionError::from)?;
        let texts = Arc::new(StringArray::from_iter_values(
            documents.iter().map(|document| document.text.as_str()),
        )) as ArrayRef;
        let mut columns = batch.columns().to_vec();
        match replaced {
            Some(index) => columns[index] = texts,
            None => columns.push(texts),
        }
        RecordBatch::try_new(stream_schema.clone(), columns).map_err(DataFusionError::from)
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        output_schema,
        stream,
    )))
}

pub(crate) fn transform_fts_document_stream(
    input: SendableRecordBatchStream,
    resolved: ResolvedFtsField,
) -> Result<SendableRecordBatchStream> {
    let input_schema = input.schema();
    if input_schema
        .column_with_name(&resolved.root_column)
        .is_none()
        && input_schema.column_with_name(VALUE_COLUMN_NAME).is_none()
    {
        return Err(Error::internal(
            "FTS document input must contain the root source column".to_string(),
        ));
    }
    // Index training/update scans always yield row addresses now; the
    // flat/residual query-time path (`FtsDocumentExec`) still scans row ids.
    // Whichever the input carries, the output keeps the same column so each
    // consumer gets the domain it needs without this shared transform having
    // to know which one called it.
    let row_id_col = if input_schema.column_with_name(ROW_ADDR).is_some() {
        ROW_ADDR
    } else if input_schema.column_with_name(ROW_ID).is_some() {
        ROW_ID
    } else {
        return Err(Error::internal(
            "FTS document input must contain _rowid or _rowaddr".to_string(),
        ));
    };
    let output_schema = fts_document_schema(resolved.coordinate_rank(), row_id_col);
    let stream_schema = output_schema.clone();
    let stream = input.map(move |batch| {
        let batch = batch?;
        let source = batch
            .column_by_name(&resolved.root_column)
            .or_else(|| batch.column_by_name(VALUE_COLUMN_NAME))
            .expect("FTS document input schema was validated");
        let mut documents = resolved
            .documents_from_array(source, batch.num_rows())
            .map_err(DataFusionError::from)?;
        let input_row_ids = batch[row_id_col].as_primitive::<arrow_array::types::UInt64Type>();
        // The row-ID validity bitmap can carry the scan's selection vector.
        if input_row_ids.null_count() > 0 {
            documents.retain(|document| input_row_ids.is_valid(document.row_index));
        }
        let texts =
            StringArray::from_iter_values(documents.iter().map(|document| document.text.as_str()));
        let row_ids = UInt64Array::from_iter_values(
            documents
                .iter()
                .map(|document| input_row_ids.value(document.row_index)),
        );
        let mut columns = vec![Arc::new(texts) as ArrayRef, Arc::new(row_ids) as ArrayRef];
        for rank in 0..resolved.coordinate_rank() {
            columns.push(Arc::new(UInt32Array::from_iter_values(
                documents.iter().map(|document| document.doc_index[rank]),
            )) as ArrayRef);
        }
        RecordBatch::try_new(stream_schema.clone(), columns).map_err(DataFusionError::from)
    });
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        output_schema,
        stream,
    )))
}

/// Fill legacy posting-format metadata while leaving protobuf-default row
/// document granularity untouched.
///
/// Below [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] the two were one axis: a segment
/// that predates `details.posting_format_version` has its posting format
/// implied by its `index_version`, so that is what the fallback recovers.
///
/// From [`INVERTED_ROW_ADDR_DOMAIN_VERSION`] they are independent -- the
/// version records the identity domain and the posting format is whatever the
/// parameters asked for, V1 included -- so there is nothing to infer. Every
/// writer of such a segment records the field, so one arriving without it is
/// rejected rather than guessed at: guessing would mean readers carrying a
/// lenient fallback for the life of the format, and silently misreading any
/// segment the guess got wrong.
pub(crate) fn normalize_inverted_details(
    index: &IndexMetadata,
    mut details: InvertedIndexDetails,
) -> Result<InvertedIndexDetails> {
    if !matches!(index.index_version, 0..=4) {
        return Err(Error::invalid_input(format!(
            "FTS index '{}' has unsupported index_version {}; expected 0, 1, 2, 3, or 4",
            index.name, index.index_version
        )));
    }
    if details.posting_format_version.is_none() {
        let posting_format_version = match index.index_version {
            0 | 1 => 1,
            2 => 2,
            3 => 3,
            _ => {
                return Err(Error::invalid_input(format!(
                    "FTS index '{}' is at index_version {} but records no \
                     posting_format_version; from version {} the two are independent and \
                     every writer records it",
                    index.name, index.index_version, INVERTED_ROW_ADDR_DOMAIN_VERSION
                )));
            }
        };
        details.posting_format_version = Some(posting_format_version);
    }
    Ok(details)
}

/// Build an empty update stream for the inverted merge API.
///
/// `InvertedIndex::merge_segments` is shaped as "merge old segments plus new
/// rows", so even a pure segment merge needs a stream with the document column
/// and `_rowaddr` fields (training always scans row addresses now). The
/// stream intentionally contains no batches.
fn empty_inverted_update_stream(
    dataset: &Dataset,
    resolved: &ResolvedFtsField,
) -> Result<SendableRecordBatchStream> {
    let field = dataset
        .schema()
        .field_by_id(resolved.final_field_id)
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "merge_existing_index_segments: field id {} does not exist",
                resolved.final_field_id
            ))
        })?;
    let schema = if resolved.has_lists() {
        fts_document_schema(resolved.coordinate_rank(), ROW_ADDR)
    } else {
        Arc::new(ArrowSchema::new(vec![
            ArrowField::new(VALUE_COLUMN_NAME, field.data_type(), true),
            ArrowField::new(ROW_ADDR, arrow_schema::DataType::UInt64, false),
        ]))
    };
    Ok(Box::pin(RecordBatchStreamAdapter::new(
        schema,
        futures::stream::empty(),
    )))
}

impl Dataset {
    /// Merge fragment-scoped, staged FTS builds into an uncommitted segment with a fresh UUID.
    /// Concurrent attempts can share the same inputs. Each attempt reads the staged files and
    /// writes its own finalized partitions. The coordinator can commit the selected result with
    /// [`DatasetIndexExt::commit_existing_index_segments`] and retire the inputs once every
    /// attempt has stopped reading them. An abandoned result is an unreferenced index directory.
    ///
    /// The callback reports each input's finalization stages followed by the stages of
    /// the final segment merge, when one is needed. It can also observe individual file copies.
    /// Merging multiple current covered segments reuses their postings and reads the
    /// projected covering values from the table when writing consolidated documents.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance_table::format::IndexMetadata;
    /// # async fn worker(dataset: &Dataset, inputs: Vec<IndexMetadata>) -> Result<IndexMetadata> {
    /// dataset.merge_staged_fts_segments(inputs, lance_index::progress::noop_progress()).await
    /// # }
    /// ```
    pub async fn merge_staged_fts_segments(
        &self,
        sources: Vec<IndexMetadata>,
        progress: Arc<dyn IndexBuildProgress>,
    ) -> Result<IndexMetadata> {
        crate::index::segment::validate_segment_metadata("staged FTS merge", &sources)?;
        if let Some(segment) = sources
            .iter()
            .find(|segment| !crate::index::segment::segment_has_inverted_details(segment))
        {
            return Err(Error::invalid_input(format!(
                "Segment {} does not declare FTS index details",
                segment.uuid
            )));
        }
        // Only UUIDs allocated by this call are eligible for intermediate cleanup.
        let mut intermediates = Vec::with_capacity(sources.len());
        let result = async {
            let mut finalized = Vec::with_capacity(sources.len());
            for source in sources {
                let source_store =
                    LanceIndexStore::from_dataset_for_existing(self, &source).await?;
                let uuid = Uuid::new_v4();
                let destination = LanceIndexStore::from_dataset_for_new(self, &uuid)?;
                let destination = Arc::new(
                    bind_document_columns(self, destination, &source.covering_fields).await?,
                );
                intermediates.push(uuid);
                let copy = finalize_staged_index_to(
                    self.table_state.object_store.as_ref(),
                    Arc::new(source_store),
                    destination.clone(),
                    if source.covering_fields.is_empty() {
                        FinalizeOptions::default()
                    } else {
                        FinalizeOptions::copy_only()
                    },
                    progress.clone(),
                );
                let (files, verified) =
                    crate::index::provenance::verify_staged_fts_copy(self, &source, copy).await?;
                // The covering population is bound to the UUID that built it.
                // Verify it under the source UUID before rebinding a byte-for-byte
                // copy. A stale or missing source proof must still force a rescan.
                let carry_population = verified
                    && !source.covering_fields.is_empty()
                    && !crate::index::fts_covering::needs_rescan(self, &source);
                let mut copied = IndexMetadata {
                    uuid,
                    base_id: None,
                    files: Some(destination.enrich_table_index_files(files)),
                    ..source
                };
                if carry_population {
                    crate::index::fts_covering::record_population(&mut copied, self);
                }
                finalized.push(copied);
            }
            self.merge_existing_index_segments_with_fts_progress(finalized, progress)
                .await
        }
        .await;
        for uuid in intermediates {
            // A single input can be promoted as the result of this attempt.
            if result.as_ref().is_ok_and(|segment| segment.uuid == uuid) {
                continue;
            }
            let dir = self.indices_dir().join(uuid.to_string());
            if let Err(error) = self.table_state.object_store.remove_dir_all(dir).await {
                log::warn!("Failed to remove intermediate FTS index {uuid}: {error}");
            }
        }
        result
    }
}

/// Finalize a staged segment in place. Returns the final index files enriched
/// with `file_metadata_size_bytes` hints where known, or `None` for an already
/// finalized segment without a staged build receipt.
pub(crate) async fn finalize_segment_files_if_needed(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Option<Vec<lance_table::format::IndexFile>>> {
    let index_dir = dataset.indices_dir().join(segment.uuid.to_string());
    let metadata_path = index_dir
        .clone()
        .join(lance_index::scalar::inverted::METADATA_FILE);
    let object_store = dataset.table_state.object_store.as_ref();
    let receipt_path = index_dir
        .clone()
        .join(crate::index::provenance::STAGED_COVERAGE_FILE);
    if object_store.exists(&metadata_path).await? && !object_store.exists(&receipt_path).await? {
        return Ok(None);
    }

    let listed_sizes: HashMap<String, u64> =
        lance_table::format::list_index_files_with_sizes(object_store, &index_dir)
            .await?
            .into_iter()
            .map(|f| (f.path, f.size_bytes))
            .collect();
    let verified_metadata_sizes: HashMap<String, u64> = segment
        .files
        .as_ref()
        .map(|files| {
            files
                .iter()
                .filter_map(|f| {
                    let meta_size = f.file_metadata_size_bytes?.get();
                    (listed_sizes.get(&f.path) == Some(&f.size_bytes))
                        .then(|| (f.path.clone(), meta_size))
                })
                .collect()
        })
        .unwrap_or_default();

    let store = LanceIndexStore::from_dataset_for_new(dataset, &segment.uuid)?
        .with_file_sizes(listed_sizes)
        .with_file_metadata_sizes(verified_metadata_sizes);
    let store = Arc::new(bind_document_columns(dataset, store, &segment.covering_fields).await?);
    let files = lance_index::scalar::inverted::builder::merge_index_files_with_options(
        object_store,
        &index_dir,
        store.clone(),
        // Staged rows belong to the builder's snapshot. Preserve their embedded
        // values when promoting a segment after a concurrent table update.
        if segment.covering_fields.is_empty() {
            FinalizeOptions::default()
        } else {
            FinalizeOptions::copy_only()
        },
        lance_index::progress::noop_progress(),
    )
    .await?;
    Ok(Some(store.enrich_table_index_files(files)))
}

/// A lone staged segment is the merged segment as it stands only while its
/// files hold live row addresses: no reuse mapping moved its coverage and no
/// tagged plan asks to translate it. Anything else must be rewritten.
fn single_segment_keeps_row_addresses(
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
    uuid: &Uuid,
    source_coverage_moved: bool,
) -> bool {
    use crate::index::frag_reuse::SegmentRemappingPlan;
    if source_coverage_moved {
        return false;
    }
    match staged.and_then(|plans| plans.get(uuid)) {
        None | Some(SegmentRemappingPlan::Identity) => true,
        Some(SegmentRemappingPlan::V0Merge(_) | SegmentRemappingPlan::Translate { .. })
        | Some(SegmentRemappingPlan::MissingCoverage(_)) => false,
    }
}

/// Promote a lone staged segment under its own uuid: finalize its files in
/// place and return its metadata with the final file list, with no second
/// copy of the index.
async fn promote_finalized_segment(
    dataset: &Dataset,
    segment: &IndexMetadata,
    details: InvertedIndexDetails,
) -> Result<IndexMetadata> {
    let mut files = match finalize_segment_files_if_needed(dataset, segment).await? {
        Some(files) => files,
        None => {
            let store = LanceIndexStore::from_dataset_for_new(dataset, &segment.uuid)?;
            index_files_to_table(
                store
                    .list_files_with_sizes()
                    .await?
                    .into_iter()
                    .filter(|file| {
                        !lance_index::scalar::inverted::builder::is_staged_path(&file.path)
                    })
                    .collect(),
            )
        }
    };
    if let Some(input_files) = &segment.files {
        let input_hints: HashMap<&str, (u64, std::num::NonZero<u64>)> = input_files
            .iter()
            .filter_map(|f| {
                f.file_metadata_size_bytes
                    .map(|meta_size| (f.path.as_str(), (f.size_bytes, meta_size)))
            })
            .collect();
        for file in &mut files {
            if file.file_metadata_size_bytes.is_none()
                && let Some(&(expected_size, meta_size)) = input_hints.get(file.path.as_str())
                && file.size_bytes == expected_size
            {
                file.file_metadata_size_bytes = Some(meta_size);
            }
        }
    }
    let details_any = prost_types::Any::from_msg(&details).map_err(|error| {
        Error::io(format!(
            "failed to encode InvertedIndexDetails payload: {error}"
        ))
    })?;
    Ok(IndexMetadata {
        dataset_version: dataset.manifest.version,
        index_details: Some(Arc::new(details_any)),
        files: Some(files),
        ..segment.clone()
    })
}

/// Cached segment-level `metadata.lance` payload read once per FTS segment so
/// partition-by-partition opens never reread `metadata.lance` or reparse the
/// full segment partition list on every partition.
#[derive(Debug)]
struct CachedFtsSegmentMetadata {
    partition_ids: Vec<u64>,
    base_schema: Schema,
    row_batch: Option<RecordBatch>,
    file_size: Option<u64>,
}

impl CachedFtsSegmentMetadata {
    fn store_for_partition(
        &self,
        inner: Arc<dyn IndexStore>,
        part_id: u64,
        include_row_batch: bool,
    ) -> Arc<dyn IndexStore> {
        let mut schema = self.base_schema.clone();
        schema
            .metadata
            .insert("partitions".to_owned(), format!("[{part_id}]"));
        let reader = Arc::new(InMemoryMetadataReader {
            schema,
            row_batch: include_row_batch.then(|| self.row_batch.clone()).flatten(),
            file_size: self.file_size,
        });
        Arc::new(CachedMetadataIndexStore {
            inner,
            metadata_reader: reader,
        })
    }

    fn store_for_empty(&self, inner: Arc<dyn IndexStore>) -> Arc<dyn IndexStore> {
        let mut schema = self.base_schema.clone();
        schema
            .metadata
            .insert("partitions".to_owned(), "[]".to_owned());
        let reader = Arc::new(InMemoryMetadataReader {
            schema,
            row_batch: self.row_batch.clone(),
            file_size: self.file_size,
        });
        Arc::new(CachedMetadataIndexStore {
            inner,
            metadata_reader: reader,
        })
    }
}

#[derive(Debug)]
struct InMemoryMetadataReader {
    schema: Schema,
    row_batch: Option<RecordBatch>,
    file_size: Option<u64>,
}

#[async_trait]
impl IndexReader for InMemoryMetadataReader {
    async fn read_record_batch(&self, n: u64, batch_size: u64) -> Result<RecordBatch> {
        let start = n.saturating_mul(batch_size) as usize;
        let end = start
            .saturating_add(batch_size as usize)
            .min(self.num_rows());
        self.read_range(start..end, None).await
    }

    async fn read_range(
        &self,
        range: Range<usize>,
        projection: Option<&[&str]>,
    ) -> Result<RecordBatch> {
        let Some(batch) = &self.row_batch else {
            let arrow_schema: ArrowSchema = (&self.schema).into();
            return Ok(RecordBatch::new_empty(Arc::new(arrow_schema)));
        };
        let start = range.start.min(batch.num_rows());
        let end = range.end.min(batch.num_rows());
        let sliced = batch.slice(start, end.saturating_sub(start));
        if let Some(cols) = projection {
            let indices: Vec<usize> = cols
                .iter()
                .map(|name| sliced.schema().index_of(name))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(sliced.project(&indices)?)
        } else {
            Ok(sliced)
        }
    }

    async fn num_batches(&self, _batch_size: u64) -> u32 {
        u32::from(self.row_batch.as_ref().is_some_and(|b| b.num_rows() > 0))
    }

    fn num_rows(&self) -> usize {
        self.row_batch.as_ref().map_or(0, |b| b.num_rows())
    }

    fn schema(&self) -> &Schema {
        &self.schema
    }

    fn file_size_bytes(&self) -> Option<u64> {
        self.file_size
    }
}

#[derive(Debug, Clone)]
struct CachedMetadataIndexStore {
    inner: Arc<dyn IndexStore>,
    metadata_reader: Arc<InMemoryMetadataReader>,
}

impl DeepSizeOf for CachedMetadataIndexStore {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.inner.deep_size_of_children(context)
    }
}

#[async_trait]
impl IndexStore for CachedMetadataIndexStore {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_arc(&self) -> Arc<dyn IndexStore> {
        Arc::new(self.clone())
    }

    fn is_same_storage_binding(&self, other: &dyn IndexStore) -> bool {
        self.inner.is_same_storage_binding(other)
    }

    fn readers_may_pin_local_files(&self) -> bool {
        self.inner.readers_may_pin_local_files()
    }

    fn io_parallelism(&self) -> usize {
        self.inner.io_parallelism()
    }

    async fn new_index_file(
        &self,
        name: &str,
        schema: Arc<ArrowSchema>,
    ) -> Result<Box<dyn IndexWriter>> {
        self.inner.new_index_file(name, schema).await
    }

    async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
        if name == METADATA_FILE {
            return Ok(self.metadata_reader.clone());
        }
        self.inner.open_index_file(name).await
    }

    fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
        // `InvertedIndex::load` reads `metadata.lance` before calling
        // `with_io_priority` for each partition, so partitions keep direct
        // access to the underlying `LanceIndexStore` (for zero-decode copies
        // and storage binding checks).
        self.inner.with_io_priority(io_priority)
    }

    fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
        self.inner.with_io_buffer_size(bytes)
    }

    fn with_write_buffer_size(&self, bytes: u64) -> Result<Arc<dyn IndexStore>> {
        self.inner.with_write_buffer_size(bytes)
    }

    async fn copy_index_file(&self, name: &str, dest_store: &dyn IndexStore) -> Result<IndexFile> {
        self.inner.copy_index_file(name, dest_store).await
    }

    async fn copy_index_file_to(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
    ) -> Result<IndexFile> {
        self.inner
            .copy_index_file_to(name, new_name, dest_store)
            .await
    }

    async fn copy_index_file_to_with_observer(
        &self,
        name: &str,
        new_name: &str,
        dest_store: &dyn IndexStore,
        observer: Option<&dyn lance_io::object_store::CopyObserver>,
    ) -> Result<IndexFile> {
        self.inner
            .copy_index_file_to_with_observer(name, new_name, dest_store, observer)
            .await
    }

    async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
        self.inner.rename_index_file(name, new_name).await
    }

    async fn delete_index_file(&self, name: &str) -> Result<()> {
        self.inner.delete_index_file(name).await
    }

    async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
        self.inner.list_files_with_sizes().await
    }
}

async fn decode_fts_segment_metadata(reader: &dyn IndexReader) -> Result<CachedFtsSegmentMetadata> {
    let raw = reader
        .schema()
        .metadata
        .get("partitions")
        .ok_or_else(|| Error::index("partitions not found in metadata".to_owned()))?;
    let mut partition_ids: Vec<u64> = serde_json::from_str(raw)?;
    partition_ids.sort_unstable();
    partition_ids.dedup();
    let row_batch = if reader.num_rows() > 0 {
        Some(reader.read_range(0..1, None).await?)
    } else {
        None
    };
    let mut base_schema = reader.schema().clone();
    // Per-partition views never hold or reparse the full partition list.
    base_schema.metadata.remove("partitions");
    Ok(CachedFtsSegmentMetadata {
        partition_ids,
        base_schema,
        row_batch,
        file_size: reader.file_size_bytes(),
    })
}

/// Read `metadata.lance` once for an FTS segment.
///
/// Returns `Ok(None)` when `metadata.lance` cannot be opened and a legacy root
/// `tokens.lance` file is readable — matching `InvertedIndex`'s legacy fallback
/// (including S3 buckets without `s3:ListBucket` that return 403 for missing
/// objects) and exact error precedence.
async fn read_fts_segment_metadata(
    store: &dyn IndexStore,
) -> Result<Option<CachedFtsSegmentMetadata>> {
    match store.open_index_file(METADATA_FILE).await {
        Ok(reader) => Ok(Some(decode_fts_segment_metadata(reader.as_ref()).await?)),
        Err(metadata_error) => match store.open_index_file(TOKENS_FILE).await {
            Ok(_) => Ok(None),
            Err(token_error) => {
                if metadata_error.is_not_found() && !token_error.is_not_found() {
                    Err(token_error)
                } else {
                    Err(metadata_error)
                }
            }
        },
    }
}

/// Shared by all segments of one logical index on a snapshot. Limit
/// both the stored file footprint and projected rows because address columns
/// can compress to a small fraction of their decoded size.
pub(in crate::index) struct FtsDocumentProofBudget {
    file_bytes: u64,
    pub(in crate::index) rows: usize,
}

impl Default for FtsDocumentProofBudget {
    fn default() -> Self {
        Self {
            file_bytes: 1024 * 1024,
            rows: 64 * 1024,
        }
    }
}

/// Verify complete row-granularity membership using only document addresses.
/// Candidates must have unchanged local physical addresses and no deletions.
pub(in crate::index) async fn prove_fts_document_coverage(
    dataset: &Dataset,
    index: &IndexMetadata,
    fragments: HashMap<u32, u32>,
    budget: &mut FtsDocumentProofBudget,
) -> Result<RoaringBitmap> {
    if fragments.is_empty() || budget.rows == 0 {
        return Ok(RoaringBitmap::new());
    }
    let Some(files) = index.files.as_ref() else {
        return Ok(RoaringBitmap::new());
    };
    let documents: HashMap<_, _> = files
        .iter()
        .filter(|file| file.size_bytes > 0 && file.path.ends_with(DOCS_FILE))
        .map(|file| (file.path.as_str(), file.size_bytes))
        .collect();
    let Some(metadata_size) = files
        .iter()
        .find(|file| file.path == METADATA_FILE && file.size_bytes > 0)
        .map(|file| file.size_bytes)
    else {
        return Ok(RoaringBitmap::new());
    };
    let Some(remaining_bytes) = documents
        .values()
        .try_fold(metadata_size, |sum, &size| sum.checked_add(size))
        .and_then(|total| budget.file_bytes.checked_sub(total))
    else {
        return Ok(RoaringBitmap::new());
    };
    if documents.is_empty() {
        return Ok(RoaringBitmap::new());
    }
    budget.file_bytes = remaining_bytes;

    let store = uncached_index_store_for_existing(dataset, index).await?;
    let reader = store.open_index_file(METADATA_FILE).await?;
    let metadata = decode_fts_segment_metadata(reader.as_ref()).await?;
    let mut candidates: HashMap<_, _> = fragments
        .into_iter()
        .map(|(id, count)| (id, (count, RoaringBitmap::new())))
        .collect();
    if let Some(deleted) = metadata
        .row_batch
        .as_ref()
        .and_then(|batch| batch.column_by_name(DELETED_FRAGMENTS_COL))
    {
        let Some(deleted) = deleted.as_binary_opt::<i32>() else {
            return Ok(RoaringBitmap::new());
        };
        if deleted.len() != 1 || deleted.is_null(0) {
            return Ok(RoaringBitmap::new());
        }
        let deleted = RoaringBitmap::deserialize_from(deleted.value(0))?;
        candidates.retain(|id, _| !deleted.contains(*id));
    }

    const BATCH_ROWS: usize = 4096;
    for partition in metadata.partition_ids {
        if candidates.is_empty() {
            break;
        }
        let path = doc_file_path(partition);
        if !documents.contains_key(path.as_str()) {
            return Ok(RoaringBitmap::new());
        }
        let reader = store.open_index_file(&path).await?;
        let [address, length] = reader.schema().fields.as_slice() else {
            return Ok(RoaringBitmap::new());
        };
        if address.name != ROW_ADDR
            || address.data_type() != DataType::UInt64
            || length.name != NUM_TOKEN_COL
        {
            return Ok(RoaringBitmap::new());
        }
        let rows = reader.num_rows();
        let Some(remaining_rows) = budget.rows.checked_sub(rows) else {
            return Ok(RoaringBitmap::new());
        };
        budget.rows = remaining_rows;
        for start in (0..rows).step_by(BATCH_ROWS) {
            let end = (start + BATCH_ROWS).min(rows);
            let batch = reader.read_range(start..end, Some(&[ROW_ADDR])).await?;
            let addresses = batch[ROW_ADDR].as_primitive::<UInt64Type>();
            if addresses.null_count() != 0 || addresses.len() != end - start {
                return Ok(RoaringBitmap::new());
            }
            for &address in addresses.values() {
                let address = RowAddress::from(address);
                if let Entry::Occupied(mut candidate) = candidates.entry(address.fragment_id()) {
                    let (count, seen) = candidate.get_mut();
                    if address.row_offset() >= *count || !seen.insert(address.row_offset()) {
                        candidate.remove();
                    }
                }
            }
        }
    }
    Ok(candidates
        .into_iter()
        .filter_map(|(id, (count, seen))| (seen.len() == u64::from(count)).then_some(id))
        .collect())
}

/// Read sorted partition IDs from a modern FTS segment's `metadata.lance`.
///
/// Returns `Ok(None)` for legacy unpartitioned segments (including S3 403 on
/// missing `metadata.lance` when legacy root `tokens.lance` is readable), or
/// `Ok(Some(ids))` for modern partitioned segments (which may be empty).
#[cfg(test)]
pub(crate) async fn read_fts_partition_ids(store: &dyn IndexStore) -> Result<Option<Vec<u64>>> {
    Ok(read_fts_segment_metadata(store)
        .await?
        .map(|meta| meta.partition_ids))
}

type SplitRemapping = (
    Option<Arc<dyn RowIdRemapper>>,
    Option<Arc<dyn BatchRowIdRemapper>>,
);

fn split_resolved_remapping(resolved: Option<(Uuid, ResolvedRemapping)>) -> SplitRemapping {
    match resolved.as_ref().map(|(_, remapping)| remapping) {
        Some(ResolvedRemapping::V0 { remapper, .. }) => (Some(remapper.clone()), None),
        Some(ResolvedRemapping::V1Identity) => (None, None),
        Some(ResolvedRemapping::V1Translate { remapper, .. }) => (None, Some(remapper.clone())),
        None => (None, None),
    }
}

async fn load_whole_fts_segment_uncached(
    index_store: Arc<dyn IndexStore>,
    index_details: &prost_types::Any,
    index_version: u32,
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    batch_remapping: Option<Arc<dyn BatchRowIdRemapper>>,
) -> Result<Arc<InvertedIndex>> {
    let no_cache = LanceCache::no_cache();
    let loaded = match batch_remapping {
        Some(remapping) => {
            InvertedIndexPlugin
                .load_index_with_remapping(
                    index_store,
                    index_details,
                    index_version,
                    Some(remapping),
                    &no_cache,
                )
                .await?
        }
        None => {
            InvertedIndexPlugin
                .load_index(
                    index_store,
                    index_details,
                    index_version,
                    frag_reuse_index,
                    &no_cache,
                )
                .await?
        }
    };
    let inverted = loaded
        .as_any()
        .downcast_ref::<InvertedIndex>()
        .cloned()
        .ok_or_else(|| {
            Error::internal("uncached FTS segment load returned an unexpected index type")
        })?;
    Ok(Arc::new(inverted))
}

async fn uncached_index_store_for_existing(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<Arc<dyn IndexStore>> {
    let index_dir = dataset
        .indice_files_dir(segment)?
        .join(segment.uuid.to_string());
    let format_version = crate::dataset::index::dataset_format_version(dataset);
    let object_store = dataset.object_store_for_index(segment).await?;
    let store = LanceIndexStore::with_format_version(
        object_store,
        index_dir,
        Arc::new(LanceCache::no_cache()),
        format_version,
    );
    Ok(Arc::new(
        store
            .with_file_sizes(segment.file_size_map())
            .with_file_metadata_sizes(segment.file_metadata_size_map()),
    ))
}

/// Open an FTS segment solely to read reference training parameters and update
/// criteria without populating `dataset.index_cache` or loading every partition.
///
/// Modern non-empty segments load at most one partition (the lowest partition ID
/// in `metadata.lance`) with `LanceCache::no_cache()`. Empty modern segments and
/// legacy unpartitioned segments load uncached as a whole segment. Non-inverted
/// wrapper indices fall back to the standard maintenance opener.
pub(crate) async fn open_fts_segment_for_reference(
    dataset: &Dataset,
    field_path: &str,
    segment: &IndexMetadata,
    metrics: &dyn MetricsCollector,
) -> Result<Arc<dyn ScalarIndex>> {
    let index_details = fetch_index_details(dataset, field_path, segment).await?;
    if !is_inverted_details_type(&index_details.type_url) {
        return super::open_scalar_index_with_plan(
            dataset,
            field_path,
            segment,
            None,
            OpenPurpose::Maintenance,
            metrics,
        )
        .await;
    }

    let resolved =
        open_row_id_remapping_with_plan(dataset, segment, None, OpenPurpose::Maintenance, metrics)
            .await?;
    let index_store = uncached_index_store_for_existing(dataset, segment).await?;
    let (frag_reuse_index, batch_remapping) = split_resolved_remapping(resolved);
    let index_version = u32::try_from(segment.index_version).unwrap_or(0);

    let loaded = match read_fts_segment_metadata(index_store.as_ref()).await? {
        Some(meta) if !meta.partition_ids.is_empty() => {
            let no_cache = LanceCache::no_cache();
            let first_id = meta.partition_ids[0];
            let scoped_store = meta.store_for_partition(index_store, first_id, true);
            InvertedIndexPlugin
                .load_index_partitions(
                    scoped_store,
                    &index_details,
                    index_version,
                    frag_reuse_index,
                    batch_remapping,
                    Arc::from([first_id]),
                    &no_cache,
                )
                .await?
        }
        Some(meta) => {
            let scoped_store = meta.store_for_empty(index_store);
            load_whole_fts_segment_uncached(
                scoped_store,
                &index_details,
                index_version,
                frag_reuse_index,
                batch_remapping,
            )
            .await?
        }
        None => {
            load_whole_fts_segment_uncached(
                index_store,
                &index_details,
                index_version,
                frag_reuse_index,
                batch_remapping,
            )
            .await?
        }
    };
    metrics.record_index_load();
    Ok(loaded as Arc<dyn ScalarIndex>)
}

struct ActiveSegmentPartitions<'a> {
    segment: &'a IndexMetadata,
    filter: Option<OldIndexDataFilter>,
    index_store: Arc<dyn IndexStore>,
    metadata: Arc<CachedFtsSegmentMetadata>,
    index_details: Arc<prost_types::Any>,
    index_version: u32,
    frag_reuse_index: Option<Arc<dyn RowIdRemapper>>,
    batch_remapping: Option<Arc<dyn BatchRowIdRemapper>>,
    remaining_partitions: VecDeque<u64>,
}

struct FtsPartitionStreamState<'a, F> {
    dataset: &'a Dataset,
    field_path: &'a str,
    staged: Option<&'a StagedRemappingPlans>,
    map_error: F,
    pending_segments: VecDeque<(&'a IndexMetadata, Option<OldIndexDataFilter>)>,
    active: Option<ActiveSegmentPartitions<'a>>,
}

/// Stream FTS merge inputs one physical partition at a time without populating
/// `dataset.index_cache`.
///
/// Modern partitioned segments yield one 1-partition `Arc<InvertedIndex>` per
/// partition ID so only a single partition's `TokenSet` FST and document
/// metadata stay resident at once. Empty modern segments, legacy unpartitioned
/// segments, and non-inverted wrapper indices (e.g. JSON) yield one whole
/// segment item.
pub(crate) fn stream_fts_source_partitions<'a, F>(
    dataset: &'a Dataset,
    field_path: &'a str,
    sources: Vec<(&'a IndexMetadata, Option<OldIndexDataFilter>)>,
    staged: Option<&'a StagedRemappingPlans>,
    map_error: F,
) -> futures::stream::BoxStream<'a, Result<(Arc<InvertedIndex>, Option<OldIndexDataFilter>)>>
where
    F: Fn(&IndexMetadata, Error) -> Error + Send + Sync + 'a,
{
    let initial = FtsPartitionStreamState {
        dataset,
        field_path,
        staged,
        map_error,
        pending_segments: VecDeque::from(sources),
        active: None,
    };

    futures::stream::try_unfold(initial, |mut state| async move {
        if let Some(mut active) = state.active.take()
            && let Some(part_id) = active.remaining_partitions.pop_front()
        {
            let no_cache = LanceCache::no_cache();
            // `deleted_fragments` was already carried by the segment's first
            // partition; reuse cached schema metadata without rereading
            // `metadata.lance` or reparsing the segment's full partition list.
            let scoped_store =
                active
                    .metadata
                    .store_for_partition(active.index_store.clone(), part_id, false);
            let part_index = InvertedIndexPlugin
                .load_index_partitions(
                    scoped_store,
                    &active.index_details,
                    active.index_version,
                    active.frag_reuse_index.clone(),
                    active.batch_remapping.clone(),
                    Arc::from([part_id]),
                    &no_cache,
                )
                .await
                .map_err(|err| (state.map_error)(active.segment, err))?;
            let filter = active.filter.clone();
            if !active.remaining_partitions.is_empty() {
                state.active = Some(active);
            }
            return Ok(Some(((part_index, filter), state)));
        }

        let Some((segment, filter)) = state.pending_segments.pop_front() else {
            return Ok(None);
        };

        let index_details = fetch_index_details(state.dataset, state.field_path, segment)
            .await
            .map_err(|err| (state.map_error)(segment, err))?;
        if !is_inverted_details_type(&index_details.type_url) {
            let opened = open_source::<InvertedIndex>(
                state.dataset,
                state.field_path,
                segment,
                state.staged.and_then(|plans| plans.get(&segment.uuid)),
                "Inverted",
            )
            .await
            .map_err(|err| (state.map_error)(segment, err))?;
            return Ok(Some(((opened, filter), state)));
        }

        let resolved = open_row_id_remapping_with_plan(
            state.dataset,
            segment,
            state.staged.and_then(|plans| plans.get(&segment.uuid)),
            OpenPurpose::Maintenance,
            &NoOpMetricsCollector,
        )
        .await
        .map_err(|err| (state.map_error)(segment, err))?;
        let index_store = uncached_index_store_for_existing(state.dataset, segment)
            .await
            .map_err(|err| (state.map_error)(segment, err))?;
        let super::PreparedScalarOpen {
            frag_reuse_index,
            batch_remapping,
            ..
        } = super::prepare_scalar_open_state(
            state.dataset,
            segment,
            &resolved,
            &InvertedIndexPlugin,
        )
        .map_err(|err| (state.map_error)(segment, err))?;
        let index_version = u32::try_from(segment.index_version).unwrap_or(0);

        match read_fts_segment_metadata(index_store.as_ref())
            .await
            .map_err(|err| (state.map_error)(segment, err))?
        {
            Some(meta) if !meta.partition_ids.is_empty() => {
                let mut remaining_partitions = VecDeque::from(meta.partition_ids.clone());
                let metadata = Arc::new(meta);
                let first_id = remaining_partitions
                    .pop_front()
                    .expect("non-empty partition list");
                let no_cache = LanceCache::no_cache();
                let scoped_store =
                    metadata.store_for_partition(index_store.clone(), first_id, true);
                let first_index = InvertedIndexPlugin
                    .load_index_partitions(
                        scoped_store,
                        &index_details,
                        index_version,
                        frag_reuse_index.clone(),
                        batch_remapping.clone(),
                        Arc::from([first_id]),
                        &no_cache,
                    )
                    .await
                    .map_err(|err| (state.map_error)(segment, err))?;
                let filter_out = filter.clone();
                if !remaining_partitions.is_empty() {
                    state.active = Some(ActiveSegmentPartitions {
                        segment,
                        filter,
                        index_store,
                        metadata,
                        index_details,
                        index_version,
                        frag_reuse_index,
                        batch_remapping,
                        remaining_partitions,
                    });
                }
                Ok(Some(((first_index, filter_out), state)))
            }
            Some(meta) => {
                let scoped_store = meta.store_for_empty(index_store);
                let whole = load_whole_fts_segment_uncached(
                    scoped_store,
                    &index_details,
                    index_version,
                    frag_reuse_index,
                    batch_remapping,
                )
                .await
                .map_err(|err| (state.map_error)(segment, err))?;
                Ok(Some(((whole, filter), state)))
            }
            None => {
                let whole = load_whole_fts_segment_uncached(
                    index_store,
                    &index_details,
                    index_version,
                    frag_reuse_index,
                    batch_remapping,
                )
                .await
                .map_err(|err| (state.map_error)(segment, err))?;
                Ok(Some(((whole, filter), state)))
            }
        }
    })
    .boxed()
}

/// Merge one caller-defined group of source FTS segments into a single segment.
pub(crate) async fn merge_segments(
    dataset: &Dataset,
    segments: Vec<IndexMetadata>,
    staged: Option<&crate::index::frag_reuse::StagedRemappingPlans>,
    source_coverage_moved: bool,
    progress: Arc<dyn IndexBuildProgress>,
) -> Result<IndexMetadata> {
    let merge = SegmentMerge::new(dataset, "Inverted", &segments)?;
    let field_id = merge.field_id();
    let details = match segments[0].index_details.as_ref() {
        Some(details_any) => {
            let details =
                InvertedIndexDetails::decode(details_any.value.as_slice()).map_err(|error| {
                    Error::io(format!(
                        "failed to decode InvertedIndexDetails payload: {error}"
                    ))
                })?;
            normalize_inverted_details(&segments[0], details)?
        }
        None => normalize_inverted_details(&segments[0], InvertedIndexDetails::default())?,
    };
    let document_granularity = DocumentGranularity::try_from(details.document_granularity)?;
    let resolved = resolve_fts_field_by_id(dataset.schema(), field_id, document_granularity)?;
    load_segment_details(dataset, &resolved.canonical_path, &segments).await?;

    if let [segment] = segments.as_slice()
        && single_segment_keeps_row_addresses(staged, &segment.uuid, source_coverage_moved)
    {
        return promote_finalized_segment(dataset, segment, details).await;
    }

    let fragment_bitmap = merge.stored_coverage_union()?;
    progress
        .stage_start(
            "prepare_fts_segments",
            Some(segments.len() as u64),
            "segments",
        )
        .await?;
    for (i, segment) in merge.segments().iter().enumerate() {
        finalize_segment_files_if_needed(dataset, segment).await?;
        progress
            .stage_progress("prepare_fts_segments", (i + 1) as u64)
            .await?;
    }
    progress.stage_complete("prepare_fts_segments").await?;
    // Like the BTree merge, each source keeps only its rows still stored in the
    // fragments it covers, so a stale posting for a row that moved into another
    // source's fragment is not carried into the merged segment. The filters are
    // built in whichever domain the sources actually store, rather than assumed
    // to be row ids: `shared_segment_domain` resolves the one every segment of
    // this named index agrees on and refuses a set that disagrees, the same
    // check NGram's merge makes. (`append.rs`'s `legacy_domain_mismatch` already
    // forces a rebuild rather than reaching here with a mixed set, so the error
    // is a backstop.)
    let segment_refs = segments.iter().collect::<Vec<_>>();
    let address_domain = super::shared_segment_domain(dataset, "Inverted", &segment_refs)?;
    let (_, old_data_filters) = merge
        .per_segment_filters(dataset, staged, address_domain)
        .await?;

    let (new_uuid, new_store) = merge.new_store(dataset)?;
    let new_store = bind_document_columns(dataset, new_store, &segments[0].covering_fields).await?;
    let sources = stream_fts_source_partitions(
        dataset,
        &resolved.canonical_path,
        segments.iter().zip(old_data_filters).collect(),
        staged,
        |_, err| err,
    );
    let created_index = InvertedIndex::merge_source_stream(
        sources,
        None,
        empty_inverted_update_stream(dataset, &resolved)?,
        &new_store,
        progress,
    )
    .await?;

    Ok(merge.build_metadata(
        new_uuid,
        dataset.manifest.version,
        fragment_bitmap,
        super::BuiltScalarIndex::from_created(created_index, &new_store),
    ))
}

/// Load all committed inverted-index segments that belong to the same named
/// FTS index on `column`.
///
/// Returns `Ok(None)` if no FTS index exists on the column. When an index
/// exists, the returned vector contains every committed segment's
/// [`IndexMetadata`] (UUID, fragment coverage, index details). All segments
/// must share the same indexed fields; mismatched fields return an error.
pub async fn load_segments(
    dataset: &Dataset,
    column: &str,
    document_granularity: DocumentGranularity,
) -> Result<Option<Vec<IndexMetadata>>> {
    let Some(index_meta) = dataset
        .load_scalar_index(
            lance_index::IndexCriteria::default()
                .for_column(column)
                .supports_fts()
                .with_fts_document_granularity(document_granularity),
        )
        .await?
    else {
        return Ok(None);
    };

    let indices = dataset.load_indices_by_name(&index_meta.name).await?;
    if indices.is_empty() {
        return Ok(None);
    }

    for meta in &indices {
        if !meta.declares_same_fields(&indices[0]) {
            return Err(Error::invalid_input(format!(
                "FTS index {} has inconsistent fields across segments",
                index_meta.name
            )));
        }
    }

    Ok(Some(indices))
}

/// Return the fragment coverage for the logical FTS index selected by `column`
/// and `document_granularity`.
///
/// Returns `None` when no FTS index is available or when any physical segment
/// has unknown coverage. In either case, callers must not use the result for
/// pruning.
pub(crate) async fn fts_index_fragment_bitmap(
    dataset: &Dataset,
    column: &str,
    document_granularity: DocumentGranularity,
) -> Result<Option<RoaringBitmap>> {
    let Some(segments) = load_segments(dataset, column, document_granularity).await? else {
        return Ok(None);
    };

    let fragment_bitmap =
        segments
            .iter()
            .try_fold(RoaringBitmap::new(), |mut coverage, segment| {
                coverage |= segment.fragment_bitmap.as_ref()?.clone();
                Some(coverage)
            });

    Ok(fragment_bitmap)
}

/// Load and validate the shared [`InvertedIndexDetails`] across committed
/// segments returned by [`load_segments`].
///
/// All segments are required to agree on their semantic `InvertedIndexDetails`
/// payload (tokenizer, position settings, etc.); inconsistent
/// segments return an error. Details are canonicalized before comparison so
/// legacy segments that omit default fields remain compatible with newly
/// written text FTS segments. `posting_format_version` is a physical
/// per-segment property and may differ when a legacy FTS v1 segment is
/// combined with a newly written one. Returns the first segment's
/// canonicalized details for tokenizer construction and query planning.
pub async fn load_segment_details(
    dataset: &Dataset,
    column: &str,
    segments: &[IndexMetadata],
) -> Result<InvertedIndexDetails> {
    let mut expected_details: Option<InvertedIndexDetails> = None;
    for meta in segments {
        let details_any = fetch_index_details(dataset, column, meta).await?;
        let details =
            InvertedIndexDetails::decode(details_any.value.as_slice()).map_err(|err| {
                Error::io(format!(
                    "failed to decode InvertedIndexDetails payload: {err}"
                ))
            })?;
        let details = canonicalize_inverted_index_details(details)?;
        match &expected_details {
            Some(expected) if !inverted_index_details_semantically_equal(expected, &details) => {
                return Err(Error::invalid_input(format!(
                    "FTS index {} has inconsistent inverted index details across segments",
                    meta.name
                )));
            }
            Some(_) => {}
            None => expected_details = Some(details),
        }
    }
    expected_details.ok_or_else(|| {
        Error::invalid_input(format!(
            "FTS index for column {} requires at least one segment",
            column
        ))
    })
}

fn canonicalize_inverted_index_details(
    details: InvertedIndexDetails,
) -> Result<InvertedIndexDetails> {
    let params = InvertedIndexParams::try_from(&details)?;
    InvertedIndexDetails::try_from(&params)
}

/// Compare canonicalized inverted-index details for shared semantic configuration.
///
/// `posting_format_version` records how a single segment physically stores
/// postings, so mixed-version FTS segments may disagree on it without being
/// incompatible. Every other field remains part of the equality check.
fn inverted_index_details_semantically_equal(
    left: &InvertedIndexDetails,
    right: &InvertedIndexDetails,
) -> bool {
    let mut left = left.clone();
    let mut right = right.clone();
    left.posting_format_version = None;
    right.posting_format_version = None;
    left == right
}

/// Read one segment's [`InvertedIndexParams`], caching decoded values in the
/// dataset's metadata cache by immutable segment UUID without populating the
/// index partition cache.
pub async fn load_segment_params(
    dataset: &Dataset,
    segment: &IndexMetadata,
) -> Result<InvertedIndexParams> {
    let params = dataset
        .table_state
        .metadata_cache
        .get_or_insert_with_key(
            InvertedIndexParamsKey {
                uuid: &segment.uuid,
            },
            || async {
                let store = LanceIndexStore::from_dataset_for_existing(dataset, segment).await?;
                InvertedIndex::load_params(&store).await
            },
        )
        .await?;
    Ok(params.as_ref().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::RecordBatchIterator;
    use lance_io::object_store::ObjectStoreRegistry;

    use crate::dataset::WriteParams;
    use crate::session::Session;

    #[rstest::rstest]
    #[case::disabled(0)]
    #[case::oversized(1024)]
    #[case::enabled(1024 * 1024)]
    #[tokio::test]
    async fn segment_params_cache_respects_budget_and_index_replacement(
        #[case] cache_bytes: usize,
    ) {
        let batch =
            arrow_array::record_batch!(("text", Utf8, [r#"{"title":"alpha beta"}"#])).unwrap();
        let session = Arc::new(Session::new(
            1024 * 1024,
            cache_bytes,
            Arc::new(ObjectStoreRegistry::default()),
        ));
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            "memory://",
            Some(WriteParams {
                session: Some(session),
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let json_params = InvertedIndexParams::default()
            .lance_tokenizer("json".into())
            .custom_stop_words(Some(vec!["x".repeat(2048)]));
        dataset
            .create_index(
                &["text"],
                lance_index::IndexType::Inverted,
                None,
                &json_params,
                true,
            )
            .await
            .unwrap();
        let old_segment = dataset.load_indices().await.unwrap()[0].clone();
        let old_snapshot = dataset.clone();
        dataset.index_cache.clear().await;
        dataset.table_state.metadata_cache.clear().await;
        let index_entries_before = dataset.index_cache_entry_count().await;

        let before = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_iops;
        let first = load_segment_params(&dataset, &old_segment).await.unwrap();
        let after_first = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_iops;
        assert!(after_first > before);
        assert!(first.same_tokenization(&json_params));
        assert_eq!(
            dataset.index_cache_entry_count().await,
            index_entries_before,
            "load_segment_params must not populate the index cache"
        );
        let repeated = load_segment_params(&dataset, &old_segment).await.unwrap();
        assert_eq!(first, repeated);
        let after_repeat = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_iops;
        if cache_bytes <= 1024 {
            assert!(after_repeat > after_first);
        } else {
            assert_eq!(after_repeat, after_first);
        }

        dataset.table_state.metadata_cache.clear().await;
        let before_reload = dataset
            .table_state
            .object_store
            .io_stats_snapshot()
            .read_iops;
        assert_eq!(
            load_segment_params(&dataset, &old_segment).await.unwrap(),
            first
        );
        assert!(
            dataset
                .table_state
                .object_store
                .io_stats_snapshot()
                .read_iops
                > before_reload
        );

        // Replacing the index changes its tokenizer but must not invalidate the
        // immutable old snapshot or reuse its cached parameters for the new one.
        let text_params = InvertedIndexParams::default().lance_tokenizer("text".into());
        dataset
            .create_index(
                &["text"],
                lance_index::IndexType::Inverted,
                None,
                &text_params,
                true,
            )
            .await
            .unwrap();
        let new_segment = dataset.load_indices().await.unwrap()[0].clone();
        assert_ne!(old_segment.uuid, new_segment.uuid);
        let replacement = load_segment_params(&dataset, &new_segment).await.unwrap();
        assert!(replacement.same_tokenization(&text_params));
        assert!(!replacement.same_tokenization(&first));
        assert_eq!(
            load_segment_params(&old_snapshot, &old_segment)
                .await
                .unwrap(),
            first
        );
    }

    /// A covered FTS index (`fields=[tags, id]`, `id` carried) must still be
    /// recognized by `indexed_fts_document_granularities`: matching on
    /// `idx.fields` as a whole (rather than its keyed prefix) would leave
    /// `available` empty and silently fall back to the `Row` default even
    /// though a `ListElement` index exists.
    #[tokio::test]
    async fn test_resolve_query_document_granularity_recognizes_covered_index() {
        use arrow_array::builder::{ListBuilder, StringBuilder};
        use arrow_array::{Int32Array, RecordBatchIterator};
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::IndexType;

        let mut tags_builder = ListBuilder::new(StringBuilder::new());
        for tag in ["alpha", "beta", "gamma", "delta"] {
            tags_builder.values().append_value(tag);
            tags_builder.append(true);
        }
        let tags: ArrayRef = Arc::new(tags_builder.finish());
        let ids: ArrayRef = Arc::new(Int32Array::from_iter_values(0..4));
        let batch = RecordBatch::try_from_iter(vec![("id", ids), ("tags", tags)]).unwrap();
        let schema = batch.schema();

        let test_dir = TempStrDir::default();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            test_dir.as_str(),
            None,
        )
        .await
        .unwrap();

        let tags_field_id = dataset.schema().field("tags").unwrap().id;
        let id_field_id = dataset.schema().field("id").unwrap().id;

        let params =
            InvertedIndexParams::default().document_granularity(DocumentGranularity::ListElement);
        let segment = dataset
            .create_index_builder(&["tags"], IndexType::Inverted, &params)
            .name("tags_idx".to_string())
            .execute_uncommitted()
            .await
            .unwrap();

        // Nothing writes a covering declaration yet, and read plumbing never
        // touches covered-column storage, so declaring the uninvolved `id`
        // column as carried is a faithful stand-in for a genuinely covered
        // FTS segment.
        let covered = IndexMetadata {
            fields: vec![tags_field_id, id_field_id],
            covering_fields: vec![id_field_id],
            ..segment
        };
        dataset
            .commit_existing_index_segments("tags_idx", "tags", vec![covered])
            .await
            .unwrap();

        let resolved = resolve_query_document_granularity(&dataset, "tags", None)
            .await
            .unwrap();
        assert_eq!(
            resolved,
            DocumentGranularity::ListElement,
            "a covered ListElement FTS index must still be recognized, not silently \
             skipped in favor of the Row default"
        );
    }

    fn fts_test_schema() -> Schema {
        let schema = ArrowSchema::new(vec![
            ArrowField::new("text", DataType::Utf8, true),
            ArrowField::new(
                "tags",
                DataType::List(Arc::new(ArrowField::new("item", DataType::Utf8, true))),
                true,
            ),
        ]);
        Schema::try_from(&schema).unwrap()
    }

    #[test]
    fn decode_legacy_inverted_details_type_url() {
        let mut details_any = prost_types::Any::from_msg(&InvertedIndexDetails::default()).unwrap();
        details_any.type_url = "/lance.index.pb.InvertedIndexDetails".to_string();

        let decoded = InvertedIndexDetails::decode(details_any.value.as_slice()).unwrap();
        assert_eq!(decoded, InvertedIndexDetails::default());
    }

    #[test]
    fn resolve_element_document_field() {
        let schema = fts_test_schema();
        let tags = schema.field("tags").unwrap();
        let resolved =
            resolve_fts_field(&schema, "tags", DocumentGranularity::ListElement).unwrap();
        assert_eq!(resolved.final_field_id, tags.id);
        assert_eq!(resolved.root_column, "tags");
        assert_eq!(resolved.canonical_path, "tags");
        assert_eq!(resolved.coordinate_rank(), 1);

        let err = resolve_fts_field(&schema, "text", DocumentGranularity::ListElement).unwrap_err();
        assert!(err.to_string().contains("has no List layer"), "{err}");

        let err =
            resolve_fts_field(&schema, "tags[*]", DocumentGranularity::ListElement).unwrap_err();
        assert!(err.to_string().contains("does not exist"), "{err}");
    }

    #[test]
    fn normalize_legacy_metadata_as_row_document() {
        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![1],
            covering_fields: vec![],
            name: "tags_idx".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 3,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let details =
            normalize_inverted_details(&metadata, InvertedIndexDetails::default()).unwrap();
        assert_eq!(
            DocumentGranularity::try_from(details.document_granularity).unwrap(),
            DocumentGranularity::Row
        );
        assert_eq!(details.posting_format_version, Some(3));
    }

    #[test]
    fn normalize_keeps_v4_row_addr_domain_metadata() {
        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![1],
            covering_fields: vec![],
            name: "tags_idx".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 4,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let details = InvertedIndexDetails::try_from(&InvertedIndexParams::default()).unwrap();
        let posting_format_version = details.posting_format_version;

        let details = normalize_inverted_details(&metadata, details).unwrap();

        assert_eq!(details.posting_format_version, posting_format_version);
    }

    #[test]
    fn normalize_rejects_unsupported_metadata() {
        let metadata = IndexMetadata {
            uuid: Uuid::new_v4(),
            fields: vec![1],
            covering_fields: vec![],
            name: "tags_idx".to_string(),
            dataset_version: 1,
            fragment_bitmap: None,
            index_details: None,
            index_version: 5,
            created_at: None,
            base_id: None,
            files: None,
            clustering_id: None,
            metadata: Default::default(),
            local_fragment_aliases: Default::default(),
            minor_version: 0,
        };
        let details = InvertedIndexDetails::try_from(&InvertedIndexParams::default()).unwrap();

        let err = normalize_inverted_details(&metadata, details).unwrap_err();

        assert!(err.to_string().contains("unsupported index_version 5"));
    }

    #[test]
    fn canonicalize_inverted_details_accepts_legacy_empty_details() {
        let legacy = InvertedIndexDetails::default();
        let current = InvertedIndexDetails::try_from(&InvertedIndexParams::default()).unwrap();

        assert_ne!(legacy, current);
        assert_eq!(
            canonicalize_inverted_index_details(legacy).unwrap(),
            canonicalize_inverted_index_details(current).unwrap()
        );
    }

    #[test]
    fn inverted_details_equal_when_only_posting_format_version_differs() {
        let left = canonicalize_inverted_index_details(
            InvertedIndexDetails::try_from(&InvertedIndexParams::default()).unwrap(),
        )
        .unwrap();
        let mut right = left.clone();
        right.posting_format_version = Some(1);

        assert_ne!(left, right);
        assert!(inverted_index_details_semantically_equal(&left, &right));
    }

    #[test]
    fn inverted_details_reject_with_position_mismatch() {
        let left = canonicalize_inverted_index_details(
            InvertedIndexDetails::try_from(&InvertedIndexParams::default()).unwrap(),
        )
        .unwrap();
        let mut right = left.clone();
        right.with_position = !left.with_position;

        assert!(!inverted_index_details_semantically_equal(&left, &right));
    }

    #[test]
    fn test_single_segment_keeps_row_addresses_only_without_translation() {
        use crate::index::frag_reuse::{MissingCoverageReason, SegmentRemappingPlan};
        let uuid = Uuid::new_v4();
        let other = Uuid::new_v4();
        assert!(single_segment_keeps_row_addresses(None, &uuid, false));
        assert!(!single_segment_keeps_row_addresses(None, &uuid, true));

        let mut plans = crate::index::frag_reuse::StagedRemappingPlans::new();
        plans.insert(other, SegmentRemappingPlan::Identity);
        assert!(
            single_segment_keeps_row_addresses(Some(&plans), &uuid, false),
            "a plan for another segment says nothing about this one"
        );
        plans.insert(uuid, SegmentRemappingPlan::Identity);
        assert!(single_segment_keeps_row_addresses(
            Some(&plans),
            &uuid,
            false
        ));
        plans.insert(
            uuid,
            SegmentRemappingPlan::Translate {
                coverage: RoaringBitmap::new(),
                excluded_fragments: RoaringBitmap::new(),
                ownership: None,
                fingerprint: [0; 32],
                keeps_live_addresses: false,
            },
        );
        assert!(!single_segment_keeps_row_addresses(
            Some(&plans),
            &uuid,
            false
        ));
        plans.insert(
            uuid,
            SegmentRemappingPlan::MissingCoverage(MissingCoverageReason::Withdrawn),
        );
        assert!(!single_segment_keeps_row_addresses(
            Some(&plans),
            &uuid,
            false
        ));
    }

    async fn write_text_dataset(uri: &str, rows_per_fragment: usize, fragments: usize) -> Dataset {
        use lance_datagen::{BatchCount, RowCount, array, gen_batch};
        let reader = gen_batch()
            // Named `i` so the fragment-reuse test helpers can label its rows.
            .col("i", array::step::<arrow_array::types::Int32Type>())
            .col("text", array::random_sentence(4, 12, false))
            .into_reader_rows(
                RowCount::from(rows_per_fragment as u64),
                BatchCount::from(fragments as u32),
            );
        Dataset::write(
            reader,
            uri,
            Some(crate::dataset::WriteParams {
                max_rows_per_file: rows_per_fragment,
                ..Default::default()
            }),
        )
        .await
        .unwrap()
    }

    async fn fts_hits(dataset: &Dataset, column: &str, terms: &str) -> Vec<(u64, u32)> {
        use lance_index::scalar::FullTextSearchQuery;
        let mut scan = dataset.scan();
        scan.full_text_search(
            FullTextSearchQuery::new(terms.to_string())
                .with_column(column.to_string())
                .unwrap()
                .limit(Some(1_000_000)),
        )
        .unwrap();
        scan.with_row_id();
        let batch = scan.try_into_batch().await.unwrap();
        let row_ids = batch
            .column_by_name(ROW_ID)
            .unwrap()
            .as_primitive::<arrow_array::types::UInt64Type>();
        let scores = batch
            .column_by_name(lance_index::scalar::inverted::SCORE_COL)
            .unwrap()
            .as_primitive::<arrow_array::types::Float32Type>();
        let mut hits = row_ids
            .values()
            .iter()
            .zip(scores.values())
            .map(|(row_id, score)| (*row_id, score.to_bits()))
            .collect::<Vec<_>>();
        // Score descending, then row id: ties are ordered deterministically
        // and scores compare bit for bit.
        hits.sort_by(|a, b| {
            f32::from_bits(b.1)
                .total_cmp(&f32::from_bits(a.1))
                .then(a.0.cmp(&b.0))
        });
        hits
    }

    #[derive(Debug, Default)]
    struct PauseBeforePartitionWrites {
        paused: tokio::sync::Notify,
        resume: tokio::sync::Notify,
        first_write: tokio::sync::OnceCell<()>,
        copied_files: std::sync::Mutex<BTreeMap<object_store::path::Path, u64>>,
        merge_progress: std::sync::Mutex<Vec<u64>>,
        last_completed_stage: std::sync::Mutex<String>,
    }

    impl lance_io::object_store::CopyObserver for PauseBeforePartitionWrites {
        fn observe(
            &self,
            dest: &object_store::path::Path,
            total: u64,
            event: lance_io::object_store::CopyEvent,
        ) {
            if event == lance_io::object_store::CopyEvent::Complete {
                self.copied_files
                    .lock()
                    .unwrap()
                    .insert(dest.clone(), total);
            }
        }
    }

    #[lance_derive::async_trait]
    impl IndexBuildProgress for PauseBeforePartitionWrites {
        fn copy_observer(&self) -> Option<&dyn lance_io::object_store::CopyObserver> {
            Some(self)
        }

        async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
            if stage == "remap_partition_files" {
                self.first_write
                    .get_or_init(|| async {
                        self.paused.notify_one();
                        self.resume.notified().await;
                    })
                    .await;
            }
            Ok(())
        }

        async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
            if stage == "merge_fts_partitions" {
                self.merge_progress.lock().unwrap().push(completed);
            }
            Ok(())
        }
        async fn stage_complete(&self, stage: &str) -> Result<()> {
            stage.clone_into(&mut self.last_completed_stage.lock().unwrap());
            Ok(())
        }
    }

    async fn index_file_contents(dataset: &Dataset, uuid: Uuid) -> BTreeMap<String, bytes::Bytes> {
        let dir = dataset.indices_dir().join(uuid.to_string());
        let store = &dataset.table_state.object_store;
        let mut entries = store.read_dir_all(&dir, None);
        let mut files = BTreeMap::new();
        while let Some(entry) = entries.next().await {
            let location = entry.unwrap().location;
            let path = object_store::path::Path::from_iter(location.prefix_match(&dir).unwrap())
                .to_string();
            files.insert(path, store.read_one_all(&location).await.unwrap());
        }
        files
    }

    #[rstest::rstest]
    #[case::single(1)]
    #[case::multiple(2)]
    #[tokio::test]
    async fn staged_fts_attempts_preserve_shared_files(#[case] input_count: usize) {
        use crate::index::provenance::STAGED_COVERAGE_FILE;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::progress::noop_progress;
        use lance_index::scalar::FullTextSearchQuery;

        let dir = TempStrDir::default();
        let batch =
            arrow_array::record_batch!(("text", Utf8, ["one match", "skip", "two match", "other"]))
                .unwrap();
        let reader = RecordBatchIterator::new([Ok(batch.clone())], batch.schema());
        let mut dataset = Dataset::write(
            reader,
            &dir,
            Some(WriteParams {
                max_rows_per_file: 2,
                max_rows_per_group: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = InvertedIndexParams::default().num_workers(1);
        crate::index::segment::test_minor_version::set(1);
        let mut sources = Vec::new();
        let mut originals = Vec::new();
        for fragments in [0, 1].chunks(2 / input_count) {
            let segment = dataset
                .create_index_builder(&["text"], lance_index::IndexType::Inverted, &params)
                .fragments(fragments.to_vec())
                .name("text_idx".into())
                .execute_uncommitted()
                .await
                .unwrap();
            let files = index_file_contents(&dataset, segment.uuid).await;
            assert!(files.contains_key(STAGED_COVERAGE_FILE));
            assert!(files.keys().any(|path| path.starts_with("staging/")));
            assert!(
                files
                    .keys()
                    .all(|path| { path == STAGED_COVERAGE_FILE || path.starts_with("staging/") })
            );
            originals.push((segment.uuid, files));
            sources.push(segment);
        }
        let read_snapshot = dataset.clone();
        let gate = Arc::new(PauseBeforePartitionWrites::default());
        let late = read_snapshot.merge_staged_fts_segments(sources.clone(), gate.clone());
        tokio::pin!(late);
        tokio::select! {
            _ = gate.paused.notified() => {},
            result = &mut late => panic!("attempt finished before partition writes: {result:?}"),
        }
        let winner = read_snapshot
            .merge_staged_fts_segments(sources.clone(), noop_progress())
            .await
            .unwrap();
        let uuid = winner.uuid;
        assert!(sources.iter().all(|source| source.uuid != uuid));
        assert!(sources.iter().all(|source| source.minor_version == 1));
        assert_eq!(winner.minor_version, 1);
        let published = index_file_contents(&dataset, uuid).await;
        let reported: BTreeMap<_, _> = winner
            .files
            .as_ref()
            .unwrap()
            .iter()
            .map(|file| (file.path.clone(), file.size_bytes))
            .collect();
        assert_eq!(
            reported,
            published
                .iter()
                .map(|(path, bytes)| (path.clone(), bytes.len() as u64))
                .collect()
        );
        dataset
            .commit_existing_index_segments("text_idx", "text", vec![winner])
            .await
            .unwrap();

        // The late worker already planned its writes against the shared input.
        gate.resume.notify_one();
        let late = late.await.unwrap();
        assert_ne!(late.uuid, uuid);
        // Each input has one partition whose three files were copied to private paths.
        let copied = gate.copied_files.lock().unwrap().clone();
        let mut expected_sizes: Vec<_> = originals
            .iter()
            .flat_map(|(_, files)| {
                files
                    .iter()
                    .filter(|(path, _)| {
                        path.starts_with("staging/") && !path.ends_with("metadata.lance")
                    })
                    .map(|(_, data)| data.len() as u64)
            })
            .collect();
        expected_sizes.sort_unstable();
        let mut actual_sizes: Vec<_> = copied.values().copied().collect();
        actual_sizes.sort_unstable();
        assert_eq!(actual_sizes, expected_sizes);
        let expected_partitions = if input_count == 1 { vec![] } else { vec![1, 2] };
        assert_eq!(*gate.merge_progress.lock().unwrap(), expected_partitions);
        let final_stage = if input_count == 1 {
            "write_merged_metadata"
        } else {
            "write_metadata"
        };
        assert_eq!(
            gate.last_completed_stage.lock().unwrap().as_str(),
            final_stage
        );
        let store = &dataset.table_state.object_store;
        store
            .remove_dir_all(dataset.indices_dir().join(late.uuid.to_string()))
            .await
            .unwrap();
        for (source, files) in originals {
            assert_eq!(index_file_contents(&dataset, source).await, files);
            store
                .remove_dir_all(dataset.indices_dir().join(source.to_string()))
                .await
                .unwrap();
        }
        assert_eq!(index_file_contents(&dataset, uuid).await, published);
        let reopened = Dataset::open(&dir).await.unwrap();
        assert_eq!(
            reopened.load_indices_by_name("text_idx").await.unwrap()[0].uuid,
            uuid
        );
        let mut scan = reopened.scan();
        scan.full_text_search(
            FullTextSearchQuery::new("match".into())
                .with_column("text".into())
                .unwrap(),
        )
        .unwrap();
        let plan = scan.explain_plan(true).await.unwrap();
        assert!(
            plan.contains("MatchQuery") && !plan.contains("FlatMatchQuery"),
            "{plan}"
        );
        let result = scan.try_into_batch().await.unwrap();
        let mut texts = result["text"]
            .as_string::<i32>()
            .iter()
            .flatten()
            .collect::<Vec<_>>();
        texts.sort_unstable();
        assert_eq!(texts, ["one match", "two match"]);
    }

    #[rstest::rstest]
    #[case::promote(vec![vec![0, 1]], false, false)]
    #[case::merge(vec![vec![0], vec![1]], false, false)]
    #[case::stable_id_deletion(vec![vec![0, 1]], true, false)]
    #[case::unreceipted_build(vec![vec![0, 1]], false, true)]
    #[tokio::test]
    async fn staged_fts_copy_preserves_only_current_covering_population(
        #[case] groups: Vec<Vec<u32>>,
        #[case] delete_after_build: bool,
        #[case] explicit_uuid: bool,
    ) {
        use lance_core::utils::tempfile::TempDir;
        use lance_index::IndexType;

        lance_testing::define_stage_event_progress!(
            RecordingProgress,
            IndexBuildProgress,
            Result<()>
        );
        let input_count = groups.len();
        let dir = TempDir::default();
        let uri = dir.path_str();
        let batch = arrow_array::record_batch!(
            ("text", Utf8, ["kiwifruit", "papaya", "banana", "apricot"]),
            ("id", Int32, [10, 20, 30, 40])
        )
        .unwrap();
        let mut dataset = Dataset::write(
            RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
            &uri,
            Some(WriteParams {
                enable_stable_row_ids: true,
                max_rows_per_file: 2,
                max_rows_per_group: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        let params = InvertedIndexParams::default()
            .num_workers(1)
            .with_covering_columns(vec!["id".into()]);
        let mut sources = Vec::new();
        for fragments in groups {
            let mut builder = dataset
                .create_index_builder(&["text"], IndexType::Inverted, &params)
                .name("text_idx".into())
                .fragments(fragments);
            if explicit_uuid {
                builder = builder.index_uuid(Uuid::new_v4());
            }
            sources.push(builder.execute_uncommitted().await.unwrap());
        }
        if delete_after_build {
            // The fragment still exists, but its stable-ID deletion vector changed.
            dataset.delete("id = 20").await.unwrap();
        } else if input_count == 1 && !explicit_uuid {
            // Promotion only copies files and publishes metadata.
            std::fs::rename(dir.std_path().join("data"), dir.std_path().join("offline")).unwrap();
        }
        let coordinator = Dataset::open(&uri).await.unwrap();
        let progress = Arc::new(RecordingProgress::default());
        let merged = coordinator
            .merge_staged_fts_segments(sources, progress.clone())
            .await
            .unwrap();
        let events = progress.recorded_events();
        let completed = |expected: &str| {
            events
                .iter()
                .filter(|(kind, stage, _)| kind == "progress" && stage == expected)
                .map(|(_, _, rows)| *rows)
                .max()
                .unwrap_or(0)
        };
        assert_eq!(
            completed("tokenize_docs"),
            if delete_after_build {
                3
            } else if explicit_uuid {
                4
            } else {
                0
            }
        );
        assert_eq!(completed("merge_fts_partitions") > 0, input_count > 1);
        let store = LanceIndexStore::from_dataset_for_existing(&coordinator, &merged)
            .await
            .unwrap();
        // Read the physical documents. A query mask could hide a stale copied
        // row even if the coordinator incorrectly reused its population.
        let mut ids = Vec::new();
        for file in merged
            .files
            .as_ref()
            .unwrap()
            .iter()
            .filter(|file| file.path.ends_with("_docs.lance"))
        {
            let docs = store.open_index_file(&file.path).await.unwrap();
            let batch = docs
                .read_range(0..docs.num_rows(), Some(&["id"]))
                .await
                .unwrap();
            ids.extend_from_slice(
                batch["id"]
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values(),
            );
        }
        ids.sort_unstable();
        assert_eq!(
            ids,
            if delete_after_build {
                vec![10, 30, 40]
            } else {
                vec![10, 20, 30, 40]
            }
        );
    }

    /// A single staged intermediate covering every fragment is finalized in
    /// place and committed under its own uuid (ENT-1419 kept: the root
    /// metadata exists), with no second copy of the index.
    #[tokio::test]
    async fn test_single_intermediate_is_promoted_in_place() {
        use futures::TryStreamExt;
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::IndexType;
        use lance_index::scalar::inverted::METADATA_FILE;

        let test_dir = TempStrDir::default();
        let mut dataset = write_text_dataset(&test_dir, 200, 4).await;
        let fragment_ids = dataset
            .get_fragments()
            .iter()
            .map(|fragment| fragment.id() as u32)
            .collect::<Vec<_>>();
        // A tiny worker budget leaves several small staged partitions.
        let params = InvertedIndexParams::default()
            .num_workers(2)
            .memory_limit_mb(1);
        let segment = dataset
            .create_index_builder(&["text"], IndexType::Inverted, &params)
            .name("text_idx".to_string())
            .fragments(fragment_ids)
            .execute_uncommitted()
            .await
            .unwrap();
        let index_dir = dataset.indices_dir().join(segment.uuid.to_string());
        let staged_paths = dataset
            .table_state
            .object_store
            .read_dir_all(&index_dir, None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(
            staged_paths
                .iter()
                .any(|meta| meta.location.as_ref().contains("/staging/")),
            "an uncommitted fragment-scoped build must be staged"
        );
        assert!(
            !dataset
                .table_state
                .object_store
                .exists(&index_dir.clone().join(METADATA_FILE))
                .await
                .unwrap()
        );

        let merged = dataset
            .merge_existing_index_segments(vec![segment.clone()])
            .await
            .unwrap();
        assert_eq!(merged.uuid, segment.uuid, "the lone segment keeps its uuid");
        assert_eq!(merged.fragment_bitmap, segment.fragment_bitmap);
        assert!(
            dataset
                .table_state
                .object_store
                .exists(&index_dir.clone().join(METADATA_FILE))
                .await
                .unwrap(),
            "finalize publishes the root metadata"
        );
        let final_paths = dataset
            .table_state
            .object_store
            .read_dir_all(&index_dir, None)
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert!(
            final_paths
                .iter()
                .all(|meta| !meta.location.as_ref().contains("/staging/")),
            "staging is cleared after the root metadata is published"
        );
        let mut listed = final_paths
            .iter()
            .map(|meta| meta.location.filename().unwrap().to_string())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(listed.remove(crate::index::provenance::STAGED_COVERAGE_FILE));
        let reported = merged
            .files
            .as_ref()
            .unwrap()
            .iter()
            .map(|file| file.path.clone())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(listed, reported, "metadata lists exactly the final files");
        let index_dirs = dataset
            .table_state
            .object_store
            .read_dir(dataset.indices_dir())
            .await
            .unwrap();
        assert_eq!(index_dirs.len(), 1, "no second index directory is written");

        dataset
            .commit_existing_index_segments("text_idx", "text", vec![merged])
            .await
            .unwrap();
        let committed = dataset.load_indices().await.unwrap();
        assert_eq!(committed.len(), 1);
        assert_eq!(committed[0].uuid, segment.uuid);

        // Reference: the same column indexed in one committed build.
        let reference_dir = TempStrDir::default();
        let mut reference = Dataset::write(
            dataset
                .scan()
                .try_into_batch()
                .await
                .map(|batch| {
                    arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema())
                })
                .unwrap(),
            &reference_dir,
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 200,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        reference
            .create_index(
                &["text"],
                IndexType::Inverted,
                Some("text_idx".into()),
                &InvertedIndexParams::default(),
                true,
            )
            .await
            .unwrap();
        let probe = dataset
            .scan()
            .limit(Some(1), None)
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        let first_text = probe
            .column_by_name("text")
            .unwrap()
            .as_string::<i32>()
            .value(0)
            .to_string();
        let first_word = first_text.split_whitespace().next().unwrap().to_string();
        let expected = fts_hits(&reference, "text", &first_word).await;
        let actual = fts_hits(&dataset, "text", &first_word).await;
        assert!(!expected.is_empty());
        assert_eq!(expected, actual);
    }

    /// Under a tagged fragment-reuse history a staged segment whose fragments
    /// no rewrite touched keeps its row addresses, so merging it alone still
    /// promotes it under its own uuid; a segment over rewritten fragments is
    /// translated into a new one.
    #[tokio::test]
    async fn test_single_intermediate_promotion_under_tagged_history() {
        use crate::index::frag_reuse_reader::tests::{install, prepare_partition};
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::IndexType;
        use lance_table::format::pb::fragment_reuse_index_details::InlineContent;
        use prost::Message;

        for rewrite_indexed_fragments in [false, true] {
            let test_dir = TempStrDir::default();
            let mut dataset = write_text_dataset(&test_dir, 50, 4).await;
            let fragment_ids = dataset
                .get_fragments()
                .iter()
                .map(|fragment| fragment.id() as u32)
                .collect::<Vec<_>>();
            let (indexed, rewritten): (Vec<u32>, Vec<u32>) = if rewrite_indexed_fragments {
                (fragment_ids[2..].to_vec(), fragment_ids[2..].to_vec())
            } else {
                (fragment_ids[2..].to_vec(), fragment_ids[..2].to_vec())
            };
            let segment = dataset
                .create_index_builder(
                    &["text"],
                    IndexType::Inverted,
                    &InvertedIndexParams::default(),
                )
                .name("text_idx".to_string())
                .fragments(indexed.clone())
                .execute_uncommitted()
                .await
                .unwrap();

            // Reference: the same rows in the same fragments, indexed over the
            // same fragments through the same staged path, on an untagged
            // table. Partial coverage is part of the scenario, so a full
            // fresh index would not score the same.
            let rows = dataset
                .scan()
                .project(&["i", "text"])
                .unwrap()
                .try_into_batch()
                .await
                .unwrap();
            let reference_dir = TempStrDir::default();
            let mut reference = Dataset::write(
                arrow_array::RecordBatchIterator::new(vec![Ok(rows.clone())], rows.schema()),
                &reference_dir,
                Some(crate::dataset::WriteParams {
                    max_rows_per_file: 50,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
            let reference_segment = reference
                .create_index_builder(
                    &["text"],
                    IndexType::Inverted,
                    &InvertedIndexParams::default(),
                )
                .name("text_idx".to_string())
                .fragments(indexed.clone())
                .execute_uncommitted()
                .await
                .unwrap();
            let reference_merged = reference
                .merge_existing_index_segments(vec![reference_segment])
                .await
                .unwrap();
            reference
                .commit_existing_index_segments("text_idx", "text", vec![reference_merged])
                .await
                .unwrap();

            // The rewrite replaces the manifest's fragment list with the
            // destinations, so the fragments it did not touch are carried
            // over and stay live.
            let rewritten_ids = rewritten.iter().map(|id| *id as u64).collect::<Vec<_>>();
            let (transition, mut destinations) =
                prepare_partition(&dataset, &rewritten_ids, 10).await;
            destinations.extend(
                dataset
                    .fragments()
                    .iter()
                    .filter(|fragment| !rewritten_ids.contains(&fragment.id))
                    .cloned(),
            );
            let content = InlineContent {
                legacy_versions: vec![],
                transitions: vec![transition],
            }
            .encode_to_vec();
            let reuse_index = install(&mut dataset, content, destinations, false).await;

            let merged = dataset
                .merge_existing_index_segments(vec![segment.clone()])
                .await
                .unwrap();
            let index_dirs = dataset
                .table_state
                .object_store
                .read_dir(dataset.indices_dir())
                .await
                .unwrap()
                .into_iter()
                .filter(|dir| dir != &reuse_index.uuid.to_string())
                .count();
            if rewrite_indexed_fragments {
                assert_ne!(
                    merged.uuid, segment.uuid,
                    "translated rows need a new segment"
                );
                assert_eq!(index_dirs, 2, "the staged segment and its rewrite");
            } else {
                assert_eq!(
                    merged.uuid, segment.uuid,
                    "untouched coverage keeps the uuid"
                );
                assert_eq!(index_dirs, 1, "no second index directory is written");
            }

            // Either way the committed index answers like the reference,
            // compared by the `i` column since the rewrite changed row addresses.
            dataset
                .commit_existing_index_segments("text_idx", "text", vec![merged])
                .await
                .unwrap();
            // A long word: short ones are mostly stop words and match nothing.
            let texts = rows.column_by_name("text").unwrap().as_string::<i32>();
            let probe = texts
                .iter()
                .flatten()
                .flat_map(|text| text.split_whitespace())
                .find(|word| word.len() >= 6)
                .unwrap()
                .to_string();
            let expected = fts_hits_by_id(&reference, "text", &probe).await;
            let actual = fts_hits_by_id(&dataset, "text", &probe).await;
            assert!(!expected.is_empty());
            assert_eq!(
                expected, actual,
                "rewrite_indexed_fragments={rewrite_indexed_fragments}"
            );
        }
    }

    /// FTS hits keyed by the `i` column rather than the row address, for
    /// datasets whose rows were rewritten; ordered by score then id, scores
    /// compared bit for bit.
    async fn fts_hits_by_id(dataset: &Dataset, column: &str, terms: &str) -> Vec<(i32, u32)> {
        use lance_index::scalar::FullTextSearchQuery;
        let mut scan = dataset.scan();
        scan.full_text_search(
            FullTextSearchQuery::new(terms.to_string())
                .with_column(column.to_string())
                .unwrap()
                .limit(Some(1_000_000)),
        )
        .unwrap();
        scan.project(&["i"]).unwrap();
        let batch = scan.try_into_batch().await.unwrap();
        let ids = batch
            .column_by_name("i")
            .unwrap()
            .as_primitive::<arrow_array::types::Int32Type>();
        let scores = batch
            .column_by_name(lance_index::scalar::inverted::SCORE_COL)
            .unwrap()
            .as_primitive::<arrow_array::types::Float32Type>();
        let mut hits = ids
            .values()
            .iter()
            .zip(scores.values())
            .map(|(id, score)| (*id, score.to_bits()))
            .collect::<Vec<_>>();
        hits.sort_by(|a, b| {
            f32::from_bits(b.1)
                .total_cmp(&f32::from_bits(a.1))
                .then(a.0.cmp(&b.0))
        });
        hits
    }

    #[tokio::test]
    async fn test_merge_segments_streams_multi_partition_without_index_cache_growth() {
        use lance_core::utils::tempfile::TempStrDir;
        use lance_index::optimize::OptimizeOptions;

        let dir = TempStrDir::default();
        let make_batch = |start_id: i32, count: i32| {
            let ids = arrow_array::Int32Array::from_iter_values(start_id..start_id + count);
            let texts = StringArray::from_iter_values((start_id..start_id + count).map(|id| {
                let mut words = Vec::with_capacity(64);
                words.push("sharedanchor".to_string());
                for w in 0..63 {
                    words.push(format!("tok{}w{}", id, w));
                }
                words.join(" ")
            }));
            let schema = Arc::new(ArrowSchema::new(vec![
                ArrowField::new("i", DataType::Int32, false),
                ArrowField::new("text", DataType::Utf8, false),
            ]));
            RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(texts)]).unwrap()
        };

        // Write fragment 0 with enough unique tokens to force >= 2 partitions at 1 MiB.
        let batch0 = make_batch(0, 600);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch0.clone())], batch0.schema()),
            dir.as_str(),
            None,
        )
        .await
        .unwrap();

        let params = InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(1);
        dataset
            .create_index(
                &["text"],
                lance_index::IndexType::Inverted,
                None,
                &params,
                true,
            )
            .await
            .unwrap();
        let first_seg = dataset.load_indices().await.unwrap()[0].clone();
        let first_store = LanceIndexStore::from_dataset_for_existing(&dataset, &first_seg)
            .await
            .unwrap();
        let part_ids = read_fts_partition_ids(&first_store)
            .await
            .unwrap()
            .expect("modern FTS segment should have metadata.lance");
        assert!(
            part_ids.len() >= 2,
            "expected multi-partition first segment, got {part_ids:?}"
        );

        // Append fragment 1 and create a second segment via optimize append.
        let batch1 = make_batch(600, 100);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch1.clone())], batch1.schema()),
                None,
            )
            .await
            .unwrap();
        dataset
            .optimize_indices(&OptimizeOptions::append())
            .await
            .unwrap();
        let segments = dataset.load_indices().await.unwrap();
        assert_eq!(segments.len(), 2);

        // 1. Test `merge_existing_index_segments` leaves `index_cache` free of FTS entries.
        dataset.index_cache.clear().await;
        let _ = dataset.load_indices().await.unwrap();
        let cache_before_merge = dataset.index_cache_entry_count().await;
        let _merged_seg = dataset
            .merge_existing_index_segments(segments.to_vec())
            .await
            .unwrap();
        assert_eq!(
            dataset.index_cache_entry_count().await,
            cache_before_merge,
            "merge_existing_index_segments must not populate session.index_cache"
        );
        for seg in segments.iter() {
            assert!(
                crate::index::scalar::cached_scalar_index_container(&dataset, &seg.uuid)
                    .await
                    .is_none(),
                "source segment {} must not be cached in session.index_cache",
                seg.uuid
            );
        }

        // 2. Test `optimize_indices` merging both segments + a newly appended fragment
        //    also leaves `index_cache` free of FTS segment/partition entries.
        let batch2 = make_batch(700, 50);
        dataset
            .append(
                RecordBatchIterator::new(vec![Ok(batch2.clone())], batch2.schema()),
                None,
            )
            .await
            .unwrap();
        let pre_opt_segments = dataset.load_indices().await.unwrap();
        dataset.index_cache.clear().await;
        // Warm only the metadata index-listing key before measuring index_cache growth.
        let _ = dataset.load_indices().await.unwrap();
        let ref_index = open_fts_segment_for_reference(
            &dataset,
            "text",
            &pre_opt_segments[0],
            &NoOpMetricsCollector,
        )
        .await
        .unwrap();
        let ref_inverted = ref_index
            .as_any()
            .downcast_ref::<InvertedIndex>()
            .expect("reference index must be InvertedIndex");
        assert_eq!(
            ref_inverted.partition_count(),
            1,
            "open_fts_segment_for_reference must load at most 1 partition from a multi-partition segment"
        );
        drop(ref_index);
        for seg in pre_opt_segments.iter() {
            assert!(
                crate::index::scalar::cached_scalar_index_container(&dataset, &seg.uuid)
                    .await
                    .is_none(),
                "open_fts_segment_for_reference must not cache segment {}",
                seg.uuid
            );
        }

        dataset
            .optimize_indices(&OptimizeOptions::merge(2))
            .await
            .unwrap();
        for seg in pre_opt_segments.iter() {
            assert!(
                crate::index::scalar::cached_scalar_index_container(&dataset, &seg.uuid)
                    .await
                    .is_none(),
                "optimize_indices FTS merge must not populate session.index_cache with segment {}",
                seg.uuid
            );
        }

        let hits = fts_hits_by_id(&dataset, "text", "sharedanchor").await;
        assert_eq!(hits.len(), 750);
    }

    #[derive(Debug, Clone)]
    struct MetadataOpenCountingStore {
        inner: Arc<dyn IndexStore>,
        metadata_opens: Arc<std::sync::atomic::AtomicUsize>,
        metadata_error: Option<String>,
        tokens_not_found: bool,
        tokens_other_error: Option<String>,
    }

    impl DeepSizeOf for MetadataOpenCountingStore {
        fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
            self.inner.deep_size_of_children(context)
        }
    }

    #[async_trait]
    impl IndexStore for MetadataOpenCountingStore {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn clone_arc(&self) -> Arc<dyn IndexStore> {
            Arc::new(self.clone())
        }

        fn io_parallelism(&self) -> usize {
            self.inner.io_parallelism()
        }

        async fn new_index_file(
            &self,
            name: &str,
            schema: Arc<ArrowSchema>,
        ) -> Result<Box<dyn IndexWriter>> {
            self.inner.new_index_file(name, schema).await
        }

        async fn open_index_file(&self, name: &str) -> Result<Arc<dyn IndexReader>> {
            if name == METADATA_FILE {
                self.metadata_opens
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if let Some(kind) = &self.metadata_error {
                    if kind == "not_found" {
                        return Err(Error::not_found(format!("{METADATA_FILE} missing")));
                    }
                    return Err(Error::io(kind.clone()));
                }
            }
            if name == TOKENS_FILE {
                if self.tokens_not_found {
                    return Err(Error::not_found(format!("{TOKENS_FILE} missing")));
                }
                if let Some(msg) = &self.tokens_other_error {
                    return Err(Error::io(msg.clone()));
                }
            }
            self.inner.open_index_file(name).await
        }

        fn with_io_priority(&self, io_priority: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_priority(io_priority),
                ..self.clone()
            })
        }

        fn with_io_buffer_size(&self, bytes: u64) -> Arc<dyn IndexStore> {
            Arc::new(Self {
                inner: self.inner.with_io_buffer_size(bytes),
                ..self.clone()
            })
        }

        async fn copy_index_file(
            &self,
            name: &str,
            dest_store: &dyn IndexStore,
        ) -> Result<IndexFile> {
            self.inner.copy_index_file(name, dest_store).await
        }

        async fn rename_index_file(&self, name: &str, new_name: &str) -> Result<IndexFile> {
            self.inner.rename_index_file(name, new_name).await
        }

        async fn delete_index_file(&self, name: &str) -> Result<()> {
            self.inner.delete_index_file(name).await
        }

        async fn list_files_with_sizes(&self) -> Result<Vec<IndexFile>> {
            self.inner.list_files_with_sizes().await
        }
    }

    #[tokio::test]
    async fn test_read_fts_segment_metadata_reuses_root_and_preserves_legacy_s3_403_fallback() {
        let tmp_dir = lance_core::utils::tempfile::TempStrDir::default();
        let make_batch = |offset: usize, count: usize| {
            let texts: Vec<String> = (offset..offset + count)
                .map(|i| {
                    let mut words = Vec::with_capacity(64);
                    words.push("metaanchor".to_string());
                    for w in 0..63 {
                        words.push(format!("mtok{i}w{w}"));
                    }
                    words.join(" ")
                })
                .collect();
            let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "text",
                DataType::Utf8,
                false,
            )]));
            RecordBatch::try_new(schema, vec![Arc::new(StringArray::from(texts))]).unwrap()
        };
        let batch0 = make_batch(0, 600);
        let mut dataset = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch0.clone())], batch0.schema()),
            tmp_dir.as_str(),
            None,
        )
        .await
        .unwrap();
        let params = InvertedIndexParams::default()
            .with_position(true)
            .num_workers(1)
            .memory_limit_mb(1);
        dataset
            .create_index(
                &["text"],
                lance_index::IndexType::Inverted,
                None,
                &params,
                true,
            )
            .await
            .unwrap();
        let seg = dataset.load_indices().await.unwrap()[0].clone();
        let raw_store = uncached_index_store_for_existing(&dataset, &seg)
            .await
            .unwrap();
        let meta_opens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counting_store = Arc::new(MetadataOpenCountingStore {
            inner: raw_store.clone(),
            metadata_opens: meta_opens.clone(),
            metadata_error: None,
            tokens_not_found: false,
            tokens_other_error: None,
        });

        // 1. Reading metadata once and opening every partition through
        //    `CachedMetadataIndexStore` must open `metadata.lance` exactly once.
        let cached = read_fts_segment_metadata(counting_store.as_ref())
            .await
            .unwrap()
            .expect("modern segment should have metadata.lance");
        assert!(
            cached.partition_ids.len() >= 2,
            "expected multi-partition segment, got {:?}",
            cached.partition_ids
        );
        let details = fetch_index_details(&dataset, "text", &seg).await.unwrap();
        let index_version = u32::try_from(seg.index_version).unwrap_or(0);
        let no_cache = LanceCache::no_cache();
        for (idx, &part_id) in cached.partition_ids.iter().enumerate() {
            let scoped = cached.store_for_partition(counting_store.clone(), part_id, idx == 0);
            let loaded = InvertedIndexPlugin
                .load_index_partitions(
                    scoped,
                    &details,
                    index_version,
                    None,
                    None,
                    Arc::from([part_id]),
                    &no_cache,
                )
                .await
                .unwrap();
            assert_eq!(loaded.partition_ids(), vec![part_id]);
        }
        assert_eq!(
            meta_opens.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "metadata.lance must be opened exactly once across all partitions"
        );

        // 2. Simulate S3 403 on missing `metadata.lance` with a readable legacy
        //    root `tokens.lance` (copied from part_0_tokens.lance into a sibling
        //    temp store) -> must fall back cleanly to `Ok(None)`.
        let legacy_dir = lance_core::utils::tempfile::TempStrDir::default();
        let (legacy_obj, legacy_path) =
            lance_io::object_store::ObjectStore::from_uri(legacy_dir.as_str())
                .await
                .unwrap();
        let legacy_store: Arc<dyn IndexStore> = Arc::new(LanceIndexStore::new(
            legacy_obj,
            legacy_path,
            Arc::new(LanceCache::no_cache()),
        ));
        raw_store
            .copy_index_file_to(
                &format!("part_{}_{TOKENS_FILE}", cached.partition_ids[0]),
                TOKENS_FILE,
                legacy_store.as_ref(),
            )
            .await
            .unwrap();
        let s3_403_legacy = MetadataOpenCountingStore {
            inner: legacy_store.clone(),
            metadata_opens: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            metadata_error: Some("403 Forbidden".to_owned()),
            tokens_not_found: false,
            tokens_other_error: None,
        };
        assert!(
            read_fts_segment_metadata(&s3_403_legacy)
                .await
                .unwrap()
                .is_none(),
            "S3 403 on missing metadata.lance must fall back to legacy root tokens.lance"
        );

        // 3. Preserve error precedence when `tokens.lance` also fails:
        //    - non-NotFound metadata error + NotFound tokens -> return metadata error
        //    - NotFound metadata error + non-NotFound tokens -> return tokens error
        let s3_403_both_fail = MetadataOpenCountingStore {
            inner: legacy_store.clone(),
            metadata_opens: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            metadata_error: Some("403 Forbidden".to_owned()),
            tokens_not_found: true,
            tokens_other_error: None,
        };
        let err = read_fts_segment_metadata(&s3_403_both_fail)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("403 Forbidden"),
            "expected metadata 403 error, got: {err}"
        );

        let not_found_meta_io_tokens = MetadataOpenCountingStore {
            inner: legacy_store,
            metadata_opens: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            metadata_error: Some("not_found".to_owned()),
            tokens_not_found: false,
            tokens_other_error: Some("tokens I/O failure".to_owned()),
        };
        let err = read_fts_segment_metadata(&not_found_meta_io_tokens)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("tokens I/O failure"),
            "expected tokens I/O error precedence when metadata is NotFound, got: {err}"
        );
    }
}
