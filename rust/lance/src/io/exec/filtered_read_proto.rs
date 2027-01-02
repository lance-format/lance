// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Protobuf serialization for [`FilteredReadExec`] and related types.
//!
//! Proto message definitions live in `lance-datafusion` (see `pb`).
//! Conversion functions live here because they need access to `FilteredReadExec`
//! and `Dataset`, which are defined in this crate.
//!
//! A datafusion `PhysicalExtensionCodec` can call these functions in `try_encode`
//! and `try_decode` to support distributed execution (planner → executor).
//! Use the V2 helpers for overlay exclusions and index-only coverage. Select the
//! version explicitly in the codec, for example with the generated [`prost::Name`]
//! type URL; the message types do not negotiate worker capabilities.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
use datafusion::execution::SessionState;
use datafusion::logical_expr::Expr;
use datafusion::physical_plan::ExecutionPlan;
use lance_core::datatypes::{BlobHandling, Projection};
use lance_core::{
    Error, ROW_ADDR, ROW_ADDR_FIELD, ROW_CREATED_AT_VERSION, ROW_CREATED_AT_VERSION_FIELD, ROW_ID,
    ROW_ID_FIELD, ROW_LAST_UPDATED_AT_VERSION, ROW_LAST_UPDATED_AT_VERSION_FIELD, Result,
};
use lance_datafusion::pb;
use lance_datafusion::substrait::{
    encode_substrait, parse_substrait, prune_schema_for_substrait, validate_substrait_expr,
};
use lance_encoding::decoder::ListReadMode;
use lance_select::{RowAddrMask, RowAddrTreeMap};
use lance_table::format::pb::Manifest as ManifestProto;
use lance_table::format::{Fragment, Manifest};
use prost::Message;

use crate::Dataset;
use crate::dataset::fragment_slice::validate_physical_rows;

use super::filtered_read::{
    FilteredReadExec, FilteredReadOptions, FilteredReadPlan, FilteredReadThreadingMode,
};
use super::table_identifier::{resolve_dataset, table_identifier_from_dataset};

// =============================================================================
// FilteredReadExec <-> Proto
// =============================================================================

/// Convert a [`FilteredReadExec`] to proto for serialization.
///
/// V1 cannot represent overlay exclusions or index-only coverage. Reads carrying
/// either option return [`Error::NotSupported`], even when preplanned: a later
/// optimizer can replace the read and must still see those options. Use
/// [`filtered_read_exec_to_proto_v2`] for these reads.
/// Physical selections require executors that understand the V1 physical allowlist.
///
/// Uses `table_identifier_from_dataset` by default (no manifest bytes).
/// The caller can replace the `table` field with
/// [`table_identifier_from_dataset_with_manifest`] if desired.
pub async fn filtered_read_exec_to_proto(
    exec: &FilteredReadExec,
    state: &SessionState,
) -> Result<pb::FilteredReadExecProto> {
    let table = table_identifier_from_dataset(exec.dataset()).await?;
    filtered_read_exec_to_proto_with_table(exec, state, table)
}

/// Encode a [`FilteredReadExec`] whose table identifier the caller has already
/// resolved.
///
/// [`filtered_read_exec_to_proto`] is async only because it resolves the
/// dataset's latest storage options into the identifier. A caller that holds
/// the identifier (or the storage options) can encode synchronously, for
/// example from a DataFusion `PhysicalExtensionCodec`, whose `try_encode` is
/// not async.
/// See [`filtered_read_exec_to_proto`] for V1's restrictions. Visibility-aware
/// codecs can use [`filtered_read_exec_to_proto_with_table_v2`].
pub fn filtered_read_exec_to_proto_with_table(
    exec: &FilteredReadExec,
    state: &SessionState,
    table: pb::TableIdentifier,
) -> Result<pb::FilteredReadExecProto> {
    if exec.options().only_indexed_fragments || exec.options().overlay_block.is_some() {
        return Err(Error::not_supported(format!(
            "FilteredReadExec V1 cannot preserve only_indexed_fragments={} and overlay_block={}; \
             use filtered_read_exec_to_proto_v2 or filtered_read_exec_to_proto_with_table_v2",
            exec.options().only_indexed_fragments,
            exec.options().overlay_block.is_some(),
        )));
    }
    encode_filtered_read(exec, state, table)
}

/// Encode a read with its overlay exclusions and index-only coverage.
///
/// The caller's codec must select V2 using a distinct identifier or negotiated
/// capability, and transport index children and replay branches separately.
/// Encoding does not evaluate the index or eagerly prepare a read plan.
///
/// ```
/// # use datafusion::execution::SessionState;
/// # use lance::io::exec::filtered_read::FilteredReadExec;
/// # use lance::io::exec::filtered_read_proto::filtered_read_exec_to_proto_v2;
/// # async fn example(exec: &FilteredReadExec, state: &SessionState) -> lance::Result<()> {
/// let message = filtered_read_exec_to_proto_v2(exec, state).await?;
/// let codec_type = <lance_datafusion::pb::FilteredReadExecV2Proto as prost::Name>::type_url();
/// # let _ = (message, codec_type);
/// # Ok(())
/// # }
/// ```
pub async fn filtered_read_exec_to_proto_v2(
    exec: &FilteredReadExec,
    state: &SessionState,
) -> Result<pb::FilteredReadExecV2Proto> {
    let table = table_identifier_from_dataset(exec.dataset()).await?;
    filtered_read_exec_to_proto_with_table_v2(exec, state, table)
}

/// Synchronously encode a V2 read with an already resolved table identifier.
///
/// This supports codecs whose encoding entry point is synchronous. See
/// [`filtered_read_exec_to_proto_v2`] for codec routing and child-plan requirements.
///
/// ```
/// # use datafusion::execution::SessionState;
/// # use lance::io::exec::filtered_read::FilteredReadExec;
/// # use lance::io::exec::filtered_read_proto::filtered_read_exec_to_proto_with_table_v2;
/// # fn example(exec: &FilteredReadExec, state: &SessionState,
/// #     table: lance_datafusion::pb::TableIdentifier) -> lance::Result<()> {
/// let message = filtered_read_exec_to_proto_with_table_v2(exec, state, table)?;
/// # let _ = message;
/// # Ok(())
/// # }
/// ```
pub fn filtered_read_exec_to_proto_with_table_v2(
    exec: &FilteredReadExec,
    state: &SessionState,
    table: pb::TableIdentifier,
) -> Result<pb::FilteredReadExecV2Proto> {
    let read = encode_filtered_read(exec, state, table)?;
    let overlay_block = exec
        .options()
        .overlay_block
        .as_ref()
        .map(|mask| {
            let mut rows = mask.block_list().cloned().ok_or_else(|| {
                Error::invalid_input("overlay_block must contain a block list, got an allow list")
            })?;
            rows.optimize();
            let mut bytes = Vec::with_capacity(rows.serialized_size());
            rows.serialize_into(&mut bytes)?;
            Ok::<Vec<u8>, Error>(bytes)
        })
        .transpose()?;
    let mut message = pb::FilteredReadExecV2Proto::default();
    message.read = Some(read);
    message.only_indexed_fragments = exec.options().only_indexed_fragments;
    message.overlay_block = overlay_block;
    Ok(message)
}

/// The input schema a read's filters are encoded against: the dataset schema,
/// followed by the row metadata columns (`_rowid`, `_rowaddr`,
/// `_row_last_updated_at_version`, `_row_created_at_version`) that `filters`
/// reference, in the order [`Projection::to_schema`] appends them.
///
/// The encoded message carries this schema, so a decoder resolves those
/// columns without knowing which ones the filters use. Callers that encode a
/// read's filters themselves should prune the result with
/// [`prune_schema_for_substrait`], as this module does.
pub fn filter_input_schema<'a>(
    dataset_schema: &ArrowSchema,
    filters: impl IntoIterator<Item = &'a Expr>,
) -> ArrowSchema {
    let referenced: Vec<String> = filters
        .into_iter()
        .flat_map(|filter| filter.column_refs())
        .map(|column| column.name.clone())
        .collect();
    let row_metadata = [
        (ROW_ID, &*ROW_ID_FIELD),
        (ROW_ADDR, &*ROW_ADDR_FIELD),
        (
            ROW_LAST_UPDATED_AT_VERSION,
            &*ROW_LAST_UPDATED_AT_VERSION_FIELD,
        ),
        (ROW_CREATED_AT_VERSION, &*ROW_CREATED_AT_VERSION_FIELD),
    ]
    .into_iter()
    .filter(|(name, _)| {
        referenced.iter().any(|column| column == name) && dataset_schema.index_of(name).is_err()
    })
    .map(|(_, field)| Arc::new(field.clone()));
    let fields: Vec<Arc<ArrowField>> = dataset_schema
        .fields()
        .iter()
        .cloned()
        .chain(row_metadata)
        .collect();
    ArrowSchema::new_with_metadata(fields, dataset_schema.metadata().clone())
}

fn encode_filtered_read(
    exec: &FilteredReadExec,
    state: &SessionState,
    table: pb::TableIdentifier,
) -> Result<pb::FilteredReadExecProto> {
    exec.dataset().ensure_published()?;
    let plan = exec.plan();
    let filters: Vec<&Expr> = exec
        .options()
        .refine_filter
        .iter()
        .chain(exec.options().full_filter.iter())
        .chain(
            plan.iter()
                .flat_map(|plan| plan.filters.values().map(AsRef::as_ref)),
        )
        .collect();
    let input_schema = filter_input_schema(&exec.dataset().schema().into(), filters.clone());
    for expr in filters {
        validate_substrait_expr(expr, &input_schema)?;
    }
    // Use the pruned input schema for filter encoding — filters can reference columns
    // outside the projection (e.g. SELECT name WHERE age > 10), and some dataset columns
    // may have types that Substrait cannot serialize (e.g. FixedSizeList, Float16).
    let filter_schema = Arc::new(prune_schema_for_substrait(&input_schema));
    let options = fr_options_to_proto(exec.options(), &filter_schema, state)?;

    let plan = match plan {
        Some(plan) => Some(plan_to_proto(&plan, &filter_schema, state)?),
        None => None,
    };

    Ok(pb::FilteredReadExecProto {
        table: Some(table),
        options: Some(options),
        plan,
    })
}

/// Reconstruct a [`FilteredReadExec`] from proto.
///
/// A supplied dataset must be the snapshot used to plan the scan: decoding
/// rejects a different URI or version, or a manifest other than the one the
/// table identifier embeds. V1 has no overlay exclusion or index-only coverage
/// fields; use [`filtered_read_exec_from_proto_v2`] for visibility-aware
/// messages.
pub async fn filtered_read_exec_from_proto(
    proto: pb::FilteredReadExecProto,
    dataset: Option<Arc<Dataset>>,
    index_input: Option<Arc<dyn ExecutionPlan>>,
    state: &SessionState,
) -> Result<FilteredReadExec> {
    decode_filtered_read(proto, dataset, index_input, state, false, None).await
}

/// Reconstruct a V2 read, preserving visibility before validating its index child.
///
/// The supplied dataset must match the encoded snapshot, as in
/// [`filtered_read_exec_from_proto`]. The caller's codec must select V2
/// explicitly and supply the decoded child, if any.
///
/// ```
/// # use std::sync::Arc;
/// # use datafusion::execution::SessionState;
/// # use datafusion::physical_plan::ExecutionPlan;
/// # use lance::io::exec::filtered_read::FilteredReadExec;
/// # use lance::io::exec::filtered_read_proto::filtered_read_exec_from_proto_v2;
/// # async fn example(message: lance_datafusion::pb::FilteredReadExecV2Proto,
/// #     dataset: Arc<lance::Dataset>, child: Option<Arc<dyn ExecutionPlan>>,
/// #     state: &SessionState) -> lance::Result<FilteredReadExec> {
/// filtered_read_exec_from_proto_v2(message, Some(dataset), child, state).await
/// # }
/// ```
pub async fn filtered_read_exec_from_proto_v2(
    proto: pb::FilteredReadExecV2Proto,
    dataset: Option<Arc<Dataset>>,
    index_input: Option<Arc<dyn ExecutionPlan>>,
    state: &SessionState,
) -> Result<FilteredReadExec> {
    let read = proto.read.ok_or_else(|| {
        Error::invalid_input(
            "Missing read in FilteredReadExecV2Proto; select the matching codec version",
        )
    })?;
    let block = RowAddrMask::from_serialized_parts(None, proto.overlay_block.as_deref())?;
    decode_filtered_read(
        read,
        dataset,
        index_input,
        state,
        proto.only_indexed_fragments,
        block,
    )
    .await
}

async fn decode_filtered_read(
    proto: pb::FilteredReadExecProto,
    dataset: Option<Arc<Dataset>>,
    index_input: Option<Arc<dyn ExecutionPlan>>,
    state: &SessionState,
    only_indexed_fragments: bool,
    overlay_block: Option<RowAddrMask>,
) -> Result<FilteredReadExec> {
    if let (Some(dataset), Some(table)) = (&dataset, &proto.table) {
        if dataset.uri() != table.uri || dataset.manifest.version != table.version {
            return Err(Error::invalid_input(format!(
                "FilteredReadExec requires dataset '{}' version {}, supplied '{}' version {}",
                table.uri,
                table.version,
                dataset.uri(),
                dataset.manifest.version
            )));
        }
        // A table recreated at the same URI can reuse the version number.
        if let Some(manifest) = &table.serialized_manifest
            && !holds_manifest(dataset, manifest)?
        {
            return Err(Error::invalid_input(format!(
                "FilteredReadExec requires the manifest embedded for dataset '{}' version {}, \
                 supplied a dataset with a different manifest",
                table.uri, table.version
            )));
        }
    }
    let dataset = resolve_dataset(dataset, proto.table.as_ref()).await?;

    let options_proto = proto.options.ok_or_else(|| {
        Error::invalid_input_source("Missing options in FilteredReadExecProto".into())
    })?;

    let mut options = fr_options_from_proto(options_proto, &dataset, state).await?;
    options.only_indexed_fragments = only_indexed_fragments;
    options.overlay_block = overlay_block;
    let exec = FilteredReadExec::try_new(dataset.clone(), options, index_input)?;

    // Apply pre-computed plan if present
    if let Some(plan_proto) = proto.plan {
        let plan = plan_from_proto(plan_proto, &dataset, state).await?;
        exec.with_plan(plan).await
    } else {
        Ok(exec)
    }
}

/// Whether `dataset` holds the manifest that `serialized` encodes.
fn holds_manifest(dataset: &Dataset, serialized: &[u8]) -> Result<bool> {
    // Decoding into a `Manifest` first gives both sides the same encoding.
    let expected = Manifest::try_from(ManifestProto::decode(serialized)?)?;
    Ok(comparable_manifest(&expected) == comparable_manifest(&dataset.manifest))
}

fn comparable_manifest(manifest: &Manifest) -> ManifestProto {
    let mut proto = ManifestProto::from(manifest);
    // Reads cache learned file sizes in the loaded manifest.
    for fragment in &mut proto.fragments {
        let overlay_files = fragment
            .overlays
            .iter_mut()
            .filter_map(|overlay| overlay.data_file.as_mut());
        for file in fragment.files.iter_mut().chain(overlay_files) {
            file.file_size_bytes = 0;
        }
    }
    // Encoded from a hash map, so the order differs between loads.
    proto.base_paths.sort_unstable_by_key(|base| base.id);
    proto
}

// =============================================================================
// FilteredReadOptions <-> Proto
// =============================================================================

fn fr_options_to_proto(
    options: &FilteredReadOptions,
    filter_schema: &Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<pb::FilteredReadOptionsProto> {
    let refine_filter_substrait = match &options.refine_filter {
        Some(expr) => Some(encode_substrait(
            expr.clone(),
            filter_schema.clone(),
            state,
        )?),
        None => None,
    };

    let full_filter_substrait = match &options.full_filter {
        Some(expr) => Some(encode_substrait(
            expr.clone(),
            filter_schema.clone(),
            state,
        )?),
        None => None,
    };

    // Serialize the filter schema as Arrow IPC if we have filters
    let filter_schema_ipc = if refine_filter_substrait.is_some() || full_filter_substrait.is_some()
    {
        Some(schema_to_bytes(filter_schema)?)
    } else {
        None
    };

    let physical_row_addr_allowlist = options
        .physical_row_addr_prefilter
        .as_ref()
        .map(|rows| {
            let mut rows = rows.as_ref().clone();
            rows.optimize();
            let mut bytes = Vec::with_capacity(rows.serialized_size());
            rows.serialize_into(&mut bytes)?;
            Ok::<Vec<u8>, Error>(bytes)
        })
        .transpose()?;

    Ok(pb::FilteredReadOptionsProto {
        scan_range_before_filter: options
            .scan_range_before_filter
            .as_ref()
            .map(range_to_proto),
        scan_range_after_filter: options.scan_range_after_filter.as_ref().map(range_to_proto),
        with_deleted_rows: options.with_deleted_rows,
        batch_size: options.batch_size,
        fragment_readahead: options.fragment_readahead.map(|v| v as u64),
        fragment_ids: options
            .fragments
            .as_ref()
            .map(|frags| frags.iter().map(|f| f.id).collect())
            .unwrap_or_default(),
        has_fragment_ids: Some(options.fragments.is_some()),
        projection: Some(projection_to_proto(&options.projection)),
        refine_filter_substrait,
        full_filter_substrait,
        threading_mode: Some(threading_mode_to_proto(&options.threading_mode)),
        io_buffer_size_bytes: options.io_buffer_size_bytes,
        filter_schema_ipc,
        materialization_readahead_bytes: options.materialization_readahead_bytes,
        batch_size_bytes: options
            .file_reader_options
            .as_ref()
            .and_then(|o| o.batch_size_bytes),
        physical_row_addr_allowlist,
        list_structure: options
            .file_reader_options
            .iter()
            .flat_map(|options| options.decoder_config.list_structure.iter())
            .map(|(&field_id, mode)| {
                let mode = match mode {
                    ListReadMode::Length => pb::filtered_read_options_proto::ListReadMode::Length,
                    ListReadMode::NonEmpty => {
                        pb::filtered_read_options_proto::ListReadMode::NonEmpty
                    }
                };
                (field_id, mode as i32)
            })
            .collect(),
    })
}

async fn fr_options_from_proto(
    proto: pb::FilteredReadOptionsProto,
    dataset: &Arc<Dataset>,
    state: &SessionState,
) -> Result<FilteredReadOptions> {
    let projection = projection_from_proto(
        proto.projection.as_ref(),
        dataset.clone() as Arc<dyn lance_core::datatypes::Projectable>,
    )?;
    let mut options = FilteredReadOptions::new(projection);

    // Fragments. `has_fragment_ids` marks an explicit selection, which may be
    // empty ("read no fragments"). Messages from older planners cannot
    // represent an explicit empty selection, so for them only a non-empty
    // list selects fragments.
    if proto.has_fragment_ids == Some(true) || !proto.fragment_ids.is_empty() {
        let fragments = fragments_from_proto(&proto.fragment_ids, dataset).await?;
        options = options.with_fragments(Arc::new(fragments));
    }

    // Physical row selection must remain an option until local planning. In
    // particular, a serialized exec may not have a pre-computed plan yet.
    if let Some(bytes) = proto.physical_row_addr_allowlist {
        let rows = RowAddrTreeMap::deserialize_from(Cursor::new(bytes))?;
        validate_physical_rows(dataset, &rows).await?;
        options = options.with_physical_row_addr_prefilter(Arc::new(rows));
    }

    // Scan ranges
    if let Some(range) = proto.scan_range_before_filter {
        options = options.with_scan_range_before_filter(range_from_proto(&range))?;
    }
    if let Some(range) = proto.scan_range_after_filter {
        options = options
            .with_scan_range_after_filter(range_from_proto(&range))
            .map_err(|e| Error::internal(e.to_string()))?;
    }

    // Deleted rows
    if proto.with_deleted_rows {
        options = options
            .with_deleted_rows()
            .map_err(|e| Error::internal(e.to_string()))?;
    }

    // Performance tuning
    if let Some(batch_size) = proto.batch_size {
        options = options.with_batch_size(batch_size);
    }
    if let Some(readahead) = proto.fragment_readahead {
        options = options.with_fragment_readahead(readahead as usize);
    }
    if let Some(io_buffer) = proto.io_buffer_size_bytes {
        options = options.with_io_buffer_size(io_buffer);
    }
    if let Some(materialization_readahead_bytes) = proto.materialization_readahead_bytes {
        options = options.with_materialization_readahead_bytes(materialization_readahead_bytes);
    }
    if proto.batch_size_bytes.is_some()
        || !proto.list_structure.is_empty()
        || dataset
            .file_reader_options()
            .is_some_and(|options| !options.decoder_config.list_structure.is_empty())
    {
        // Preserve executor-side validation and I/O settings, but replace the
        // structural demand: placeholder values are safe only for this plan.
        let mut file_reader_options = dataset.file_reader_options().cloned().unwrap_or_default();
        if let Some(batch_size_bytes) = proto.batch_size_bytes {
            file_reader_options.batch_size_bytes = Some(batch_size_bytes);
        }
        file_reader_options.decoder_config.list_structure = Arc::new(
            proto
                .list_structure
                .into_iter()
                .map(|(field_id, mode)| {
                    let mode = match pb::filtered_read_options_proto::ListReadMode::try_from(mode) {
                        Ok(pb::filtered_read_options_proto::ListReadMode::Length) => {
                            ListReadMode::Length
                        }
                        Ok(pb::filtered_read_options_proto::ListReadMode::NonEmpty) => {
                            ListReadMode::NonEmpty
                        }
                        _ => {
                            return Err(Error::invalid_input_source(
                                format!("invalid list_structure mode {mode} for field {field_id}")
                                    .into(),
                            ));
                        }
                    };
                    Ok((field_id, mode))
                })
                .collect::<Result<_>>()?,
        );
        options = options.with_file_reader_options(file_reader_options);
    }
    if let Some(mode) = proto.threading_mode {
        options.threading_mode = threading_mode_from_proto(&mode)?;
    }

    // Filters — require filter_schema_ipc when filters are present
    let has_filters =
        proto.refine_filter_substrait.is_some() || proto.full_filter_substrait.is_some();
    // The same pairing `FilteredReadOptions::with_filter` rejects. The two fields
    // are assigned independently below, so without this a wire message carrying a
    // refine filter alone would build options that setter would have refused.
    if proto.refine_filter_substrait.is_some() && proto.full_filter_substrait.is_none() {
        return Err(Error::invalid_input_source(
            "refine_filter is set but full_filter is not".into(),
        ));
    }
    if has_filters {
        let filter_schema =
            schema_from_bytes(proto.filter_schema_ipc.as_ref().ok_or_else(|| {
                Error::invalid_input_source(
                    "missing filter_schema_ipc but filters are present".into(),
                )
            })?)?;

        if let Some(bytes) = &proto.refine_filter_substrait {
            options.refine_filter =
                Some(parse_substrait(bytes, filter_schema.clone(), state).await?);
        }
        if let Some(bytes) = &proto.full_filter_substrait {
            options.full_filter = Some(parse_substrait(bytes, filter_schema, state).await?);
        }
    }

    Ok(options)
}

// =============================================================================
// FilteredReadPlan <-> Proto
// =============================================================================

/// Convert a [`FilteredReadPlan`] to proto.
///
/// Deduplicates filter expressions: many fragments often share the same `Arc<Expr>`.
/// We detect sharing via `Arc::as_ptr()` and encode each unique expression only once.
pub fn plan_to_proto(
    plan: &FilteredReadPlan,
    filter_schema: &Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<pb::FilteredReadPlanProto> {
    let mut rows = plan.rows.clone();
    rows.optimize();
    let mut buf = Vec::with_capacity(rows.serialized_size());
    rows.serialize_into(&mut buf)?;

    // Deduplicate filter expressions by Arc pointer identity.
    let mut ptr_to_id: HashMap<*const Expr, u32> = HashMap::new();
    let mut filter_expressions: Vec<Vec<u8>> = Vec::new();
    let mut fragment_filter_ids: HashMap<u32, u32> = HashMap::new();

    for (frag_id, expr) in &plan.filters {
        let ptr = Arc::as_ptr(expr);
        let id = match ptr_to_id.get(&ptr) {
            Some(&id) => id,
            None => {
                let id = filter_expressions.len() as u32;
                let encoded =
                    encode_substrait(expr.as_ref().clone(), filter_schema.clone(), state)?;
                filter_expressions.push(encoded);
                ptr_to_id.insert(ptr, id);
                id
            }
        };
        fragment_filter_ids.insert(*frag_id, id);
    }

    let filter_schema_ipc = if fragment_filter_ids.is_empty() {
        None
    } else {
        Some(schema_to_bytes(filter_schema)?)
    };

    Ok(pb::FilteredReadPlanProto {
        row_addr_tree_map: buf,
        scan_range_after_filter: plan.scan_range_after_filter.as_ref().map(range_to_proto),
        filter_schema_ipc,
        fragment_filter_ids,
        filter_expressions,
    })
}

async fn plan_from_proto(
    proto: pb::FilteredReadPlanProto,
    _dataset: &Arc<Dataset>,
    state: &SessionState,
) -> Result<FilteredReadPlan> {
    let rows = RowAddrTreeMap::deserialize_from(Cursor::new(&proto.row_addr_tree_map))?;

    let mut filters = HashMap::new();
    if !proto.fragment_filter_ids.is_empty() {
        let filter_schema =
            schema_from_bytes(proto.filter_schema_ipc.as_ref().ok_or_else(|| {
                Error::invalid_input_source("missing filter_schema_ipc but plan has filters".into())
            })?)?;

        // Decode each unique expression once, then share via Arc.
        let mut decoded: Vec<Arc<Expr>> = Vec::with_capacity(proto.filter_expressions.len());
        for bytes in &proto.filter_expressions {
            let expr = parse_substrait(bytes, filter_schema.clone(), state).await?;
            decoded.push(Arc::new(expr));
        }

        for (frag_id, expr_id) in &proto.fragment_filter_ids {
            let expr = decoded.get(*expr_id as usize).ok_or_else(|| {
                Error::invalid_input_source(
                    format!(
                        "filter expression index {} out of bounds (have {})",
                        expr_id,
                        decoded.len()
                    )
                    .into(),
                )
            })?;
            filters.insert(*frag_id, Arc::clone(expr));
        }
    }

    Ok(FilteredReadPlan {
        rows,
        filters,
        scan_range_after_filter: proto.scan_range_after_filter.map(|r| range_from_proto(&r)),
    })
}

// =============================================================================
// Projection <-> Proto
// =============================================================================

fn projection_to_proto(proj: &Projection) -> pb::ProjectionProto {
    pb::ProjectionProto {
        field_ids: proj.field_ids.iter().copied().collect(),
        with_row_id: proj.with_row_id,
        with_row_addr: proj.with_row_addr,
        with_row_last_updated_at_version: proj.with_row_last_updated_at_version,
        with_row_created_at_version: proj.with_row_created_at_version,
        blob_handling: Some(blob_handling_to_proto(&proj.blob_handling)),
    }
}

fn blob_handling_to_proto(bh: &BlobHandling) -> pb::BlobHandlingProto {
    use pb::blob_handling_proto::Mode;
    let mode = match bh {
        BlobHandling::AllBinary => Some(Mode::AllBinary(true)),
        BlobHandling::BlobsDescriptions => Some(Mode::BlobsDescriptions(true)),
        BlobHandling::AllDescriptions => Some(Mode::AllDescriptions(true)),
        BlobHandling::SomeBlobsBinary(ids) => Some(Mode::SomeBlobsBinary(pb::FieldIdSet {
            field_ids: ids.iter().copied().collect(),
        })),
        BlobHandling::SomeBinary(ids) => Some(Mode::SomeBinary(pb::FieldIdSet {
            field_ids: ids.iter().copied().collect(),
        })),
    };
    pb::BlobHandlingProto { mode }
}

fn blob_handling_from_proto(proto: Option<&pb::BlobHandlingProto>) -> BlobHandling {
    use pb::blob_handling_proto::Mode;
    match proto.and_then(|p| p.mode.as_ref()) {
        Some(Mode::AllBinary(_)) => BlobHandling::AllBinary,
        Some(Mode::BlobsDescriptions(_)) => BlobHandling::BlobsDescriptions,
        Some(Mode::AllDescriptions(_)) => BlobHandling::AllDescriptions,
        Some(Mode::SomeBlobsBinary(ids)) => {
            BlobHandling::SomeBlobsBinary(ids.field_ids.iter().copied().collect())
        }
        Some(Mode::SomeBinary(ids)) => {
            BlobHandling::SomeBinary(ids.field_ids.iter().copied().collect())
        }
        // Default for backwards compatibility with protos that don't have blob_handling
        None => BlobHandling::default(),
    }
}

fn projection_from_proto(
    proto: Option<&pb::ProjectionProto>,
    base: Arc<dyn lance_core::datatypes::Projectable>,
) -> Result<Projection> {
    let proto =
        proto.ok_or_else(|| Error::invalid_input_source("Missing projection in proto".into()))?;

    let mut projection = Projection::empty(base);
    for field_id in &proto.field_ids {
        projection.field_ids.insert(*field_id);
    }
    if proto.with_row_id {
        projection = projection.with_row_id();
    }
    if proto.with_row_addr {
        projection = projection.with_row_addr();
    }
    if proto.with_row_last_updated_at_version {
        projection = projection.with_row_last_updated_at_version();
    }
    if proto.with_row_created_at_version {
        projection = projection.with_row_created_at_version();
    }
    projection =
        projection.with_blob_handling(blob_handling_from_proto(proto.blob_handling.as_ref()));
    Ok(projection)
}

// =============================================================================
// Threading mode <-> Proto
// =============================================================================

fn threading_mode_to_proto(mode: &FilteredReadThreadingMode) -> pb::FilteredReadThreadingModeProto {
    let mode_oneof = match mode {
        FilteredReadThreadingMode::OnePartitionMultipleThreads(n) => {
            pb::filtered_read_threading_mode_proto::Mode::OnePartitionMultipleThreads(*n as u64)
        }
        FilteredReadThreadingMode::MultiplePartitions(n) => {
            pb::filtered_read_threading_mode_proto::Mode::MultiplePartitions(*n as u64)
        }
    };
    pb::FilteredReadThreadingModeProto {
        mode: Some(mode_oneof),
    }
}

fn threading_mode_from_proto(
    proto: &pb::FilteredReadThreadingModeProto,
) -> Result<FilteredReadThreadingMode> {
    match &proto.mode {
        Some(pb::filtered_read_threading_mode_proto::Mode::OnePartitionMultipleThreads(n)) => Ok(
            FilteredReadThreadingMode::OnePartitionMultipleThreads(*n as usize),
        ),
        Some(pb::filtered_read_threading_mode_proto::Mode::MultiplePartitions(n)) => {
            Ok(FilteredReadThreadingMode::MultiplePartitions(*n as usize))
        }
        None => Err(Error::invalid_input_source(
            "Missing threading mode in proto".into(),
        )),
    }
}

// =============================================================================
// Helpers
// =============================================================================

fn range_to_proto(range: &Range<u64>) -> pb::U64Range {
    pb::U64Range {
        start: range.start,
        end: range.end,
    }
}

fn range_from_proto(proto: &pb::U64Range) -> Range<u64> {
    proto.start..proto.end
}

async fn fragments_from_proto(fragment_ids: &[u64], dataset: &Dataset) -> Result<Vec<Fragment>> {
    // Duplicate IDs in legacy manifests must resolve to their first stored fragment,
    // and fragment_bitmap only indexes u32 IDs.
    let ids_are_unique =
        dataset.load_fragment_bitmap().await?.len() as usize == dataset.count_fragments();
    if ids_are_unique && fragment_ids.iter().all(|&id| u32::try_from(id).is_ok()) {
        let loaded = dataset.table_view().load_fragments(fragment_ids).await?;
        return fragment_ids
            .iter()
            .zip(loaded)
            .map(|(id, fragment)| {
                fragment.map(Cow::into_owned).ok_or_else(|| {
                    Error::invalid_input_source(
                        format!("Fragment {} not found in dataset", id).into(),
                    )
                })
            })
            .collect();
    }
    let fragments = dataset.table_view().load_all_fragments().await?;
    fragment_ids
        .iter()
        .map(|id| {
            fragments
                .iter()
                .find(|f| f.id == *id)
                .cloned()
                .ok_or_else(|| {
                    Error::invalid_input_source(
                        format!("Fragment {} not found in dataset", id).into(),
                    )
                })
        })
        .collect()
}

fn schema_to_bytes(schema: &ArrowSchema) -> Result<Vec<u8>> {
    let options =
        arrow_ipc::writer::IpcWriteOptions::try_new(8, false, arrow_ipc::MetadataVersion::V5)
            .map_err(|e| Error::internal(format!("Failed to create IPC write options: {}", e)))?;
    let generator = arrow_ipc::writer::IpcDataGenerator::default();
    let mut tracker = arrow_ipc::writer::DictionaryTracker::new(false);
    let encoded = generator.schema_to_bytes_with_dictionary_tracker(schema, &mut tracker, &options);
    Ok(encoded.ipc_message.to_vec())
}

fn schema_from_bytes(bytes: &[u8]) -> Result<Arc<ArrowSchema>> {
    let message = arrow_ipc::root_as_message(bytes)
        .map_err(|e| Error::internal(format!("Failed to parse IPC schema message: {}", e)))?;
    let ipc_schema = message
        .header_as_schema()
        .ok_or_else(|| Error::internal("IPC message does not contain a schema".to_string()))?;
    let schema = arrow_ipc::convert::fb_to_schema(ipc_schema);
    Ok(Arc::new(schema))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::types::{Float32Type, Int32Type, UInt32Type};
    use arrow_array::{
        Array, ArrayRef, Int32Array, LargeBinaryArray, ListArray, MapArray, RecordBatch,
        RecordBatchIterator, StringArray, StructArray,
    };
    use arrow_buffer::{NullBuffer, OffsetBuffer};
    use arrow_schema::{DataType, Field};
    use datafusion::common::tree_node::{Transformed, TreeNode};
    use datafusion::execution::TaskContext;
    use datafusion::physical_plan::collect;
    use datafusion::prelude::SessionContext;
    use lance_core::datatypes::OnMissing;
    use lance_datagen::{ArrayGeneratorExt, Dimension, array, gen_batch};
    use lance_select::RowAddrTreeMap;
    use prost::{Message, Name};
    use roaring::RoaringBitmap;
    use rstest::rstest;
    use std::collections::HashMap;
    use std::collections::HashSet;

    use crate::dataset::transaction::Operation;
    use crate::dataset::{CommitBuilder, InsertBuilder};
    use crate::io::exec::table_identifier::table_identifier_from_dataset_with_manifest;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};
    use lance_core::utils::tempfile::TempStdDir;
    use lance_encoding::decoder::DecoderConfig;
    use lance_file::reader::FileReaderOptions;
    use lance_io::utils::CachedFileSize;

    #[rstest]
    #[case::length(false)]
    #[case::nonempty(true)]
    #[tokio::test]
    async fn test_filtered_read_roundtrip_omits_list_payload(
        #[case] nonempty: bool,
        #[values(false, true)] preplanned: bool,
    ) {
        let payloads: Vec<Vec<u8>> = (1..=2)
            .map(|seed| {
                let mut state = seed * 0x9E37_79B9_u64;
                (0..4096)
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        state as u8
                    })
                    .collect()
            })
            .collect();
        let values = LargeBinaryArray::from(vec![
            Some(payloads[0].as_slice()),
            None,
            Some(b"".as_slice()),
            Some(payloads[1].as_slice()),
        ]);
        let images = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::LargeBinary, true)),
            OffsetBuffer::new(vec![0_i32, 0, 0, 2, 4].into()),
            Arc::new(values),
            Some(NullBuffer::from(vec![false, true, true, true])),
        )) as ArrayRef;
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("images", images.data_type().clone(), true).with_metadata(HashMap::from([
                (
                    lance_encoding::constants::STRUCTURAL_ENCODING_META_KEY.to_owned(),
                    "fullzip".to_owned(),
                ),
            ])),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(Int32Array::from(vec![0, 1, 2, 3])), images.clone()],
        )
        .unwrap();
        let dir = lance_core::utils::tempfile::TempStrDir::default();
        let written = Dataset::write(
            RecordBatchIterator::new(vec![Ok(batch)], schema),
            &dir,
            Some(crate::dataset::WriteParams {
                max_rows_per_file: 2,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(written.fragments().len(), 2);
        // Locate stored payloads independently of the decoder's structural headers.
        let mut forbidden = HashMap::new();
        let mut found = 0;
        for fragment in written.get_fragments() {
            for file in &fragment.metadata().files {
                let path = written
                    .data_file_dir(file)
                    .unwrap()
                    .join(file.path.as_str());
                let bytes = written
                    .table_state
                    .storage
                    .read_one_all(&path)
                    .await
                    .unwrap();
                let spans: Vec<_> = payloads
                    .iter()
                    .filter_map(|payload| {
                        bytes
                            .windows(payload.len())
                            .position(|window| window == payload)
                            .map(|start| {
                                found += 1;
                                start as u64..(start + payload.len()) as u64
                            })
                    })
                    .collect();
                forbidden.insert(path, spans);
            }
        }
        assert_eq!(found, payloads.len());
        let dataset = Arc::new(Dataset::open(&dir).await.unwrap());
        dataset.table_state.storage.io_stats_incremental();
        let mut scanner = dataset.scan();
        if nonempty {
            scanner
                .project(&["id"])
                .unwrap()
                .filter("array_length(images) > 0")
                .unwrap();
        } else {
            scanner
                .project_with_transform(&[("length", "array_length(images)")])
                .unwrap();
        }
        let plan = scanner.create_plan().await.unwrap();
        let read =
            crate::dataset::scanner::test_dataset::find_filtered_read(plan.as_ref()).unwrap();
        let ctx = SessionContext::new();
        if preplanned {
            read.get_or_create_plan(ctx.task_ctx()).await.unwrap();
        }
        let proto = filtered_read_exec_to_proto(read, &ctx.state())
            .await
            .unwrap();
        assert_eq!(proto.plan.is_some(), preplanned);
        let decoded = filtered_read_exec_from_proto(
            pb::FilteredReadExecProto::decode(proto.encode_to_vec().as_slice()).unwrap(),
            Some(dataset.clone()),
            None,
            &ctx.state(),
        )
        .await
        .unwrap();
        let decoded = Arc::new(decoded) as Arc<dyn ExecutionPlan>;
        let plan = plan
            .transform_up(|node| {
                Ok(if node.is::<FilteredReadExec>() {
                    Transformed::yes(decoded.clone())
                } else {
                    Transformed::no(node)
                })
            })
            .unwrap()
            .data;
        let batches = collect(plan.clone(), ctx.task_ctx()).await.unwrap();
        let result = arrow_select::concat::concat_batches(&plan.schema(), &batches).unwrap();
        if nonempty {
            assert_eq!(
                result
                    .column(0)
                    .as_primitive::<arrow_array::types::Int32Type>()
                    .values()
                    .as_ref(),
                &[2, 3]
            );
        } else {
            assert_eq!(
                result
                    .column(0)
                    .as_primitive::<arrow_array::types::UInt64Type>()
                    .iter()
                    .collect::<Vec<_>>(),
                vec![None, Some(0), Some(2), Some(2)]
            );
        }
        let stats = dataset.table_state.storage.io_stats_incremental();
        assert!(stats.read_iops > 0);
        for request in &stats.requests {
            if let Some(payloads) = forbidden.get(&request.path) {
                if let Some(range) = &request.range {
                    assert!(
                        !payloads
                            .iter()
                            .any(|payload| range.start < payload.end && payload.start < range.end),
                        "remote structural scan read an element payload: {request:?}"
                    );
                } else {
                    assert_eq!(request.method, "head");
                }
            }
        }
        // Decoding a structural request must not mutate the cached dataset's ordinary reads.
        let full = dataset
            .scan()
            .project(&["images"])
            .unwrap()
            .try_into_batch()
            .await
            .unwrap();
        assert_eq!(full.column(0).to_data(), images.to_data());
    }

    #[test]
    fn test_v1_struct_literals() {
        // Intentionally exhaustive: V1 remains directly constructible by
        // downstream crates even as visibility-aware reads use the V2 envelope.
        let options = pb::FilteredReadOptionsProto {
            scan_range_before_filter: None,
            scan_range_after_filter: None,
            with_deleted_rows: false,
            batch_size: None,
            fragment_readahead: None,
            fragment_ids: Vec::new(),
            projection: None,
            refine_filter_substrait: None,
            full_filter_substrait: None,
            threading_mode: None,
            io_buffer_size_bytes: None,
            filter_schema_ipc: None,
            materialization_readahead_bytes: None,
            batch_size_bytes: None,
            physical_row_addr_allowlist: None,
            list_structure: HashMap::new(),
            has_fragment_ids: None,
        };
        let message = pb::FilteredReadExecProto {
            table: None,
            options: Some(options),
            plan: None,
        };
        assert_eq!(message.encode_to_vec(), [0x12, 0x00]);
        assert_ne!(
            pb::FilteredReadExecProto::type_url(),
            pb::FilteredReadExecV2Proto::type_url()
        );
    }

    #[tokio::test]
    async fn test_released_v1_wire_fixture() {
        // Frozen v14.0.2 wire fields: batch_size=7, fragment_ids=[1],
        // projection.field_ids=[0, 1]. No V2 fields or current encoder involved.
        let bytes = [
            0x12, 0x0b, 0x20, 0x07, 0x32, 0x01, 0x01, 0x3a, 0x04, 0x0a, 0x02, 0x00, 0x01,
        ];
        let proto = pb::FilteredReadExecProto::decode(bytes.as_slice()).unwrap();
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let back = filtered_read_exec_from_proto(proto, Some(dataset), None, &state)
            .await
            .unwrap();
        assert_eq!(back.options().batch_size, Some(7));
        assert_eq!(back.options().fragments.as_ref().unwrap()[0].id, 1);
        let batches = collect(Arc::new(back), Arc::new(TaskContext::default()))
            .await
            .unwrap();
        assert_eq!(
            batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
            50
        );
    }

    #[rstest]
    #[case::v1_decoder(false, "Missing options")]
    #[case::v2_decoder(true, "Missing read")]
    #[tokio::test]
    async fn test_wire_versions_reject_each_other(#[case] decode_v2: bool, #[case] expected: &str) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let exec = FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::basic_full_read(&dataset),
            None,
        )
        .unwrap();
        let message = filtered_read_exec_to_proto_v2(&exec, &state).await.unwrap();
        let error = if decode_v2 {
            let bytes = message.read.unwrap().encode_to_vec();
            let wrong = pb::FilteredReadExecV2Proto::decode(bytes.as_slice()).unwrap();
            filtered_read_exec_from_proto_v2(wrong, Some(dataset), None, &state)
                .await
                .unwrap_err()
        } else {
            let bytes = message.encode_to_vec();
            let wrong = pb::FilteredReadExecProto::decode(bytes.as_slice()).unwrap();
            filtered_read_exec_from_proto(wrong, Some(dataset), None, &state)
                .await
                .unwrap_err()
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(expected), "{error}");
    }

    #[rstest]
    #[case::overlay(false, true)]
    #[case::coverage(true, false)]
    #[case::both(true, true)]
    #[tokio::test]
    async fn test_v1_rejects_visibility(
        #[case] only_indexed_fragments: bool,
        #[case] has_block: bool,
        #[values(false, true)] is_planned: bool,
    ) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let mut options = FilteredReadOptions::basic_full_read(&dataset);
        options.only_indexed_fragments = only_indexed_fragments;
        if has_block {
            options =
                options.with_overlay_block(RowAddrMask::from_block(RowAddrTreeMap::from_iter([7])));
        }
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        if is_planned {
            exec.get_or_create_plan(Arc::new(TaskContext::default()))
                .await
                .unwrap();
        }
        let table = table_identifier_from_dataset(&dataset).await.unwrap();
        let errors = [
            filtered_read_exec_to_proto(&exec, &state)
                .await
                .unwrap_err(),
            filtered_read_exec_to_proto_with_table(&exec, &state, table).unwrap_err(),
        ];
        for error in errors {
            assert!(matches!(error, Error::NotSupported { .. }));
            assert!(error.to_string().contains("V1 cannot preserve"), "{error}");
            assert!(
                error.to_string().contains("filtered_read_exec_to_proto_v2"),
                "{error}"
            );
        }
    }

    #[test]
    fn test_range_roundtrip() {
        let range = 10u64..42u64;
        let proto = range_to_proto(&range);
        let back = range_from_proto(&proto);
        assert_eq!(range, back);
    }

    #[test]
    fn test_threading_mode_roundtrip() {
        let mode = FilteredReadThreadingMode::OnePartitionMultipleThreads(8);
        let proto = threading_mode_to_proto(&mode);
        let back = threading_mode_from_proto(&proto).unwrap();
        assert_eq!(mode, back);

        let mode = FilteredReadThreadingMode::MultiplePartitions(4);
        let proto = threading_mode_to_proto(&mode);
        let back = threading_mode_from_proto(&proto).unwrap();
        assert_eq!(mode, back);
    }

    #[test]
    fn test_schema_roundtrip() {
        let schema = ArrowSchema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
        ]);
        let bytes = schema_to_bytes(&schema).unwrap();
        let back = schema_from_bytes(&bytes).unwrap();
        assert_eq!(schema, *back);
    }

    #[test]
    fn test_projection_roundtrip() {
        let schema = lance_core::datatypes::Schema::try_from(&ArrowSchema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
            Field::new("c", DataType::Float64, true),
        ]))
        .unwrap();

        let base: Arc<dyn lance_core::datatypes::Projectable> = Arc::new(schema);

        let mut projection = Projection::empty(base.clone());
        projection.field_ids = HashSet::from([0, 2]);
        projection = projection
            .with_row_id()
            .with_row_addr()
            .with_row_last_updated_at_version()
            .with_row_created_at_version()
            .with_blob_handling(BlobHandling::SomeBlobsBinary(HashSet::from([1, 3])));

        let proto = projection_to_proto(&projection);
        let back = projection_from_proto(Some(&proto), base).unwrap();

        assert_eq!(projection.field_ids, back.field_ids);
        assert_eq!(projection.with_row_id, back.with_row_id);
        assert_eq!(projection.with_row_addr, back.with_row_addr);
        assert_eq!(
            projection.with_row_last_updated_at_version,
            back.with_row_last_updated_at_version
        );
        assert_eq!(
            projection.with_row_created_at_version,
            back.with_row_created_at_version
        );
        assert_eq!(projection.blob_handling, back.blob_handling);
    }

    #[test]
    fn test_row_addr_tree_map_roundtrip_in_plan_proto() {
        let mut rows = RowAddrTreeMap::new();
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert_range(0..100);
        rows.insert_bitmap(0, bitmap);
        rows.insert_fragment(1); // Full fragment

        let mut buf = Vec::with_capacity(rows.serialized_size());
        rows.serialize_into(&mut buf).unwrap();
        let back = RowAddrTreeMap::deserialize_from(Cursor::new(&buf)).unwrap();
        assert_eq!(rows, back);
    }

    async fn make_test_dataset() -> Arc<Dataset> {
        let dataset = gen_batch()
            .col("x", array::step::<UInt32Type>())
            .col("y", array::step::<UInt32Type>())
            .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(50))
            .await
            .unwrap();
        Arc::new(dataset)
    }

    /// Create a test dataset with non-default file-reader options so that
    /// round-trip tests can verify that scanner-level overrides preserve the
    /// dataset-level defaults.
    async fn make_test_dataset_with_file_reader_options() -> Arc<Dataset> {
        let mut dataset = make_test_dataset().await;
        if let Some(ds) = Arc::get_mut(&mut dataset) {
            ds.table_state.file_reader_options = Some(Arc::new(FileReaderOptions {
                read_chunk_size: 1234,
                decoder_config: DecoderConfig {
                    validate_on_decode: true,
                    ..Default::default()
                },
                batch_size_bytes: None,
            }));
        }
        dataset
    }

    #[tokio::test]
    async fn test_options_roundtrip_basic() {
        let dataset = make_test_dataset_with_file_reader_options().await;
        let ctx = SessionContext::new();
        let state = ctx.state();
        let filter_schema = Arc::new(prune_schema_for_substrait(&dataset.schema().into()));

        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_scan_range_before_filter(10..90)
            .unwrap()
            .with_batch_size(64)
            .with_file_reader_options(FileReaderOptions {
                batch_size_bytes: Some(4096),
                ..Default::default()
            })
            .with_fragment_readahead(4)
            .with_io_buffer_size(1024 * 1024)
            .with_materialization_readahead_bytes(8 * 1024 * 1024);

        let proto = fr_options_to_proto(&options, &filter_schema, &state).unwrap();
        let back = fr_options_from_proto(proto, &dataset, &state)
            .await
            .unwrap();

        assert_eq!(
            options.scan_range_before_filter,
            back.scan_range_before_filter
        );
        assert_eq!(options.batch_size, back.batch_size);
        assert_eq!(options.fragment_readahead, back.fragment_readahead);
        assert_eq!(options.io_buffer_size_bytes, back.io_buffer_size_bytes);
        assert_eq!(
            options.materialization_readahead_bytes,
            back.materialization_readahead_bytes
        );
        assert_eq!(
            options
                .file_reader_options
                .as_ref()
                .and_then(|o| o.batch_size_bytes),
            back.file_reader_options
                .as_ref()
                .and_then(|o| o.batch_size_bytes)
        );
        // The scanner-level byte budget must be merged into the dataset's
        // existing file-reader options, not replace them.
        let effective = back.file_reader_options.as_ref().unwrap();
        assert_eq!(effective.read_chunk_size, 1234);
        assert!(effective.decoder_config.validate_on_decode);
        assert_eq!(options.threading_mode, back.threading_mode);
        assert_eq!(options.with_deleted_rows, back.with_deleted_rows);
        assert!(!back.only_indexed_fragments);
        assert!(back.overlay_block.is_none());
        assert_eq!(options.projection.field_ids, back.projection.field_ids);
        assert_eq!(options.projection.with_row_id, back.projection.with_row_id);
        assert_eq!(
            options.projection.with_row_addr,
            back.projection.with_row_addr
        );
    }

    #[rstest]
    #[case::no_block(None)]
    #[case::empty_block(Some(RowAddrTreeMap::new()))]
    #[case::sparse_block(Some(RowAddrTreeMap::from_iter([7, 9])))]
    #[tokio::test]
    async fn test_visibility_options_roundtrip(
        #[case] rows: Option<RowAddrTreeMap>,
        #[values(false, true)] only_indexed_fragments: bool,
    ) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let mut options = FilteredReadOptions::basic_full_read(&dataset);
        options.only_indexed_fragments = only_indexed_fragments;
        options.overlay_block = rows.clone().map(RowAddrMask::from_block);
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let proto = filtered_read_exec_to_proto_v2(&exec, &state).await.unwrap();
        assert!(
            exec.plan().is_none(),
            "encoding must not eagerly plan the read"
        );
        let table = proto.read.as_ref().unwrap().table.as_ref().unwrap().clone();
        let synchronous = filtered_read_exec_to_proto_with_table_v2(&exec, &state, table).unwrap();
        assert_eq!(synchronous, proto);
        let decoded =
            pb::FilteredReadExecV2Proto::decode(proto.encode_to_vec().as_slice()).unwrap();
        let back = filtered_read_exec_from_proto_v2(decoded, Some(dataset), None, &state)
            .await
            .unwrap();
        assert_eq!(
            back.options().only_indexed_fragments,
            only_indexed_fragments
        );
        assert_eq!(
            back.options()
                .overlay_block
                .as_ref()
                .and_then(RowAddrMask::block_list),
            rows.as_ref()
        );
    }

    #[tokio::test]
    async fn test_visibility_options_reject_invalid_block() {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let mut options = FilteredReadOptions::basic_full_read(&dataset);
        let exec = FilteredReadExec::try_new(dataset.clone(), options.clone(), None).unwrap();
        let mut proto = filtered_read_exec_to_proto_v2(&exec, &state).await.unwrap();
        proto.overlay_block = Some(b"invalid block".to_vec());
        let error = filtered_read_exec_from_proto_v2(proto, Some(dataset.clone()), None, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("blocklist"));

        options.overlay_block = Some(RowAddrMask::from_allowed(RowAddrTreeMap::new()));
        let exec = FilteredReadExec::try_new(dataset, options, None).unwrap();
        let error = filtered_read_exec_to_proto_v2(&exec, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("overlay_block must contain a block list")
        );
    }

    #[rstest]
    #[case::version(false)]
    #[case::uri(true)]
    #[tokio::test]
    async fn test_exec_rejects_different_snapshot(
        #[case] has_wrong_uri: bool,
        #[values(false, true)] use_v2: bool,
    ) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let exec = FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::basic_full_read(&dataset),
            None,
        )
        .unwrap();
        let mut proto = filtered_read_exec_to_proto_v2(&exec, &state).await.unwrap();
        let table = proto.read.as_mut().unwrap().table.as_mut().unwrap();
        if has_wrong_uri {
            table.uri.push_str("/other");
        } else {
            table.version += 1;
        }
        let error = if use_v2 {
            filtered_read_exec_from_proto_v2(proto, Some(dataset), None, &state)
                .await
                .unwrap_err()
        } else {
            filtered_read_exec_from_proto(proto.read.unwrap(), Some(dataset), None, &state)
                .await
                .unwrap_err()
        };
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("FilteredReadExec requires dataset")
        );
    }

    /// A table recreated at the same URI can reuse the version, so a supplied
    /// dataset must also hold the embedded manifest. Cached file sizes do not
    /// make a handle of the same snapshot differ.
    #[tokio::test]
    async fn test_exec_rejects_different_embedded_manifest() {
        // Omits file sizes, as older writers did, so that reads cache them.
        async fn write_ids(uri: &str, ids: Vec<i32>) -> Arc<Dataset> {
            let batch =
                RecordBatch::try_from_iter([("id", Arc::new(Int32Array::from(ids)) as ArrayRef)])
                    .unwrap();
            let mut transaction = InsertBuilder::new(uri)
                .execute_uncommitted(vec![batch])
                .await
                .unwrap();
            let Operation::Overwrite { fragments, .. } = &mut transaction.operation else {
                panic!("expected an overwrite, got {:?}", transaction.operation);
            };
            for file in fragments
                .iter_mut()
                .flat_map(|fragment| &mut fragment.files)
            {
                file.file_size_bytes = CachedFileSize::unknown();
            }
            Arc::new(CommitBuilder::new(uri).execute(transaction).await.unwrap())
        }

        let dir = TempStdDir::default();
        let table = dir.join("table");
        let uri = table.to_str().unwrap();
        let original = write_ids(uri, vec![1, 2]).await;
        let ctx = SessionContext::new();
        let state = ctx.state();
        let exec = FilteredReadExec::try_new(
            original.clone(),
            FilteredReadOptions::basic_full_read(&original),
            None,
        )
        .unwrap();
        let identifier = table_identifier_from_dataset_with_manifest(&original)
            .await
            .unwrap();
        let message = filtered_read_exec_to_proto_with_table_v2(&exec, &state, identifier).unwrap();

        let reopened = Arc::new(Dataset::open(uri).await.unwrap());
        // Stands in for a read that caches the size it probes in the manifest.
        let data_file = &reopened.manifest.fragments[0].files[0];
        assert_eq!(data_file.file_size_bytes.get(), None);
        let size = std::fs::metadata(table.join("data").join(&data_file.path))
            .unwrap()
            .len();
        data_file.file_size_bytes.set(size.try_into().unwrap());

        // The replacement takes the path; the original files stay readable.
        std::fs::rename(&table, dir.join("original")).unwrap();
        let replacement = write_ids(uri, vec![91, 92]).await;
        assert_eq!(
            (replacement.uri(), replacement.version_id()),
            (original.uri(), original.version_id())
        );
        for folder in ["data", "_transactions"] {
            for entry in std::fs::read_dir(dir.join("original").join(folder)).unwrap() {
                let entry = entry.unwrap();
                std::fs::copy(entry.path(), table.join(folder).join(entry.file_name())).unwrap();
            }
        }

        for (name, dataset) in [
            ("embedded", None),
            ("original", Some(original)),
            ("reopened", Some(reopened)),
        ] {
            let exec = filtered_read_exec_from_proto_v2(message.clone(), dataset, None, &state)
                .await
                .unwrap();
            let batches = collect(Arc::new(exec), ctx.task_ctx()).await.unwrap();
            let ids = batches
                .iter()
                .flat_map(|batch| batch["id"].as_primitive::<Int32Type>().values().to_vec())
                .collect::<Vec<_>>();
            assert_eq!(ids, [1, 2], "{name}");
        }
        for use_v2 in [false, true] {
            let error = if use_v2 {
                filtered_read_exec_from_proto_v2(
                    message.clone(),
                    Some(replacement.clone()),
                    None,
                    &state,
                )
                .await
                .unwrap_err()
            } else {
                filtered_read_exec_from_proto(
                    message.read.clone().unwrap(),
                    Some(replacement.clone()),
                    None,
                    &state,
                )
                .await
                .unwrap_err()
            };
            assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("supplied a dataset with a different manifest"),
                "{error}"
            );
        }
    }

    #[rstest]
    #[case::ordinary(vec![])]
    #[case::length(vec![(1, ListReadMode::Length)])]
    #[case::nonempty(vec![(2, ListReadMode::NonEmpty)])]
    #[case::mixed(vec![(1, ListReadMode::Length), (2, ListReadMode::NonEmpty)])]
    #[tokio::test]
    async fn test_options_roundtrip_list_structure(
        #[case] modes: Vec<(i32, ListReadMode)>,
        #[values(None, Some(4096))] batch_size_bytes: Option<u64>,
    ) {
        let mut dataset = make_test_dataset_with_file_reader_options().await;
        let defaults = Arc::make_mut(
            Arc::get_mut(&mut dataset)
                .unwrap()
                .table_state
                .file_reader_options
                .as_mut()
                .unwrap(),
        );
        defaults.batch_size_bytes = Some(8192);
        // A cached dataset's structural demand must never leak into another plan.
        defaults.decoder_config.list_structure =
            Arc::new([(99, ListReadMode::Length)].into_iter().collect());
        let modes = Arc::new(modes.into_iter().collect());
        let options = FilteredReadOptions::basic_full_read(&dataset).with_file_reader_options(
            FileReaderOptions {
                batch_size_bytes,
                decoder_config: DecoderConfig {
                    list_structure: Arc::clone(&modes),
                    ..Default::default()
                },
                ..Default::default()
            },
        );
        let state = SessionContext::new().state();
        let proto =
            fr_options_to_proto(&options, &Arc::new(dataset.schema().into()), &state).unwrap();
        let back = fr_options_from_proto(
            pb::FilteredReadOptionsProto::decode(proto.encode_to_vec().as_slice()).unwrap(),
            &dataset,
            &state,
        )
        .await
        .unwrap();
        let effective = back.file_reader_options.unwrap();
        assert_eq!(effective.decoder_config.list_structure, modes);
        assert_eq!(effective.batch_size_bytes, batch_size_bytes.or(Some(8192)));
        assert_eq!(effective.read_chunk_size, 1234);
        assert!(effective.decoder_config.validate_on_decode);
        assert_eq!(
            dataset
                .file_reader_options()
                .unwrap()
                .decoder_config
                .list_structure
                .as_ref(),
            &[(99, ListReadMode::Length)].into_iter().collect()
        );
    }

    #[rstest]
    #[case::unspecified(0)]
    #[case::unknown(99)]
    #[case::negative(-1)]
    #[tokio::test]
    async fn test_options_reject_invalid_list_structure_mode(#[case] mode: i32) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let options = FilteredReadOptions::basic_full_read(&dataset);
        let mut proto =
            fr_options_to_proto(&options, &Arc::new(dataset.schema().into()), &state).unwrap();
        proto.list_structure.insert(1, mode);
        let error = fr_options_from_proto(proto, &dataset, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains(&format!("invalid list_structure mode {mode} for field 1"))
        );
    }

    #[tokio::test]
    async fn test_options_roundtrip_with_filter() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();
        let filter_schema = Arc::new(prune_schema_for_substrait(&dataset.schema().into()));

        let filter_expr = datafusion_expr::col("x").gt(datafusion_expr::lit(5i32));
        let refine_expr = datafusion_expr::col("x").lt(datafusion_expr::lit(100i32));
        let projection = dataset
            .empty_projection()
            .union_column("x", OnMissing::Error)
            .unwrap()
            .with_row_id();
        let mut options = FilteredReadOptions::new(projection)
            .with_deleted_rows()
            .unwrap();
        options.full_filter = Some(filter_expr);
        options.refine_filter = Some(refine_expr);
        options.threading_mode = FilteredReadThreadingMode::MultiplePartitions(4);

        let proto = fr_options_to_proto(&options, &filter_schema, &state).unwrap();

        // Verify filter schema IPC was generated
        assert!(proto.filter_schema_ipc.is_some());
        assert!(proto.full_filter_substrait.is_some());
        assert!(proto.refine_filter_substrait.is_some());

        let back = fr_options_from_proto(proto, &dataset, &state)
            .await
            .unwrap();

        assert!(back.full_filter.is_some());
        assert!(back.refine_filter.is_some());
        assert!(back.with_deleted_rows);
        assert_eq!(options.threading_mode, back.threading_mode);
        assert_eq!(options.projection.field_ids, back.projection.field_ids);
        assert!(back.projection.with_row_id);
    }

    /// Proto decoding must enforce the same filter pairing as `with_filter`.
    #[tokio::test]
    async fn test_options_from_proto_reject_refine_without_full_filter() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();
        let filter_schema = Arc::new(prune_schema_for_substrait(&dataset.schema().into()));

        let projection = dataset
            .empty_projection()
            .union_column("x", OnMissing::Error)
            .unwrap();
        let mut options = FilteredReadOptions::new(projection);
        options.full_filter = Some(datafusion_expr::col("x").gt(datafusion_expr::lit(5i32)));
        options.refine_filter = Some(datafusion_expr::col("x").lt(datafusion_expr::lit(100i32)));

        let mut proto = fr_options_to_proto(&options, &filter_schema, &state).unwrap();
        proto.full_filter_substrait = None;

        let err = fr_options_from_proto(proto, &dataset, &state)
            .await
            .expect_err("a refine filter without a full filter is not a readable plan");
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("refine_filter"),
            "the error should name the field, got: {err}"
        );
    }

    #[tokio::test]
    async fn test_options_roundtrip_with_fragments() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();
        let filter_schema = Arc::new(prune_schema_for_substrait(&dataset.schema().into()));

        let frags = dataset.get_fragments();
        let first_frag = vec![frags[0].metadata().clone()];
        let options =
            FilteredReadOptions::basic_full_read(&dataset).with_fragments(Arc::new(first_frag));

        let mut proto = fr_options_to_proto(&options, &filter_schema, &state).unwrap();
        assert_eq!(proto.fragment_ids.len(), 1);
        // Planners released before `has_fragment_ids` leave it absent; a
        // non-empty list is still a selection.
        for has_fragment_ids in [Some(true), None] {
            proto.has_fragment_ids = has_fragment_ids;
            let back = fr_options_from_proto(proto.clone(), &dataset, &state)
                .await
                .unwrap();
            assert!(back.fragments.is_some());
            assert_eq!(back.fragments.as_ref().unwrap().len(), 1);
            assert_eq!(
                back.fragments.as_ref().unwrap()[0].id,
                options.fragments.as_ref().unwrap()[0].id
            );
        }
    }

    // Physical row counts distinguish fragments with the same ID.
    async fn make_test_dataset_with_stored_ids(stored_ids: &[u64]) -> Dataset {
        let fragments: Vec<_> = stored_ids
            .iter()
            .enumerate()
            .map(|(position, id)| {
                let mut fragment = Fragment::new(*id);
                fragment.physical_rows = Some(position);
                fragment
            })
            .collect();
        let mut dataset = (*make_test_dataset().await).clone();
        let mut manifest = dataset.manifest.as_ref().clone();
        manifest.fragments = Arc::new(fragments);
        let location = dataset.manifest_location().clone();
        dataset
            .table_state
            .set_manifest(&mut dataset.manifest, Arc::new(manifest), location);
        dataset
    }

    #[rstest]
    #[case::sorted(&[0, 1, 2, 5, 8])]
    #[case::unsorted(&[5, 0, 8, 2, 1])]
    #[case::sorted_repeated(&[0, 1, 2, 2, 5, 8])]
    // A binary search for 2 lands on the copy at position 3 of this list.
    #[case::unsorted_repeated(&[2, 0, 1, 2, 5, 8])]
    #[tokio::test]
    async fn fragments_from_proto_returns_first_stored_fragment_in_request_order(
        #[case] stored_ids: &[u64],
    ) {
        let dataset = make_test_dataset_with_stored_ids(stored_ids).await;
        let requested_ids = [8, 2, 5, 0, 2, 1];

        let resolved = fragments_from_proto(&requested_ids, &dataset)
            .await
            .unwrap();

        let first_stored = requested_ids
            .iter()
            .map(|id| {
                dataset
                    .manifest
                    .fragments
                    .iter()
                    .find(|f| f.id == *id)
                    .unwrap()
                    .clone()
            })
            .collect::<Vec<_>>();
        assert_eq!(resolved, first_stored);
    }

    #[tokio::test]
    async fn fragments_from_proto_preserves_wide_fragment_ids() {
        let id = u64::from(u32::MAX) + 1;
        let dataset = make_test_dataset_with_stored_ids(&[id]).await;
        let resolved = fragments_from_proto(&[id], &dataset).await.unwrap();
        assert_eq!(resolved, dataset.manifest.fragments.as_ref().clone());
    }

    #[rstest]
    #[case::sorted(&[0, 1, 2, 5, 8])]
    #[case::unsorted_repeated(&[2, 0, 1, 2, 5, 8])]
    #[tokio::test]
    async fn fragments_from_proto_rejects_missing_id(#[case] stored_ids: &[u64]) {
        let dataset = make_test_dataset_with_stored_ids(stored_ids).await;

        let err = fragments_from_proto(&[1, 3], &dataset).await.unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));

        assert!(
            err.to_string().contains("Fragment 3 not found"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_exec_to_proto_roundtrip() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();

        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_batch_size(32)
            .with_scan_range_before_filter(0..50)
            .unwrap();

        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();

        let proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();

        // Check table identifier
        let table = proto.table.as_ref().unwrap();
        assert_eq!(table.uri, dataset.uri());
        assert_eq!(table.version, dataset.manifest.version);
        assert!(table.serialized_manifest.is_none());

        // Roundtrip back
        let back = filtered_read_exec_from_proto(proto, Some(dataset.clone()), None, &state)
            .await
            .unwrap();

        assert_eq!(exec.options().batch_size, back.options().batch_size);
        assert_eq!(
            exec.options().scan_range_before_filter,
            back.options().scan_range_before_filter
        );
        assert_eq!(
            exec.options().projection.field_ids,
            back.options().projection.field_ids
        );
    }

    /// An explicit empty fragment selection reads nothing after decoding,
    /// instead of every fragment in the manifest.
    #[rstest]
    #[case::no_filter(None)]
    #[case::filter(Some("x > 10"))]
    #[tokio::test]
    async fn test_exec_roundtrip_keeps_empty_fragment_selection(#[case] filter: Option<&str>) {
        let dataset = make_test_dataset().await;
        let mut scanner = dataset.scan();
        scanner.with_fragments(vec![]);
        if let Some(filter) = filter {
            scanner.filter(filter).unwrap();
        }
        let plan = scanner.create_plan().await.unwrap();
        let read =
            crate::dataset::scanner::test_dataset::find_filtered_read(plan.as_ref()).unwrap();
        let ctx = SessionContext::new();
        let proto = filtered_read_exec_to_proto(read, &ctx.state())
            .await
            .unwrap();
        assert!(proto.plan.is_none());
        let decoded = filtered_read_exec_from_proto(
            pb::FilteredReadExecProto::decode(proto.encode_to_vec().as_slice()).unwrap(),
            Some(dataset.clone()),
            None,
            &ctx.state(),
        )
        .await
        .unwrap();
        let batches = collect(Arc::new(decoded), ctx.task_ctx()).await.unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 0);
    }

    /// The synchronous encoder produces what the async one does, with the
    /// caller's table identifier carried verbatim.
    #[tokio::test]
    async fn test_exec_to_proto_with_table_matches_async_encoding() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();

        let filter = datafusion_expr::col("x").gt(datafusion_expr::lit(10_i32));
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_filter(Some(filter.clone()), Some(filter))
            .unwrap()
            .with_scan_range_after_filter(5..30)
            .unwrap();
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();

        let from_async = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        let table = pb::TableIdentifier {
            uri: dataset.uri().to_string(),
            version: dataset.manifest.version,
            manifest_etag: dataset.manifest_location().e_tag.clone(),
            serialized_manifest: None,
            storage_options: [("region".to_string(), "test".to_string())].into(),
        };
        let from_sync =
            filtered_read_exec_to_proto_with_table(&exec, &state, table.clone()).unwrap();

        assert_eq!(from_sync.options, from_async.options);
        assert_eq!(from_sync.plan, from_async.plan);
        assert_eq!(from_sync.table, Some(table));

        let back = filtered_read_exec_from_proto(from_sync, Some(dataset.clone()), None, &state)
            .await
            .unwrap();
        assert_eq!(
            exec.options().scan_range_after_filter,
            back.options().scan_range_after_filter
        );
        assert_eq!(exec.options().full_filter, back.options().full_filter);
    }

    #[tokio::test]
    async fn test_preplanned_vector_read_coalesces_after_roundtrip() {
        let dataset = Arc::new(
            gen_batch()
                .col("i", array::step::<UInt32Type>())
                .col(
                    "vec",
                    array::cycle_vec(array::step::<Float32Type>(), Dimension::from(4)),
                )
                .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(16))
                .await
                .unwrap(),
        );
        let projection = dataset
            .empty_projection()
            .union_column("vec", OnMissing::Error)
            .unwrap()
            .with_row_id();
        let i = datafusion_expr::col("i");
        let predicate = i
            .clone()
            .eq(datafusion_expr::lit(2_u32))
            .or(i.eq(datafusion_expr::lit(7_u32)));
        let options = FilteredReadOptions::new(projection)
            .with_filter(None, Some(predicate))
            .unwrap()
            .with_fragments(dataset.fragments().clone());
        let read = FilteredReadExec::try_new(dataset.clone(), options, None)
            .unwrap()
            .with_plan(FilteredReadPlan {
                rows: RowAddrTreeMap::from_iter([2, 7]),
                filters: HashMap::new(),
                scan_range_after_filter: None,
            })
            .await
            .unwrap();
        let ctx = SessionContext::new();
        let proto = filtered_read_exec_to_proto(&read, &ctx.state())
            .await
            .unwrap();
        let decoded = Arc::new(
            filtered_read_exec_from_proto(
                pb::FilteredReadExecProto::decode(proto.encode_to_vec().as_slice()).unwrap(),
                Some(dataset),
                None,
                &ctx.state(),
            )
            .await
            .unwrap(),
        );
        let batches = collect(decoded.clone(), ctx.task_ctx()).await.unwrap();
        let batch = arrow_select::concat::concat_batches(&decoded.schema(), &batches).unwrap();
        assert_eq!(
            batch[lance_core::ROW_ID]
                .as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .as_ref(),
            &[2, 7]
        );
        assert!(batch.column_by_name(lance_core::ROW_ADDR).is_none());
        let metrics = decoded.metrics().unwrap();
        assert_eq!(metrics.sum_by_name("ranges_scanned").unwrap().as_usize(), 1);
        assert_eq!(metrics.sum_by_name("rows_scanned").unwrap().as_usize(), 6);
    }

    #[tokio::test]
    async fn test_exec_to_proto_rejects_fixed_size_list_filter() {
        let dataset = Arc::new(
            gen_batch()
                .col("before", array::step::<UInt32Type>())
                .col(
                    "vector",
                    array::cycle_vec(array::step::<Float32Type>(), Dimension::from(4))
                        .with_nulls(&[true, false]),
                )
                .col("after", array::step::<UInt32Type>())
                .into_ram_dataset(FragmentCount::from(2), FragmentRowCount::from(2))
                .await
                .unwrap(),
        );
        let mut options = FilteredReadOptions::basic_full_read(&dataset);
        let unsupported_expr = datafusion_expr::col("before")
            .gt(datafusion_expr::lit(0_u32))
            .and(datafusion_expr::col("vector").is_null())
            .and(datafusion_expr::col("after").lt(datafusion_expr::lit(10_u32)));
        options.full_filter = Some(unsupported_expr.clone());
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let state = SessionContext::new().state();

        let error = filtered_read_exec_to_proto(&exec, &state)
            .await
            .expect_err("FixedSizeList predicates must stay on another execution path");

        assert!(matches!(error, Error::NotSupported { .. }));
        assert!(
            error.to_string().contains("'vector' (FixedSizeList"),
            "unexpected error: {error}"
        );

        let mut rows = RowAddrTreeMap::new();
        rows.insert_fragment(0);
        let plan = FilteredReadPlan {
            rows,
            filters: HashMap::from([(0, Arc::new(unsupported_expr))]),
            scan_range_after_filter: None,
        };
        let exec = FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::basic_full_read(&dataset),
            None,
        )
        .unwrap()
        .with_plan(plan)
        .await
        .unwrap();

        let error = filtered_read_exec_to_proto(&exec, &state)
            .await
            .expect_err("precomputed FixedSizeList predicates must not use Substrait transport");
        assert!(matches!(error, Error::NotSupported { .. }));
    }

    #[tokio::test]
    async fn test_unplanned_physical_row_addr_prefilter_roundtrip() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();

        let rows = RowAddrTreeMap::from_iter(0..10);
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_physical_row_addr_prefilter(Arc::new(rows.clone()));
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        assert!(exec.plan().is_none());

        let proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        assert!(proto.plan.is_none());
        let serialized_rows = proto
            .options
            .as_ref()
            .unwrap()
            .physical_row_addr_allowlist
            .as_ref()
            .unwrap();
        assert!(serialized_rows.len() < 1024);

        let back = filtered_read_exec_from_proto(proto, Some(dataset), None, &state)
            .await
            .unwrap();
        assert_eq!(
            back.options().physical_row_addr_prefilter.as_deref(),
            Some(&rows)
        );
    }

    #[rstest::rstest]
    #[case::missing_fragment(42, 0, "not present")]
    #[case::invalid_offset(0, 1_000_000, "physical_row_count")]
    #[tokio::test]
    async fn test_physical_selection_decode_validation(
        #[case] fragment_id: u32,
        #[case] row_offset: u32,
        #[case] message: &str,
    ) {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let exec = FilteredReadExec::try_new(
            dataset.clone(),
            FilteredReadOptions::basic_full_read(&dataset),
            None,
        )
        .unwrap();
        let mut proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        let rows = RowAddrTreeMap::from_iter([u64::from(
            lance_core::utils::address::RowAddress::new_from_parts(fragment_id, row_offset),
        )]);
        let mut bytes = Vec::new();
        rows.serialize_into(&mut bytes).unwrap();
        proto.options.as_mut().unwrap().physical_row_addr_allowlist = Some(bytes);
        let error = filtered_read_exec_from_proto(proto, Some(dataset), None, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[tokio::test]
    async fn test_physical_selection_rejects_prefilter_range() {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let rows = Arc::new(RowAddrTreeMap::from_iter([0]));
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_physical_row_addr_prefilter(rows.clone());
        let error = options
            .clone()
            .with_scan_range_before_filter(0..1)
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be combined"));
        let reversed = FilteredReadOptions::basic_full_read(&dataset)
            .with_scan_range_before_filter(0..1)
            .unwrap()
            .with_physical_row_addr_prefilter(rows);
        let error = FilteredReadExec::try_new(dataset.clone(), reversed, None).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be combined"));
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        let mut proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        proto.options.as_mut().unwrap().scan_range_before_filter = Some(range_to_proto(&(0..1)));
        let error = filtered_read_exec_from_proto(proto, Some(dataset), None, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("cannot be combined"));
    }

    #[test]
    fn test_physical_selection_plan_compression() {
        let state = SessionContext::new().state();
        let plan = FilteredReadPlan {
            rows: RowAddrTreeMap::from_iter(0..1_000_000),
            filters: HashMap::new(),
            scan_range_after_filter: None,
        };
        let proto = plan_to_proto(&plan, &Arc::new(ArrowSchema::empty()), &state).unwrap();
        assert!(proto.row_addr_tree_map.len() < 1024);
        assert!(proto.row_addr_tree_map.len() * 10 < plan.rows.serialized_size());
        assert_eq!(
            RowAddrTreeMap::deserialize_from(Cursor::new(proto.row_addr_tree_map)).unwrap(),
            plan.rows
        );
    }

    /// A row-stream (take) exec serializes like any other: the input plan
    /// travels as the node's child through the plan codec, and decoding
    /// re-derives the row-stream selector from the child's schema
    #[tokio::test]
    async fn test_exec_to_proto_roundtrip_row_stream() {
        use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
        use lance_core::{ROW_ID, ROW_ID_FIELD};
        use lance_datafusion::exec::OneShotExec;

        fn keys_input() -> Arc<dyn ExecutionPlan> {
            let schema = Arc::new(ArrowSchema::new(vec![ROW_ID_FIELD.clone()]));
            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(arrow_array::UInt64Array::from(vec![3u64, 1, 4]))],
            )
            .unwrap();
            let stream = futures::stream::iter(vec![Ok(batch)]);
            Arc::new(OneShotExec::new(Box::pin(RecordBatchStreamAdapter::new(
                schema, stream,
            ))))
        }

        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();

        let options = FilteredReadOptions::basic_full_read(&dataset);
        let exec = FilteredReadExec::try_new(dataset.clone(), options, Some(keys_input())).unwrap();
        assert!(exec.row_stream_input().is_some());

        let proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();

        // The codec hands the decoded child back; the selector re-derives
        // from its schema
        let back =
            filtered_read_exec_from_proto(proto, Some(dataset.clone()), Some(keys_input()), &state)
                .await
                .unwrap();
        assert!(back.row_stream_input().is_some());
        assert_eq!(exec.schema(), back.schema());
        assert_eq!(
            exec.options().projection.field_ids,
            back.options().projection.field_ids
        );
        assert!(
            back.row_stream_input()
                .unwrap()
                .schema()
                .column_with_name(ROW_ID)
                .is_some()
        );
    }

    #[tokio::test]
    async fn test_plan_proto_roundtrip() {
        let dataset = make_test_dataset().await;
        let ctx = SessionContext::new();
        let state = ctx.state();

        let mut rows = RowAddrTreeMap::new();
        let mut bitmap0 = RoaringBitmap::new();
        bitmap0.insert_range(0..25);
        rows.insert_bitmap(0, bitmap0);
        let mut bitmap1 = RoaringBitmap::new();
        bitmap1.insert_range(0..30);
        rows.insert_bitmap(1, bitmap1);

        // Two fragments share the same Arc<Expr> — dedup should encode it once.
        let shared_filter = Arc::new(datafusion_expr::col("x").gt(datafusion_expr::lit(10i32)));
        let mut filters = HashMap::new();
        filters.insert(0u32, Arc::clone(&shared_filter));
        filters.insert(1u32, Arc::clone(&shared_filter));

        let plan = FilteredReadPlan {
            rows,
            filters,
            scan_range_after_filter: Some(5..20),
        };

        let filter_schema = Arc::new(prune_schema_for_substrait(&dataset.schema().into()));
        let proto = plan_to_proto(&plan, &filter_schema, &state).unwrap();

        // Verify dedup: 2 fragments but only 1 unique expression
        assert_eq!(proto.fragment_filter_ids.len(), 2);
        assert_eq!(
            proto.filter_expressions.len(),
            1,
            "shared Arc<Expr> should be deduplicated into a single expression"
        );

        let back = plan_from_proto(proto, &dataset, &state).await.unwrap();

        assert_eq!(plan.rows, back.rows);
        assert_eq!(plan.scan_range_after_filter, back.scan_range_after_filter);
        assert_eq!(back.filters.len(), 2);
        assert!(back.filters.contains_key(&0));
        assert!(back.filters.contains_key(&1));
        // After roundtrip, the decoded expressions should be shared via Arc too
        assert!(Arc::ptr_eq(&back.filters[&0], &back.filters[&1]));
    }

    /// A filter on row metadata columns encodes against those columns, and the
    /// decoded read returns the rows the original read returns.
    #[rstest]
    #[case::unplanned(false)]
    #[case::planned(true)]
    #[tokio::test]
    async fn test_exec_roundtrip_row_metadata_filter(#[case] planned: bool) {
        use crate::dataset::WriteParams;
        use datafusion_expr::{col, lit};
        use lance_datagen::{BatchCount, RowCount};

        let mut dataset = gen_batch()
            .col("x", array::step::<UInt32Type>())
            .into_ram_dataset_with_params(
                FragmentCount::from(2),
                FragmentRowCount::from(50),
                Some(WriteParams {
                    max_rows_per_file: 50,
                    enable_stable_row_ids: true,
                    ..Default::default()
                }),
            )
            .await
            .unwrap();
        let first_version = dataset.manifest.version;
        let appended = gen_batch()
            .col("x", array::step_custom::<UInt32Type>(1000, 1))
            .into_reader_rows(RowCount::from(10), BatchCount::from(1));
        dataset.append(appended, None).await.unwrap();
        let dataset = Arc::new(dataset);

        let filter = col(ROW_LAST_UPDATED_AT_VERSION)
            .gt(lit(first_version))
            .and(col(ROW_CREATED_AT_VERSION).gt(lit(first_version)))
            .or(col(ROW_ID).lt(lit(3_u64)));
        let projection = dataset
            .empty_projection()
            .union_column("x", OnMissing::Error)
            .unwrap()
            .with_row_created_at_version();
        let options = FilteredReadOptions::new(projection)
            .with_filter(None, Some(filter))
            .unwrap();
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        if planned {
            exec.get_or_create_plan(Arc::new(TaskContext::default()))
                .await
                .unwrap();
        }
        let state = SessionContext::new().state();
        let proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        let wire_schema = schema_from_bytes(
            proto
                .options
                .as_ref()
                .unwrap()
                .filter_schema_ipc
                .as_ref()
                .unwrap(),
        )
        .unwrap();
        let mut wire_columns: Vec<&str> = wire_schema
            .fields()
            .iter()
            .map(|field| field.name().as_str())
            .collect();
        assert_eq!(
            wire_columns.split_off(1),
            [ROW_ID, ROW_LAST_UPDATED_AT_VERSION, ROW_CREATED_AT_VERSION]
        );
        assert_eq!(proto.plan.is_some(), planned);

        let decoded = filtered_read_exec_from_proto(proto, Some(dataset.clone()), None, &state)
            .await
            .unwrap();
        let read = |exec: FilteredReadExec| async move {
            let batches = collect(Arc::new(exec), Arc::new(TaskContext::default()))
                .await
                .unwrap();
            let mut rows: Vec<(u32, u64)> = batches
                .iter()
                .flat_map(|batch| {
                    let x = batch["x"].as_primitive::<UInt32Type>().clone();
                    let created = batch[ROW_CREATED_AT_VERSION]
                        .as_primitive::<arrow_array::types::UInt64Type>()
                        .clone();
                    (0..batch.num_rows()).map(move |i| (x.value(i), created.value(i)))
                })
                .collect();
            rows.sort_unstable();
            rows
        };
        let expected: Vec<(u32, u64)> = (0..3)
            .map(|x| (x, first_version))
            .chain((1000..1010).map(|x| (x, dataset.manifest.version)))
            .collect();
        assert_eq!(read(exec).await, expected);
        assert_eq!(read(decoded).await, expected);
    }

    /// A planned read hands every fragment the same filter, so the encoded
    /// plan carries the filter once rather than once per fragment
    #[tokio::test]
    async fn test_planned_filter_encoded_once() {
        let dataset = make_test_dataset().await;
        let state = SessionContext::new().state();
        let filter = datafusion_expr::col("x").gt(datafusion_expr::lit(5u32));
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_filter(None, Some(filter))
            .unwrap();
        let exec = FilteredReadExec::try_new(dataset, options, None).unwrap();
        exec.get_or_create_plan(Arc::new(TaskContext::default()))
            .await
            .unwrap();

        let plan = filtered_read_exec_to_proto(&exec, &state)
            .await
            .unwrap()
            .plan
            .unwrap();
        assert_eq!(plan.fragment_filter_ids.len(), 2);
        assert_eq!(plan.filter_expressions.len(), 1);
    }

    #[tokio::test]
    async fn test_exec_to_proto_roundtrip_with_map_of_struct() {
        let value_fields = vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
        ];
        let value_type = DataType::Struct(value_fields.clone().into());
        let entries_field = Arc::new(Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", value_type, true),
                ]
                .into(),
            ),
            false,
        ));
        let item_fields = vec![Field::new("c", DataType::Int32, true)];
        let item_field = Arc::new(Field::new(
            "item",
            DataType::Struct(item_fields.clone().into()),
            true,
        ));
        let schema = Arc::new(ArrowSchema::new(vec![
            Field::new("m", DataType::Map(entries_field.clone(), false), true),
            Field::new("ls", DataType::List(item_field.clone()), true),
            Field::new("id", DataType::Int32, false),
        ]));

        let value_struct = StructArray::new(
            value_fields.into(),
            vec![
                Arc::new(Int32Array::from(vec![Some(10)])) as ArrayRef,
                Arc::new(StringArray::from(vec![Some("x")])) as ArrayRef,
            ],
            None,
        );
        let entries = StructArray::new(
            vec![
                Field::new("key", DataType::Utf8, false),
                Field::new("value", value_struct.data_type().clone(), true),
            ]
            .into(),
            vec![
                Arc::new(StringArray::from(vec!["k0"])) as ArrayRef,
                Arc::new(value_struct) as ArrayRef,
            ],
            None,
        );
        let map_array = MapArray::new(
            entries_field,
            OffsetBuffer::new(vec![0i32, 1, 1, 1].into()),
            entries,
            Some(NullBuffer::from(vec![true, true, false])),
            false,
        );
        let item_struct = StructArray::new(
            item_fields.into(),
            vec![Arc::new(Int32Array::from(vec![Some(100)])) as ArrayRef],
            None,
        );
        let list_array = ListArray::new(
            item_field,
            OffsetBuffer::new(vec![0i32, 1, 1, 1].into()),
            Arc::new(item_struct),
            Some(NullBuffer::from(vec![true, true, false])),
        );
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(map_array) as ArrayRef,
                Arc::new(list_array) as ArrayRef,
                Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef,
            ],
        )
        .unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let dataset = Arc::new(Dataset::write(reader, "memory://", None).await.unwrap());

        let state = SessionContext::new().state();
        let full_filter = datafusion_expr::col("id").eq(datafusion_expr::lit(2i32));
        let refine_filter = datafusion_expr::col("id").lt(datafusion_expr::lit(3i32));
        let options = FilteredReadOptions::basic_full_read(&dataset)
            .with_filter(Some(refine_filter), Some(full_filter))
            .unwrap();
        let exec = FilteredReadExec::try_new(dataset.clone(), options, None).unwrap();
        exec.get_or_create_plan(Arc::new(TaskContext::default()))
            .await
            .unwrap();

        let proto = filtered_read_exec_to_proto(&exec, &state).await.unwrap();
        assert!(proto.plan.is_some());
        let back = filtered_read_exec_from_proto(proto, Some(dataset), None, &state)
            .await
            .unwrap();
        let out_schema = back.schema();
        let batches = collect(Arc::new(back), Arc::new(TaskContext::default()))
            .await
            .unwrap();
        let result = arrow_select::concat::concat_batches(&out_schema, &batches).unwrap();
        assert_eq!(result.num_rows(), 1);
        assert_eq!(result["id"].as_primitive::<Int32Type>().values(), &[2]);
        assert!(result["m"].is_valid(0));
        assert_eq!(result["m"].as_map().value_length(0), 0);
    }
}
