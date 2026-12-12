// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Rewrite Blob v2 batches into the logical writer representation.
//!
//! The transformation is shared by scans, updates, merge-insert, managed
//! clones, and compaction. Nested structs and lists retain their own nulls and
//! offsets while Blob v2 leaves are converted from stored descriptors to the
//! payload representation accepted by writers.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::{LargeBinaryBuilder, PrimitiveBuilder, StringBuilder};
use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{
    Array, ArrayRef, GenericListArray, OffsetSizeTrait, RecordBatch, RecordBatchOptions,
    StructArray, UInt32Array, UInt64Array,
};
use arrow_buffer::{OffsetBuffer, ScalarBuffer};
use arrow_schema::{
    DataType as ArrowDataType, Field as ArrowField, Schema as ArrowSchema, SchemaRef,
};
use futures::future::BoxFuture;
use futures::{FutureExt, TryStreamExt};
use lance_arrow::{list::ListArrayExt, r#struct::StructArrayExt};
use lance_core::datatypes::{
    BLOB_V2_LOGICAL_FIELDS, BLOB_V2_LOGICAL_TYPE, BlobKind, BlobV2Layout, Field as LanceField,
    FieldId,
};
use lance_core::{Error, Result};

use super::locate::collect_blob_files_v1;
use super::managed::{TargetBaseMapping, preserve_managed_descriptors_with_reservation};
use super::{collect_blob_v2_descriptor_files, read_blob_files};
use crate::Table;
use crate::optimize::budget::ActiveBatchReservation;

/// Classification for one blob v2 row during rewrite.
///
/// - `Null`: NULL row.
/// - `External`: External blob referenced by URI.
/// - `DataBlob`: Inline/Packed/Dedicated blob stored in Lance files.
enum RowClass {
    Null,
    External,
    DataBlob,
}

/// Column views for the 5 fields in a blob v2 descriptor struct.
struct BlobV2Descriptor<'a> {
    kind_col: &'a arrow_array::UInt8Array,
    position_col: &'a arrow_array::UInt64Array,
    size_col: &'a arrow_array::UInt64Array,
    blob_uri_col: &'a arrow_array::StringArray,
    blob_id_col: &'a arrow_array::UInt32Array,
}

impl<'a> BlobV2Descriptor<'a> {
    /// Extract the 5 descriptor arrays from a blob v2 descriptor struct array.
    fn try_from_struct(struct_arr: &'a StructArray, column_name: &str) -> Result<Self> {
        if BlobV2Layout::classify(struct_arr.fields()) != Some(BlobV2Layout::Descriptor) {
            let actual = BlobV2Layout::classify(struct_arr.fields())
                .map(|layout| layout.to_string())
                .unwrap_or_else(|| format!("unrecognized ({:?})", struct_arr.fields()));
            return Err(Error::invalid_input(format!(
                "Blob v2 column '{column_name}' has {actual} layout; expected descriptor layout before conversion to logical"
            )));
        }
        let kind_col = struct_arr
            .column_by_name("kind")
            .ok_or_else(|| {
                Error::internal(format!(
                    "Blob v2 descriptor for column '{}' missing `kind` field",
                    column_name
                ))
            })?
            .as_primitive::<UInt8Type>();
        let position_col = struct_arr
            .column_by_name("position")
            .ok_or_else(|| {
                Error::internal(format!(
                    "Blob v2 descriptor for column '{}' missing `position` field",
                    column_name
                ))
            })?
            .as_primitive::<UInt64Type>();
        let size_col = struct_arr
            .column_by_name("size")
            .ok_or_else(|| {
                Error::internal(format!(
                    "Blob v2 descriptor for column '{}' missing `size` field",
                    column_name
                ))
            })?
            .as_primitive::<UInt64Type>();
        let blob_uri_col = struct_arr
            .column_by_name("blob_uri")
            .ok_or_else(|| {
                Error::internal(format!(
                    "Blob v2 descriptor for column '{}' missing `blob_uri` field",
                    column_name
                ))
            })?
            .as_string::<i32>();
        let blob_id_col = struct_arr
            .column_by_name("blob_id")
            .ok_or_else(|| {
                Error::internal(format!(
                    "Blob v2 descriptor for column '{}' missing `blob_id` field",
                    column_name
                ))
            })?
            .as_primitive::<UInt32Type>();
        Ok(Self {
            kind_col,
            position_col,
            size_col,
            blob_uri_col,
            blob_id_col,
        })
    }
}

/// Result of row classification for a blob v2 rewrite.
struct RowClassification {
    row_classes: Vec<RowClass>,
    data_blob_indices: Vec<usize>,
}

/// Classify each row of a blob v2 column as Null, External, or DataBlob.
fn classify_rows(
    struct_arr: &StructArray,
    descriptor: &BlobV2Descriptor<'_>,
    column_name: &str,
) -> Result<RowClassification> {
    let num_rows = struct_arr.len();
    let mut row_classes = Vec::with_capacity(num_rows);
    let mut data_blob_indices = Vec::with_capacity(num_rows);

    for i in 0..num_rows {
        if struct_arr.is_null(i) || descriptor.kind_col.is_null(i) {
            row_classes.push(RowClass::Null);
        } else {
            let kind = BlobKind::try_from(descriptor.kind_col.value(i)).map_err(|e| {
                Error::internal(format!(
                    "Blob v2 column '{}' has invalid kind at row {}: {e}",
                    column_name, i
                ))
            })?;
            if kind == BlobKind::External {
                row_classes.push(RowClass::External);
            } else {
                row_classes.push(RowClass::DataBlob);
                data_blob_indices.push(i);
            }
        }
    }

    Ok(RowClassification {
        row_classes,
        data_blob_indices,
    })
}

/// The URI of the object at `relative_path` under the base at `base_uri`, each
/// path segment escaped so characters such as `#` and `?` stay in the name.
fn external_blob_uri(base_uri: &str, relative_path: &str) -> Result<String> {
    let mut url = lance_io::storage::uri_to_url(base_uri)?;
    url.path_segments_mut()
        .map_err(|_| {
            Error::invalid_input(format!(
                "External blob base '{base_uri}' cannot hold an object path"
            ))
        })?
        .pop_if_empty()
        .extend(relative_path.split('/'));
    Ok(url.to_string())
}

/// Read the blobs that legacy descriptors in `array` select, as the binary column that
/// a writer takes for a legacy blob.
async fn legacy_blob_array(
    dataset: &Table,
    blob_field_id: FieldId,
    array: &StructArray,
    row_addrs: &[u64],
    batch_reservation: Option<&ActiveBatchReservation>,
) -> Result<ArrayRef> {
    let row_addrs = UInt64Array::from(row_addrs.to_vec());
    let files = collect_blob_files_v1(dataset.view(), blob_field_id, array, &row_addrs).await?;
    let bytes = usize::try_from(legacy_payload_bytes(array))
        .map_err(|_| Error::internal("Legacy blob batch does not fit in memory"))?;
    if let Some(reservation) = batch_reservation {
        reservation.grow_by(bytes as u64);
    }
    let mut payloads = read_blob_files(files.iter().map(Option::as_ref))
        .try_into_stream()
        .await?;
    let mut builder = LargeBinaryBuilder::with_capacity(array.len(), bytes);
    while let Some(payload) = payloads.try_next().await? {
        builder.append_option(payload.data);
    }
    Ok(Arc::new(builder.finish()))
}

fn legacy_payload_bytes(array: &StructArray) -> u64 {
    let sizes = array.column(1).as_primitive::<UInt64Type>();
    (0..array.len())
        .filter(|&row| array.is_valid(row) && sizes.is_valid(row))
        .fold(0, |bytes, row| sizes.value(row).saturating_add(bytes))
}

/// Convert a blob v2 descriptor into the logical writer representation.
///
/// Reads blob data lazily using row addresses to avoid materializing all blob
/// payloads in memory at once.
#[allow(clippy::too_many_arguments)]
async fn descriptor_to_logical_blob_array(
    dataset: &Table,
    blob_field_id: FieldId,
    struct_arr: &StructArray,
    descriptor: &BlobV2Descriptor<'_>,
    classification: &RowClassification,
    row_addrs: &[u64],
    field_name: &str,
    refuse_links: bool,
    batch_reservation: Option<&ActiveBatchReservation>,
) -> Result<StructArray> {
    if struct_arr.len() != row_addrs.len() {
        return Err(Error::internal(format!(
            "Blob v2 field '{}' row count {} did not match row address count {}",
            field_name,
            struct_arr.len(),
            row_addrs.len()
        )));
    }
    let mut classes = classification.row_classes.iter();
    if refuse_links && classes.any(|class| matches!(class, RowClass::External)) {
        return Err(Error::invalid_input(format!(
            "Cannot copy the external blobs of column '{field_name}': the dataset that is \
             written can have other storage options, so a link to the same URI could find \
             another object there"
        )));
    }

    let blob_files = if classification.data_blob_indices.is_empty() {
        Vec::new()
    } else {
        let indices = classification
            .data_blob_indices
            .iter()
            .map(|index| {
                u32::try_from(*index).map_err(|_| {
                    Error::internal(format!(
                        "Blob v2 row index {} in field '{}' does not fit in u32",
                        index, field_name
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let indices = UInt32Array::from(indices);
        let descriptions = arrow_select::take::take(struct_arr, &indices, None)?;
        let descriptions = descriptions.as_struct();
        let data_row_addrs = classification
            .data_blob_indices
            .iter()
            .map(|index| row_addrs[*index])
            .collect::<Vec<_>>();
        collect_blob_v2_descriptor_files(dataset, blob_field_id, descriptions, &data_row_addrs)
            .await?
    };
    let data_capacity =
        classification
            .data_blob_indices
            .iter()
            .try_fold(0usize, |data_capacity, row_idx| {
                if descriptor.size_col.is_null(*row_idx) {
                    return Err(Error::internal(format!(
                        "Non-null blob row {} in field '{}' is missing its size",
                        row_idx, field_name
                    )));
                }
                let size = usize::try_from(descriptor.size_col.value(*row_idx)).map_err(|_| {
                    Error::internal(format!(
                        "Blob size {} at row {} in field '{}' does not fit in usize",
                        descriptor.size_col.value(*row_idx),
                        row_idx,
                        field_name
                    ))
                })?;
                data_capacity.checked_add(size).ok_or_else(|| {
                    Error::internal(format!(
                        "Total blob size in field '{}' exceeds usize",
                        field_name
                    ))
                })
            })?;

    if let Some(reservation) = batch_reservation {
        reservation.grow_by(data_capacity as u64);
    }

    // One planned read for the batch coalesces neighbouring payloads and keeps
    // requests in flight, instead of a round trip per row. Consume it as a
    // stream so packed and dedicated payloads, which can be large, are copied
    // into the builder one at a time rather than all held at once.
    let mut payloads = read_blob_files(blob_files.iter().map(Option::as_ref))
        .try_into_stream()
        .await?;

    let num_rows = struct_arr.len();
    let mut data_builder = LargeBinaryBuilder::with_capacity(num_rows, data_capacity);
    let mut uri_builder = StringBuilder::with_capacity(num_rows, 0);
    let mut out_position_builder = PrimitiveBuilder::<UInt64Type>::with_capacity(num_rows);
    let mut out_size_builder = PrimitiveBuilder::<UInt64Type>::with_capacity(num_rows);

    #[allow(clippy::needless_range_loop)]
    for i in 0..num_rows {
        match classification.row_classes[i] {
            RowClass::Null => {
                data_builder.append_null();
                uri_builder.append_null();
                out_position_builder.append_null();
                out_size_builder.append_null();
            }
            RowClass::External => {
                data_builder.append_null();
                let base_id = descriptor.blob_id_col.value(i);
                let uri_val = descriptor.blob_uri_col.value(i);
                if base_id == 0 {
                    uri_builder.append_value(uri_val);
                } else {
                    let base = dataset.manifest().base_paths.get(&base_id).ok_or_else(|| {
                        Error::internal(format!(
                            "External blob in column '{}' references unknown base_id {}",
                            field_name, base_id
                        ))
                    })?;
                    uri_builder.append_value(external_blob_uri(&base.path, uri_val)?);
                }
                let position =
                    (!descriptor.position_col.is_null(i)).then(|| descriptor.position_col.value(i));
                let size = (!descriptor.size_col.is_null(i)).then(|| descriptor.size_col.value(i));
                if position == Some(0) && size == Some(0) {
                    // Stable descriptors use (0, 0) for the complete external object.
                    // Logical input represents the same value by omitting the range.
                    out_position_builder.append_null();
                    out_size_builder.append_null();
                } else {
                    out_position_builder.append_option(position);
                    out_size_builder.append_option(size);
                }
            }
            RowClass::DataBlob => {
                let data = payloads
                    .try_next()
                    .await?
                    .and_then(|payload| payload.data)
                    .ok_or_else(|| {
                        Error::internal(format!(
                            "Non-null blob row {} in field '{}' resolved to null",
                            i, field_name
                        ))
                    })?;
                data_builder.append_value(data.as_ref());
                uri_builder.append_null();
                out_position_builder.append_null();
                out_size_builder.append_null();
            }
        }
    }

    Ok(StructArray::try_new(
        BLOB_V2_LOGICAL_FIELDS.clone(),
        vec![
            Arc::new(data_builder.finish()),
            Arc::new(uri_builder.finish()),
            Arc::new(out_position_builder.finish()),
            Arc::new(out_size_builder.finish()),
        ],
        struct_arr.nulls().cloned(),
    )?)
}

fn transformed_arrow_field(field: &LanceField, data_type: ArrowDataType) -> Arc<ArrowField> {
    let arrow_field = ArrowField::from(field);
    arrow_field_with_data_type(&arrow_field, data_type)
}

fn arrow_field_with_data_type(field: &ArrowField, data_type: ArrowDataType) -> Arc<ArrowField> {
    Arc::new(
        ArrowField::new(field.name(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

/// Who reads the batches that a plan makes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RewriteTarget {
    /// This dataset, or one that shares its storage options.
    Same,
    /// Any dataset. Legacy blob descriptors become bytes.
    Other,
    /// As `Other`, but refuse External blobs.
    OtherWithoutLinks,
}

/// Whether `field` holds a blob of either kind.
fn has_blob(field: &LanceField) -> bool {
    field.is_blob() || field.is_blob_v2() || field.children.iter().any(has_blob)
}

pub fn field_contains_blob_v2(field: &LanceField) -> bool {
    field.is_blob_v2() || field.children.iter().any(field_contains_blob_v2)
}

#[derive(Clone)]
enum PayloadRewrite {
    Sidecars(Arc<super::SidecarRewrite>),
    Evacuate(Arc<super::evacuation::SlotRewrite>),
}

enum BlobV2FieldRewritePlan {
    Passthrough {
        output_field: Arc<ArrowField>,
    },
    Blob {
        rewrite: Option<PayloadRewrite>,
        refuse_links: bool,
        field_id: FieldId,
        field_name: String,
        output_field: Arc<ArrowField>,
    },
    /// Descriptors of a legacy blob, which become its bytes.
    LegacyBlob {
        field_id: FieldId,
        output_field: Arc<ArrowField>,
    },
    Struct {
        field_name: String,
        output_field: Arc<ArrowField>,
        children: Vec<Self>,
    },
    List {
        field_name: String,
        output_field: Arc<ArrowField>,
        child: Box<Self>,
    },
    LargeList {
        field_name: String,
        output_field: Arc<ArrowField>,
        child: Box<Self>,
    },
}

impl BlobV2FieldRewritePlan {
    fn passthrough(field: &ArrowField) -> Self {
        Self::Passthrough {
            output_field: Arc::new(field.clone()),
        }
    }

    fn try_new(
        field: &LanceField,
        input_field: &ArrowField,
        preserve_managed: bool,
        reject_prepared: bool,
        reader: RewriteTarget,
    ) -> Result<Self> {
        if !(field_contains_blob_v2(field) || reader != RewriteTarget::Same && has_blob(field)) {
            return Ok(Self::passthrough(input_field));
        }

        if field.is_blob() || field.is_blob_v2() {
            let field_id = field.id;
            if !field_id.is_schema() {
                return Err(Error::internal(format!(
                    "Blob field id {} for '{}' does not fit in u32",
                    field_id, field.name
                )));
            }
            if !field.is_blob_v2() {
                return Ok(match input_field.data_type() {
                    ArrowDataType::Struct(_) => Self::LegacyBlob {
                        field_id,
                        output_field: transformed_arrow_field(field, ArrowDataType::LargeBinary),
                    },
                    // The scan read the bytes already.
                    _ => Self::passthrough(input_field),
                });
            }
            let ArrowDataType::Struct(input_children) = input_field.data_type() else {
                // Legacy blob bytes: the writer converts them to Blob v2.
                if matches!(
                    input_field.data_type(),
                    ArrowDataType::Binary | ArrowDataType::LargeBinary
                ) {
                    return Ok(Self::passthrough(input_field));
                }
                return Err(Error::invalid_input(format!(
                    "Blob v2 field '{}' has non-struct input type {:?}",
                    field.name,
                    input_field.data_type()
                )));
            };
            let output_field = match BlobV2Layout::classify(input_children) {
                // Reject prepared inputs: source-specific base IDs cannot pass through un-remapped.
                Some(BlobV2Layout::Prepared) if reject_prepared => {
                    return Err(Error::invalid_input(format!(
                        "Blob v2 field '{}' has prepared input layout; cross-dataset adoption \
                         requires scanned descriptor layout so base IDs can be remapped to the \
                         target dataset",
                        field.name
                    )));
                }
                // The writer takes both as they are.
                Some(BlobV2Layout::Logical | BlobV2Layout::Prepared) => {
                    Arc::new(input_field.clone())
                }
                Some(BlobV2Layout::Descriptor) => {
                    let mut out = transformed_arrow_field(
                        field,
                        if preserve_managed {
                            lance_core::datatypes::BLOB_V2_PREPARED_TYPE.clone()
                        } else {
                            BLOB_V2_LOGICAL_TYPE.clone()
                        },
                    );
                    if reject_prepared {
                        let mut metadata = out.metadata().clone();
                        metadata.insert(
                            super::managed::ADOPTED_PRIMARY_BASE_META_KEY.to_string(),
                            "true".to_string(),
                        );
                        out = Arc::new(out.as_ref().clone().with_metadata(metadata));
                    }
                    out
                }
                Some(actual) => {
                    return Err(Error::invalid_input(format!(
                        "Blob v2 field '{}' has {actual} input layout; expected logical, prepared or descriptor layout during rewrite",
                        field.name
                    )));
                }
                None => {
                    return Err(Error::invalid_input(format!(
                        "Blob v2 field '{}' has unrecognized input layout {:?}; expected logical, prepared or descriptor layout during rewrite",
                        field.name, input_children
                    )));
                }
            };
            return Ok(Self::Blob {
                rewrite: None,
                refuse_links: reader == RewriteTarget::OtherWithoutLinks,
                field_id,
                field_name: field.name.clone(),
                output_field,
            });
        }

        match (field.data_type(), input_field.data_type()) {
            (ArrowDataType::Struct(_), ArrowDataType::Struct(input_children)) => {
                if field.children.len() != input_children.len() {
                    return Err(Error::internal(format!(
                        "Struct field '{}' expected {} children in blob rewrite plan, got {}",
                        field.name,
                        field.children.len(),
                        input_children.len()
                    )));
                }
                // Child arrays arrive in input order, while Blob field IDs belong to the dataset.
                let mut dataset_children: HashMap<_, _> = field
                    .children
                    .iter()
                    .map(|child| (child.name.as_str(), child))
                    .collect();
                let mut children = Vec::with_capacity(input_children.len());
                for input_child in input_children {
                    let name = input_child.name().as_str();
                    let child = dataset_children.remove(name).ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Struct field '{}' has an unknown or repeated input child '{name}'",
                            field.name
                        ))
                    })?;
                    children.push(Self::try_new(
                        child,
                        input_child,
                        preserve_managed,
                        reject_prepared,
                        reader,
                    )?);
                }
                let output_children = children
                    .iter()
                    .map(|child| child.output_field().clone())
                    .collect::<Vec<_>>();
                Ok(Self::Struct {
                    field_name: field.name.clone(),
                    output_field: arrow_field_with_data_type(
                        input_field,
                        ArrowDataType::Struct(output_children.into()),
                    ),
                    children,
                })
            }
            (ArrowDataType::List(_), ArrowDataType::List(input_child)) => {
                let child = field.children.first().ok_or_else(|| {
                    Error::internal(format!(
                        "List field '{}' is missing its child in blob rewrite plan",
                        field.name
                    ))
                })?;
                let child = Box::new(Self::try_new(
                    child,
                    input_child,
                    preserve_managed,
                    reject_prepared,
                    reader,
                )?);
                Ok(Self::List {
                    field_name: field.name.clone(),
                    output_field: arrow_field_with_data_type(
                        input_field,
                        ArrowDataType::List(child.output_field().clone()),
                    ),
                    child,
                })
            }
            (ArrowDataType::LargeList(_), ArrowDataType::LargeList(input_child)) => {
                let child = field.children.first().ok_or_else(|| {
                    Error::internal(format!(
                        "Large list field '{}' is missing its child in blob rewrite plan",
                        field.name
                    ))
                })?;
                let child = Box::new(Self::try_new(
                    child,
                    input_child,
                    preserve_managed,
                    reject_prepared,
                    reader,
                )?);
                Ok(Self::LargeList {
                    field_name: field.name.clone(),
                    output_field: arrow_field_with_data_type(
                        input_field,
                        ArrowDataType::LargeList(child.output_field().clone()),
                    ),
                    child,
                })
            }
            // Legacy blobs are not stored as descriptors in a Map or FixedSizeList.
            _ if !field_contains_blob_v2(field) => Ok(Self::passthrough(input_field)),
            (logical_type, input_type) => Err(Error::invalid_input(format!(
                "Field '{}' contains blob v2 descendants but logical type {:?} and input type {:?} do not form a supported rewrite container",
                field.name, logical_type, input_type
            ))),
        }
    }

    /// Payload bytes that [`Self::transform`] reads for the descriptors in `array`.
    fn payload_bytes(&self, array: &ArrayRef) -> Result<u64> {
        match self {
            Self::Passthrough { .. } => Ok(0),
            Self::LegacyBlob { .. } => Ok(legacy_payload_bytes(array.as_struct())),
            Self::Blob { field_name, .. } => {
                let array = array.as_struct();
                if BlobV2Layout::classify(array.fields()) != Some(BlobV2Layout::Descriptor) {
                    return Ok(0);
                }
                let blobs = BlobV2Descriptor::try_from_struct(array, field_name)?;
                Ok((0..array.len())
                    .filter(|&row| {
                        array.is_valid(row) && blobs.kind_col.value(row) != BlobKind::External as u8
                    })
                    .fold(0, |bytes, row| {
                        blobs.size_col.value(row).saturating_add(bytes)
                    }))
            }
            Self::Struct { children, .. } => {
                let array = array.as_struct();
                children
                    .iter()
                    .zip(array.columns())
                    .try_fold(0_u64, |bytes, (child, array)| {
                        Ok(bytes.saturating_add(child.payload_bytes(array)?))
                    })
            }
            Self::List { child, .. } => child.payload_bytes(&list_items(array.as_list::<i32>())),
            Self::LargeList { child, .. } => {
                child.payload_bytes(&list_items(array.as_list::<i64>()))
            }
        }
    }

    fn output_field(&self) -> &Arc<ArrowField> {
        match self {
            Self::Passthrough { output_field }
            | Self::Blob { output_field, .. }
            | Self::LegacyBlob { output_field, .. }
            | Self::Struct { output_field, .. }
            | Self::List { output_field, .. }
            | Self::LargeList { output_field, .. } => output_field,
        }
    }

    fn transform<'a>(
        &'a self,
        dataset: &'a Table,
        array: ArrayRef,
        row_addrs: Arc<[u64]>,
        batch_reservation: Option<&'a ActiveBatchReservation>,
        target_mapping: Option<&'a TargetBaseMapping>,
    ) -> BoxFuture<'a, Result<ArrayRef>> {
        async move {
            match self {
                Self::Passthrough { .. } => Ok(array),
                Self::LegacyBlob { field_id, .. } => {
                    legacy_blob_array(
                        dataset,
                        *field_id,
                        array.as_struct(),
                        &row_addrs,
                        batch_reservation,
                    )
                    .await
                }
                Self::Blob {
                    rewrite,
                    refuse_links,
                    field_id,
                    field_name,
                    output_field,
                } => {
                    let struct_arr = array.as_struct();
                    match BlobV2Layout::classify(struct_arr.fields()) {
                        Some(BlobV2Layout::Prepared) if target_mapping.is_some() => {
                            Err(Error::invalid_input(format!(
                                "Blob v2 field '{}' has prepared input layout; cross-dataset \
                                 adoption requires scanned descriptor layout",
                                field_name
                            )))
                        }
                        Some(BlobV2Layout::Logical | BlobV2Layout::Prepared) => Ok(array),
                        Some(BlobV2Layout::Descriptor) => {
                            if matches!(output_field.data_type(), ArrowDataType::Struct(fields) if BlobV2Layout::classify(fields) == Some(BlobV2Layout::Prepared)) {
                                if let Some(PayloadRewrite::Sidecars(sidecars)) = rewrite {
                                    return sidecars
                                        .prepare(
                                            dataset,
                                            *field_id,
                                            struct_arr,
                                            &row_addrs,
                                            output_field,
                                            batch_reservation,
                                        )
                                        .await;
                                }
                                return preserve_managed_descriptors_with_reservation(
                                    dataset,
                                    *field_id,
                                    struct_arr,
                                    &row_addrs,
                                    output_field,
                                    None,
                                    batch_reservation,
                                    target_mapping,
                                    match rewrite {
                                        Some(PayloadRewrite::Evacuate(slots)) => {
                                            Some(slots.as_ref())
                                        }
                                        _ => None,
                                    },
                                )
                                .await;
                            }
                            let descriptor =
                                BlobV2Descriptor::try_from_struct(struct_arr, field_name)?;
                            let classification =
                                classify_rows(struct_arr, &descriptor, field_name)?;
                            let logical = descriptor_to_logical_blob_array(
                                dataset,
                                *field_id,
                                struct_arr,
                                &descriptor,
                                &classification,
                                row_addrs.as_ref(),
                                field_name,
                                *refuse_links,
                                batch_reservation,
                            )
                            .await?;
                            Ok(Arc::new(logical) as ArrayRef)
                        }
                        Some(actual) => Err(Error::invalid_input(format!(
                            "Blob v2 field '{}' has {actual} layout; expected logical, prepared or descriptor layout during rewrite",
                            field_name
                        ))),
                        None => Err(Error::invalid_input(format!(
                            "Blob v2 field '{}' has unrecognized layout {:?}; expected logical, prepared or descriptor layout during rewrite",
                            field_name,
                            struct_arr.fields()
                        ))),
                    }
                }
                Self::Struct {
                    field_name,
                    output_field,
                    children,
                } => {
                    let struct_arr = array.as_struct().normalize_slicing()?;
                    let parent_nulls = struct_arr.nulls().cloned();
                    let struct_arr = struct_arr.pushdown_nulls()?;
                    if children.len() != struct_arr.num_columns() {
                        return Err(Error::internal(format!(
                            "Struct field '{}' expected {} children during blob rewrite, got {}",
                            field_name,
                            children.len(),
                            struct_arr.num_columns()
                        )));
                    }
                    let mut child_arrays = Vec::with_capacity(children.len());
                    for (child, child_array) in children.iter().zip(struct_arr.columns()) {
                        child_arrays.push(
                            child
                                .transform(
                                    dataset,
                                    child_array.clone(),
                                    row_addrs.clone(),
                                    batch_reservation,
                                    target_mapping,
                                )
                                .await?,
                        );
                    }
                    let ArrowDataType::Struct(output_fields) = output_field.data_type() else {
                        return Err(Error::internal(format!(
                            "Struct field '{}' rewrite plan has non-struct output type {:?}",
                            field_name,
                            output_field.data_type()
                        )));
                    };
                    Ok(Arc::new(StructArray::try_new(
                        output_fields.clone(),
                        child_arrays,
                        parent_nulls,
                    )?) as ArrayRef)
                }
                Self::List {
                    field_name, child, ..
                } => {
                    transform_blob_v2_list_array::<i32>(
                        dataset,
                        field_name,
                        child,
                        array.as_list::<i32>(),
                        row_addrs,
                        batch_reservation,
                        target_mapping,
                    )
                    .await
                }
                Self::LargeList {
                    field_name, child, ..
                } => {
                    transform_blob_v2_list_array::<i64>(
                        dataset,
                        field_name,
                        child,
                        array.as_list::<i64>(),
                        row_addrs,
                        batch_reservation,
                        target_mapping,
                    )
                    .await
                }
            }
        }
        .boxed()
    }
}

#[allow(clippy::too_many_arguments)]
async fn transform_blob_v2_list_array<O: OffsetSizeTrait>(
    dataset: &Table,
    field_name: &str,
    child: &BlobV2FieldRewritePlan,
    list_array: &GenericListArray<O>,
    row_addrs: Arc<[u64]>,
    batch_reservation: Option<&ActiveBatchReservation>,
    target_mapping: Option<&TargetBaseMapping>,
) -> Result<ArrayRef> {
    let list_array = if list_array.null_count() > 0 {
        list_array.filter_garbage_nulls()
    } else {
        list_array.clone()
    };
    let offsets = list_array.value_offsets();
    let values_start = offsets[0].as_usize();
    let values_end = offsets[list_array.len()].as_usize();
    if values_end < values_start {
        return Err(Error::internal(format!(
            "List field '{}' has invalid offsets during blob rewrite",
            field_name
        )));
    }

    let values_len = values_end - values_start;
    let mut normalized_offsets = Vec::with_capacity(list_array.len() + 1);
    normalized_offsets.push(O::usize_as(0));
    let mut child_row_addrs = Vec::with_capacity(values_len);
    for row_idx in 0..list_array.len() {
        let start = offsets[row_idx].as_usize();
        let end = offsets[row_idx + 1].as_usize();
        if end < start {
            return Err(Error::internal(format!(
                "List field '{}' has decreasing offsets during blob rewrite",
                field_name
            )));
        }
        let row_addr = row_addrs.get(row_idx).copied().ok_or_else(|| {
            Error::internal(format!(
                "List field '{}' row address count {} did not match row count {}",
                field_name,
                row_addrs.len(),
                list_array.len()
            ))
        })?;
        child_row_addrs.extend(std::iter::repeat_n(row_addr, end - start));
        normalized_offsets.push(O::usize_as(end - values_start));
    }

    let values = list_array.values().slice(values_start, values_len);
    let values = child
        .transform(
            dataset,
            values,
            Arc::<[u64]>::from(child_row_addrs),
            batch_reservation,
            target_mapping,
        )
        .await?;
    let list_array = GenericListArray::<O>::try_new(
        child.output_field().clone(),
        OffsetBuffer::new(ScalarBuffer::from(normalized_offsets)),
        values,
        list_array.nulls().cloned(),
    )?;
    Ok(Arc::new(list_array))
}

/// The items of the lists in `array`, without those a slice left out.
fn list_items<O: OffsetSizeTrait>(array: &GenericListArray<O>) -> ArrayRef {
    let offsets = array.value_offsets();
    let (start, end) = (offsets[0].as_usize(), offsets[array.len()].as_usize());
    array.values().slice(start, end - start)
}

/// Reusable Blob v2 rewrite plan for compaction and cross-dataset managed blob adoption.
pub struct BlobV2BatchRewritePlan {
    row_addr_idx: usize,
    columns: Vec<(usize, BlobV2FieldRewritePlan)>,
    output_schema: SchemaRef,
    batch_reservation: Option<ActiveBatchReservation>,
    target_mapping: Option<TargetBaseMapping>,
}

impl BlobV2BatchRewritePlan {
    /// Build a plan from the dataset schema and scanned batch schema.
    ///
    /// Input must include `_rowaddr`. Structs containing Blob v2 fields must
    /// include all children. Children are matched by name and retain their input order.
    /// Scan legacy blobs as binary and Blob v2 as descriptors.
    /// `keep_row_addr` retains `_rowaddr` in the output.
    ///
    /// `preserve_managed` keeps payload references instead of materializing bytes.
    /// It requires Managed blobs and a V2_2+ writer. Write output to the same
    /// dataset's primary storage.
    pub fn try_new(
        schema: &lance_core::datatypes::Schema,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
        preserve_managed: bool,
    ) -> Result<Self> {
        Self::try_new_impl(
            schema,
            input_schema,
            keep_row_addr,
            preserve_managed,
            false,
            RewriteTarget::Same,
        )
    }

    /// Build a plan whose output another dataset can be written from.
    ///
    /// The input is as for [`Self::try_new`], but scan legacy blobs as descriptors as
    /// well. They become binary columns that keep their legacy blob metadata.
    ///
    /// With `refuse_links`, [`Self::transform_batch`] fails for the descriptor of an External
    /// blob: another dataset could find another object under the same URI.
    pub fn try_new_for_copy(
        schema: &lance_core::datatypes::Schema,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
        refuse_links: bool,
    ) -> Result<Self> {
        let reader = if refuse_links {
            RewriteTarget::OtherWithoutLinks
        } else {
            RewriteTarget::Other
        };
        Self::try_new_impl(schema, input_schema, keep_row_addr, false, false, reader)
    }

    fn try_new_impl(
        schema: &lance_core::datatypes::Schema,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
        preserve_managed: bool,
        reject_prepared: bool,
        reader: RewriteTarget,
    ) -> Result<Self> {
        let row_addr_idx = input_schema
            .column_with_name(lance_core::ROW_ADDR)
            .ok_or_else(|| {
                Error::internal(format!(
                    "_rowaddr column missing from batch for blob v2 rewrite, columns: {:?}",
                    input_schema
                        .fields()
                        .iter()
                        .map(|f| f.name())
                        .collect::<Vec<_>>()
                ))
            })?
            .0;
        let mut columns = Vec::with_capacity(input_schema.fields().len());
        let mut output_fields = Vec::with_capacity(input_schema.fields().len());
        for (column_idx, input_field) in input_schema.fields().iter().enumerate() {
            if input_field.name() == lance_core::ROW_ADDR && !keep_row_addr {
                continue;
            }
            // Not `Schema::field`: a projection can name a column `meta.blob`.
            let field = schema.fields.iter().find(|f| &f.name == input_field.name());
            let field_plan = if let Some(field) = field {
                BlobV2FieldRewritePlan::try_new(
                    field,
                    input_field,
                    preserve_managed,
                    reject_prepared,
                    reader,
                )?
            } else {
                BlobV2FieldRewritePlan::passthrough(input_field)
            };
            output_fields.push(field_plan.output_field().as_ref().clone());
            columns.push((column_idx, field_plan));
        }

        Ok(Self {
            row_addr_idx,
            columns,
            output_schema: Arc::new(ArrowSchema::new_with_metadata(
                output_fields,
                input_schema.metadata().clone(),
            )),
            batch_reservation: None,
            target_mapping: None,
        })
    }

    /// Build a plan converting scanned descriptor batches (with `_rowaddr`) from `source`
    /// into writer-prepared batches for `target`, rebinding matching managed bases zero-copy.
    pub fn try_new_for_target(
        source: &Table,
        target: &Table,
        input_schema: &ArrowSchema,
        keep_row_addr: bool,
    ) -> Result<Self> {
        let mut plan = Self::try_new_impl(
            source.schema(),
            input_schema,
            keep_row_addr,
            true,
            true,
            RewriteTarget::Same,
        )?;
        plan.target_mapping = Some(TargetBaseMapping::new(source, target)?);
        Ok(plan)
    }

    pub(crate) fn with_batch_reservation(mut self, reservation: ActiveBatchReservation) -> Self {
        self.batch_reservation = Some(reservation);
        self
    }

    /// Build the prepared rewrite used by ordinary sidecar compaction.
    #[doc(hidden)]
    pub fn with_sidecar_rewrite(self, sidecars: Arc<super::SidecarRewrite>) -> Self {
        self.with_rewrite(PayloadRewrite::Sidecars(sidecars))
    }

    pub(super) fn with_evacuation(self, slots: super::evacuation::SlotRewrite) -> Self {
        self.with_rewrite(PayloadRewrite::Evacuate(Arc::new(slots)))
    }

    fn with_rewrite(mut self, rewrite: PayloadRewrite) -> Self {
        fn configure(plan: &mut BlobV2FieldRewritePlan, rewrite: &PayloadRewrite) {
            match plan {
                BlobV2FieldRewritePlan::Blob {
                    rewrite: context, ..
                } => *context = Some(rewrite.clone()),
                BlobV2FieldRewritePlan::Struct { children, .. } => {
                    for child in children {
                        configure(child, rewrite);
                    }
                }
                BlobV2FieldRewritePlan::List { child, .. }
                | BlobV2FieldRewritePlan::LargeList { child, .. } => configure(child, rewrite),
                BlobV2FieldRewritePlan::Passthrough { .. }
                | BlobV2FieldRewritePlan::LegacyBlob { .. } => {}
            }
        }
        for (_, column) in &mut self.columns {
            configure(column, &rewrite);
        }
        self
    }

    /// Schema of rewritten batches, for opening the destination writer.
    pub fn output_schema(&self) -> &SchemaRef {
        &self.output_schema
    }

    /// Split a scanned batch, without copying it, so that [`Self::transform_batch`] reads
    /// at most `max_bytes` of payloads for each part. A part has at least one row.
    pub fn split_by_payload(&self, batch: RecordBatch, max_bytes: u64) -> Result<Vec<RecordBatch>> {
        let mut parts = Vec::new();
        let mut pending = vec![batch];
        while let Some(batch) = pending.pop() {
            let bytes = self
                .columns
                .iter()
                .try_fold(0_u64, |bytes, (index, plan)| {
                    Ok::<_, Error>(bytes.saturating_add(plan.payload_bytes(batch.column(*index))?))
                })?;
            let rows = batch.num_rows();
            if bytes <= max_bytes || rows <= 1 {
                parts.push(batch);
                continue;
            }
            // Last in, first out: the first half comes next.
            pending.push(batch.slice(rows / 2, rows - rows / 2));
            pending.push(batch.slice(0, rows / 2));
        }
        Ok(parts)
    }

    /// Rewrite a batch using Blob payloads from `dataset`.
    ///
    /// `batch` must match the planned schema and contain valid, non-null `UInt64`
    /// row addresses from this dataset snapshot. These preconditions are not
    /// validated. Keep the snapshot alive until the output is committed.
    ///
    /// May read from storage. Batches can be transformed concurrently.
    pub async fn transform_batch(
        &self,
        dataset: &Table,
        batch: RecordBatch,
    ) -> Result<RecordBatch> {
        let row_addrs: Arc<[u64]> = batch
            .column(self.row_addr_idx)
            .as_primitive::<UInt64Type>()
            .values()
            .iter()
            .copied()
            .collect::<Vec<_>>()
            .into();
        let mut output_columns = Vec::with_capacity(self.columns.len());
        for (column_idx, field_plan) in &self.columns {
            output_columns.push(
                field_plan
                    .transform(
                        dataset,
                        batch.column(*column_idx).clone(),
                        row_addrs.clone(),
                        self.batch_reservation.as_ref(),
                        self.target_mapping.as_ref(),
                    )
                    .await?,
            );
        }
        // The row count keeps a batch with no output columns (an update that
        // assigns every column) the size of its input.
        Ok(RecordBatch::try_new_with_options(
            self.output_schema.clone(),
            output_columns,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?)
    }
}

pub async fn transform_blob_v2_batch(
    dataset: &Table,
    schema: &lance_core::datatypes::Schema,
    batch: RecordBatch,
    keep_row_addr: bool,
) -> Result<RecordBatch> {
    let plan =
        BlobV2BatchRewritePlan::try_new(schema, batch.schema().as_ref(), keep_row_addr, false)?;
    plan.transform_batch(dataset, batch).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{ListArray, StringArray, UInt8Array, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};
    use lance_core::datatypes::BLOB_V2_DESC_FIELDS;

    #[rstest::rstest]
    #[case::unassigned(-1)]
    #[case::tombstone(-2)]
    #[case::row_id(-3)]
    #[case::unknown_reserved(-6)]
    #[case::minimum(i32::MIN)]
    fn test_blob_v2_rewrite_plan_rejects_negative_field_ids(#[case] raw_id: i32) {
        let blob = crate::blob::blob_field("blob", true);
        let mut schema =
            lance_core::datatypes::Schema::try_from(&Schema::new(vec![blob.clone()])).unwrap();
        schema.fields[0].id = FieldId::from(raw_id);
        let input = Schema::new(vec![blob, lance_core::ROW_ADDR_FIELD.clone()]);
        let error = BlobV2BatchRewritePlan::try_new(&schema, &input, false, false)
            .err()
            .expect("negative blob field IDs must be rejected");
        assert!(matches!(error, Error::Internal { .. }));
        assert!(error.to_string().contains(&format!(
            "Blob field id {raw_id} for 'blob' does not fit in u32"
        )));
    }

    #[test]
    fn test_blob_v2_rewrite_plan_skips_non_blob_list_subtree() {
        let items_field = Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        );
        let info_field = Field::new(
            "info",
            DataType::Struct(
                vec![
                    Arc::new(items_field),
                    Arc::new(crate::blob::blob_field("blob", true)),
                ]
                .into(),
            ),
            true,
        );
        let logical_arrow_schema = Schema::new(vec![info_field]);
        let logical_schema =
            lance_core::datatypes::Schema::try_from(&logical_arrow_schema).unwrap();
        let mut input_schema = logical_schema.clone();
        input_schema.fields[0].unload_blobs_recursive();
        let input_field = Field::from(&input_schema.fields[0]);

        let plan = BlobV2FieldRewritePlan::try_new(
            &logical_schema.fields[0],
            &input_field,
            false,
            false,
            RewriteTarget::Same,
        )
        .unwrap();
        let BlobV2FieldRewritePlan::Struct { children, .. } = &plan else {
            panic!("nested blob field should produce a struct rewrite plan");
        };
        assert!(matches!(
            children[0],
            BlobV2FieldRewritePlan::Passthrough { .. }
        ));
        assert!(matches!(children[1], BlobV2FieldRewritePlan::Blob { .. }));

        let DataType::Struct(output_children) = plan.output_field().data_type() else {
            panic!("nested blob rewrite plan should declare a struct output");
        };
        let DataType::Struct(input_children) = input_field.data_type() else {
            panic!("nested blob input should be a struct");
        };
        assert_eq!(output_children[0], input_children[0]);
        let DataType::Struct(blob_children) = output_children[1].data_type() else {
            panic!("blob rewrite plan should declare a struct blob output");
        };
        assert_eq!(
            BlobV2Layout::classify(blob_children),
            Some(BlobV2Layout::Logical)
        );
    }

    #[test]
    fn test_split_by_payload_counts_nested_blobs() {
        // An External blob costs nothing: its payload is not read.
        let sizes = [4_u64, 4, 100, 1000, 0, 8];
        let external = 3;
        let kinds = (0..sizes.len()).map(|row| match row {
            _ if row == external => BlobKind::External as u8,
            _ => BlobKind::Inline as u8,
        });
        let rows = sizes.len();
        let descriptors: ArrayRef = Arc::new(StructArray::new(
            BLOB_V2_DESC_FIELDS.clone(),
            vec![
                Arc::new(UInt8Array::from_iter_values(kinds)) as ArrayRef,
                Arc::new(UInt64Array::from(vec![0; rows])),
                Arc::new(UInt64Array::from(sizes.to_vec())),
                Arc::new(UInt32Array::from(vec![0; rows])),
                Arc::new(StringArray::from(vec![""; rows])),
            ],
            None,
        ));
        let blob = crate::blob::blob_field("item", true);
        let logical = Schema::new(vec![Field::new(
            "blobs",
            DataType::List(Arc::new(blob.clone())),
            true,
        )]);
        let schema = lance_core::datatypes::Schema::try_from(&logical).unwrap();
        let item = Arc::new(blob.with_data_type(descriptors.data_type().clone()));
        // Rows of 2, 1, 1, 0 and 2 blobs: 8, 100, 0, 0 and 8 bytes.
        let lists = ListArray::new(
            item,
            OffsetBuffer::from_lengths([2, 1, 1, 0, 2]),
            descriptors,
            None,
        );
        let input = Arc::new(Schema::new(vec![
            Field::new("blobs", lists.data_type().clone(), true),
            Field::new(lance_core::ROW_ADDR, DataType::UInt64, true),
        ]));
        let addresses = Arc::new(UInt64Array::from_iter_values(0..5));
        let batch = RecordBatch::try_new(input.clone(), vec![Arc::new(lists), addresses]).unwrap();
        let plan = BlobV2BatchRewritePlan::try_new(&schema, &input, false, false).unwrap();

        for (max_bytes, expected) in [
            (116, vec![5]),
            (100, vec![1, 1, 3]),
            // One row can hold more than the limit.
            (1, vec![1, 1, 1, 1, 1]),
        ] {
            let parts = plan.split_by_payload(batch.clone(), max_bytes).unwrap();
            let rows = parts.iter().map(RecordBatch::num_rows).collect::<Vec<_>>();
            assert_eq!(rows, expected, "{max_bytes}");
            assert_eq!(
                arrow_select::concat::concat_batches(&input, &parts).unwrap(),
                batch
            );
        }
    }
}
