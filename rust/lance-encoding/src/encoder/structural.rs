// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Version-free structural field encoder builders.

use std::sync::Arc;

use arrow_schema::DataType;
use lance_arrow::BLOB_META_KEY;
use lance_core::{Error, Result, datatypes::Field, error::LanceOptionExt};

pub use crate::encodings::logical::primitive::PrimitivePageEncoding;

use crate::compression::validate_packed_struct_children;
use crate::encodings::logical::{
    blob::{BlobStructuralEncoder, BlobV2StructuralEncoder},
    fixed_size_list::FixedSizeListStructuralEncoder,
    list::ListStructuralEncoder,
    map::MapStructuralEncoder,
    primitive::PrimitiveStructuralEncoder,
    r#struct::StructStructuralEncoder,
};

use super::{ColumnIndexSequence, FieldEncoder, FieldEncodingContext};

/// Encode primitive leaves, primitive fixed-size lists, dictionaries, and
/// packed or empty structs using one concrete primitive page grammar.
#[derive(Debug, Clone)]
pub struct PrimitiveFieldEncoding {
    page_encodings: Arc<[PrimitivePageEncoding]>,
    /// Whether `Decimal32` and `Decimal64` values get an encoder; when false they are
    /// rejected. File versions whose released readers cannot parse the `decimal:32` and
    /// `decimal:64` logical types leave this off.
    allows_decimal32_and_decimal64: bool,
}

impl PrimitiveFieldEncoding {
    /// Create a primitive field mechanism from ordered executable page behaviors.
    pub fn new(page_encodings: impl IntoIterator<Item = PrimitivePageEncoding>) -> Self {
        Self {
            page_encodings: page_encodings.into_iter().collect(),
            allows_decimal32_and_decimal64: false,
        }
    }

    /// Accept `Decimal32` and `Decimal64` values, including inside fixed-size lists and
    /// packed structs.
    pub fn with_decimal32_and_decimal64(mut self) -> Self {
        self.allows_decimal32_and_decimal64 = true;
        self
    }

    fn is_primitive_type(data_type: &DataType) -> bool {
        match data_type {
            DataType::FixedSizeList(inner, _) => Self::is_primitive_type(inner.data_type()),
            _ => matches!(
                data_type,
                DataType::Boolean
                    | DataType::Date32
                    | DataType::Date64
                    | DataType::Decimal32(_, _)
                    | DataType::Decimal64(_, _)
                    | DataType::Decimal128(_, _)
                    | DataType::Decimal256(_, _)
                    | DataType::Duration(_)
                    | DataType::Float16
                    | DataType::Float32
                    | DataType::Float64
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::Int8
                    | DataType::Interval(_)
                    | DataType::Null
                    | DataType::Time32(_)
                    | DataType::Time64(_)
                    | DataType::Timestamp(_, _)
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
                    | DataType::UInt8
                    | DataType::FixedSizeBinary(_)
                    | DataType::Binary
                    | DataType::LargeBinary
                    | DataType::Utf8
                    | DataType::LargeUtf8,
            ),
        }
    }

    /// Whether a value this mechanism encodes holds a `Decimal32` or `Decimal64` anywhere.
    fn contains_decimal32_or_decimal64(data_type: &DataType) -> bool {
        match data_type {
            DataType::Decimal32(_, _) | DataType::Decimal64(_, _) => true,
            DataType::FixedSizeList(inner, _) => {
                Self::contains_decimal32_or_decimal64(inner.data_type())
            }
            DataType::Struct(fields) => fields
                .iter()
                .any(|child| Self::contains_decimal32_or_decimal64(child.data_type())),
            _ => false,
        }
    }

    /// Compose a primitive encoder at an already allocated physical column.
    /// File grammars use this when another logical type, such as a Blob,
    /// supplies the physical descriptor field instead of the logical field.
    fn create_at(
        &self,
        field: Field,
        column_index: u32,
        context: &FieldEncodingContext<'_>,
    ) -> Result<Box<dyn FieldEncoder>> {
        Ok(Box::new(PrimitiveStructuralEncoder::try_new(
            context.options,
            self.page_encodings.clone(),
            column_index,
            field,
            Arc::new(context.root_field_metadata.clone()),
        )?))
    }

    /// Create a primitive field encoder when this mechanism recognizes `field`.
    pub fn try_create(
        &self,
        field: &Field,
        column_index: &mut ColumnIndexSequence,
        context: &FieldEncodingContext<'_>,
    ) -> Result<Option<Box<dyn FieldEncoder>>> {
        let logical = &field.logical_type;
        if field.is_blob()
            || logical.is_list()
            || logical.is_large_list()
            || logical.is_map()
            || logical.is_fixed_size_list_struct()
            || (logical.is_struct() && !field.children.is_empty() && !field.is_packed_struct())
        {
            return Ok(None);
        }

        let data_type = field.data_type();
        let is_primitive = Self::is_primitive_type(&data_type);
        let is_packed_or_empty_struct = matches!(
            &data_type,
            DataType::Struct(fields) if field.is_packed_struct() || fields.is_empty()
        );
        let is_primitive_dictionary = matches!(
            &data_type,
            DataType::Dictionary(_, value_type) if Self::is_primitive_type(value_type)
        );

        if !is_primitive && !is_packed_or_empty_struct && !is_primitive_dictionary {
            if let DataType::Dictionary(_, value_type) = data_type {
                return Err(Error::not_supported_source(
                    format!(
                        "cannot encode a dictionary column whose value type is a logical type ({})",
                        value_type
                    )
                    .into(),
                ));
            }
            return Ok(None);
        }
        if field.is_packed_struct() {
            validate_packed_struct_children(field)?;
        }
        if !self.allows_decimal32_and_decimal64 && Self::contains_decimal32_or_decimal64(&data_type)
        {
            return Err(Error::invalid_input(format!(
                "field '{}' has data type {}, which the selected file format cannot store; \
                 write Decimal32 and Decimal64 columns with file version 2.3 or later",
                field.name, data_type
            )));
        }

        Ok(Some(self.create_at(
            field.clone(),
            column_index.next_column_index(field.id as u32),
            context,
        )?))
    }
}

/// Whether `field` is stored in the original blob page layout.
fn is_binary_blob(field: &Field) -> bool {
    field.is_blob() && matches!(field.data_type(), DataType::Binary | DataType::LargeBinary)
}

/// Refuse a list or map with a binary blob at any depth. The original blob page
/// layout has no place for repetition levels, so its lists could never be read back.
fn reject_repeated_binary_blob(field: &Field) -> Result<()> {
    fn holds_binary_blob(field: &Field) -> bool {
        is_binary_blob(field) || field.children.iter().any(holds_binary_blob)
    }
    if holds_binary_blob(field) {
        return Err(Error::not_supported(format!(
            "Field '{}' holds blobs inside a list or map, and the legacy blob layout cannot keep \
             track of which row each blob belongs to. Write the dataset with data file version 2.2 \
             or later, which stores lists of blobs as Blob v2, or remove the '{}' metadata",
            field.name, BLOB_META_KEY
        )));
    }
    Ok(())
}

/// Create the original binary blob descriptor when `field` matches.
pub fn try_create_binary_blob(
    primitive: &PrimitiveFieldEncoding,
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !is_binary_blob(field) {
        return Ok(None);
    }
    let descriptor_column_index = column_index.next_column_index(field.id as u32);
    Ok(Some(Box::new(BlobStructuralEncoder::new(
        field,
        |descriptor_field| primitive.create_at(descriptor_field, descriptor_column_index, context),
    )?)))
}

/// Create the structural blob descriptor when `field` matches.
pub fn try_create_structural_blob(
    primitive: &PrimitiveFieldEncoding,
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !field.is_blob() || !matches!(field.data_type(), DataType::Struct(_)) {
        return Ok(None);
    }
    let descriptor_column_index = column_index.next_column_index(field.id as u32);
    Ok(Some(Box::new(BlobV2StructuralEncoder::new(
        field,
        |descriptor_field| primitive.create_at(descriptor_field, descriptor_column_index, context),
    )?)))
}

/// Create a variable-size list encoder when `field` matches.
pub fn try_create_list(
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !field.logical_type.is_list() && !field.logical_type.is_large_list() {
        return Ok(None);
    }
    reject_repeated_binary_blob(field)?;
    let child = field.children.first().expect_ok()?;
    let child_encoder = context
        .strategy
        .create_field_encoder(child, column_index, context)?;
    Ok(Some(Box::new(ListStructuralEncoder::new(
        context.options.keep_original_array,
        child_encoder,
    ))))
}

/// Create a fixed-size-list encoder whose child is a struct when applicable.
pub fn try_create_structural_fixed_size_list(
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !field.logical_type.is_fixed_size_list_struct() {
        return Ok(None);
    }
    let child = field.children.first().expect_ok()?;
    let child_encoder = context
        .strategy
        .create_field_encoder(child, column_index, context)?;
    Ok(Some(Box::new(FixedSizeListStructuralEncoder::new(
        context.options.keep_original_array,
        child_encoder,
    ))))
}

/// Create an Arrow map encoder when `field` matches.
pub fn try_create_map(
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !field.logical_type.is_map() {
        return Ok(None);
    }
    let DataType::Map(_, keys_sorted) = field.data_type() else {
        return Ok(None);
    };
    reject_repeated_binary_blob(field)?;
    if keys_sorted {
        return Err(Error::not_supported_source(
            format!(
                "Map data type is not supported with keys_sorted=true now, current value is {}",
                keys_sorted
            )
            .into(),
        ));
    }
    let entries_child = field
        .children
        .first()
        .ok_or_else(|| Error::schema("Map should have an entries child".to_string()))?;
    let DataType::Struct(struct_fields) = entries_child.data_type() else {
        return Err(Error::schema(
            "Map entries field must be a Struct<key, value>".to_string(),
        ));
    };
    if struct_fields.len() < 2 {
        return Err(Error::schema(
            "Map entries struct must contain both key and value fields".to_string(),
        ));
    }
    let key_field = &struct_fields[0];
    if key_field.is_nullable() {
        return Err(Error::schema(format!(
            "Map key field '{}' must be non-nullable according to Arrow Map specification",
            key_field.name()
        )));
    }
    let child_encoder =
        context
            .strategy
            .create_field_encoder(entries_child, column_index, context)?;
    Ok(Some(Box::new(MapStructuralEncoder::new(
        context.options.keep_original_array,
        child_encoder,
    ))))
}

/// Create a non-packed, non-empty struct encoder when `field` matches.
pub fn try_create_struct(
    field: &Field,
    column_index: &mut ColumnIndexSequence,
    context: &FieldEncodingContext<'_>,
) -> Result<Option<Box<dyn FieldEncoder>>> {
    if !field.logical_type.is_struct()
        || field.is_blob()
        || field.is_packed_struct()
        || field.children.is_empty()
    {
        return Ok(None);
    }
    let children_encoders = field
        .children
        .iter()
        .map(|child| {
            context
                .strategy
                .create_field_encoder(child, column_index, context)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(Box::new(StructStructuralEncoder::new(
        context.options.keep_original_array,
        children_encoders,
    ))))
}
