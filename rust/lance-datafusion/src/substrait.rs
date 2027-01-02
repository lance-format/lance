// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_schema::{DataType, Schema as ArrowSchema, TimeUnit};
use datafusion::{
    catalog::TableProvider,
    execution::SessionState,
    functions_aggregate::{
        array_agg::ArrayAgg,
        first_last::{FirstValue, LastValue},
        string_agg::StringAgg,
    },
    logical_expr::{
        BinaryExpr, Expr, ExprSchemable, LogicalPlan, Operator, ScalarUDF,
        expr::{InList, ScalarFunction},
        registry::FunctionRegistry,
    },
};
use lance_derive::async_trait;

use crate::aggregate::Aggregate;
use crate::signed_zero::COMPARE_FLOATS_UDF;
use datafusion_common::{
    Column, DFSchema, ScalarValue, TableReference, not_impl_err, plan_datafusion_err, plan_err,
    tree_node::{Transformed, TreeNode, TreeNodeRecursion},
};
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_substrait::extensions::Extensions;
use datafusion_substrait::logical_plan::consumer::{
    DefaultSubstraitConsumer, SubstraitConsumer, from_field_reference, from_scalar_function,
    from_singular_or_list, from_substrait_agg_func, from_substrait_named_struct,
    from_substrait_rex, from_substrait_sorts,
};
use datafusion_substrait::substrait::proto::{
    AggregateRel, Expression, ExpressionReference, ExtendedExpression, ExtensionLeafRel,
    ExtensionMultiRel, ExtensionSingleRel, NamedStruct, Plan, ReadRel, Type,
    expression::{
        FieldReference, Literal, ReferenceSegment, RexType, SingularOrList,
        field_reference::{ReferenceType, RootType},
        literal::{
            LiteralType, PrecisionTime, PrecisionTimestamp,
            user_defined::{TypeAnchorType, Val},
        },
        nested::NestedType,
        reference_segment,
    },
    expression_reference::ExprType,
    extensions::{SimpleExtensionDeclaration, simple_extension_declaration::MappingType},
    function_argument::ArgType,
    read_rel::ReadType,
    rel::RelType,
    rel_common::EmitKind,
    sort_field::{SortDirection, SortKind},
    r#type::{self, Kind, Struct},
};
use datafusion_substrait::variation_const::{
    DATE_64_TYPE_VARIATION_REF, DEFAULT_MAP_TYPE_VARIATION_REF, DICTIONARY_MAP_TYPE_VARIATION_REF,
    LARGE_CONTAINER_TYPE_VARIATION_REF, TIME_32_TYPE_VARIATION_REF, TIME_64_TYPE_VARIATION_REF,
    UNSIGNED_INTEGER_TYPE_VARIATION_REF,
};
use lance_core::{Error, Result};
use prost::Message;
use std::collections::HashMap;
use std::sync::Arc;

/// Copy `state` with the functions Lance's own rewrites emit, which the decoder
/// has to resolve by name even when the caller registered none of Lance's UDFs.
fn decode_state(state: &SessionState) -> Result<SessionState> {
    let mut state = state.clone();
    state.register_udf(COMPARE_FLOATS_UDF.clone())?;
    Ok(state)
}

/// FixedSizeList, Decimal32 and Decimal64 have no Substrait producer support in
/// datafusion-substrait. Other unsupported types (Null, Float16) are encoded as
/// UserDefined and handled by `remove_extension_types` on the decode side.
fn is_substrait_compatible(data_type: &DataType) -> bool {
    match data_type {
        DataType::FixedSizeList(_, _) | DataType::Decimal32(_, _) | DataType::Decimal64(_, _) => {
            false
        }
        DataType::List(inner) | DataType::LargeList(inner) => {
            is_substrait_compatible(inner.data_type())
        }
        DataType::Map(entries, _) => is_substrait_compatible(entries.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .all(|f| is_substrait_compatible(f.data_type())),
        _ => true,
    }
}

/// Validates that every input field referenced by an expression can be
/// represented by DataFusion's Substrait producer.
///
/// This is a preflight check for callers that prune unsupported fields before
/// calling [`encode_substrait`]. It distinguishes an unsupported transport from
/// an expression that references a field missing from the input schema. The
/// producer may still reject unsupported expression operators during encoding.
///
/// # Example
///
/// ```
/// use std::sync::Arc;
///
/// use arrow_schema::{DataType, Field, Schema};
/// use datafusion::prelude::col;
/// use lance_core::Error;
/// use lance_datafusion::substrait::validate_substrait_expr;
///
/// let schema = Schema::new(vec![Field::new(
///     "vector",
///     DataType::FixedSizeList(
///         Arc::new(Field::new("item", DataType::Float32, true)),
///         4,
///     ),
///     true,
/// )]);
/// let error = validate_substrait_expr(&col("vector").is_null(), &schema).unwrap_err();
/// assert!(matches!(error, Error::NotSupported { .. }));
/// ```
pub fn validate_substrait_expr(expr: &Expr, schema: &ArrowSchema) -> Result<()> {
    let mut columns = expr.column_refs().into_iter().collect::<Vec<_>>();
    columns.sort_unstable_by(|left, right| left.name.cmp(&right.name));

    let mut unsupported_columns = Vec::new();
    for column in columns {
        let field = schema.field_with_name(&column.name).map_err(|_| {
            Error::schema(format!(
                "Substrait expression references column '{}' which is missing from the input schema",
                column.name
            ))
        })?;
        if !is_substrait_compatible(field.data_type()) {
            unsupported_columns.push(format!("'{}' ({})", column.name, field.data_type()));
        }
    }

    if unsupported_columns.is_empty() {
        Ok(())
    } else {
        Err(Error::not_supported(format!(
            "Substrait expression transport cannot encode predicates referencing unsupported columns: {}",
            unsupported_columns.join(", ")
        )))
    }
}

/// Removes top-level fields with a FixedSizeList, Decimal32 or Decimal64, which the
/// Substrait producer cannot encode, as the field's type or inside lists, maps and structs.
pub fn prune_schema_for_substrait(schema: &ArrowSchema) -> ArrowSchema {
    ArrowSchema::new(
        schema
            .fields()
            .iter()
            .filter(|f| is_substrait_compatible(f.data_type()))
            .cloned()
            .collect::<Vec<_>>(),
    )
}

/// Convert a DF Expr into a Substrait ExtendedExpressions message
///
/// The schema needs to contain all of the fields that are referenced in the expression.
/// It is ok if the schema has more fields than are required.  However, we cannot currently
/// convert all field types (e.g. extension types, FSL, Decimal64) and if these fields are
/// present then the conversion will fail.
///
/// As a result, it may be a good idea for now to remove those types from the schema before
/// calling this function.
pub fn encode_substrait(
    expr: Expr,
    schema: Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<Vec<u8>> {
    use arrow_schema::Field;
    use datafusion::logical_expr::ExprSchemable;
    use datafusion_common::DFSchema;

    let df_schema = Arc::new(DFSchema::try_from(schema)?);
    let output_type = expr.get_type(&df_schema)?;
    // Nullability doesn't matter
    let output_field = Field::new("output", output_type, /*nullable=*/ true);
    let mut extended_expr =
        datafusion_substrait::logical_plan::producer::to_substrait_extended_expr(
            &[(&expr, &output_field)],
            &df_schema,
            state,
        )?;
    // The producer lists declarations in hash map order, so sort them for
    // equal expressions to encode to equal bytes.
    extended_expr.extensions.sort_by_key(declaration_order);

    Ok(extended_expr.encode_to_vec())
}

/// Sort key of a declaration: its kind, then its anchor.
fn declaration_order(declaration: &SimpleExtensionDeclaration) -> (u8, u32) {
    match &declaration.mapping_type {
        Some(MappingType::ExtensionFunction(function)) => (0, function.function_anchor),
        Some(MappingType::ExtensionType(extension_type)) => (1, extension_type.type_anchor),
        Some(MappingType::ExtensionTypeVariation(variation)) => {
            (2, variation.type_variation_anchor)
        }
        None => (3, 0),
    }
}

fn count_fields(dtype: &Type) -> usize {
    match dtype.kind.as_ref() {
        Some(Kind::Struct(struct_type)) => {
            struct_type.types.iter().map(count_fields).sum::<usize>() + 1
        }
        Some(Kind::List(list_type)) => {
            // Recursively count fields in the list's child type.
            // This is critical for schemas with List<Struct> patterns.
            list_type.r#type.as_deref().map_or(1, count_fields)
        }
        Some(Kind::Map(map_type)) => match (map_type.key.as_deref(), map_type.value.as_deref()) {
            // DataFusion's consumer reads both key and value names for every Kind::Map,
            // including the dictionary map variation.
            (Some(key), Some(value)) => count_fields(key) + count_fields(value) - 1,
            _ => 1,
        },
        _ => 1,
    }
}

fn count_fields_without_container_children(dtype: &Type) -> usize {
    match dtype.kind.as_ref() {
        Some(Kind::Struct(struct_type)) => {
            struct_type
                .types
                .iter()
                .map(count_fields_without_container_children)
                .sum::<usize>()
                + 1
        }
        Some(Kind::List(_) | Kind::Map(_)) => 1,
        _ => 1,
    }
}

fn append_nested_field_names(
    substrait_type: &Type,
    arrow_type: &DataType,
    names: &mut Vec<String>,
) -> Result<()> {
    let kind = substrait_type.kind.as_ref().ok_or_else(|| {
        Error::invalid_input_source(
            "the provided substrait schema contained a type without a kind".into(),
        )
    })?;
    match kind {
        // The Python bindings bind a column that a filter may only check for nulls as
        // an empty struct. It has no nested names, whatever the stored type is.
        Kind::Struct(substrait_struct) if substrait_struct.types.is_empty() => {}
        Kind::Struct(substrait_struct) => {
            let DataType::Struct(arrow_fields) = arrow_type else {
                return Err(Error::invalid_input_source(
                    format!(
                        "the provided substrait schema contained a struct where the input schema contained {arrow_type}"
                    )
                    .into(),
                ));
            };
            if substrait_struct.types.len() != arrow_fields.len() {
                return Err(Error::invalid_input_source(
                    format!(
                        "the provided substrait struct had {} fields but the corresponding input struct had {} fields",
                        substrait_struct.types.len(),
                        arrow_fields.len()
                    )
                    .into(),
                ));
            }
            for (substrait_field, arrow_field) in
                substrait_struct.types.iter().zip(arrow_fields.iter())
            {
                names.push(arrow_field.name().to_string());
                append_nested_field_names(substrait_field, arrow_field.data_type(), names)?;
            }
        }
        Kind::List(substrait_list) => {
            let (DataType::List(arrow_field) | DataType::LargeList(arrow_field)) = arrow_type
            else {
                return Err(Error::invalid_input_source(
                    format!(
                        "the provided substrait schema contained a list where the input schema contained {arrow_type}"
                    )
                    .into(),
                ));
            };
            let substrait_element = substrait_list
                .r#type
                .as_ref()
                .ok_or_else(missing_list_element_type)?;
            append_nested_field_names(substrait_element, arrow_field.data_type(), names)?;
        }
        Kind::Map(substrait_map) => {
            let substrait_key = substrait_map
                .key
                .as_deref()
                .ok_or_else(missing_map_key_type)?;
            let substrait_value = substrait_map
                .value
                .as_deref()
                .ok_or_else(missing_map_value_type)?;
            match (substrait_map.type_variation_reference, arrow_type) {
                (DEFAULT_MAP_TYPE_VARIATION_REF, DataType::Map(entries_field, _)) => {
                    let DataType::Struct(key_and_value) = entries_field.data_type() else {
                        return Err(Error::invalid_input_source(
                            format!(
                                "the input schema map entries field had non-struct type {}",
                                entries_field.data_type()
                            )
                            .into(),
                        ));
                    };
                    if key_and_value.len() != 2 {
                        return Err(Error::invalid_input_source(
                            format!(
                                "the input schema map entries struct had {} fields, expected 2",
                                key_and_value.len()
                            )
                            .into(),
                        ));
                    }
                    append_nested_field_names(substrait_key, key_and_value[0].data_type(), names)?;
                    append_nested_field_names(
                        substrait_value,
                        key_and_value[1].data_type(),
                        names,
                    )?;
                }
                (
                    DICTIONARY_MAP_TYPE_VARIATION_REF,
                    DataType::Dictionary(arrow_key, arrow_value),
                ) => {
                    append_nested_field_names(substrait_key, arrow_key, names)?;
                    append_nested_field_names(substrait_value, arrow_value, names)?;
                }
                _ => {
                    return Err(Error::invalid_input_source(
                        format!(
                            "the provided substrait schema contained a map (type variation {}) where the input schema contained {arrow_type}",
                            substrait_map.type_variation_reference
                        )
                        .into(),
                    ));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn normalize_substrait_names(
    substrait_schema: &NamedStruct,
    arrow_schema: &ArrowSchema,
) -> Result<Vec<String>> {
    let fields = substrait_schema.r#struct.as_ref().unwrap();
    let expected_names = fields.types.iter().map(count_fields).sum::<usize>();
    if substrait_schema.names.len() == expected_names {
        return Ok(substrait_schema.names.clone());
    }

    // PyArrow stops emitting names below list and map types, while DataFusion's
    // Substrait consumer requires the complete depth-first list of struct names.
    let expected_pyarrow_names = fields
        .types
        .iter()
        .map(count_fields_without_container_children)
        .sum::<usize>();
    if substrait_schema.names.len() != expected_pyarrow_names {
        return Err(Error::invalid_input_source(
            format!(
                "the provided substrait schema had {} names but its types require either {} names or {} names when list and map children are omitted",
                substrait_schema.names.len(),
                expected_names,
                expected_pyarrow_names
            )
            .into(),
        ));
    }

    let mut names = Vec::with_capacity(expected_names);
    let mut name_index = 0;
    for (substrait_field, arrow_field) in fields.types.iter().zip(arrow_schema.fields().iter()) {
        names.push(substrait_schema.names[name_index].clone());
        append_nested_field_names(substrait_field, arrow_field.data_type(), &mut names)?;
        name_index += count_fields_without_container_children(substrait_field);
    }
    Ok(names)
}

fn remove_extension_types(
    substrait_schema: &NamedStruct,
    arrow_schema: Arc<ArrowSchema>,
) -> Result<(NamedStruct, Arc<ArrowSchema>, HashMap<usize, usize>)> {
    let fields = substrait_schema.r#struct.as_ref().unwrap();
    if fields.types.len() != arrow_schema.fields.len() {
        return Err(Error::invalid_input_source("the number of fields in the provided substrait schema did not match the number of fields in the input schema.".into()));
    }
    let substrait_names = normalize_substrait_names(substrait_schema, arrow_schema.as_ref())?;
    let mut kept_substrait_fields = Vec::with_capacity(fields.types.len());
    let mut kept_arrow_fields = Vec::with_capacity(arrow_schema.fields.len());
    let mut name_index_mapping = HashMap::with_capacity(substrait_names.len());
    let mut field_index_mapping = HashMap::with_capacity(arrow_schema.fields.len());
    let mut kept_name_count = 0;
    let mut name_index = 0;
    let mut kept_field_count = 0;
    // TODO: this logic doesn't catch user defined fields inside of struct fields
    for (field_index, (substrait_field, arrow_field)) in fields
        .types
        .iter()
        .zip(arrow_schema.fields.iter())
        .enumerate()
    {
        let num_fields = count_fields(substrait_field);

        let kind = substrait_field.kind.as_ref().unwrap();
        let is_user_defined = match kind {
            Kind::UserDefined(_) => true,
            // Keep compatibility with older Substrait plans.
            #[allow(deprecated)]
            Kind::UserDefinedTypeReference(_) => true,
            _ => false,
        };

        if !substrait_names[name_index].starts_with("__unlikely_name_placeholder")
            && !is_user_defined
        {
            kept_substrait_fields.push(substrait_field.clone());
            kept_arrow_fields.push(arrow_field.clone());
            for i in 0..num_fields {
                name_index_mapping.insert(name_index + i, kept_name_count + i);
            }
            field_index_mapping.insert(field_index, kept_field_count);
            kept_name_count += num_fields;
            kept_field_count += 1;
        }
        name_index += num_fields;
    }
    let mut names = vec![String::new(); name_index_mapping.len()];
    for (old_idx, old_name) in substrait_names.iter().enumerate() {
        if let Some(new_idx) = name_index_mapping.get(&old_idx) {
            names[*new_idx] = old_name.clone();
        }
    }
    let new_arrow_schema = Arc::new(ArrowSchema::new(kept_arrow_fields));
    let new_substrait_schema = NamedStruct {
        names,
        r#struct: Some(Struct {
            nullability: fields.nullability,
            type_variation_reference: fields.type_variation_reference,
            types: kept_substrait_fields,
        }),
    };
    Ok((new_substrait_schema, new_arrow_schema, field_index_mapping))
}

/// Substrait's optional message fields are `None` when a producer omits them, so unwrapping one
/// turns a malformed (or merely terse) filter into a panic. This walker runs on every filter, so
/// report the missing field instead.
fn missing_field(what: &str) -> Error {
    Error::invalid_input(format!(
        "filter expression was missing a required {what} field"
    ))
}

fn missing_list_element_type() -> Error {
    Error::invalid_input_source(
        "the provided substrait schema contained a list without an element type".into(),
    )
}

fn missing_map_key_type() -> Error {
    Error::invalid_input_source(
        "the provided substrait schema contained a map without a key type".into(),
    )
}

fn missing_map_value_type() -> Error {
    Error::invalid_input_source(
        "the provided substrait schema contained a map without a value type".into(),
    )
}

/// `Type.kind`, `List.element_type`, `Map.key`, and `Map.value` are optional,
/// and the schema walkers behind `remove_extension_types` expect them. Reject
/// a malformed schema before walking it.
fn validate_schema_types(substrait_type: &Type) -> Result<()> {
    let kind = substrait_type.kind.as_ref().ok_or_else(|| {
        Error::invalid_input_source(
            "the provided substrait schema contained a type without a kind".into(),
        )
    })?;
    match kind {
        Kind::Struct(struct_type) => {
            for child in &struct_type.types {
                validate_schema_types(child)?;
            }
        }
        Kind::List(list_type) => {
            let element = list_type
                .r#type
                .as_ref()
                .ok_or_else(missing_list_element_type)?;
            validate_schema_types(element)?;
        }
        Kind::Map(map_type) => {
            let key = map_type.key.as_deref().ok_or_else(missing_map_key_type)?;
            let value = map_type
                .value
                .as_deref()
                .ok_or_else(missing_map_value_type)?;
            validate_schema_types(key)?;
            validate_schema_types(value)?;
        }
        _ => {}
    }
    Ok(())
}

/// Substrait's deprecated `timestamp`/`timestamp_tz` literals and types are always
/// microseconds. DataFusion takes the unit of `timestamp` from `type_variation_reference` and
/// reads the default 0 as seconds, and it rejects `timestamp_tz`. PyArrow 14.0.2 emits both.
///
/// Return the precision of the `precision_timestamp` form that states the unit.
fn deprecated_timestamp_precision(type_variation_reference: u32) -> Option<i32> {
    match type_variation_reference {
        // 0 is Substrait's default reference (microseconds); 1..=3 are DataFusion's ms/us/ns.
        0 | 2 => Some(6),
        1 => Some(3),
        3 => Some(9),
        _ => None,
    }
}

/// The precision of Substrait's deprecated `time` literals and types, which are always
/// microseconds. PyArrow writes `time64("us")` as this type, and DataFusion only decodes
/// `precision_time`.
const DEPRECATED_TIME_PRECISION: i32 = 6;

#[allow(deprecated)]
fn normalize_deprecated_time_literal(lit: &mut Literal) {
    if let Some(LiteralType::Time(value)) = lit.literal_type {
        lit.literal_type = Some(LiteralType::PrecisionTime(PrecisionTime {
            precision: DEPRECATED_TIME_PRECISION,
            value,
        }));
        lit.type_variation_reference = TIME_64_TYPE_VARIATION_REF;
    }
}

#[allow(deprecated)]
fn normalize_deprecated_timestamp_literal(lit: &mut Literal) {
    let Some(precision) = deprecated_timestamp_precision(lit.type_variation_reference) else {
        return;
    };
    let replacement = match lit.literal_type {
        Some(LiteralType::Timestamp(value)) => {
            LiteralType::PrecisionTimestamp(PrecisionTimestamp { precision, value })
        }
        Some(LiteralType::TimestampTz(value)) => {
            LiteralType::PrecisionTimestampTz(PrecisionTimestamp { precision, value })
        }
        _ => return,
    };
    lit.literal_type = Some(replacement);
    lit.type_variation_reference = 0;
}

/// Cast targets and base schemas hold the deprecated types too, also inside list, struct and
/// map types.
#[allow(deprecated)]
fn normalize_deprecated_timestamp_type(ty: &mut Type) {
    match ty.kind.as_mut() {
        Some(Kind::Timestamp(ts)) => {
            if let Some(precision) = deprecated_timestamp_precision(ts.type_variation_reference) {
                ty.kind = Some(Kind::PrecisionTimestamp(r#type::PrecisionTimestamp {
                    precision,
                    type_variation_reference: 0,
                    nullability: ts.nullability,
                }));
            }
        }
        Some(Kind::TimestampTz(ts)) => {
            if let Some(precision) = deprecated_timestamp_precision(ts.type_variation_reference) {
                ty.kind = Some(Kind::PrecisionTimestampTz(r#type::PrecisionTimestampTz {
                    precision,
                    type_variation_reference: 0,
                    nullability: ts.nullability,
                }));
            }
        }
        Some(Kind::Time(time)) => {
            ty.kind = Some(Kind::PrecisionTime(r#type::PrecisionTime {
                precision: DEPRECATED_TIME_PRECISION,
                type_variation_reference: TIME_64_TYPE_VARIATION_REF,
                nullability: time.nullability,
            }));
        }
        Some(Kind::List(list)) => {
            if let Some(element) = list.r#type.as_deref_mut() {
                normalize_deprecated_timestamp_type(element);
            }
        }
        Some(Kind::Struct(fields)) => fields
            .types
            .iter_mut()
            .for_each(normalize_deprecated_timestamp_type),
        Some(Kind::Map(map)) => {
            for side in [map.key.as_deref_mut(), map.value.as_deref_mut()]
                .into_iter()
                .flatten()
            {
                normalize_deprecated_timestamp_type(side);
            }
        }
        _ => {}
    }
}

/// Arrow types that PyArrow's Substrait producer (Acero) encodes as user-defined types. DataFusion
/// decodes the same Arrow types from built-in Substrait types with a type variation, so a filter
/// on a column of one of these types used to fail with "not yet supported by Substrait
/// conversion". Polars writes every string column as `large_string`, which hits this.
#[derive(Clone, Copy, Debug)]
enum AceroType {
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    LargeUtf8,
    LargeBinary,
    Date64,
    Time32Second,
    Time32Millisecond,
    Time64Nanosecond,
}

const MILLISECONDS_PER_DAY: i64 = 86_400_000;

impl AceroType {
    /// The names Arrow gives these types in its Substrait extension types.
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "u8" => Some(Self::UInt8),
            "u16" => Some(Self::UInt16),
            "u32" => Some(Self::UInt32),
            "u64" => Some(Self::UInt64),
            "large_string" => Some(Self::LargeUtf8),
            "large_binary" => Some(Self::LargeBinary),
            "date_millis" => Some(Self::Date64),
            "time_seconds" => Some(Self::Time32Second),
            "time_millis" => Some(Self::Time32Millisecond),
            "time_nanos" => Some(Self::Time64Nanosecond),
            _ => None,
        }
    }

    fn kind(self, nullability: i32) -> Kind {
        let unsigned = UNSIGNED_INTEGER_TYPE_VARIATION_REF;
        let large = LARGE_CONTAINER_TYPE_VARIATION_REF;
        match self {
            Self::UInt8 => Kind::I8(r#type::I8 {
                type_variation_reference: unsigned,
                nullability,
            }),
            Self::UInt16 => Kind::I16(r#type::I16 {
                type_variation_reference: unsigned,
                nullability,
            }),
            Self::UInt32 => Kind::I32(r#type::I32 {
                type_variation_reference: unsigned,
                nullability,
            }),
            Self::UInt64 => Kind::I64(r#type::I64 {
                type_variation_reference: unsigned,
                nullability,
            }),
            Self::LargeUtf8 => Kind::String(r#type::String {
                type_variation_reference: large,
                nullability,
            }),
            Self::LargeBinary => Kind::Binary(r#type::Binary {
                type_variation_reference: large,
                nullability,
            }),
            Self::Date64 => Kind::Date(r#type::Date {
                type_variation_reference: DATE_64_TYPE_VARIATION_REF,
                nullability,
            }),
            Self::Time32Second | Self::Time32Millisecond | Self::Time64Nanosecond => {
                let (precision, type_variation_reference) = self.time_precision();
                Kind::PrecisionTime(r#type::PrecisionTime {
                    precision,
                    type_variation_reference,
                    nullability,
                })
            }
        }
    }

    /// The Substrait precision and type variation of a time type.
    fn time_precision(self) -> (i32, u32) {
        match self {
            Self::Time32Second => (0, TIME_32_TYPE_VARIATION_REF),
            Self::Time32Millisecond => (3, TIME_32_TYPE_VARIATION_REF),
            _ => (9, TIME_64_TYPE_VARIATION_REF),
        }
    }

    /// Acero stores these literals as a protobuf wrapper message in an `Any`. Unsigned values go
    /// into the signed literal of the same width; DataFusion casts them back by the variation.
    fn literal(self, type_url: &str, bytes: &[u8]) -> Result<(LiteralType, u32)> {
        let wrapper = match self {
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64 => "UInt64Value",
            Self::LargeUtf8 => "StringValue",
            Self::LargeBinary => "BytesValue",
            Self::Time32Second | Self::Time32Millisecond => "Int32Value",
            Self::Date64 | Self::Time64Nanosecond => "Int64Value",
        };
        if type_url != format!("type.googleapis.com/google.protobuf.{wrapper}") {
            return Err(Error::invalid_input(format!(
                "expected a {wrapper} for a {self:?} literal, found {type_url}"
            )));
        }
        let invalid = |err: prost::DecodeError| {
            Error::invalid_input(format!("invalid {self:?} literal: {err}"))
        };
        Ok(match self {
            Self::UInt8 | Self::UInt16 | Self::UInt32 | Self::UInt64 => {
                let n = u64::decode(bytes).map_err(invalid)?;
                let literal = match self {
                    Self::UInt8 => LiteralType::I8(n as i32),
                    Self::UInt16 => LiteralType::I16(n as i32),
                    Self::UInt32 => LiteralType::I32(n as u32 as i32),
                    _ => LiteralType::I64(n as i64),
                };
                (literal, UNSIGNED_INTEGER_TYPE_VARIATION_REF)
            }
            Self::LargeUtf8 => (
                LiteralType::String(String::decode(bytes).map_err(invalid)?),
                LARGE_CONTAINER_TYPE_VARIATION_REF,
            ),
            Self::LargeBinary => (
                LiteralType::Binary(Vec::<u8>::decode(bytes).map_err(invalid)?),
                LARGE_CONTAINER_TYPE_VARIATION_REF,
            ),
            // DataFusion only decodes a date literal as days. A date64 holds whole days, and
            // comparing the column with the day literal coerces it back to milliseconds.
            Self::Date64 => {
                let millis = i64::decode(bytes).map_err(invalid)?;
                if millis % MILLISECONDS_PER_DAY != 0 {
                    return Err(Error::invalid_input(format!(
                        "date64 literal {millis} is not a whole number of days"
                    )));
                }
                let days = i32::try_from(millis / MILLISECONDS_PER_DAY).map_err(|_| {
                    Error::invalid_input(format!("date64 literal {millis} is out of range"))
                })?;
                (LiteralType::Date(days), 0)
            }
            Self::Time32Second | Self::Time32Millisecond | Self::Time64Nanosecond => {
                let value = match self {
                    Self::Time64Nanosecond => i64::decode(bytes).map_err(invalid)?,
                    _ => i64::from(i32::decode(bytes).map_err(invalid)?),
                };
                let (precision, variation) = self.time_precision();
                (
                    LiteralType::PrecisionTime(PrecisionTime { precision, value }),
                    variation,
                )
            }
        })
    }
}

/// The type anchors an Acero filter declares for the types in [`AceroType`].
fn acero_types(envelope: &ExtendedExpression) -> HashMap<u32, AceroType> {
    let is_acero = envelope
        .version
        .as_ref()
        .is_some_and(|version| version.producer.starts_with("Acero "));
    if !is_acero {
        return HashMap::new();
    }
    envelope
        .extensions
        .iter()
        .filter_map(|extension| match &extension.mapping_type {
            Some(MappingType::ExtensionType(declaration)) => {
                AceroType::from_name(&declaration.name).map(|ty| (declaration.type_anchor, ty))
            }
            _ => None,
        })
        .collect()
}

/// Replace Acero's user-defined types with the built-in types DataFusion decodes.
fn resolve_acero_type(substrait_type: &mut Type, acero_types: &HashMap<u32, AceroType>) {
    let replacement = match substrait_type.kind.as_mut() {
        Some(Kind::UserDefined(user_defined)) => acero_types
            .get(&user_defined.type_reference)
            .map(|ty| ty.kind(user_defined.nullability)),
        Some(Kind::Struct(struct_type)) => {
            for child in &mut struct_type.types {
                resolve_acero_type(child, acero_types);
            }
            None
        }
        Some(Kind::List(list_type)) => {
            if let Some(element) = list_type.r#type.as_deref_mut() {
                resolve_acero_type(element, acero_types);
            }
            None
        }
        Some(Kind::Map(map_type)) => {
            for child in [map_type.key.as_deref_mut(), map_type.value.as_deref_mut()]
                .into_iter()
                .flatten()
            {
                resolve_acero_type(child, acero_types);
            }
            None
        }
        _ => None,
    };
    if let Some(kind) = replacement {
        substrait_type.kind = Some(kind);
    }
}

fn resolve_acero_literal(lit: &mut Literal, acero_types: &HashMap<u32, AceroType>) -> Result<()> {
    let Some(LiteralType::UserDefined(user_defined)) = &lit.literal_type else {
        return Ok(());
    };
    // PyArrow writes the anchor as a plain field, so anchor 0 arrives as no anchor at all.
    let anchor = match user_defined.type_anchor_type {
        Some(TypeAnchorType::TypeReference(anchor)) => anchor,
        Some(TypeAnchorType::TypeAliasReference(_)) => return Ok(()),
        None => 0,
    };
    let Some(acero_type) = acero_types.get(&anchor) else {
        return Ok(());
    };
    let Some(Val::Value(value)) = &user_defined.val else {
        return Err(missing_field("user-defined literal value"));
    };
    let (literal_type, variation) = acero_type.literal(&value.type_url, value.value.as_ref())?;
    lit.literal_type = Some(literal_type);
    lit.type_variation_reference = variation;
    Ok(())
}

/// DataFusion unwraps an empty list's element type and a map entry's key and value when it
/// decodes a literal, so report them missing instead.
fn validate_literal(lit: &Literal) -> Result<()> {
    match &lit.literal_type {
        Some(LiteralType::EmptyList(list)) if list.r#type.is_none() => Err(Error::invalid_input(
            "filter expression has an empty list literal without an element type",
        )),
        Some(LiteralType::List(list)) => list.values.iter().try_for_each(validate_literal),
        Some(LiteralType::Struct(fields)) => fields.fields.iter().try_for_each(validate_literal),
        Some(LiteralType::Map(map)) => map.key_values.iter().try_for_each(|entry| {
            validate_literal(
                entry
                    .key
                    .as_ref()
                    .ok_or_else(|| missing_field("map literal key"))?,
            )?;
            validate_literal(
                entry
                    .value
                    .as_ref()
                    .ok_or_else(|| missing_field("map literal value"))?,
            )
        }),
        _ => Ok(()),
    }
}

/// Reject operators we cannot push down, normalize ambiguous literals, and remap field
/// references onto the schema `remove_extension_types` left behind.
fn normalize_expr(
    expr: &mut Expression,
    mapping: &HashMap<usize, usize>,
    acero_types: &HashMap<u32, AceroType>,
) -> Result<()> {
    match expr
        .rex_type
        .as_mut()
        .ok_or_else(|| missing_field("expression"))?
    {
        RexType::Literal(lit) => {
            normalize_deprecated_timestamp_literal(lit);
            normalize_deprecated_time_literal(lit);
            resolve_acero_literal(lit, acero_types)?;
            validate_literal(lit)
        }
        // List, struct and map constructors hold full expressions, so their elements can
        // reference fields too.
        RexType::Nested(nested) => {
            match nested.nested_type.as_mut() {
                Some(NestedType::List(list)) => {
                    for value in &mut list.values {
                        normalize_expr(value, mapping, acero_types)?;
                    }
                }
                Some(NestedType::Struct(fields)) => {
                    for field in &mut fields.fields {
                        normalize_expr(field, mapping, acero_types)?;
                    }
                }
                Some(NestedType::Map(map)) => {
                    for entry in &mut map.key_values {
                        normalize_expr(
                            entry.key.as_mut().ok_or_else(|| missing_field("map key"))?,
                            mapping,
                            acero_types,
                        )?;
                        normalize_expr(
                            entry
                                .value
                                .as_mut()
                                .ok_or_else(|| missing_field("map value"))?,
                            mapping,
                            acero_types,
                        )?;
                    }
                }
                // DataFusion rejects a constructor without a type when decoding.
                None => {}
            }
            Ok(())
        }
        // Simple, no field references possible
        RexType::DynamicParameter(_) => Ok(()),
        // Enum literals are deprecated in Substrait and should only appear in older plans.
        #[allow(deprecated)]
        RexType::Enum(_) => Ok(()),
        // Complex operators not supported in filters
        RexType::WindowFunction(_) | RexType::Subquery(_) => Err(Error::invalid_input(
            "Window functions or subqueries not allowed in filter expression",
        )),
        RexType::Lambda(_) | RexType::LambdaInvocation(_) => Err(Error::invalid_input(
            "Lambda expressions not allowed in filter expression",
        )),
        // Pass through operators, nested children may have field references
        RexType::ScalarFunction(func) => {
            #[allow(deprecated)]
            for arg in &mut func.args {
                normalize_expr(arg, mapping, acero_types)?;
            }
            for arg in &mut func.arguments {
                match arg
                    .arg_type
                    .as_mut()
                    .ok_or_else(|| missing_field("function argument"))?
                {
                    ArgType::Value(expr) => normalize_expr(expr, mapping, acero_types)?,
                    ArgType::Enum(_) | ArgType::Type(_) => {}
                }
            }
            Ok(())
        }
        RexType::IfThen(ifthen) => {
            for (i, clause) in ifthen.ifs.iter_mut().enumerate() {
                normalize_expr(
                    clause
                        .r#if
                        .as_mut()
                        .ok_or_else(|| missing_field("if clause condition"))?,
                    mapping,
                    acero_types,
                )?;
                match clause.then.as_mut() {
                    Some(then) => normalize_expr(then, mapping, acero_types)?,
                    // Only the leading clause may omit `then`, in which case its condition is
                    // the case expression being matched against.
                    None if i == 0 => {}
                    None => return Err(missing_field("if clause result")),
                }
            }
            if let Some(otherwise) = ifthen.r#else.as_mut() {
                normalize_expr(otherwise, mapping, acero_types)?;
            }
            Ok(())
        }
        RexType::SwitchExpression(switch) => {
            for clause in switch.ifs.iter_mut() {
                if let Some(then) = clause.then.as_mut() {
                    normalize_expr(then, mapping, acero_types)?;
                }
            }
            if let Some(otherwise) = switch.r#else.as_mut() {
                normalize_expr(otherwise, mapping, acero_types)?;
            }
            Ok(())
        }
        RexType::SingularOrList(orlist) => {
            for opt in orlist.options.iter_mut() {
                normalize_expr(opt, mapping, acero_types)?;
            }
            normalize_expr(
                orlist
                    .value
                    .as_mut()
                    .ok_or_else(|| missing_field("IN list value"))?,
                mapping,
                acero_types,
            )?;
            Ok(())
        }
        RexType::MultiOrList(orlist) => {
            for opt in orlist.options.iter_mut() {
                for field in opt.fields.iter_mut() {
                    normalize_expr(field, mapping, acero_types)?;
                }
            }
            for val in orlist.value.iter_mut() {
                normalize_expr(val, mapping, acero_types)?;
            }
            Ok(())
        }
        RexType::Cast(cast) => {
            if let Some(target) = cast.r#type.as_mut() {
                normalize_deprecated_timestamp_type(target);
                resolve_acero_type(target, acero_types);
            }
            normalize_expr(
                cast.input
                    .as_mut()
                    .ok_or_else(|| missing_field("cast input"))?,
                mapping,
                acero_types,
            )?;
            Ok(())
        }
        RexType::Selection(sel) => {
            // Finally, the selection, which might actually have field references.
            // An omitted root is a reference into the input, same as RootReference.
            if matches!(
                sel.root_type.as_mut(),
                Some(RootType::Expression(_) | RootType::OuterReference(_))
            ) {
                // These types of references do not reference input fields so no remap needed
                return Ok(());
            }
            match sel
                .reference_type
                .as_mut()
                .ok_or_else(|| missing_field("field reference"))?
            {
                ReferenceType::DirectReference(direct) => {
                    match direct
                        .reference_type
                        .as_mut()
                        .ok_or_else(|| missing_field("reference segment"))?
                    {
                        reference_segment::ReferenceType::ListElement(_)
                        | reference_segment::ReferenceType::MapKey(_) => Err(Error::invalid_input(
                            "map/list nested references not supported in pushdown filters",
                        )),
                        reference_segment::ReferenceType::StructField(field) => {
                            // A field inside a struct is the column followed by one segment
                            // per level. Only the column moves: kept structs keep all their
                            // fields, so the inner indices stay valid.
                            reject_list_and_map_segments(field.child.as_deref())?;
                            if let Some(new_index) = mapping.get(&(field.field as usize)) {
                                field.field = *new_index as i32;
                            } else {
                                return Err(Error::invalid_input(
                                    "pushdown filter referenced a field that is not yet supported by Substrait conversion",
                                ));
                            }
                            Ok(())
                        }
                    }
                }
                ReferenceType::MaskedReference(_) => Err(Error::invalid_input(
                    "masked references not yet supported in filter expressions",
                )),
            }
        }
    }
}

/// Struct-field segments decode to `get_field` calls; list and map segments do not decode.
fn reject_list_and_map_segments(mut segment: Option<&ReferenceSegment>) -> Result<()> {
    while let Some(current) = segment {
        segment = match current
            .reference_type
            .as_ref()
            .ok_or_else(|| missing_field("reference segment"))?
        {
            reference_segment::ReferenceType::StructField(field) => field.child.as_deref(),
            reference_segment::ReferenceType::ListElement(_)
            | reference_segment::ReferenceType::MapKey(_) => {
                return Err(Error::invalid_input(
                    "map/list nested references not supported in pushdown filters",
                ));
            }
        };
    }
    Ok(())
}

/// Decodes like [`DefaultSubstraitConsumer`], and also decodes a reference to a field inside a
/// struct column, which DataFusion rejects. PyArrow encodes `pc.field("s", "x")` that way, and
/// DuckDB pushes `WHERE s.x = 1` down as that expression.
struct ExpressionConsumer<'a> {
    inner: DefaultSubstraitConsumer<'a>,
    is_acero: bool,
}

#[async_trait]
impl SubstraitConsumer for ExpressionConsumer<'_> {
    async fn resolve_table_ref(
        &self,
        table_ref: &TableReference,
    ) -> datafusion_common::Result<Option<Arc<dyn TableProvider>>> {
        self.inner.resolve_table_ref(table_ref).await
    }

    fn get_extensions(&self) -> &Extensions {
        self.inner.get_extensions()
    }

    fn get_function_registry(&self) -> &impl FunctionRegistry {
        self.inner.get_function_registry()
    }

    fn push_outer_schema(&self, schema: Arc<DFSchema>) {
        self.inner.push_outer_schema(schema)
    }

    fn pop_outer_schema(&self) {
        self.inner.pop_outer_schema()
    }

    fn get_outer_schema(&self, steps_out: usize) -> Option<Arc<DFSchema>> {
        self.inner.get_outer_schema(steps_out)
    }

    async fn consume_extension_leaf(
        &self,
        rel: &ExtensionLeafRel,
    ) -> datafusion_common::Result<LogicalPlan> {
        self.inner.consume_extension_leaf(rel).await
    }

    async fn consume_extension_single(
        &self,
        rel: &ExtensionSingleRel,
    ) -> datafusion_common::Result<LogicalPlan> {
        self.inner.consume_extension_single(rel).await
    }

    async fn consume_extension_multi(
        &self,
        rel: &ExtensionMultiRel,
    ) -> datafusion_common::Result<LogicalPlan> {
        self.inner.consume_extension_multi(rel).await
    }

    fn push_lambda_parameters(
        &self,
        lambda_parameters: &[Type],
        input_schema: &DFSchema,
    ) -> datafusion_common::Result<Vec<String>> {
        self.inner
            .push_lambda_parameters(lambda_parameters, input_schema)
    }

    fn pop_lambda_parameters(&self) {
        self.inner.pop_lambda_parameters()
    }

    fn lambda_variable(
        &self,
        steps_out: usize,
        field_idx: usize,
    ) -> datafusion_common::Result<Expr> {
        self.inner.lambda_variable(steps_out, field_idx)
    }

    async fn consume_singular_or_list(
        &self,
        expr: &SingularOrList,
        input_schema: &DFSchema,
    ) -> datafusion_common::Result<Expr> {
        // Acero drops Arrow's skip_nulls option when serializing is_in as SQL IN.
        // Both null matching modes have the same encoding, so neither is safe to infer.
        if self.is_acero
            && expr.options.iter().any(|option| {
                matches!(
                    &option.rex_type,
                    Some(RexType::Literal(Literal {
                        literal_type: Some(LiteralType::Null(_)),
                        ..
                    }))
                )
            })
        {
            return not_impl_err!(
                "PyArrow is_in filters with nulls in the value set are not supported: \
                 PyArrow's Substrait serializer discards skip_nulls. Use a null-free \
                 value set with an explicit is_null() expression, or a SQL filter"
            );
        }
        from_singular_or_list(self, expr, input_schema).await
    }

    async fn consume_scalar_function(
        &self,
        expr: &datafusion_substrait::substrait::proto::expression::ScalarFunction,
        input_schema: &DFSchema,
    ) -> datafusion_common::Result<Expr> {
        // DataFusion drops function options and matches strings case-sensitively.
        // Substrait has a consumer reject an option whose preferences it cannot follow.
        if let Some(option) = expr.options.iter().find(|option| {
            option.name.eq_ignore_ascii_case("case_sensitivity")
                && !option
                    .preference
                    .iter()
                    .any(|value| value.eq_ignore_ascii_case("CASE_SENSITIVE"))
        }) {
            let function = self
                .inner
                .get_extensions()
                .functions
                .get(&expr.function_reference)
                .map_or("<unknown>", String::as_str);
            return not_impl_err!(
                "function `{function}` asks for {} {:?}, but Lance evaluates it case-sensitively",
                option.name,
                option.preference
            );
        }
        from_scalar_function(self, expr, input_schema).await
    }

    async fn consume_field_reference(
        &self,
        field_ref: &FieldReference,
        input_schema: &DFSchema,
    ) -> datafusion_common::Result<Expr> {
        let (
            Some(ReferenceType::DirectReference(ReferenceSegment {
                reference_type: Some(reference_segment::ReferenceType::StructField(column)),
            })),
            None | Some(RootType::RootReference(_)),
        ) = (&field_ref.reference_type, &field_ref.root_type)
        else {
            return from_field_reference(self, field_ref, input_schema).await;
        };
        let index = usize::try_from(column.field)
            .ok()
            .filter(|index| *index < input_schema.fields().len())
            .ok_or_else(|| {
                plan_datafusion_err!(
                    "field reference {} is out of range for {} input fields",
                    column.field,
                    input_schema.fields().len()
                )
            })?;
        // Select the column as DataFusion would, then each struct field with the
        // `get_field` call the SQL planner builds for `s.x`.
        let (qualifier, field) = input_schema.qualified_field(index);
        let mut expr = Expr::Column(Column::from((qualifier, field)));
        let mut data_type = field.data_type();
        let mut segment = column.child.as_deref();
        while let Some(current) = segment {
            let Some(reference_segment::ReferenceType::StructField(child)) =
                &current.reference_type
            else {
                return not_impl_err!(
                    "field reference into {expr} uses a segment other than a struct field"
                );
            };
            let DataType::Struct(children) = data_type else {
                return plan_err!(
                    "field reference selects field {} of {expr}, which is {data_type}, not a struct",
                    child.field
                );
            };
            let child_field = usize::try_from(child.field)
                .ok()
                .and_then(|index| children.get(index))
                .ok_or_else(|| {
                    plan_datafusion_err!(
                        "field reference selects field {} of {expr}, which has {} fields",
                        child.field,
                        children.len()
                    )
                })?;
            expr = Expr::ScalarFunction(ScalarFunction {
                args: vec![
                    expr,
                    Expr::Literal(ScalarValue::Utf8(Some(child_field.name().clone())), None),
                ],
                func: Arc::new(ScalarUDF::new_from_impl(GetFieldFunc::default())),
            });
            data_type = child_field.data_type();
            segment = child.child.as_deref();
        }
        Ok(expr)
    }
}

/// Give every `IN` in a filter from Acero the result of Arrow's `is_in`, which is false
/// for a null value where SQL `IN` is null.
///
/// A filter drops the row for either result, and AND/OR keep it that way, so an `IN` in
/// those positions stays as it is. Any other parent, such as NOT, can tell them apart.
fn restore_arrow_in_list_nulls(filter: Expr) -> datafusion_common::Result<Expr> {
    fn false_for_null(expr: Expr) -> datafusion_common::Result<Transformed<Expr>> {
        let Expr::InList(list) = &expr else {
            return Ok(Transformed::no(expr));
        };
        let is_field = match list.expr.as_ref() {
            Expr::Column(_) => true,
            Expr::ScalarFunction(function) => function.name() == "get_field",
            _ => false,
        };
        Ok(Transformed::yes(if is_field {
            list.expr.as_ref().clone().is_not_null().and(expr)
        } else {
            // Use a computed operand only once. Repeating it would double the filter at
            // every level of nested lists.
            expr.is_true()
        }))
    }

    let restored = filter.transform_down(|expr| {
        if let Expr::BinaryExpr(BinaryExpr {
            op: Operator::And | Operator::Or,
            ..
        }) = &expr
        {
            return Ok(Transformed::no(expr));
        }
        let mut restored = expr.map_children(|child| child.transform_up(false_for_null))?;
        restored.tnr = TreeNodeRecursion::Jump;
        Ok(restored)
    })?;
    Ok(restored.data)
}

/// The single-expression case of `from_substrait_extended_expr`, decoded with
/// [`ExpressionConsumer`].
async fn decode_filter(
    state: &SessionState,
    extended_expr: &ExtendedExpression,
) -> datafusion_common::Result<Expr> {
    let extensions = Extensions::try_from(&extended_expr.extensions)?;
    if !extensions.type_variations.is_empty() {
        return not_impl_err!("Type variation extensions are not supported");
    }
    let consumer = ExpressionConsumer {
        inner: DefaultSubstraitConsumer::new(&extensions, state),
        is_acero: is_acero(extended_expr),
    };
    let Some(base_schema) = &extended_expr.base_schema else {
        return plan_err!(
            "required property `base_schema` missing from Substrait ExtendedExpression message"
        );
    };
    let input_schema = from_substrait_named_struct(&consumer, base_schema)?;
    let [
        ExpressionReference {
            expr_type: Some(ExprType::Expression(expr)),
            ..
        },
    ] = extended_expr.referred_expr.as_slice()
    else {
        return plan_err!("Substrait filter must contain exactly one scalar expression");
    };
    let mut expr = consumer.consume_expression(expr, &input_schema).await?;
    if consumer.is_acero {
        reject_conditional_on_microsecond_time(&expr, &input_schema)?;
        expr = restore_arrow_in_list_nulls(expr)?;
    }
    // Type-check against the input, as `from_substrait_extended_expr` does.
    expr.to_field(&input_schema)?;
    Ok(expr)
}

/// Reject a PyArrow filter that has both a conditional and a `time64[us]` value.
///
/// PyArrow's `if_else` returns null when its condition is null, but `case_when` takes the else
/// branch, as SQL does. PyArrow writes both as the same expression, so evaluating an `if_else`
/// as `CASE` can select, or delete, rows that PyArrow leaves out. Such filters on the other
/// types were already accepted.
fn reject_conditional_on_microsecond_time(
    filter: &Expr,
    schema: &DFSchema,
) -> datafusion_common::Result<()> {
    if filter.exists(|expr| Ok(matches!(expr, Expr::Case(_))))?
        && reads_microsecond_time(filter, schema)?
    {
        return not_impl_err!(
            "PyArrow if_else and case_when filters with time64[us] values are not supported: \
             PyArrow's Substrait serializer does not record which rows a null condition \
             selects. Combine comparisons with &, | and is_null(), or use a SQL filter"
        );
    }
    Ok(())
}

fn reads_microsecond_time(filter: &Expr, schema: &DFSchema) -> datafusion_common::Result<bool> {
    let mut found = false;
    filter.apply(|expr| {
        if holds_microsecond_time(&expr.get_type(schema)?) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        // Selecting a struct field does not read its siblings, so leave out the parent struct.
        // A computed parent can read a time value itself, so it is still visited.
        Ok(if stored_type(expr, schema.as_arrow()).is_some() {
            TreeNodeRecursion::Jump
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    Ok(found)
}

fn holds_microsecond_time(data_type: &DataType) -> bool {
    match data_type {
        DataType::Time64(TimeUnit::Microsecond) => true,
        DataType::List(field) | DataType::Map(field, _) => {
            holds_microsecond_time(field.data_type())
        }
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| holds_microsecond_time(field.data_type())),
        _ => false,
    }
}

/// Whether PyArrow (Acero) produced the message.
fn is_acero(extended_expr: &ExtendedExpression) -> bool {
    extended_expr
        .version
        .as_ref()
        .is_some_and(|version| version.producer.starts_with("Acero "))
}

/// The stored type of a column, or of a struct field selected from one.
fn stored_type<'a>(expr: &Expr, schema: &'a ArrowSchema) -> Option<&'a DataType> {
    match expr {
        Expr::Column(column) => Some(schema.field_with_name(&column.name).ok()?.data_type()),
        Expr::ScalarFunction(ScalarFunction { func, args }) if func.name() == "get_field" => {
            let [parent, Expr::Literal(ScalarValue::Utf8(Some(name)), _)] = args.as_slice() else {
                return None;
            };
            let DataType::Struct(children) = stored_type(parent, schema)? else {
                return None;
            };
            children.find(name).map(|(_, child)| child.data_type())
        }
        _ => None,
    }
}

/// A float from an `is_in` value set as a value of the column's type, or `None`
/// if that type does not hold it.
///
/// An integer column holds a whole number in its range, and reads `-0.0` as 0. A
/// `float32` column takes the nearest `float32`, which is an infinity or zero for a
/// value outside its range.
fn narrow_is_in_value(value: &ScalarValue, column_type: &DataType) -> Option<ScalarValue> {
    let float = match value {
        ScalarValue::Float32(Some(value)) => f64::from(*value),
        ScalarValue::Float64(Some(value)) => *value,
        _ => return None,
    };
    if *column_type == DataType::Float32 {
        return Some(ScalarValue::Float32(Some(float as f32)));
    }
    if !column_type.is_integer() {
        return None;
    }
    // The cast drops a fraction, so keep only a value that survives the round trip.
    let whole = ScalarValue::Float64(Some(float))
        .cast_to(column_type)
        .ok()?;
    // Compare as numbers. `ScalarValue` compares floats by their bits, and would
    // find that 0 is not -0.0.
    match whole.cast_to(&DataType::Float64).ok()? {
        ScalarValue::Float64(Some(round_trip)) if round_trip == float => Some(whole),
        _ => None,
    }
}

/// Compare each PyArrow `is_in` value set in the type of its column.
///
/// PyArrow writes `is_in` as a column, or a struct field of one, and a list of
/// literals in the value set's type, with no cast. Left alone, a `float32` or
/// integer column is widened to `float64` to meet a float list, so `0.1` misses
/// the `float32` nearest to it and an integer above 2^53 matches its neighbors.
/// PyArrow itself casts the value set to the column's type. Do the same when
/// every value fits that type, and leave the list as it is otherwise.
fn narrow_is_in_lists(filter: Expr, schema: &ArrowSchema) -> datafusion_common::Result<Expr> {
    filter
        .transform(|expr| {
            let Expr::InList(InList {
                expr: column,
                list,
                negated,
            }) = &expr
            else {
                return Ok(Transformed::no(expr));
            };
            let Some(column_type) = stored_type(column, schema) else {
                return Ok(Transformed::no(expr));
            };
            let narrowed = list
                .iter()
                .map(|item| match item {
                    Expr::Literal(value, metadata) => narrow_is_in_value(value, column_type)
                        .map(|value| Expr::Literal(value, metadata.clone())),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>();
            let Some(narrowed) = narrowed else {
                return Ok(Transformed::no(expr));
            };
            Ok(Transformed::yes(Expr::InList(InList::new(
                column.clone(),
                narrowed,
                *negated,
            ))))
        })
        .map(|transformed| transformed.data)
}

/// Convert a Substrait ExtendedExpressions message into a DF Expr
///
/// The ExtendedExpressions message must contain a single scalar expression
pub async fn parse_substrait(
    expr: &[u8],
    input_schema: Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<Expr> {
    let mut envelope = ExtendedExpression::decode(expr)?;
    if envelope.referred_expr.is_empty() {
        return Err(Error::invalid_input_source(
            "the provided substrait expression is empty (contains no expressions)".into(),
        ));
    }
    if envelope.referred_expr.len() > 1 {
        return Err(Error::invalid_input_source(
            format!(
                "the provided substrait expression had {} expressions when only 1 was expected",
                envelope.referred_expr.len()
            )
            .into(),
        ));
    }
    let mut expr = match &envelope.referred_expr[0].expr_type {
        None => Err(Error::invalid_input_source(
            "the provided substrait had an expression but was missing an expr_type".into(),
        )),
        Some(ExprType::Expression(expr)) => Ok(expr.clone()),
        _ => Err(Error::invalid_input_source(
            "the provided substrait was not a scalar expression".into(),
        )),
    }?;
    let acero_types = acero_types(&envelope);

    // The Substrait may have come from a producer that uses extension types that DF doesn't support (e.g.
    // from pyarrow) so we need to remove them and remap expr references (since they are indexes into the
    // schema and we may have removed some fields)
    // `base_schema` is optional in the Substrait proto, and a filter without
    // one used to panic here instead of reporting the malformed input.
    let Some(base_schema) = envelope.base_schema.as_mut() else {
        return Err(Error::invalid_input_source(
            "the provided substrait expression was missing its base schema".into(),
        ));
    };
    let substrait_schema = if let Some(struct_type) = &mut base_schema.r#struct {
        for field in &mut struct_type.types {
            validate_schema_types(field)?;
            normalize_deprecated_timestamp_type(field);
            resolve_acero_type(field, &acero_types);
        }
        let (substrait_schema, _, index_mapping) =
            remove_extension_types(base_schema, input_schema.clone())?;

        // Always walk the expression: this also rejects operators we cannot push down and
        // normalizes literals. When no fields were removed the mapping is the identity, so the
        // remap itself is a no-op.
        normalize_expr(&mut expr, &index_mapping, &acero_types)?;

        substrait_schema
    } else {
        base_schema.clone()
    };

    let extended_expr = ExtendedExpression {
        base_schema: Some(substrait_schema),
        referred_expr: vec![ExpressionReference {
            output_names: envelope.referred_expr[0].output_names.clone(),
            expr_type: Some(ExprType::Expression(expr)),
        }],
        ..envelope
    };

    let filter = decode_filter(&decode_state(state)?, &extended_expr).await?;
    if is_acero(&extended_expr) {
        return Ok(narrow_is_in_lists(filter, &input_schema)?);
    }
    Ok(filter)
}

/// The number of names Substrait lists for the struct fields inside a value of
/// `data_type`, not counting the name of the value itself.
fn nested_name_count(data_type: &DataType) -> usize {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .map(|field| 1 + nested_name_count(field.data_type()))
            .sum(),
        DataType::List(item) | DataType::LargeList(item) => nested_name_count(item.data_type()),
        // The key and value are not named, only the struct fields inside them.
        DataType::Map(entries, _) => match entries.data_type() {
            DataType::Struct(key_value) => key_value
                .iter()
                .map(|field| nested_name_count(field.data_type()))
                .sum(),
            _ => 0,
        },
        _ => 0,
    }
}

/// Parse Substrait Plan bytes containing an AggregateRel.
pub async fn parse_substrait_aggregate(
    bytes: &[u8],
    input_schema: Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<Aggregate> {
    let plan = Plan::decode(bytes)?;
    let (aggregate_rel, output_names) = extract_aggregate_from_plan(&plan)?;
    let extensions = Extensions::try_from(&plan.extensions)?;

    let df_schema = DFSchema::try_from(input_schema.as_ref().clone())?;
    let mut agg =
        parse_aggregate_rel_with_extensions(&aggregate_rel, input_schema, state, &extensions)
            .await?;

    // Apply aliases from RelRoot.names to expressions. The names are depth-first:
    // the fields inside a struct follow the name of the output column that holds
    // them. Also accept plans that name only the output columns.
    let has_nested_names = output_names.len() > agg.group_by.len() + agg.aggregates.len();
    let mut names = output_names.into_iter();
    for expr in agg.group_by.iter_mut().chain(&mut agg.aggregates) {
        let Some(name) = names.next() else { break };
        if has_nested_names {
            let nested = nested_name_count(&expr.get_type(&df_schema)?);
            names.by_ref().take(nested).for_each(drop);
        }
        *expr = expr.clone().alias(name);
    }

    Ok(agg)
}

fn extract_aggregate_from_plan(plan: &Plan) -> Result<(Box<AggregateRel>, Vec<String>)> {
    if plan.relations.is_empty() {
        return Err(Error::invalid_input("Substrait Plan has no relations"));
    }

    let plan_rel = &plan.relations[0];
    let (rel, output_names) = match &plan_rel.rel_type {
        Some(datafusion_substrait::substrait::proto::plan_rel::RelType::Root(root)) => {
            (root.input.as_ref(), root.names.clone())
        }
        Some(datafusion_substrait::substrait::proto::plan_rel::RelType::Rel(rel)) => {
            (Some(rel), vec![])
        }
        None => (None, vec![]),
    };

    let rel = rel.ok_or_else(|| Error::invalid_input("Plan relation has no input"))?;

    match &rel.rel_type {
        Some(RelType::Aggregate(agg)) => Ok((agg.clone(), output_names)),
        Some(other) => Err(Error::invalid_input(format!(
            "Expected Substrait AggregateRel, got {:?}",
            std::mem::discriminant(other)
        ))),
        None => Err(Error::invalid_input("Substrait Rel has no rel_type")),
    }
}

// The scanner supplies the rows and resolves field indices against the dataset
// schema. A read can name that input, but cannot change rows or remap fields.
fn is_plain_aggregate_read(read: &ReadRel) -> bool {
    let table_extension = match &read.read_type {
        None => None,
        Some(ReadType::NamedTable(table)) => table.advanced_extension.as_ref(),
        Some(_) => return false,
    };
    let common = read.common.as_ref();
    // DataFusion can emit an explicit projection even for COUNT(*) or a
    // scan of every column. Keeping a prefix preserves every field index.
    let projection = read.projection.as_ref().and_then(|p| p.select.as_ref());
    if let Some(select) = projection {
        for (index, item) in select.struct_items.iter().enumerate() {
            if item.field as usize != index || item.child.is_some() {
                return false;
            }
        }
    }
    if let Some(EmitKind::Emit(emit)) = common.and_then(|c| c.emit_kind.as_ref()) {
        for (index, &field) in emit.output_mapping.iter().enumerate() {
            if field as usize != index {
                return false;
            }
        }
    }
    read.filter.is_none()
        && read.best_effort_filter.is_none()
        && [
            table_extension,
            read.advanced_extension.as_ref(),
            common.and_then(|c| c.advanced_extension.as_ref()),
        ]
        .into_iter()
        .flatten()
        .all(|extension| extension.enhancement.is_none())
}

/// Parse an AggregateRel proto with provided extensions.
///
/// The input may be omitted or a plain table read with dataset field positions.
/// Apply row filters on the scanner.
pub async fn parse_aggregate_rel_with_extensions(
    aggregate_rel: &AggregateRel,
    input_schema: Arc<ArrowSchema>,
    state: &SessionState,
    extensions: &Extensions,
) -> Result<Aggregate> {
    if let Some(input) = &aggregate_rel.input {
        let kind = input.rel_type.as_ref().ok_or_else(|| {
            Error::invalid_input("Substrait AggregateRel input is missing its relation type")
        })?;
        if !matches!(kind, RelType::Read(read) if is_plain_aggregate_read(read)) {
            return Err(Error::not_supported(
                "Substrait AggregateRel input must be a plain ReadRel with unchanged field positions. \
                 Use the scanner filter for WHERE clauses.",
            ));
        }
    }
    let df_schema = DFSchema::try_from(input_schema.as_ref().clone())?;
    let state = decode_state(state)?;
    // Use checked field references for sort keys. The default consumer
    // indexes the input schema directly, even for a malformed field index.
    let consumer = ExpressionConsumer {
        inner: DefaultSubstraitConsumer::new(extensions, &state),
        is_acero: false,
    };
    let group_by = parse_groupings(aggregate_rel, &df_schema, &consumer.inner).await?;
    let aggregates = parse_measures(aggregate_rel, &df_schema, &consumer).await?;

    let aggregate = Aggregate::new(group_by, aggregates);
    match aggregate_rel
        .common
        .as_ref()
        .and_then(|c| c.emit_kind.as_ref())
    {
        Some(EmitKind::Emit(emit)) => apply_aggregate_emit(aggregate, &emit.output_mapping),
        _ => Ok(aggregate),
    }
}

// Aggregate emits all grouping keys before its measures. We can fold a
// projection into those expressions only if it preserves the grouping itself.
fn apply_aggregate_emit(aggregate: Aggregate, mapping: &[i32]) -> Result<Aggregate> {
    let key_count = aggregate.group_by.len();
    let field_count = key_count + aggregate.aggregates.len();
    if mapping.is_empty() || mapping.len() < key_count {
        return Err(Error::not_supported(
            "Substrait aggregate output mapping must retain all grouping keys and at least one output",
        ));
    }
    if mapping
        .iter()
        .map(|&field| field as usize)
        .eq(0..field_count)
    {
        return Ok(aggregate);
    }
    let mut fields = aggregate
        .group_by
        .into_iter()
        .chain(aggregate.aggregates)
        .map(Some)
        .collect::<Vec<_>>();
    let mut output = Vec::with_capacity(mapping.len());
    for (position, &index) in mapping.iter().enumerate() {
        let Some(field) = fields.get_mut(index as usize) else {
            return Err(Error::invalid_input(format!(
                "Substrait aggregate output mapping index {index} is outside {field_count} output fields"
            )));
        };
        if (position < key_count) != ((index as usize) < key_count) {
            return Err(Error::not_supported(
                "Substrait aggregate output mapping must retain all grouping keys before the measures",
            ));
        }
        output.push(field.take().ok_or_else(|| Error::not_supported(format!(
            "Substrait aggregate output mapping repeats field {index}; this requires a post-aggregate projection"
        )))?);
    }
    let measures = output.split_off(key_count);
    Ok(Aggregate::new(output, measures))
}

/// Parse an AggregateRel proto with default extensions.
pub async fn parse_aggregate_rel(
    aggregate_rel: &AggregateRel,
    input_schema: Arc<ArrowSchema>,
    state: &SessionState,
) -> Result<Aggregate> {
    let extensions = Extensions::default();
    parse_aggregate_rel_with_extensions(aggregate_rel, input_schema, state, &extensions).await
}

async fn parse_groupings(
    agg_rel: &AggregateRel,
    schema: &DFSchema,
    consumer: &DefaultSubstraitConsumer<'_>,
) -> Result<Vec<Expr>> {
    if agg_rel.groupings.len() > 1 {
        return Err(Error::not_supported(format!(
            "Substrait aggregates with multiple grouping sets are not supported (got {})",
            agg_rel.groupings.len()
        )));
    }
    let mut group_exprs = Vec::new();

    // First, handle the new-style grouping_expressions + expression_references
    if !agg_rel.grouping_expressions.is_empty() {
        for grouping in &agg_rel.groupings {
            for expr_ref in &grouping.expression_references {
                let idx = *expr_ref as usize;
                if idx >= agg_rel.grouping_expressions.len() {
                    return Err(Error::invalid_input(format!(
                        "Grouping expression reference {} out of bounds (max: {})",
                        idx,
                        agg_rel.grouping_expressions.len()
                    )));
                }
                let expr = &agg_rel.grouping_expressions[idx];
                let df_expr = from_substrait_rex(consumer, expr, schema)
                    .await
                    .map_err(|e| {
                        Error::invalid_input(format!("Failed to parse grouping expression: {}", e))
                    })?;
                group_exprs.push(df_expr);
            }
        }
    } else {
        // Fallback to deprecated inline grouping_expressions within each Grouping
        #[allow(deprecated)]
        for grouping in &agg_rel.groupings {
            for expr in &grouping.grouping_expressions {
                let df_expr = from_substrait_rex(consumer, expr, schema)
                    .await
                    .map_err(|e| {
                        Error::invalid_input(format!("Failed to parse grouping expression: {}", e))
                    })?;
                group_exprs.push(df_expr);
            }
        }
    }

    Ok(group_exprs)
}

async fn parse_measures(
    agg_rel: &AggregateRel,
    schema: &DFSchema,
    sort_consumer: &ExpressionConsumer<'_>,
) -> Result<Vec<Expr>> {
    let consumer = &sort_consumer.inner;
    let mut aggregates = Vec::new();

    for measure in &agg_rel.measures {
        if let Some(agg_func) = &measure.measure {
            // Parse optional filter
            let filter = if let Some(filter_expr) = &measure.filter {
                let df_filter = from_substrait_rex(consumer, filter_expr, schema)
                    .await
                    .map_err(|e| {
                        Error::invalid_input(format!("Failed to parse measure filter: {}", e))
                    })?;
                Some(Box::new(df_filter))
            } else {
                None
            };

            // DataFusion 55 unwraps both the expression and the direction
            // in from_substrait_sorts. Validate both before calling it.
            for (i, key) in agg_func.sorts.iter().enumerate() {
                if key.expr.is_none() {
                    return Err(Error::invalid_input(format!(
                        "aggregate sort key {i} is missing its expression"
                    )));
                }
                let direction = match key.sort_kind {
                    Some(SortKind::Direction(dir)) => SortDirection::try_from(dir).ok(),
                    Some(SortKind::ComparisonFunctionReference(id)) => {
                        return Err(Error::not_supported(format!(
                            "aggregate sort key {i} uses comparison function {id}"
                        )));
                    }
                    None => None,
                };
                if direction == Some(SortDirection::Clustered) {
                    return Err(Error::not_supported(format!(
                        "aggregate sort key {i} uses clustered ordering"
                    )));
                }
                if matches!(direction, None | Some(SortDirection::Unspecified)) {
                    return Err(Error::invalid_input(format!(
                        "aggregate sort key {i} has missing or invalid direction: {:?}",
                        key.sort_kind
                    )));
                }
            }
            let order_by = from_substrait_sorts(sort_consumer, &agg_func.sorts, schema).await?;

            // Check for DISTINCT invocation
            let distinct = matches!(
                agg_func.invocation,
                i if i == datafusion_substrait::substrait::proto::aggregate_function::AggregationInvocation::Distinct as i32
            );
            // DataFusion rewrites zero-argument COUNT to COUNT(1). Doing that
            // for DISTINCT would silently turn a missing argument into a value.
            if distinct && agg_func.arguments.is_empty() {
                return Err(Error::invalid_input(
                    "DISTINCT aggregate requires an argument",
                ));
            }

            // Convert Substrait AggregateFunction to DataFusion Expr
            let df_expr =
                from_substrait_agg_func(consumer, agg_func, schema, filter, order_by, distinct)
                    .await
                    .map_err(|e| {
                        Error::invalid_input(format!("Failed to parse aggregate function: {}", e))
                    })?;

            // DataFusion drops aggregate options, so an IGNORE NULLS request
            // would otherwise silently change the selected values.
            if let Some(option) = agg_func.options.first()
                && let Expr::AggregateFunction(function) = df_expr.as_ref()
                && (function.func.inner().is::<FirstValue>()
                    || function.func.inner().is::<LastValue>()
                    || (!function.params.order_by.is_empty()
                        && (function.func.inner().is::<ArrayAgg>()
                            || function.func.inner().is::<StringAgg>())))
            {
                return Err(Error::not_supported(format!(
                    "{} does not support Substrait option {} {:?}",
                    function.func.name(),
                    option.name,
                    option.preference
                )));
            }
            aggregates.push(df_expr.as_ref().clone());
        }
    }

    Ok(aggregates)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{
        Array, Float64Array, Int32Array, ListArray, RecordBatch, cast::AsArray, types::Float64Type,
    };
    use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
    use datafusion::{
        execution::SessionState,
        functions::expr_fn::starts_with,
        logical_expr::{BinaryExpr, Case, Operator},
        prelude::{Expr, SessionContext, col, lit, not},
    };
    use datafusion_common::{
        Column, ScalarValue,
        tree_node::{TreeNode, TreeNodeRecursion},
    };
    use datafusion_functions::core::expr_ext::FieldAccessor;
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;
    use datafusion_substrait::substrait::proto::{
        Expression, ExpressionReference, ExtendedExpression, FunctionArgument, FunctionOption,
        NamedStruct, Type, Version,
        expression::{
            Cast, FieldReference, IfThen, Literal, Nested, ReferenceSegment, RexType,
            ScalarFunction,
            field_reference::{ReferenceType, RootReference, RootType},
            if_then::IfClause,
            literal::{self, LiteralType},
            nested::{self, NestedType},
            reference_segment::{self, ListElement, StructField},
        },
        expression_reference::ExprType,
        extensions::{
            SimpleExtensionDeclaration, SimpleExtensionUrn,
            simple_extension_declaration::{ExtensionFunction, MappingType},
        },
        function_argument::ArgType,
        r#type::{self, Boolean, I8, I32, Kind, Nullability, Struct},
    };
    use prost::Message;
    use rstest::rstest;

    use crate::planner::Planner;
    use crate::substrait::{encode_substrait, parse_substrait, validate_substrait_expr};

    fn session_state() -> SessionState {
        let ctx = SessionContext::new();
        ctx.state()
    }

    #[tokio::test]
    async fn test_substrait_conversion() {
        let expr = ExtendedExpression {
            version: Some(Version {
                major_number: 0,
                minor_number: 63,
                patch_number: 1,
                git_hash: "".to_string(),
                producer: "unit-test".to_string(),
            }),
            extension_urns: vec![
                SimpleExtensionUrn {
                    extension_urn_anchor: 1,
                    urn: "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml".to_string(),
                }
            ],
            extensions: vec![
                SimpleExtensionDeclaration {
                    mapping_type: Some(MappingType::ExtensionFunction(ExtensionFunction {
                        extension_urn_reference: 1,
                        function_anchor: 1,
                        name: "lt".to_string(),
                    })),
                }
            ],
            referred_expr: vec![ExpressionReference {
                output_names: vec!["filter_mask".to_string()],
                expr_type: Some(ExprType::Expression(Expression {
                    rex_type: Some(RexType::ScalarFunction(ScalarFunction {
                        function_reference: 1,
                        arguments: vec![
                            FunctionArgument {
                                arg_type: Some(ArgType::Value(Expression {
                                    rex_type: Some(RexType::Selection(Box::new(FieldReference {
                                        reference_type: Some(ReferenceType::DirectReference(ReferenceSegment {
                                            reference_type: Some(reference_segment::ReferenceType::StructField(Box::new(StructField { field: 0, child: None })))
                                        })),
                                        root_type: Some(RootType::RootReference(RootReference {}))
                                    })))
                                }))
                            },
                            FunctionArgument {
                                arg_type: Some(ArgType::Value(Expression {
                                    rex_type: Some(RexType::Literal(Literal {
                                        nullable: false,
                                        type_variation_reference: 0,
                                        literal_type: Some(LiteralType::I32(0))
                                    }))
                                }))
                            }
                        ],
                        options: vec![],
                        output_type: Some(Type {
                            kind: Some(Kind::Bool(Boolean {
                                type_variation_reference: 0,
                                nullability: Nullability::Required as i32,
                            })),
                        }),
                        #[allow(deprecated)]
                        args: vec![],
                    }))
                })),
            }],
            base_schema: Some(NamedStruct {
                names: vec!["x".to_string()],
                r#struct: Some(Struct {
                    types: vec![Type {
                        kind: Some(Kind::I32(I32 {
                            type_variation_reference: 0,
                            nullability: Nullability::Nullable as i32,
                        })),
                    }],
                    type_variation_reference: 0,
                    nullability: Nullability::Required as i32,
                }),
            }),
            advanced_extensions: None,
            expected_type_urls: vec![],
        };
        let expr_bytes = expr.encode_to_vec();

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));

        let df_expr = parse_substrait(expr_bytes.as_slice(), schema, &session_state())
            .await
            .unwrap();

        let expected = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column(Column::new_unqualified("x"))),
            op: Operator::Lt,
            right: Box::new(Expr::Literal(ScalarValue::Int32(Some(0)), None)),
        });
        assert_eq!(df_expr, expected);
    }

    /// A base schema with no extension types needs no field pruning, which is the case that
    /// used to skip validation entirely.
    async fn parse_unpruned_expr(rex_type: RexType) -> lance_core::Result<Expr> {
        let expr = ExtendedExpression {
            version: Some(Version {
                major_number: 0,
                minor_number: 63,
                patch_number: 1,
                git_hash: "".to_string(),
                producer: "unit-test".to_string(),
            }),
            extension_urns: vec![],
            extensions: vec![],
            referred_expr: vec![ExpressionReference {
                output_names: vec!["filter_mask".to_string()],
                expr_type: Some(ExprType::Expression(Expression {
                    rex_type: Some(rex_type),
                })),
            }],
            base_schema: Some(NamedStruct {
                names: vec!["x".to_string()],
                r#struct: Some(Struct {
                    types: vec![Type {
                        kind: Some(Kind::I32(I32 {
                            type_variation_reference: 0,
                            nullability: Nullability::Nullable as i32,
                        })),
                    }],
                    type_variation_reference: 0,
                    nullability: Nullability::Required as i32,
                }),
            }),
            advanced_extensions: None,
            expected_type_urls: vec![],
        };

        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        parse_substrait(expr.encode_to_vec().as_slice(), schema, &session_state()).await
    }

    #[tokio::test]
    async fn test_unsupported_operator_rejected_without_pruning() {
        let err = parse_unpruned_expr(RexType::Subquery(Box::default()))
            .await
            .expect_err("subqueries should be rejected in filter expressions");
        assert!(
            err.to_string()
                .contains("Window functions or subqueries not allowed in filter expression"),
            "unexpected error: {err}"
        );

        let err = parse_unpruned_expr(RexType::Lambda(Box::default()))
            .await
            .expect_err("lambdas should be rejected in filter expressions");
        assert!(
            err.to_string()
                .contains("Lambda expressions not allowed in filter expression"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_unpruned_selection_without_explicit_root() {
        let expr = parse_unpruned_expr(RexType::Selection(Box::new(FieldReference {
            reference_type: Some(ReferenceType::DirectReference(ReferenceSegment {
                reference_type: Some(reference_segment::ReferenceType::StructField(Box::new(
                    StructField {
                        field: 0,
                        child: None,
                    },
                ))),
            })),
            root_type: None,
        })))
        .await
        .unwrap();

        assert_eq!(expr, Expr::Column(Column::new_unqualified("x")));
    }

    fn substrait_type(kind: Kind) -> Type {
        Type { kind: Some(kind) }
    }

    fn i32_type() -> Type {
        substrait_type(Kind::I32(I32 {
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        }))
    }

    fn struct_type(types: Vec<Type>) -> Type {
        substrait_type(Kind::Struct(Struct {
            types,
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        }))
    }

    /// `id: i32, meta: struct<x: i32, inner: struct<y: i32>>` as PyArrow encodes it, optionally
    /// with the placeholder Python substitutes for an unsupported column before `meta`.
    fn struct_schema(with_placeholder: bool) -> (NamedStruct, Arc<Schema>) {
        let meta_type = struct_type(vec![i32_type(), struct_type(vec![i32_type()])]);
        let inner = Fields::from(vec![Field::new("y", DataType::Int32, true)]);
        let meta = Field::new(
            "meta",
            DataType::Struct(Fields::from(vec![
                Field::new("x", DataType::Int32, true),
                Field::new("inner", DataType::Struct(inner), true),
            ])),
            true,
        );
        let (mut names, mut types, mut fields) = (
            vec!["id"],
            vec![i32_type()],
            vec![Field::new("id", DataType::Int32, true)],
        );
        if with_placeholder {
            names.push("__unlikely_name_placeholder_1");
            types.push(substrait_type(Kind::I8(I8 {
                type_variation_reference: 0,
                nullability: Nullability::Nullable as i32,
            })));
            fields.push(Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ));
        }
        names.extend(["meta", "x", "inner", "y"]);
        types.push(meta_type);
        fields.push(meta);
        let base_schema = NamedStruct {
            names: names.into_iter().map(String::from).collect(),
            r#struct: Some(Struct {
                types,
                type_variation_reference: 0,
                nullability: Nullability::Required as i32,
            }),
        };
        (base_schema, Arc::new(Schema::new(fields)))
    }

    /// A reference to column `path[0]`, then to struct field `path[1]` of it, and so on.
    fn struct_field_path(path: &[i32]) -> ReferenceSegment {
        let (field, rest) = path.split_first().unwrap();
        ReferenceSegment {
            reference_type: Some(reference_segment::ReferenceType::StructField(Box::new(
                StructField {
                    field: *field,
                    child: (!rest.is_empty()).then(|| Box::new(struct_field_path(rest))),
                },
            ))),
        }
    }

    fn selection(segment: ReferenceSegment) -> Expression {
        Expression {
            rex_type: Some(RexType::Selection(Box::new(FieldReference {
                reference_type: Some(ReferenceType::DirectReference(segment)),
                root_type: Some(RootType::RootReference(RootReference {})),
            }))),
        }
    }

    async fn parse_struct_schema_expr(
        with_placeholder: bool,
        filter: Expression,
    ) -> lance_core::Result<Expr> {
        let (base_schema, input_schema) = struct_schema(with_placeholder);
        let expr = ExtendedExpression {
            version: None,
            extension_urns: vec![],
            extensions: vec![],
            referred_expr: vec![ExpressionReference {
                output_names: vec!["filter_mask".to_string()],
                expr_type: Some(ExprType::Expression(filter)),
            }],
            base_schema: Some(base_schema),
            advanced_extensions: None,
            expected_type_urls: vec![],
        };
        parse_substrait(
            expr.encode_to_vec().as_slice(),
            input_schema,
            &session_state(),
        )
        .await
    }

    /// PyArrow encodes `pc.field("meta", "x")` as a reference to `meta` with a child segment.
    /// It decodes to the `get_field` chain the SQL planner builds for `meta.x`.
    #[rstest]
    #[case::struct_field(false, vec![1, 0], col("meta").field("x"))]
    #[case::nested_struct_field(false, vec![1, 1, 0], col("meta").field("inner").field("y"))]
    #[case::after_placeholder(true, vec![2, 0], col("meta").field("x"))]
    #[tokio::test]
    async fn test_struct_field_reference(
        #[case] with_placeholder: bool,
        #[case] path: Vec<i32>,
        #[case] expected: Expr,
    ) {
        let expr = parse_struct_schema_expr(with_placeholder, selection(struct_field_path(&path)))
            .await
            .unwrap();
        assert_eq!(expr, expected);
    }

    /// A list constructor holds expressions, so a reference inside it must also be remapped
    /// past the placeholder column.
    #[rstest]
    #[case::column(vec![2], col("meta"))]
    #[case::struct_field(vec![2, 0], col("meta").field("x"))]
    #[tokio::test]
    async fn test_reference_in_list_constructor(#[case] path: Vec<i32>, #[case] element: Expr) {
        let list = Expression {
            rex_type: Some(RexType::Nested(Nested {
                nullable: true,
                type_variation_reference: 0,
                nested_type: Some(NestedType::List(nested::List {
                    values: vec![selection(struct_field_path(&path))],
                })),
            })),
        };
        let expr = parse_struct_schema_expr(true, list).await.unwrap();
        let Expr::ScalarFunction(array) = &expr else {
            panic!("expected make_array, got {expr}");
        };
        assert_eq!(array.name(), "make_array");
        assert_eq!(array.args, vec![element]);
    }

    #[rstest]
    #[case::list_element(
        ReferenceSegment {
            reference_type: Some(reference_segment::ReferenceType::StructField(Box::new(
                StructField {
                    field: 1,
                    child: Some(Box::new(ReferenceSegment {
                        reference_type: Some(reference_segment::ReferenceType::ListElement(
                            Box::new(ListElement { offset: 0, child: None }),
                        )),
                    })),
                },
            ))),
        },
        "map/list nested references not supported in pushdown filters"
    )]
    #[case::missing_struct_field(struct_field_path(&[1, 2]), "field 2 of meta, which has 2 fields")]
    #[case::field_of_non_struct(struct_field_path(&[0, 0]), "field 0 of id, which is Int32, not a struct")]
    #[tokio::test]
    async fn test_invalid_struct_field_reference(
        #[case] segment: ReferenceSegment,
        #[case] message: &str,
    ) {
        let err = parse_struct_schema_expr(false, selection(segment))
            .await
            .unwrap_err();
        assert!(err.to_string().contains(message), "unexpected error: {err}");
    }

    /// The deprecated literal is always microseconds, but DataFusion reads the default
    /// variation reference as seconds.
    #[rstest]
    #[case::default_reference(0, TimeUnit::Microsecond)]
    #[case::milli_reference(1, TimeUnit::Millisecond)]
    #[case::micro_reference(2, TimeUnit::Microsecond)]
    #[case::nano_reference(3, TimeUnit::Nanosecond)]
    #[tokio::test]
    async fn test_deprecated_timestamp_literal_units(
        #[case] type_variation_reference: u32,
        #[case] expected_unit: TimeUnit,
    ) {
        const MICROS: i64 = 1_704_247_200_000_000;

        #[allow(deprecated)]
        let expr = parse_unpruned_expr(RexType::Literal(Literal {
            nullable: false,
            type_variation_reference,
            literal_type: Some(LiteralType::Timestamp(MICROS)),
        }))
        .await
        .unwrap();

        let expected = match expected_unit {
            TimeUnit::Millisecond => ScalarValue::TimestampMillisecond(Some(MICROS), None),
            TimeUnit::Microsecond => ScalarValue::TimestampMicrosecond(Some(MICROS), None),
            TimeUnit::Nanosecond => ScalarValue::TimestampNanosecond(Some(MICROS), None),
            other => panic!("unexpected time unit {other:?}"),
        };
        assert_eq!(expr, Expr::Literal(expected, None));
    }

    /// DataFusion has no consumer branch for the deprecated `timestamp_tz`, so it failed the
    /// filter outright rather than answering wrongly.
    #[tokio::test]
    async fn test_deprecated_timestamp_tz_literal() {
        const MICROS: i64 = 1_704_247_200_000_000;

        #[allow(deprecated)]
        let expr = parse_unpruned_expr(RexType::Literal(Literal {
            nullable: false,
            type_variation_reference: 0,
            literal_type: Some(LiteralType::TimestampTz(MICROS)),
        }))
        .await
        .unwrap();

        assert_eq!(
            expr,
            Expr::Literal(
                ScalarValue::TimestampMicrosecond(Some(MICROS), Some("UTC".into())),
                None
            )
        );
    }

    /// PyArrow writes a `time64("us")` literal as the deprecated `time`, for which DataFusion has
    /// no consumer branch.
    #[tokio::test]
    async fn test_deprecated_time_literal() {
        const NOON: i64 = 43_200_000_000;

        #[allow(deprecated)]
        let expr = parse_unpruned_expr(RexType::Literal(Literal {
            nullable: false,
            type_variation_reference: 0,
            literal_type: Some(LiteralType::Time(NOON)),
        }))
        .await
        .unwrap();

        assert_eq!(
            expr,
            Expr::Literal(ScalarValue::Time64Microsecond(Some(NOON)), None)
        );
    }

    fn substrait_literal(literal_type: LiteralType) -> Literal {
        Literal {
            literal_type: Some(literal_type),
            ..Default::default()
        }
    }

    /// The proto leaves these parts of a literal optional, but DataFusion unwraps them when it
    /// decodes the literal.
    #[rstest]
    #[case::empty_list(
        LiteralType::EmptyList(Default::default()),
        "empty list literal without an element type"
    )]
    #[case::map_without_key(
        LiteralType::Map(literal::Map {
            key_values: vec![literal::map::KeyValue {
                key: None,
                value: Some(substrait_literal(LiteralType::I32(1))),
            }],
        }),
        "map literal key"
    )]
    #[case::map_without_value(
        LiteralType::Map(literal::Map {
            key_values: vec![literal::map::KeyValue {
                key: Some(substrait_literal(LiteralType::I32(1))),
                value: None,
            }],
        }),
        "map literal value"
    )]
    #[case::empty_list_in_list(
        LiteralType::List(literal::List {
            values: vec![substrait_literal(LiteralType::EmptyList(Default::default()))],
        }),
        "empty list literal without an element type"
    )]
    #[case::empty_list_in_struct(
        LiteralType::Struct(literal::Struct {
            fields: vec![substrait_literal(LiteralType::EmptyList(Default::default()))],
        }),
        "empty list literal without an element type"
    )]
    #[tokio::test]
    async fn test_incomplete_literals_are_errors(
        #[case] literal_type: LiteralType,
        #[case] missing: &str,
    ) {
        let error = parse_unpruned_expr(RexType::Literal(substrait_literal(literal_type)))
            .await
            .unwrap_err();
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "{error}"
        );
        assert!(error.to_string().contains(missing), "{error}");
    }

    #[tokio::test]
    async fn test_empty_list_literal_with_element_type() {
        let expr = parse_unpruned_expr(RexType::Literal(substrait_literal(
            LiteralType::EmptyList(r#type::List {
                r#type: Some(Box::new(i32_type())),
                ..Default::default()
            }),
        )))
        .await
        .unwrap();

        assert_eq!(
            expr,
            Expr::Literal(
                ScalarValue::List(ScalarValue::new_list_nullable(&[], &DataType::Int32)),
                None
            )
        );
    }

    /// Cast targets use the same deprecated types, so they read the same unit as the literals.
    #[rstest]
    #[case::timestamp(
        Kind::Timestamp(r#type::Timestamp::default()),
        DataType::Timestamp(TimeUnit::Microsecond, None)
    )]
    #[case::timestamp_tz(
        Kind::TimestampTz(r#type::TimestampTz::default()),
        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    )]
    #[case::list_element(
        Kind::List(Box::new(r#type::List {
            r#type: Some(Box::new(Type {
                kind: Some(Kind::Timestamp(r#type::Timestamp::default())),
            })),
            ..Default::default()
        })),
        DataType::new_list(DataType::Timestamp(TimeUnit::Microsecond, None), true)
    )]
    #[case::struct_field(
        Kind::Struct(Struct {
            types: vec![Type {
                kind: Some(Kind::Timestamp(r#type::Timestamp {
                    nullability: Nullability::Required as i32,
                    ..Default::default()
                })),
            }],
            ..Default::default()
        }),
        DataType::Struct(Fields::from(vec![Field::new(
            "c0",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        )]))
    )]
    #[case::map_key_and_value(
        Kind::Map(Box::new(r#type::Map {
            key: Some(Box::new(Type {
                kind: Some(Kind::Timestamp(r#type::Timestamp::default())),
            })),
            value: Some(Box::new(Type {
                kind: Some(Kind::TimestampTz(r#type::TimestampTz::default())),
            })),
            ..Default::default()
        })),
        DataType::Map(
            Arc::new(Field::new_struct(
                "entries",
                vec![
                    Field::new("key", DataType::Timestamp(TimeUnit::Microsecond, None), false),
                    Field::new(
                        "value",
                        DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
                        true,
                    ),
                ],
                false,
            )),
            false,
        )
    )]
    #[tokio::test]
    #[allow(deprecated)]
    async fn test_deprecated_timestamp_cast_target(
        #[case] target: Kind,
        #[case] expected: DataType,
    ) {
        let expr = parse_unpruned_expr(RexType::Cast(Box::new(Cast {
            r#type: Some(Type { kind: Some(target) }),
            input: Some(Box::new(selection(struct_field_path(&[0])))),
            failure_behavior: 0,
        })))
        .await
        .unwrap();

        let Expr::Cast(cast) = expr else {
            panic!("expected a cast, got {expr:?}");
        };
        assert_eq!(cast.field.data_type(), &expected);
    }

    /// PyArrow before 16 declares `timestamp[us]` and `timestamp[us, UTC]` fields with the
    /// deprecated types, and every version does so for `time64[us]`, so they must decode even
    /// when the filter ignores them.
    #[rstest]
    #[case::timestamp(
        Kind::Timestamp(r#type::Timestamp {
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        }),
        ScalarValue::TimestampMicrosecond(Some(1), None)
    )]
    #[case::timestamp_tz(
        Kind::TimestampTz(r#type::TimestampTz {
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        }),
        ScalarValue::TimestampMicrosecond(Some(1), Some("UTC".into()))
    )]
    #[case::time(
        Kind::Time(r#type::Time {
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        }),
        ScalarValue::Time64Microsecond(Some(1))
    )]
    #[case::list_of_timestamp_tz(
        Kind::List(Box::new(r#type::List {
            r#type: Some(Box::new(substrait_type(Kind::TimestampTz(r#type::TimestampTz {
                type_variation_reference: 0,
                nullability: Nullability::Nullable as i32,
            })))),
            type_variation_reference: 0,
            nullability: Nullability::Nullable as i32,
        })),
        ScalarValue::List(ScalarValue::new_list_nullable(
            &[ScalarValue::TimestampMicrosecond(Some(1), Some("UTC".into()))],
            &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
        ))
    )]
    #[tokio::test]
    #[allow(deprecated)]
    async fn test_deprecated_timestamp_base_schema(
        #[case] declared: Kind,
        #[case] value: ScalarValue,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("ts", value.data_type(), true),
        ]));
        for expr in [col("x").gt(lit(1)), col("ts").gt(lit(value))] {
            let bytes = encode_substrait(expr.clone(), schema.clone(), &session_state()).unwrap();
            let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
            envelope
                .base_schema
                .as_mut()
                .unwrap()
                .r#struct
                .as_mut()
                .unwrap()
                .types[1] = substrait_type(declared.clone());
            let bytes = envelope.encode_to_vec();

            let decoded = parse_substrait(&bytes, schema.clone(), &session_state()).await;
            assert_eq!(decoded.unwrap(), expr);
        }
    }

    /// Optional message fields that a producer may legitimately omit must not panic the walker.
    #[tokio::test]
    async fn test_unpruned_if_then_with_omitted_optional_fields() {
        let condition = Expression {
            rex_type: Some(RexType::Literal(Literal {
                nullable: false,
                type_variation_reference: 0,
                literal_type: Some(LiteralType::Boolean(true)),
            })),
        };

        // A leading clause without `then` supplies the case expression, and `else` is optional.
        let expr = parse_unpruned_expr(RexType::IfThen(Box::new(IfThen {
            ifs: vec![IfClause {
                r#if: Some(condition),
                then: None,
            }],
            r#else: None,
        })))
        .await
        .unwrap();

        assert_eq!(
            expr,
            Expr::Case(Case {
                expr: Some(Box::new(Expr::Literal(
                    ScalarValue::Boolean(Some(true)),
                    None
                ))),
                when_then_expr: vec![],
                else_expr: None,
            })
        );
    }

    /// DataFusion only tolerates an omitted `then` on the leading clause, so a later clause
    /// missing one has to be rejected here rather than reaching the consumer.
    #[tokio::test]
    async fn test_unpruned_if_then_missing_nonleading_then() {
        let condition = || Expression {
            rex_type: Some(RexType::Literal(Literal {
                nullable: false,
                type_variation_reference: 0,
                literal_type: Some(LiteralType::Boolean(true)),
            })),
        };

        let err = parse_unpruned_expr(RexType::IfThen(Box::new(IfThen {
            ifs: vec![
                IfClause {
                    r#if: Some(condition()),
                    then: Some(condition()),
                },
                IfClause {
                    r#if: Some(condition()),
                    then: None,
                },
            ],
            r#else: None,
        })))
        .await
        .expect_err("a non-leading clause without `then` is not valid");

        assert!(
            err.to_string().contains("if clause result"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_expr_substrait_roundtrip() {
        let schema = arrow_schema::Schema::new(vec![Field::new("x", DataType::Int32, true)]);
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column(Column::new_unqualified("x"))),
            op: Operator::Lt,
            right: Box::new(Expr::Literal(ScalarValue::Int32(Some(0)), None)),
        });

        let bytes =
            encode_substrait(expr.clone(), Arc::new(schema.clone()), &session_state()).unwrap();

        let decoded = parse_substrait(bytes.as_slice(), Arc::new(schema.clone()), &session_state())
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    #[tokio::test]
    async fn test_encode_substrait_is_byte_stable() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let expr = col("a").eq(lit(1_i32)).or(col("b").gt(lit(5_i32)));
        let state = session_state();

        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();
        for _ in 1..20 {
            assert_eq!(
                encode_substrait(expr.clone(), schema.clone(), &state).unwrap(),
                bytes
            );
        }
        let decoded = parse_substrait(&bytes, schema, &state).await.unwrap();
        assert_eq!(decoded, expr);
    }

    #[rstest]
    #[case::float32(DataType::Float32, vec![0.1, 0.7], Some(vec![
        ScalarValue::Float32(Some(0.1_f64 as f32)),
        ScalarValue::Float32(Some(0.7_f64 as f32)),
    ]))]
    #[case::float32_infinity(DataType::Float32, vec![f64::INFINITY], Some(vec![
        ScalarValue::Float32(Some(f32::INFINITY)),
    ]))]
    #[case::float32_overflow(DataType::Float32, vec![0.1, 1e300, -1e300], Some(vec![
        ScalarValue::Float32(Some(0.1_f64 as f32)),
        ScalarValue::Float32(Some(f32::INFINITY)),
        ScalarValue::Float32(Some(f32::NEG_INFINITY)),
    ]))]
    #[case::float32_underflow(DataType::Float32, vec![0.1, 1e-50, -1e-50], Some(vec![
        ScalarValue::Float32(Some(0.1_f64 as f32)),
        ScalarValue::Float32(Some(0.0)),
        ScalarValue::Float32(Some(-0.0)),
    ]))]
    #[case::int64(DataType::Int64, vec![9_007_199_254_740_992.0], Some(vec![
        ScalarValue::Int64(Some(1 << 53)),
    ]))]
    #[case::int64_negative_zero(DataType::Int64, vec![-0.0, 9_007_199_254_740_992.0], Some(vec![
        ScalarValue::Int64(Some(0)),
        ScalarValue::Int64(Some(1 << 53)),
    ]))]
    #[case::uint64_negative_zero(DataType::UInt64, vec![-0.0], Some(vec![
        ScalarValue::UInt64(Some(0)),
    ]))]
    #[case::int64_fraction(DataType::Int64, vec![1.0, 1.5], None)]
    #[case::int64_out_of_range(DataType::Int64, vec![9_223_372_036_854_775_808.0], None)]
    #[case::int64_nan(DataType::Int64, vec![f64::NAN], None)]
    #[case::uint8(DataType::UInt8, vec![255.0], Some(vec![ScalarValue::UInt8(Some(255))]))]
    #[case::uint8_negative(DataType::UInt8, vec![-1.0], None)]
    #[case::float64(DataType::Float64, vec![0.1], None)]
    #[tokio::test]
    async fn test_arrow_in_list_uses_column_type(
        #[case] column_type: DataType,
        #[case] values: Vec<f64>,
        #[case] narrowed: Option<Vec<ScalarValue>>,
    ) {
        let schema = Arc::new(Schema::new(vec![Field::new("x", column_type, true)]));
        let in_list = |values: Vec<ScalarValue>| {
            col("x").in_list(values.into_iter().map(lit).collect(), false)
        };
        let expr = in_list(
            values
                .into_iter()
                .map(|value| ScalarValue::Float64(Some(value)))
                .collect(),
        );
        let state = session_state();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();

        // Lance's own expressions keep the list as it was written.
        let decoded = parse_substrait(&bytes, schema.clone(), &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);

        // PyArrow casts the value set to the column's type when every value fits.
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.version.as_mut().unwrap().producer = "Acero 26.0.1".into();
        let decoded = parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap();
        assert_eq!(decoded, narrowed.map_or(expr, in_list));
    }

    #[rstest]
    #[case::mixed(vec![Some(1), None])]
    #[case::all_null(vec![None])]
    #[case::non_null(vec![Some(1)])]
    #[case::empty(vec![])]
    #[tokio::test]
    async fn test_arrow_in_list_null_semantics(#[case] values: Vec<Option<i32>>) {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let expr = col("x").in_list(
            values
                .iter()
                .map(|value| lit(ScalarValue::Int32(*value)))
                .collect(),
            false,
        );
        let state = session_state();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();

        // SQL IN retains its null semantics when Lance transports its own expressions.
        let decoded = parse_substrait(&bytes, schema.clone(), &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);

        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.version.as_mut().unwrap().producer = "Acero 26.0.1".into();
        let result = parse_substrait(&envelope.encode_to_vec(), schema, &state).await;
        if values.contains(&None) {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            assert!(error.to_string().contains("skip_nulls"), "{error}");
        } else {
            assert_eq!(result.unwrap(), expr);
        }
    }

    fn x_in_one() -> Expr {
        col("x").in_list(vec![lit(1_i32)], false)
    }

    async fn decode_from_acero(filter: Expr, schema: Arc<Schema>) -> Expr {
        let state = session_state();
        let bytes = encode_substrait(filter, schema.clone(), &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.version.as_mut().unwrap().producer = "Acero 26.0.1".into();
        parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap()
    }

    #[rstest]
    #[case::not(not(x_in_one()), &[1, 2])]
    #[case::not_and(not(x_in_one().and(col("x").is_null())), &[0, 1, 2])]
    #[case::below_or(x_in_one().or(not(x_in_one())), &[0, 1, 2])]
    #[case::equals_false(x_in_one().eq(lit(false)), &[1, 2])]
    #[case::is_null(x_in_one().is_null(), &[])]
    #[case::in_list(x_in_one().in_list(vec![lit(false)], false), &[1, 2])]
    #[case::not_in_list(not(x_in_one().in_list(vec![lit(false)], false)), &[0])]
    #[case::computed(not((col("x") + lit(1_i32)).in_list(vec![lit(2_i32)], false)), &[1, 2])]
    #[tokio::test]
    async fn test_arrow_in_list_is_false_for_null(
        #[case] filter: Expr,
        #[case] expected_rows: &[usize],
    ) {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let decoded = decode_from_acero(filter, schema.clone()).await;

        let x = Int32Array::from(vec![Some(1), Some(2), None]);
        let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(x)]).unwrap();
        let mask = Planner::new(schema)
            .create_physical_expr(&decoded)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        let mask = mask.as_boolean();
        let rows = (0..mask.len())
            .filter(|&row| mask.is_valid(row) && mask.value(row))
            .collect::<Vec<_>>();
        assert_eq!(rows, expected_rows, "{decoded}");
    }

    #[tokio::test]
    async fn test_arrow_in_list_is_unchanged_below_and_or() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let filter = x_in_one().or(col("x").gt(lit(5_i32)).and(x_in_one()));

        assert_eq!(decode_from_acero(filter.clone(), schema).await, filter);
    }

    #[tokio::test]
    async fn test_nested_arrow_in_lists_grow_linearly() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let mut filter = x_in_one();
        let mut sizes = Vec::new();
        for _ in 0..8 {
            filter = filter.in_list(vec![lit(false)], false);
            let mut size = 0;
            decode_from_acero(filter.clone(), schema.clone())
                .await
                .apply(|_| {
                    size += 1;
                    Ok(TreeNodeRecursion::Continue)
                })
                .unwrap();
            sizes.push(size);
        }
        let growth = sizes.windows(2).map(|s| s[1] - s[0]).collect::<Vec<_>>();
        assert!(growth.iter().all(|step| *step == growth[0]), "{sizes:?}");
    }

    /// PyArrow (Acero) encodes unsigned integer and large string/binary columns, and literals of
    /// those types, as Arrow's user-defined Substrait types. Rewrite a filter DataFusion encoded
    /// into that shape and check it decodes back to the same expression.
    #[rstest]
    #[case::uint8("u8", DataType::UInt8, ScalarValue::UInt8(Some(200)), 200u64.encode_to_vec())]
    #[case::uint16("u16", DataType::UInt16, ScalarValue::UInt16(Some(65_000)), 65_000u64.encode_to_vec())]
    #[case::uint32("u32", DataType::UInt32, ScalarValue::UInt32(Some(4_000_000_000)), 4_000_000_000u64.encode_to_vec())]
    #[case::uint64("u64", DataType::UInt64, ScalarValue::UInt64(Some(u64::MAX - 1)), (u64::MAX - 1).encode_to_vec())]
    #[case::large_string(
        "large_string",
        DataType::LargeUtf8,
        ScalarValue::LargeUtf8(Some("b".into())),
        "b".to_string().encode_to_vec()
    )]
    #[case::large_binary(
        "large_binary",
        DataType::LargeBinary,
        ScalarValue::LargeBinary(Some(vec![1, 2])),
        vec![1u8, 2].encode_to_vec()
    )]
    #[tokio::test]
    async fn test_pyarrow_user_defined_types(
        #[case] name: &str,
        #[case] data_type: DataType,
        #[case] value: ScalarValue,
        #[case] wrapper: Vec<u8>,
    ) {
        use datafusion_substrait::substrait::proto::{
            expression::literal::{
                UserDefined as UserDefinedLiteral,
                user_defined::{TypeAnchorType, Val},
            },
            extensions::simple_extension_declaration::ExtensionType,
            r#type::UserDefined,
        };

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("x", data_type, true),
        ]));
        let expr = col("x").eq(lit(value.clone()));
        let state = session_state();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();

        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.version.as_mut().unwrap().producer = "Acero 26.0.1".into();
        let anchor = 900;
        envelope.extensions.push(SimpleExtensionDeclaration {
            mapping_type: Some(MappingType::ExtensionType(ExtensionType {
                type_anchor: anchor,
                name: name.into(),
                ..Default::default()
            })),
        });
        let column = &mut envelope
            .base_schema
            .as_mut()
            .unwrap()
            .r#struct
            .as_mut()
            .unwrap()
            .types[1];
        column.kind = Some(Kind::UserDefined(UserDefined {
            type_reference: anchor,
            nullability: Nullability::Nullable as i32,
            ..Default::default()
        }));
        let Some(ExprType::Expression(Expression {
            rex_type: Some(RexType::ScalarFunction(function)),
        })) = envelope.referred_expr[0].expr_type.as_mut()
        else {
            panic!("expected a scalar function");
        };
        let Some(ArgType::Value(Expression {
            rex_type: Some(RexType::Literal(literal)),
        })) = function.arguments[1].arg_type.as_mut()
        else {
            panic!("expected a literal argument");
        };
        let mut value_literal = Val::Value(Default::default());
        if let Val::Value(any) = &mut value_literal {
            let wrapper_name = match name {
                "large_string" => "StringValue",
                "large_binary" => "BytesValue",
                _ => "UInt64Value",
            };
            any.type_url = format!("type.googleapis.com/google.protobuf.{wrapper_name}");
            any.value = wrapper.into();
        }
        literal.type_variation_reference = 0;
        literal.literal_type = Some(LiteralType::UserDefined(UserDefinedLiteral {
            type_anchor_type: Some(TypeAnchorType::TypeReference(anchor)),
            val: Some(value_literal),
            ..Default::default()
        }));

        let decoded = parse_substrait(&envelope.encode_to_vec(), schema.clone(), &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);

        // Other producers keep the old behavior: an unknown user-defined column is unsupported.
        envelope.version.as_mut().unwrap().producer = "other".into();
        let error = parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("not yet supported by Substrait conversion"),
            "{error}"
        );
    }

    /// PyArrow (Acero) also encodes `date64`, `time32` and `time64("ns")` columns as Arrow's
    /// user-defined Substrait types, with literals in an `Int64Value` or `Int32Value` wrapper.
    /// A filter such as `pc.field("x") > datetime.time(1, 0, 1)` on such a column must select
    /// the same rows as the SQL filter.
    #[rstest]
    #[case::date64(
        "date_millis",
        DataType::Date64,
        "Int64Value",
        (19_723i64 * 86_400_000).encode_to_vec(),
        Arc::new(arrow_array::Date64Array::from(vec![
            19_722 * 86_400_000,
            19_723 * 86_400_000,
            19_724 * 86_400_000,
        ])) as arrow_array::ArrayRef
    )]
    #[case::time32_second(
        "time_seconds",
        DataType::Time32(TimeUnit::Second),
        "Int32Value",
        3_601i32.encode_to_vec(),
        Arc::new(arrow_array::Time32SecondArray::from(vec![3_600, 3_601, 3_602])) as arrow_array::ArrayRef
    )]
    #[case::time32_millisecond(
        "time_millis",
        DataType::Time32(TimeUnit::Millisecond),
        "Int32Value",
        3_601_000i32.encode_to_vec(),
        Arc::new(arrow_array::Time32MillisecondArray::from(vec![
            3_600_000, 3_601_000, 3_602_000,
        ])) as arrow_array::ArrayRef
    )]
    #[case::time64_nanosecond(
        "time_nanos",
        DataType::Time64(TimeUnit::Nanosecond),
        "Int64Value",
        3_601_000_000_000i64.encode_to_vec(),
        Arc::new(arrow_array::Time64NanosecondArray::from(vec![
            3_600_000_000_000,
            3_601_000_000_000,
            3_602_000_000_000,
        ])) as arrow_array::ArrayRef
    )]
    #[tokio::test]
    async fn test_pyarrow_user_defined_temporal_types(
        #[case] name: &str,
        #[case] data_type: DataType,
        #[case] wrapper_name: &str,
        #[case] wrapper: Vec<u8>,
        #[case] values: arrow_array::ArrayRef,
    ) {
        use datafusion_substrait::substrait::proto::{
            expression::literal::{
                UserDefined as UserDefinedLiteral,
                user_defined::{TypeAnchorType, Val},
            },
            extensions::simple_extension_declaration::ExtensionType,
            r#type::UserDefined,
        };

        // Encode `x > 0` on an integer column, then give the column and the literal the
        // user-defined types PyArrow writes for `data_type`.
        let int_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("x", DataType::Int64, true),
        ]));
        let state = session_state();
        let bytes = encode_substrait(col("x").gt(lit(0i64)), int_schema, &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.version.as_mut().unwrap().producer = "Acero 26.0.1".into();
        let anchor = 900;
        envelope.extensions.push(SimpleExtensionDeclaration {
            mapping_type: Some(MappingType::ExtensionType(ExtensionType {
                type_anchor: anchor,
                name: name.into(),
                ..Default::default()
            })),
        });
        envelope
            .base_schema
            .as_mut()
            .unwrap()
            .r#struct
            .as_mut()
            .unwrap()
            .types[1]
            .kind = Some(Kind::UserDefined(UserDefined {
            type_reference: anchor,
            nullability: Nullability::Nullable as i32,
            ..Default::default()
        }));
        let Some(ExprType::Expression(Expression {
            rex_type: Some(RexType::ScalarFunction(function)),
        })) = envelope.referred_expr[0].expr_type.as_mut()
        else {
            panic!("expected a scalar function");
        };
        let Some(ArgType::Value(Expression {
            rex_type: Some(RexType::Literal(literal)),
        })) = function.arguments[1].arg_type.as_mut()
        else {
            panic!("expected a literal argument");
        };
        let mut value_literal = Val::Value(Default::default());
        if let Val::Value(any) = &mut value_literal {
            any.type_url = format!("type.googleapis.com/google.protobuf.{wrapper_name}");
            any.value = wrapper.into();
        }
        literal.type_variation_reference = 0;
        literal.literal_type = Some(LiteralType::UserDefined(UserDefinedLiteral {
            type_anchor_type: Some(TypeAnchorType::TypeReference(anchor)),
            val: Some(value_literal),
            ..Default::default()
        }));

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, true),
            Field::new("x", data_type, true),
        ]));
        let filter = parse_substrait(&envelope.encode_to_vec(), schema.clone(), &state)
            .await
            .unwrap();

        // Only the last of the three rows is after the literal.
        let planner = crate::planner::Planner::new(schema.clone());
        let filter = planner.optimize_expr(filter).unwrap();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(arrow_array::Int64Array::from(vec![0, 1, 2])),
                values,
            ],
        )
        .unwrap();
        let selected = planner
            .create_physical_expr(&filter)
            .unwrap()
            .evaluate(&batch)
            .unwrap()
            .into_array(batch.num_rows())
            .unwrap();
        assert_eq!(
            selected.as_boolean(),
            &arrow_array::BooleanArray::from(vec![false, false, true])
        );
    }

    /// `base_schema` is optional in the Substrait proto. A filter that omits it
    /// must be rejected, not unwrapped.
    #[tokio::test]
    async fn test_missing_base_schema_is_an_error() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let state = session_state();
        let bytes = encode_substrait(col("id").eq(lit(1i32)), schema.clone(), &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.base_schema = None;

        let error = parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("base schema"), "{error}");
    }

    /// `Type.kind` and `List.element_type` are optional in the proto, and the
    /// schema walkers used to unwrap them.
    #[tokio::test]
    async fn test_schema_types_without_kind_are_errors() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let state = session_state();
        let bytes = encode_substrait(col("id").eq(lit(1i32)), schema.clone(), &state).unwrap();

        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope
            .base_schema
            .as_mut()
            .unwrap()
            .r#struct
            .as_mut()
            .unwrap()
            .types[0] = Type { kind: None };
        let error = parse_substrait(&envelope.encode_to_vec(), schema.clone(), &state)
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("without a kind"), "{error}");

        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        let list = datafusion_substrait::substrait::proto::r#type::List {
            r#type: None,
            ..Default::default()
        };
        envelope
            .base_schema
            .as_mut()
            .unwrap()
            .r#struct
            .as_mut()
            .unwrap()
            .types[0] = substrait_type(Kind::List(list.into()));
        let error = parse_substrait(&envelope.encode_to_vec(), schema.clone(), &state)
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(
            error.to_string().contains("without an element type"),
            "{error}"
        );

        // Nested types are validated recursively, not only at the top level.
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope
            .base_schema
            .as_mut()
            .unwrap()
            .r#struct
            .as_mut()
            .unwrap()
            .types[0] = struct_type(vec![Type { kind: None }]);
        let error = parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap_err();
        assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
        assert!(error.to_string().contains("without a kind"), "{error}");
    }

    /// Helper to create a simple equality filter on the "id" field
    fn id_filter(value: &str) -> Expr {
        Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column(Column::new_unqualified("id"))),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(
                ScalarValue::Utf8(Some(value.to_string())),
                None,
            )),
        })
    }

    /// Helper to test substrait roundtrip encode/decode
    async fn assert_substrait_roundtrip(schema: Schema, expr: Expr) {
        let schema = Arc::new(schema);
        let bytes = encode_substrait(expr.clone(), schema.clone(), &session_state()).unwrap();
        let decoded = parse_substrait(bytes.as_slice(), schema, &session_state())
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    /// Helper to create List<Struct> field
    fn list_of_struct(name: &str, fields: Vec<Field>) -> Field {
        Field::new(
            name,
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::Struct(fields.into()),
                true,
            ))),
            true,
        )
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_list_of_struct() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            list_of_struct(
                "top_previous_companies",
                vec![
                    Field::new("company_id", DataType::Int64, true),
                    Field::new("company_name", DataType::Utf8, true),
                ],
            ),
            Field::new("name", DataType::Utf8, true),
        ]);

        assert_substrait_roundtrip(schema, id_filter("test-id")).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_any_element() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            list_of_struct(
                "detections",
                vec![
                    Field::new("label", DataType::Utf8, true),
                    Field::new("confidence", DataType::Float32, true),
                ],
            ),
        ]));
        // The decoder resolves the function by name in the caller's session.
        let ctx = SessionContext::new();
        crate::udf::register_functions(&ctx);
        let state = ctx.state();
        let any_element = state.scalar_functions()["any_element"].clone();
        let expr = any_element.call(vec![
            col("detections"),
            lit("label = 'car' AND confidence > 0.9"),
        ]);

        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();
        let decoded = parse_substrait(bytes.as_slice(), schema, &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    #[tokio::test]
    async fn test_parse_substrait_with_pyarrow_list_struct_names() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            list_of_struct(
                "items",
                vec![
                    Field::new("value", DataType::Float32, true),
                    Field::new("label", DataType::Utf8, true),
                ],
            ),
            Field::new("checkpoint", DataType::Int64, true),
        ]));
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column(Column::new_unqualified("checkpoint"))),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(ScalarValue::Int64(Some(0)), None)),
        });

        let bytes = encode_substrait(expr.clone(), schema.clone(), &session_state()).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        let base_schema = envelope.base_schema.as_mut().unwrap();
        assert_eq!(
            base_schema.names,
            ["id", "items", "value", "label", "checkpoint"]
        );

        // PyArrow omits names nested beneath list element types.
        base_schema.names = ["id", "items", "checkpoint"]
            .map(ToString::to_string)
            .to_vec();
        let bytes = envelope.encode_to_vec();

        let decoded = parse_substrait(bytes.as_slice(), schema, &session_state())
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    #[tokio::test]
    async fn test_pyarrow_shallow_names_with_placeholder_before_filter() {
        let list_field = list_of_struct(
            "items",
            vec![
                Field::new("value", DataType::Float32, true),
                Field::new("label", DataType::Utf8, true),
            ],
        );
        let placeholder = "__unlikely_name_placeholder_0";
        let serialized_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            list_field.clone(),
            Field::new(placeholder, DataType::Int8, true),
            Field::new("checkpoint", DataType::Int64, true),
        ]));
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            list_field,
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
            Field::new("checkpoint", DataType::Int64, true),
        ]));
        let expr = Expr::BinaryExpr(BinaryExpr {
            left: Box::new(Expr::Column(Column::new_unqualified("checkpoint"))),
            op: Operator::Eq,
            right: Box::new(Expr::Literal(ScalarValue::Int64(Some(0)), None)),
        });

        let bytes = encode_substrait(expr.clone(), serialized_schema, &session_state()).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.base_schema.as_mut().unwrap().names = ["id", "items", placeholder, "checkpoint"]
            .map(ToString::to_string)
            .to_vec();

        let decoded = parse_substrait(
            envelope.encode_to_vec().as_slice(),
            input_schema,
            &session_state(),
        )
        .await
        .unwrap();
        assert_eq!(decoded, expr);
    }

    /// The Python bindings bind a column that a filter may only check for nulls, such as a vector,
    /// as an empty struct with the name of the column.
    #[rstest]
    #[case::null_check(col("vector").is_null())]
    #[case::nested_null_check(col("meta").field("vector").is_not_null())]
    #[case::column_after(col("checkpoint").eq(lit(0i64)))]
    #[tokio::test]
    async fn test_pyarrow_shallow_names_with_empty_struct_columns(#[case] expr: Expr) {
        let schema = |vector_type: DataType| {
            let meta = Fields::from(vec![
                Field::new("vector", vector_type.clone(), true),
                Field::new("n", DataType::Int64, true),
            ]);
            Arc::new(Schema::new(vec![
                Field::new("vector", vector_type, true),
                Field::new("meta", DataType::Struct(meta), true),
                list_of_struct("items", vec![Field::new("value", DataType::Float32, true)]),
                Field::new("checkpoint", DataType::Int64, true),
            ]))
        };
        let bound_schema = schema(DataType::Struct(Fields::empty()));
        let stored_schema = schema(DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            4,
        ));

        let bytes = encode_substrait(expr.clone(), bound_schema, &session_state()).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        // PyArrow omits "value", the name nested beneath the list.
        envelope.base_schema.as_mut().unwrap().names =
            ["vector", "meta", "vector", "n", "items", "checkpoint"]
                .map(ToString::to_string)
                .to_vec();

        let decoded = parse_substrait(&envelope.encode_to_vec(), stored_schema, &session_state())
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_list_struct_struct() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            list_of_struct(
                "employees_count_breakdown_by_month",
                vec![
                    Field::new("date", DataType::Utf8, true),
                    Field::new(
                        "breakdown",
                        DataType::Struct(
                            vec![
                                Field::new("employees_count_owner", DataType::Int64, true),
                                Field::new("employees_count_founder", DataType::Int64, true),
                                Field::new("employees_count_clevel", DataType::Int64, true),
                            ]
                            .into(),
                        ),
                        true,
                    ),
                ],
            ),
            Field::new("name", DataType::Utf8, true),
        ]);

        assert_substrait_roundtrip(schema, id_filter("test-id")).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_many_nested_columns() {
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(
                "location",
                DataType::Struct(
                    vec![
                        Field::new("city", DataType::Utf8, true),
                        Field::new("country", DataType::Utf8, true),
                    ]
                    .into(),
                ),
                true,
            ),
            list_of_struct(
                "top_previous_companies",
                vec![
                    Field::new("company_id", DataType::Int64, true),
                    Field::new("company_name", DataType::Utf8, true),
                ],
            ),
            list_of_struct(
                "employees_by_month",
                vec![
                    Field::new("date", DataType::Utf8, true),
                    Field::new(
                        "breakdown",
                        DataType::Struct(
                            vec![
                                Field::new("count_owner", DataType::Int64, true),
                                Field::new("count_founder", DataType::Int64, true),
                            ]
                            .into(),
                        ),
                        true,
                    ),
                ],
            ),
            Field::new("name", DataType::Utf8, true),
        ]);

        assert_substrait_roundtrip(schema, id_filter("test-id")).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_null_and_float16_columns() {
        // Float16 and Null are encoded as UserDefined types in Substrait.
        // The decode side (remove_extension_types) strips them and remaps
        // field references, so filters on other columns still work.
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("embedding", DataType::Float16, true),
            Field::new("empty", DataType::Null, true),
            Field::new("name", DataType::Utf8, true),
        ]);

        assert_substrait_roundtrip(schema, id_filter("test-id")).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_fixed_size_list_column() {
        // FixedSizeList has no Substrait producer support, so it must be
        // pruned from the schema before encoding. Verify that a schema with
        // FSL columns works when the filter references a different column.
        use crate::substrait::prune_schema_for_substrait;

        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 128),
                true,
            ),
            Field::new("name", DataType::Utf8, true),
        ]);

        let supported_expr = col("id").is_not_null().and(col("name").is_not_null());
        validate_substrait_expr(&supported_expr, &schema).unwrap();

        // Encoding with the full schema would fail, but pruning removes the FSL column.
        // The compound filter verifies references on both sides retain their mappings.
        let pruned = prune_schema_for_substrait(&schema);
        assert_eq!(pruned.fields().len(), 2); // id and name only
        assert_substrait_roundtrip(pruned, supported_expr).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_narrow_decimal_column() {
        use crate::substrait::prune_schema_for_substrait;

        let schema = Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("small", DataType::Decimal32(9, 2), true),
        ]);

        let pruned = prune_schema_for_substrait(&schema);
        assert_eq!(pruned.fields().len(), 1);
        assert_substrait_roundtrip(pruned, col("id").gt(lit(5_i32))).await;
    }

    #[rstest]
    #[case::is_null(col("vector").is_null(), "'vector' (FixedSizeList")]
    #[case::is_not_null(col("vector").is_not_null(), "'vector' (FixedSizeList")]
    #[case::compound(
        col("before")
            .gt(lit(0_i64))
            .and(col("vector").is_null())
            .and(col("after").lt(lit(10_i64))),
        "'vector' (FixedSizeList"
    )]
    #[case::decimal32(col("small").is_null(), "'small' (Decimal32(9, 2))")]
    #[case::decimal64(col("price").is_not_null(), "'price' (Decimal64(12, 2))")]
    fn test_validate_substrait_expr_rejects_unsupported_types(
        #[case] expr: Expr,
        #[case] unsupported: &str,
    ) {
        let schema = Schema::new(vec![
            Field::new("before", DataType::Int64, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
            Field::new("small", DataType::Decimal32(9, 2), true),
            Field::new("price", DataType::Decimal64(12, 2), true),
            Field::new("after", DataType::Int64, true),
        ]);

        let error = validate_substrait_expr(&expr, &schema)
            .expect_err("the column type is not supported by Substrait transport");
        assert!(matches!(error, lance_core::Error::NotSupported { .. }));
        assert!(
            error.to_string().contains(unsupported),
            "unexpected error: {error}"
        );
    }

    #[tokio::test]
    async fn test_prune_schema_for_substrait_nested_list_types() {
        // The producer recurses into LargeList and Map children, so an FSL
        // nested under them must still be pruned, as must narrow decimals.
        use crate::substrait::prune_schema_for_substrait;

        let fsl = |width: i32| {
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), width)
        };
        let map_of = |value: DataType| {
            DataType::Map(
                Arc::new(Field::new(
                    "entries",
                    DataType::Struct(Fields::from(vec![
                        Field::new("key", DataType::Utf8, false),
                        Field::new("value", value, true),
                    ])),
                    false,
                )),
                false,
            )
        };
        let schema = Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("map_ok", map_of(DataType::Int32), true),
            Field::new(
                "ll_ok",
                DataType::LargeList(Arc::new(Field::new("item", DataType::Int32, true))),
                true,
            ),
            Field::new(
                "ll_fsl",
                DataType::LargeList(Arc::new(Field::new("item", fsl(16), true))),
                true,
            ),
            Field::new("map_fsl", map_of(fsl(8)), true),
            Field::new("small", DataType::Decimal32(9, 2), true),
            Field::new(
                "prices",
                DataType::LargeList(Arc::new(Field::new(
                    "item",
                    DataType::Decimal64(12, 2),
                    true,
                ))),
                true,
            ),
        ]);

        let pruned = prune_schema_for_substrait(&schema);
        let names: Vec<&str> = pruned.fields().iter().map(|f| f.name().as_str()).collect();
        assert_eq!(names, vec!["id", "map_ok", "ll_ok"]);
        // The encoder writes the whole schema, so a filter on another column
        // only encodes once those columns are gone.
        assert_substrait_roundtrip(pruned, id_filter("test-id")).await;
    }

    // ==================== Aggregate parsing tests ====================

    use datafusion_substrait::substrait::proto::{
        AggregateFunction, AggregateRel, Plan, PlanRel, ReadRel, Rel, RelCommon, RelRoot,
        SortField,
        aggregate_function::AggregationInvocation,
        aggregate_rel::{Grouping, Measure},
        expression::{
            MaskExpression,
            mask_expression::{Select, StructItem, StructSelect},
        },
        read_rel::{NamedTable, ReadType},
        rel::RelType,
        rel_common::{Emit, EmitKind},
        sort_field::{SortDirection, SortKind},
    };

    /// Helper to create a field reference expression for a column index
    fn agg_field_ref(field_index: i32) -> Expression {
        Expression {
            rex_type: Some(RexType::Selection(Box::new(FieldReference {
                reference_type: Some(ReferenceType::DirectReference(ReferenceSegment {
                    reference_type: Some(reference_segment::ReferenceType::StructField(Box::new(
                        StructField {
                            field: field_index,
                            child: None,
                        },
                    ))),
                })),
                root_type: Some(RootType::RootReference(RootReference {})),
            }))),
        }
    }

    /// Create extension declaration for an aggregate function
    fn agg_extension(anchor: u32, name: &str) -> SimpleExtensionDeclaration {
        SimpleExtensionDeclaration {
            mapping_type: Some(MappingType::ExtensionFunction(ExtensionFunction {
                extension_urn_reference: 1,
                function_anchor: anchor,
                name: name.to_string(),
            })),
        }
    }

    /// Helper to create a Substrait Plan with AggregateRel
    fn create_aggregate_plan(
        measures: Vec<Measure>,
        grouping_expressions: Vec<Expression>,
        groupings: Vec<Grouping>,
        extensions: Vec<SimpleExtensionDeclaration>,
    ) -> Vec<u8> {
        let aggregate_rel = AggregateRel {
            common: None,
            input: None, // The scanner supplies the input rows.
            groupings,
            measures,
            grouping_expressions,
            advanced_extension: None,
        };

        let rel = Rel {
            rel_type: Some(RelType::Aggregate(Box::new(aggregate_rel))),
        };

        // Wrap in a Plan to include extensions
        let plan = Plan {
            version: Some(Version {
                major_number: 0,
                minor_number: 63,
                patch_number: 0,
                git_hash: String::new(),
                producer: "lance-test".to_string(),
            }),
            extension_urns: vec![SimpleExtensionUrn {
                extension_urn_anchor: 1,
                urn: "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml".to_string(),
            }],
            extensions,
            relations: vec![PlanRel {
                rel_type: Some(
                    datafusion_substrait::substrait::proto::plan_rel::RelType::Root(RelRoot {
                        input: Some(rel),
                        names: vec![],
                    }),
                ),
            }],
            advanced_extensions: None,
            expected_type_urls: vec![],
            parameter_bindings: vec![],
            type_aliases: vec![],
        };

        plan.encode_to_vec()
    }

    /// Create a COUNT(*) measure
    fn count_star_measure(function_ref: u32) -> Measure {
        Measure {
            measure: Some(AggregateFunction {
                function_reference: function_ref,
                arguments: vec![],
                options: vec![],
                output_type: None,
                phase: 0,
                sorts: vec![],
                invocation: AggregationInvocation::All as i32,
                #[allow(deprecated)]
                args: vec![],
            }),
            filter: None,
        }
    }

    /// Create a SUM/AVG/MIN/MAX measure on a column
    fn simple_agg_measure(function_ref: u32, column_index: i32) -> Measure {
        Measure {
            measure: Some(AggregateFunction {
                function_reference: function_ref,
                arguments: vec![FunctionArgument {
                    arg_type: Some(ArgType::Value(agg_field_ref(column_index))),
                }],
                options: vec![],
                output_type: None,
                phase: 0,
                sorts: vec![],
                invocation: AggregationInvocation::All as i32,
                #[allow(deprecated)]
                args: vec![],
            }),
            filter: None,
        }
    }

    fn aggregate_projection(field: i32, child: Option<Select>) -> MaskExpression {
        MaskExpression {
            select: Some(StructSelect {
                struct_items: vec![StructItem { field, child }],
            }),
            ..Default::default()
        }
    }

    #[rstest]
    #[case::filter(|r: &mut ReadRel| r.filter = Some(Box::new(agg_field_ref(0))))]
    #[case::best_effort(|r: &mut ReadRel| r.best_effort_filter = Some(Box::new(agg_field_ref(0))))]
    #[case::projection(|r: &mut ReadRel| r.projection = Some(aggregate_projection(1, None)))]
    #[case::nested(|r: &mut ReadRel| r.projection = Some(aggregate_projection(0, Some(Select::default()))))]
    #[case::emit(|r: &mut ReadRel| {
        r.common.get_or_insert_default().emit_kind = Some(EmitKind::Emit(Emit {
            output_mapping: vec![1, 0],
        }));
    })]
    #[case::values(|r: &mut ReadRel| r.read_type = Some(ReadType::VirtualTable(Default::default())))]
    #[case::enhancement(|r: &mut ReadRel| {
        r.advanced_extension.get_or_insert_default().enhancement = Some(Default::default());
    })]
    #[tokio::test]
    async fn test_reject_unsupported_aggregate_read(#[case] change: fn(&mut ReadRel)) {
        let mut read = ReadRel {
            read_type: Some(ReadType::NamedTable(NamedTable {
                names: vec!["source".into()],
                ..Default::default()
            })),
            ..Default::default()
        };
        change(&mut read);
        let aggregate = AggregateRel {
            input: Some(Box::new(Rel {
                rel_type: Some(RelType::Read(Box::new(read))),
            })),
            groupings: vec![Grouping::default()],
            ..Default::default()
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("keep", DataType::Boolean, true),
            Field::new("x", DataType::Int32, true),
        ]));
        let err = super::parse_aggregate_rel(&aggregate, schema, &session_state())
            .await
            .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::NotSupported { .. }),
            "{err}"
        );
        assert!(err.to_string().contains("AggregateRel input"), "{err}");
    }

    #[tokio::test]
    async fn test_aggregate_missing_input_type() {
        let aggregate = AggregateRel {
            input: Some(Box::default()),
            groupings: vec![Grouping::default()],
            ..Default::default()
        };
        let err =
            super::parse_aggregate_rel(&aggregate, Arc::new(Schema::empty()), &session_state())
                .await
                .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "{err}"
        );
        assert!(
            err.to_string().contains("missing its relation type"),
            "{err}"
        );
    }

    #[test]
    fn test_aggregate_read_preserves_field_positions() {
        let read = ReadRel {
            projection: Some(aggregate_projection(0, None)),
            common: Some(RelCommon {
                emit_kind: Some(EmitKind::Emit(Emit {
                    output_mapping: vec![0],
                })),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(super::is_plain_aggregate_read(&read));
    }

    #[tokio::test]
    async fn test_parse_substrait_aggregate_count_star() {
        let bytes = create_aggregate_plan(
            vec![count_star_measure(0)],
            vec![],
            vec![],
            vec![agg_extension(0, "count")],
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int64, true),
        ]));

        let result =
            crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state()).await;

        let agg = result.expect("Failed to parse COUNT(*) aggregate");
        assert!(agg.group_by.is_empty(), "COUNT(*) should have no group by");
        assert_eq!(agg.aggregates.len(), 1, "Should have exactly one aggregate");

        // Verify it's a COUNT aggregate
        let agg_expr = &agg.aggregates[0];
        assert!(
            agg_expr.schema_name().to_string().contains("count"),
            "Expected COUNT aggregate, got: {}",
            agg_expr.schema_name()
        );
    }

    #[tokio::test]
    async fn test_parse_distinct_measure_with_filter() {
        let mut measure = simple_agg_measure(0, 0);
        measure.measure.as_mut().unwrap().invocation = AggregationInvocation::Distinct as i32;
        measure.filter = Some(agg_field_ref(1));
        let mut pairs = measure.clone();
        let count = pairs.measure.as_mut().unwrap();
        count.function_reference = 1;
        count.arguments.push(FunctionArgument {
            arg_type: Some(ArgType::Value(agg_field_ref(2))),
        });
        count.sorts = vec![
            SortField {
                expr: Some(agg_field_ref(2)),
                sort_kind: Some(SortKind::Direction(SortDirection::DescNullsFirst as i32)),
            },
            SortField {
                expr: Some(agg_field_ref(0)),
                sort_kind: Some(SortKind::Direction(SortDirection::AscNullsLast as i32)),
            },
        ];
        let bytes = create_aggregate_plan(
            vec![measure, pairs],
            vec![],
            vec![],
            vec![agg_extension(0, "sum"), agg_extension(1, "count")],
        );
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("keep", DataType::Boolean, true),
            Field::new("tag", DataType::Utf8, true),
        ]));
        let agg = crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state())
            .await
            .unwrap();
        let [Expr::AggregateFunction(sum), Expr::AggregateFunction(count)] =
            agg.aggregates.as_slice()
        else {
            panic!("expected two aggregate functions, got {:?}", agg.aggregates);
        };
        for function in [sum, count] {
            assert!(function.params.distinct);
            assert_eq!(function.params.filter.as_deref(), Some(&col("keep")));
        }
        assert_eq!(sum.params.args, [col("x")]);
        assert!(sum.params.order_by.is_empty());
        assert_eq!(count.params.args, [col("x"), col("tag")]);
        assert_eq!(
            count.params.order_by,
            [col("tag").sort(false, true), col("x").sort(true, false)]
        );
    }

    #[rstest]
    #[case::first("first_value")]
    #[case::last("last_value")]
    #[case::array("array_agg")]
    #[case::string("string_agg")]
    #[tokio::test]
    async fn test_ordered_aggregates_reject_unsupported_options(#[case] name: &str) {
        let mut measure = simple_agg_measure(0, 0);
        let function = measure.measure.as_mut().unwrap();
        if name == "string_agg" {
            function.arguments.push(FunctionArgument {
                arg_type: Some(ArgType::Value(Expression {
                    rex_type: Some(RexType::Literal(Literal {
                        literal_type: Some(LiteralType::String(",".into())),
                        ..Default::default()
                    })),
                })),
            });
        }
        function.sorts.push(SortField {
            expr: Some(agg_field_ref(0)),
            sort_kind: Some(SortKind::Direction(SortDirection::AscNullsLast as i32)),
        });
        function.options.push(FunctionOption {
            name: "null_treatment".into(),
            preference: vec!["IGNORE_NULLS".into()],
        });
        let bytes =
            create_aggregate_plan(vec![measure], vec![], vec![], vec![agg_extension(0, name)]);
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Utf8, true)]));
        let err = crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state())
            .await
            .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::NotSupported { .. })
                && err.to_string().contains("IGNORE_NULLS"),
            "{err}"
        );
    }

    #[rstest]
    #[case::missing_expr(None, Some(SortKind::Direction(SortDirection::AscNullsLast as i32)), "missing its expression")]
    #[case::bad_field(Some(1), Some(SortKind::Direction(SortDirection::AscNullsLast as i32)), "out of range")]
    #[case::missing_direction(Some(0), None, "missing or invalid direction")]
    #[case::unspecified(Some(0), Some(SortKind::Direction(SortDirection::Unspecified as i32)), "invalid direction")]
    #[case::clustered(Some(0), Some(SortKind::Direction(SortDirection::Clustered as i32)), "clustered")]
    #[case::comparison(
        Some(0),
        Some(SortKind::ComparisonFunctionReference(7)),
        "comparison function 7"
    )]
    #[tokio::test]
    async fn test_parse_invalid_aggregate_sort(
        #[case] field: Option<i32>,
        #[case] sort_kind: Option<SortKind>,
        #[case] message: &str,
    ) {
        let mut measure = simple_agg_measure(0, 0);
        measure.measure.as_mut().unwrap().sorts.push(SortField {
            expr: field.map(agg_field_ref),
            sort_kind,
        });
        let bytes = create_aggregate_plan(
            vec![measure],
            vec![],
            vec![],
            vec![agg_extension(0, "last_value")],
        );
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let err = crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state())
            .await
            .unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }

    #[tokio::test]
    async fn test_parse_distinct_count_requires_argument() {
        let mut measure = count_star_measure(0);
        measure.measure.as_mut().unwrap().invocation = AggregationInvocation::Distinct as i32;
        let bytes = create_aggregate_plan(
            vec![measure],
            vec![],
            vec![],
            vec![agg_extension(0, "count")],
        );
        let err = crate::substrait::parse_substrait_aggregate(
            &bytes,
            Arc::new(Schema::empty()),
            &session_state(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, lance_core::Error::InvalidInput { .. }),
            "{err}"
        );
        assert!(
            err.to_string()
                .contains("DISTINCT aggregate requires an argument"),
            "{err}"
        );
    }

    #[tokio::test]
    async fn test_parse_substrait_aggregate_sum() {
        let bytes = create_aggregate_plan(
            vec![simple_agg_measure(0, 1)], // SUM on column index 1 (y)
            vec![],
            vec![],
            vec![agg_extension(0, "sum")],
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int64, true),
        ]));

        let result =
            crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state()).await;

        let agg = result.expect("Failed to parse SUM aggregate");
        assert!(agg.group_by.is_empty(), "SUM should have no group by");
        assert_eq!(agg.aggregates.len(), 1, "Should have exactly one aggregate");

        // Verify it's a SUM aggregate
        let agg_expr = &agg.aggregates[0];
        assert!(
            agg_expr.schema_name().to_string().contains("sum"),
            "Expected SUM aggregate, got: {}",
            agg_expr.schema_name()
        );
    }

    #[tokio::test]
    async fn test_parse_substrait_aggregate_sum_with_group_by() {
        // SUM(y) GROUP BY x
        let bytes = create_aggregate_plan(
            vec![simple_agg_measure(0, 1)], // SUM on column index 1 (y)
            vec![agg_field_ref(0)],         // Group by column index 0 (x)
            vec![Grouping {
                #[allow(deprecated)]
                grouping_expressions: vec![],
                expression_references: vec![0], // Reference to first grouping_expression
            }],
            vec![agg_extension(0, "sum")],
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int64, true),
        ]));

        let result =
            crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state()).await;

        let agg = result.expect("Failed to parse SUM with GROUP BY");
        assert_eq!(
            agg.group_by.len(),
            1,
            "Should have exactly one group by expression"
        );
        assert_eq!(agg.aggregates.len(), 1, "Should have exactly one aggregate");

        // Verify group by is column x
        let group_expr = &agg.group_by[0];
        assert!(
            group_expr.schema_name().to_string().contains('x'),
            "Expected group by on column x, got: {}",
            group_expr.schema_name()
        );

        // Verify it's a SUM aggregate
        let agg_expr = &agg.aggregates[0];
        assert!(
            agg_expr.schema_name().to_string().contains("sum"),
            "Expected SUM aggregate, got: {}",
            agg_expr.schema_name()
        );
    }

    #[tokio::test]
    async fn test_parse_substrait_aggregate_multiple_aggregates() {
        // COUNT(*) and SUM(y)
        let bytes = create_aggregate_plan(
            vec![count_star_measure(0), simple_agg_measure(1, 1)],
            vec![],
            vec![],
            vec![agg_extension(0, "count"), agg_extension(1, "sum")],
        );

        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int64, true),
        ]));

        let result =
            crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state()).await;

        let agg = result.expect("Failed to parse multiple aggregates");
        assert!(agg.group_by.is_empty(), "Should have no group by");
        assert_eq!(agg.aggregates.len(), 2, "Should have two aggregates");

        // Verify COUNT
        assert!(
            agg.aggregates[0]
                .schema_name()
                .to_string()
                .contains("count"),
            "Expected COUNT aggregate, got: {}",
            agg.aggregates[0].schema_name()
        );

        // Verify SUM
        assert!(
            agg.aggregates[1].schema_name().to_string().contains("sum"),
            "Expected SUM aggregate, got: {}",
            agg.aggregates[1].schema_name()
        );
    }

    /// The float sign rewrites emit an internal UDF, which a plain session state
    /// cannot resolve unless decoding registers it. Decoding also drops the
    /// literal metadata that marks the rewrite's own ranges, and the scanner
    /// optimizes the decoded filter again, so that second pass must not change
    /// the answer either.
    #[rstest]
    #[case::column_comparison("a = b")]
    #[case::nan_bound("a < CAST('NaN' AS DOUBLE)")]
    #[case::array_has("array_has(l, 0.0)")]
    #[case::upper_bound("a < 1.0")]
    #[case::lower_bound("a > 1.0")]
    #[case::two_sided_bound("a BETWEEN 0.0 AND 1.0")]
    #[case::negative_infinity_lower_bound("a BETWEEN CAST('-inf' AS DOUBLE) AND 1.0")]
    #[tokio::test]
    async fn test_substrait_roundtrip_float_sign_rewrites(#[case] filter: &str) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float64, true),
            Field::new("b", DataType::Float64, true),
            Field::new_list("l", Field::new_list_field(DataType::Float64, true), true),
        ]));
        let nan = f64::NAN;
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Float64Array::from(vec![
                    Some(-nan),
                    Some(nan),
                    Some(-0.0),
                    Some(f64::NEG_INFINITY),
                    Some(2.0),
                    None,
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(nan),
                    Some(-nan),
                    Some(0.0),
                    Some(1.0),
                    Some(1.0),
                    Some(1.0),
                ])),
                Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(vec![
                    Some(vec![Some(-0.0)]),
                    Some(vec![Some(0.0)]),
                    Some(vec![]),
                    Some(vec![None]),
                    None,
                    Some(vec![Some(1.0)]),
                ])),
            ],
        )
        .unwrap();
        let planner = crate::planner::Planner::new(schema.clone());
        let answers = |expr: &Expr| {
            let result = planner
                .create_physical_expr(expr)
                .unwrap()
                .evaluate(&batch)
                .unwrap()
                .into_array(batch.num_rows())
                .unwrap();
            result.as_boolean().iter().collect::<Vec<_>>()
        };
        let expr = planner
            .optimize_expr(planner.parse_filter(filter).unwrap())
            .unwrap();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &session_state()).unwrap();
        let decoded = parse_substrait(bytes.as_slice(), schema, &session_state())
            .await
            .unwrap();
        let reoptimized = planner.optimize_expr(decoded).unwrap();
        assert_eq!(answers(&reoptimized), answers(&expr), "{reoptimized}");
    }

    #[tokio::test]
    async fn test_substrait_round_trip_registered_filter_function() {
        let udf = Arc::new(datafusion::logical_expr::create_udf(
            "test_substrait_registered_udf",
            vec![DataType::Utf8],
            DataType::Utf8,
            datafusion::logical_expr::Volatility::Immutable,
            Arc::new(|args: &[datafusion::logical_expr::ColumnarValue]| Ok(args[0].clone())),
        ));
        crate::udf::register_filter_function(udf).unwrap();

        let ctx = crate::exec::get_session_context(&crate::exec::LanceExecutionOptions::default());
        let state = ctx.state();
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let expr = crate::planner::Planner::new(schema.clone())
            .parse_expr("test_substrait_registered_udf(s)")
            .unwrap();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();
        let decoded = parse_substrait(&bytes, schema, &state).await.unwrap();
        assert_eq!(decoded, expr);
    }

    /// A root lists the fields of a struct after the struct itself. They must not
    /// become the names of the output columns that follow it.
    #[rstest]
    #[case::struct_key("SELECT place, count(id), sum(id) FROM source GROUP BY place")]
    #[case::struct_measure("SELECT min(place), count(id) FROM source")]
    #[case::list_key("SELECT visits, count(id) FROM source GROUP BY visits")]
    #[tokio::test]
    async fn aggregate_names_skip_struct_fields(#[case] sql: &str) {
        let point = DataType::Struct(Fields::from(vec![Field::new("lat", DataType::Int32, true)]));
        let place = DataType::Struct(Fields::from(vec![
            Field::new("city", DataType::Utf8, true),
            Field::new("point", point, true),
        ]));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("place", place.clone(), true),
            Field::new("visits", DataType::new_list(place, true), true),
        ]));
        let ctx = SessionContext::new();
        ctx.register_batch("source", RecordBatch::new_empty(schema.clone()))
            .unwrap();
        let query = ctx.sql(sql).await.unwrap();
        // The aggregate below the SELECT projection
        let aggregate = query.logical_plan().inputs()[0].clone();
        let bytes = to_substrait_plan(&aggregate, &ctx.state())
            .unwrap()
            .encode_to_vec();

        let agg = crate::substrait::parse_substrait_aggregate(&bytes, schema, &ctx.state())
            .await
            .unwrap();

        let names = agg
            .group_by
            .iter()
            .chain(&agg.aggregates)
            .map(|expr| expr.schema_name().to_string())
            .collect::<Vec<_>>();
        let expected = aggregate.schema().fields().iter();
        let expected = expected
            .map(|field| field.name().clone())
            .collect::<Vec<_>>();
        assert_eq!(names, expected);
    }

    /// Aggregate decoding resolves functions through its own consumer, so it has
    /// to register the internal UDF as well.
    #[tokio::test]
    async fn test_substrait_aggregate_decodes_float_sign_rewrites() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Float64, true),
            Field::new("b", DataType::Float64, true),
        ]));
        let planner = crate::planner::Planner::new(schema.clone());
        let expr = planner
            .optimize_expr(planner.parse_filter("a = b").unwrap())
            .unwrap();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &session_state()).unwrap();
        let envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        let Some(ExprType::Expression(grouping)) = envelope.referred_expr[0].expr_type.clone()
        else {
            panic!("expected a scalar expression");
        };
        let bytes = create_aggregate_plan(
            vec![],
            vec![grouping],
            vec![Grouping {
                #[allow(deprecated)]
                grouping_expressions: vec![],
                expression_references: vec![0],
            }],
            envelope.extensions,
        );
        let aggregate =
            crate::substrait::parse_substrait_aggregate(&bytes, schema, &session_state())
                .await
                .unwrap();
        assert_eq!(aggregate.group_by, vec![expr]);
    }

    // ==================== LIKE and starts_with tests ====================

    #[tokio::test]
    async fn test_substrait_roundtrip_like() {
        use datafusion::logical_expr::Like;

        let schema = Schema::new(vec![Field::new("name", DataType::Utf8, true)]);

        let like_expr = Expr::Like(Like {
            negated: false,
            expr: Box::new(Expr::Column(Column::new_unqualified("name"))),
            pattern: Box::new(Expr::Literal(
                ScalarValue::Utf8(Some("test%".to_string())),
                None,
            )),
            escape_char: None,
            case_insensitive: false,
        });

        assert_substrait_roundtrip(schema, like_expr).await;
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_starts_with() {
        use datafusion::functions::string::starts_with;

        let schema = Schema::new(vec![Field::new("name", DataType::Utf8, true)]);

        let starts_with_expr = starts_with().call(vec![
            Expr::Column(Column::new_unqualified("name")),
            Expr::Literal(ScalarValue::Utf8(Some("prefix".to_string())), None),
        ]);

        assert_substrait_roundtrip(schema, starts_with_expr).await;
    }

    /// DataFusion drops function options, so a `case_sensitivity` option decodes only
    /// when it accepts the case-sensitive match. Other options pass through.
    #[rstest]
    #[case::insensitive_only(
        starts_with(col("name"), lit("a")),
        "case_sensitivity",
        &["CASE_INSENSITIVE"],
        false
    )]
    #[case::sensitive_fallback(
        starts_with(col("name"), lit("a")),
        "case_sensitivity",
        &["CASE_INSENSITIVE", "CASE_SENSITIVE"],
        true
    )]
    #[case::sensitive_only(
        starts_with(col("name"), lit("a")),
        "case_sensitivity",
        &["CASE_SENSITIVE"],
        true
    )]
    #[case::mixed_case_insensitive(
        starts_with(col("name"), lit("a")),
        "Case_Sensitivity",
        &["case_insensitive"],
        false
    )]
    #[case::mixed_case_sensitive(
        starts_with(col("name"), lit("a")),
        "Case_Sensitivity",
        &["Case_Sensitive"],
        true
    )]
    #[case::overflow(col("id") + lit(1_i32), "overflow", &["ERROR"], true)]
    #[tokio::test]
    async fn test_function_option_preferences(
        #[case] expr: Expr,
        #[case] option: &str,
        #[case] preference: &[&str],
        #[case] accepted: bool,
    ) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, true),
            Field::new("name", DataType::Utf8, true),
        ]));
        let state = session_state();
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        let Some(ExprType::Expression(Expression {
            rex_type: Some(RexType::ScalarFunction(function)),
        })) = &mut envelope.referred_expr[0].expr_type
        else {
            panic!("expected a function call: {envelope:?}");
        };
        function.options.push(FunctionOption {
            name: option.to_string(),
            preference: preference.iter().map(ToString::to_string).collect(),
        });

        let result = parse_substrait(&envelope.encode_to_vec(), schema, &state).await;
        if accepted {
            assert_eq!(result.unwrap(), expr);
        } else {
            let error = result.unwrap_err();
            assert!(matches!(error, lance_core::Error::NotSupported { .. }));
            let message = error.to_string();
            assert!(
                message.contains("starts_with") && message.contains(option),
                "{message}"
            );
        }
    }

    fn map_field(name: &str, key_type: DataType, value_type: DataType) -> Field {
        let entries = Field::new(
            "entries",
            DataType::Struct(
                vec![
                    Field::new("key", key_type, false),
                    Field::new("value", value_type, true),
                ]
                .into(),
            ),
            false,
        );
        Field::new(name, DataType::Map(Arc::new(entries), false), true)
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_map_of_struct() {
        let value_struct = DataType::Struct(
            vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Int32, true),
            ]
            .into(),
        );
        let key_struct = DataType::Struct(
            vec![
                Field::new("k1", DataType::Utf8, false),
                Field::new("k2", DataType::Int32, false),
            ]
            .into(),
        );
        let other_value_struct = DataType::Struct(
            vec![
                Field::new("v1", DataType::Float32, true),
                Field::new("v2", DataType::Utf8, true),
            ]
            .into(),
        );
        let single_struct = DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into());
        let list_of_single =
            DataType::List(Arc::new(Field::new("item", single_struct.clone(), true)));
        let map_of_single = map_field("inner", DataType::Utf8, single_struct)
            .data_type()
            .clone();

        let cases = [
            map_field("m", DataType::Utf8, value_struct),
            map_field("m", key_struct, other_value_struct),
            map_field("m", DataType::Utf8, list_of_single),
            Field::new(
                "lm",
                DataType::List(Arc::new(Field::new("item", map_of_single.clone(), true))),
                true,
            ),
            map_field("mm", DataType::Utf8, map_of_single.clone()),
            Field::new(
                "s",
                DataType::Struct(
                    vec![
                        Field::new("m", map_of_single, true),
                        Field::new("x", DataType::Int32, true),
                    ]
                    .into(),
                ),
                true,
            ),
        ];

        for field in cases {
            let schema = Schema::new(vec![field, Field::new("id", DataType::Int32, false)]);
            assert_substrait_roundtrip(schema, col("id").eq(lit(1i32))).await;
        }
    }

    #[tokio::test]
    async fn test_parse_substrait_pyarrow_map_and_list_struct_names() {
        let map_col = map_field(
            "m",
            DataType::Utf8,
            DataType::Struct(vec![Field::new("a", DataType::Int32, true)].into()),
        );
        let list_col = list_of_struct("ls", vec![Field::new("b", DataType::Int32, true)]);
        let expr = col("id").eq(lit(2i32));
        let state = session_state();

        // Direct PyArrow shallow names: omitting "a" must not shift "ls", "b", and "id".
        let schema = Arc::new(Schema::new(vec![
            map_col.clone(),
            list_col.clone(),
            Field::new("id", DataType::Int32, false),
        ]));
        let bytes = encode_substrait(expr.clone(), schema.clone(), &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        let base_schema = envelope.base_schema.as_mut().unwrap();
        assert_eq!(base_schema.names, ["m", "a", "ls", "b", "id"]);
        base_schema.names = ["m", "ls", "id"].map(ToString::to_string).to_vec();
        let decoded = parse_substrait(&envelope.encode_to_vec(), schema, &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);

        // Deep names with a leading UserDefined (Null) column before Map<Utf8, Struct>.
        let null_deep_schema = Arc::new(Schema::new(vec![
            Field::new("ext", DataType::Null, true),
            map_col.clone(),
            Field::new("id", DataType::Int32, false),
        ]));
        let bytes = encode_substrait(expr.clone(), null_deep_schema.clone(), &state).unwrap();
        let decoded = parse_substrait(&bytes, null_deep_schema, &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);

        // Shallow names with leading placeholder (FixedSizeList) and UserDefined (Null) columns.
        let placeholder = "__unlikely_name_placeholder_0";
        let serialized_schema = Arc::new(Schema::new(vec![
            Field::new(placeholder, DataType::Int8, true),
            Field::new("ext", DataType::Null, true),
            map_col.clone(),
            list_col.clone(),
            Field::new("id", DataType::Int32, false),
        ]));
        let input_schema = Arc::new(Schema::new(vec![
            Field::new(
                "vector",
                DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), 4),
                true,
            ),
            Field::new("ext", DataType::Null, true),
            map_col,
            list_col,
            Field::new("id", DataType::Int32, false),
        ]));
        let bytes = encode_substrait(expr.clone(), serialized_schema, &state).unwrap();
        let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
        envelope.base_schema.as_mut().unwrap().names = [placeholder, "ext", "m", "ls", "id"]
            .map(ToString::to_string)
            .to_vec();
        let decoded = parse_substrait(&envelope.encode_to_vec(), input_schema, &state)
            .await
            .unwrap();
        assert_eq!(decoded, expr);
    }

    #[tokio::test]
    async fn test_substrait_roundtrip_with_dictionary_map_variation() {
        let primitive_dict = Schema::new(vec![
            Field::new(
                "d",
                DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                true,
            ),
            Field::new("id", DataType::Int32, false),
        ]);
        assert_substrait_roundtrip(primitive_dict, col("id").eq(lit(1i32))).await;

        let struct_dict = Schema::new(vec![
            Field::new(
                "d",
                DataType::Dictionary(
                    Box::new(DataType::Int32),
                    Box::new(DataType::Struct(
                        vec![Field::new("a", DataType::Int32, true)].into(),
                    )),
                ),
                true,
            ),
            Field::new("id", DataType::Int32, false),
        ]);
        assert_substrait_roundtrip(struct_dict, col("id").eq(lit(1i32))).await;
    }

    #[tokio::test]
    async fn test_parse_substrait_rejects_incomplete_map_schema() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let state = session_state();
        let bytes = encode_substrait(col("id").eq(lit(1i32)), schema.clone(), &state).unwrap();

        let cases = [
            (None, Some(Box::new(i32_type())), "without a key type"),
            (Some(Box::new(i32_type())), None, "without a value type"),
            (
                Some(Box::new(Type { kind: None })),
                Some(Box::new(i32_type())),
                "without a kind",
            ),
            (
                Some(Box::new(i32_type())),
                Some(Box::new(Type { kind: None })),
                "without a kind",
            ),
        ];

        for (key, value, expected_msg) in cases {
            let mut envelope = ExtendedExpression::decode(bytes.as_slice()).unwrap();
            let map = r#type::Map {
                key,
                value,
                ..Default::default()
            };
            envelope
                .base_schema
                .as_mut()
                .unwrap()
                .r#struct
                .as_mut()
                .unwrap()
                .types[0] = substrait_type(Kind::Map(Box::new(map)));
            let error = parse_substrait(&envelope.encode_to_vec(), schema.clone(), &state)
                .await
                .unwrap_err();
            assert!(matches!(error, lance_core::Error::InvalidInput { .. }));
            assert!(error.to_string().contains(expected_msg), "{error}");
        }
    }
}
