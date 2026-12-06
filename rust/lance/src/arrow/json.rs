// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Serialization and deserialization of Arrow Schema to JSON.
//!
//! This serialization is a convenience utility.  It is not intended to be a standard
//! serialization format for Arrow.  No guarantees are made about the stability of the
//! serialization format.  Use at your own risk.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, Schema};
use serde::{Deserialize, Serialize};

use crate::datatypes::LogicalType;
use lance_core::error::{Error, Result};

/// JSON representation of an Apache Arrow [DataType].
#[derive(Serialize, Deserialize, Debug)]
pub struct JsonDataType {
    #[serde(rename = "type")]
    type_: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    fields: Option<Vec<JsonField>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    length: Option<usize>,
}

impl JsonDataType {
    fn try_new(dt: &DataType) -> Result<Self> {
        dt.try_into()
    }
}

impl TryFrom<&DataType> for JsonDataType {
    type Error = Error;

    fn try_from(dt: &DataType) -> Result<Self> {
        let (type_name, fields) = match dt {
            DataType::Null
            | DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal32(_, _)
            | DataType::Decimal64(_, _)
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
            | DataType::Utf8
            | DataType::Binary
            | DataType::LargeUtf8
            | DataType::LargeBinary
            | DataType::Date32
            | DataType::Date64
            | DataType::Time32(_)
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_)
            | DataType::Interval(_)
            | DataType::Dictionary(_, _) => {
                let logical_type: LogicalType = dt.try_into()?;
                (logical_type.to_string(), None)
            }
            DataType::List(f) => {
                let fields = vec![JsonField::try_from(f.as_ref())?];
                ("list".to_string(), Some(fields))
            }
            DataType::LargeList(f) => {
                let fields = vec![JsonField::try_from(f.as_ref())?];
                ("large_list".to_string(), Some(fields))
            }
            DataType::FixedSizeList(f, len) => {
                let fields = vec![JsonField::try_from(f.as_ref())?];
                return Ok(Self {
                    type_: "fixed_size_list".to_string(),
                    fields: Some(fields),
                    length: Some(*len as usize),
                });
            }
            DataType::FixedSizeBinary(len) => {
                return Ok(Self {
                    type_: "fixed_size_binary".to_string(),
                    fields: None,
                    length: Some(*len as usize),
                });
            }
            // Lance table LogicalType normalizes views to `string`/`binary`, so
            // encode them explicitly here to preserve the Arrow layout on round-trip.
            DataType::Utf8View => ("string_view".to_string(), None),
            DataType::BinaryView => ("binary_view".to_string(), None),
            DataType::Struct(fields) => {
                let fields = fields
                    .iter()
                    .map(|f| JsonField::try_from(f.as_ref()))
                    .collect::<Result<Vec<_>>>()?;
                ("struct".to_string(), Some(fields))
            }
            _ => {
                return Err(Error::arrow(format!(
                    "Json conversion: Unsupported type: {dt}"
                )));
            }
        };

        Ok(Self {
            type_: type_name,
            fields,
            length: None,
        })
    }
}

impl TryFrom<&JsonDataType> for DataType {
    type Error = Error;

    fn try_from(value: &JsonDataType) -> Result<Self> {
        let type_name = value.type_.as_str();
        match type_name {
            "null" | "bool" | "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16"
            | "uint32" | "uint64" | "halffloat" | "float" | "double" | "string" | "binary"
            | "large_string" | "large_binary" | "date32:day" | "date64:ms" => {
                let logical_type: LogicalType = type_name.into();
                (&logical_type).try_into()
            }
            dt if dt.starts_with("time32:")
                || dt.starts_with("time64:")
                || dt.starts_with("timestamp:")
                || dt.starts_with("duration:")
                || dt.starts_with("dict:")
                || dt.starts_with("decimal:") =>
            {
                let logical_type: LogicalType = dt.into();
                (&logical_type).try_into()
            }
            "list" | "large_list" | "fixed_size_list" | "struct" => {
                let fields = value
                    .fields
                    .as_ref()
                    .ok_or_else(|| {
                        Error::arrow("Json conversion: List type requires a field".to_string())
                    })?
                    .iter()
                    .map(Field::try_from)
                    .collect::<Result<Vec<_>>>()?;

                match type_name {
                    "list" | "large_list" | "fixed_size_list" => {
                        // A list holds one element field. A document naming
                        // none or several is malformed, and must not be read
                        // as the first one.
                        let [field] = fields.as_slice() else {
                            return Err(Error::arrow(format!(
                                "Json conversion: {type_name} type requires exactly one field, got {}",
                                fields.len()
                            )));
                        };
                        let field = Arc::new(field.clone());
                        match type_name {
                            "list" => Ok(Self::List(field)),
                            "large_list" => Ok(Self::LargeList(field)),
                            _ => {
                                let length = value.length.ok_or_else(|| {
                                    Error::arrow(
                                        "Json conversion: FixedSizeList type requires a length"
                                            .to_string(),
                                    )
                                })?;
                                Ok(Self::FixedSizeList(
                                    field,
                                    fixed_size_length(type_name, length)?,
                                ))
                            }
                        }
                    }
                    "struct" => Ok(Self::Struct(fields.into())),
                    _ => unreachable!(),
                }
            }
            "string_view" => Ok(Self::Utf8View),
            "binary_view" => Ok(Self::BinaryView),
            "fixed_size_binary" => {
                let length = value.length.ok_or_else(|| {
                    Error::arrow(
                        "Json conversion: FixedSizeBinary type requires a length".to_string(),
                    )
                })?;
                Ok(Self::FixedSizeBinary(fixed_size_length(type_name, length)?))
            }
            _ => Err(Error::arrow(format!(
                "Json conversion: Unsupported type: {value:?}"
            ))),
        }
    }
}

/// The width of a fixed-size type as read from JSON. Arrow widths are `i32`,
/// so a larger one is an error rather than another width after wrapping.
fn fixed_size_length(type_name: &str, length: usize) -> Result<i32> {
    i32::try_from(length).map_err(|_| {
        Error::arrow(format!(
            "Json conversion: {type_name} type length {length} does not fit a 32-bit integer"
        ))
    })
}

/// JSON representation of an Apache Arrow [Field].
#[derive(Serialize, Deserialize, Debug)]
pub struct JsonField {
    name: String,
    #[serde(rename = "type")]
    type_: JsonDataType,
    nullable: bool,

    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<HashMap<String, String>>,
}

impl TryFrom<&Field> for JsonField {
    type Error = Error;

    fn try_from(field: &Field) -> Result<Self> {
        let data_type = JsonDataType::try_new(field.data_type())?;

        let metadata = if field.metadata().is_empty() {
            None
        } else {
            Some(field.metadata().clone())
        };

        Ok(Self {
            name: field.name().clone(),
            nullable: field.is_nullable(),
            type_: data_type,
            metadata,
        })
    }
}

impl TryFrom<&JsonField> for Field {
    type Error = Error;

    fn try_from(value: &JsonField) -> Result<Self> {
        let data_type = DataType::try_from(&value.type_)?;
        let mut field = Self::new(&value.name, data_type, value.nullable);
        if let Some(metadata) = value.metadata.clone() {
            field.set_metadata(metadata);
        }
        Ok(field)
    }
}

/// JSON representation of a Apache Arrow [Schema].
#[derive(Serialize, Deserialize, Debug)]
pub struct JsonSchema {
    fields: Vec<JsonField>,

    #[serde(skip_serializing_if = "Option::is_none")]
    metadata: Option<HashMap<String, String>>,
}

/// Convert Schema to JSON representation.
impl TryFrom<&Schema> for JsonSchema {
    type Error = Error;

    fn try_from(schema: &Schema) -> Result<Self> {
        let fields = schema
            .fields()
            .iter()
            .map(|f| JsonField::try_from(f.as_ref()))
            .collect::<Result<Vec<_>>>()?;

        let metadata = if schema.metadata.is_empty() {
            None
        } else {
            Some(schema.metadata.clone())
        };
        Ok(Self { fields, metadata })
    }
}

impl TryFrom<JsonSchema> for Schema {
    type Error = Error;

    fn try_from(json_schema: JsonSchema) -> Result<Self> {
        Self::try_from(&json_schema)
    }
}

impl TryFrom<&JsonSchema> for Schema {
    type Error = Error;

    fn try_from(json_schema: &JsonSchema) -> Result<Self> {
        let fields = json_schema
            .fields
            .iter()
            .map(Field::try_from)
            .collect::<Result<Vec<_>>>()?;

        let metadata = if let Some(metadata) = &json_schema.metadata {
            metadata.clone()
        } else {
            HashMap::new()
        };

        Ok(Self::new_with_metadata(fields, metadata))
    }
}

/// Conversion between Arrow [Schema] and JSON representation (string).
pub trait ArrowJsonExt: Sized {
    fn to_json(&self) -> Result<String>;

    fn from_json(json: &str) -> Result<Self>;
}

impl ArrowJsonExt for Schema {
    fn to_json(&self) -> Result<String> {
        let json_schema = JsonSchema::try_from(self)?;
        Ok(serde_json::to_string(&json_schema)?)
    }

    fn from_json(json: &str) -> Result<Self> {
        let json_schema: JsonSchema = serde_json::from_str(json)?;
        json_schema.try_into()
    }
}

#[cfg(test)]
mod test {
    use super::*;

    use arrow_schema::TimeUnit;
    use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY};
    use serde_json::{Value, json};

    fn assert_type_json_str(dt: DataType, val: Value) {
        assert_eq!(
            serde_json::from_str::<Value>(
                &serde_json::to_string(&JsonDataType::try_new(&dt).unwrap()).unwrap()
            )
            .unwrap(),
            val
        );
    }

    fn assert_primitive_types(dt: DataType, type_name: &str) {
        assert_type_json_str(dt, json!({ "type": type_name }));
    }

    #[test]
    fn test_data_type_to_json() {
        assert_primitive_types(DataType::Null, "null");
        assert_primitive_types(DataType::Boolean, "bool");
        assert_primitive_types(DataType::Int8, "int8");
        assert_primitive_types(DataType::Int16, "int16");
        assert_primitive_types(DataType::Int32, "int32");
        assert_primitive_types(DataType::Int64, "int64");
        assert_primitive_types(DataType::UInt8, "uint8");
        assert_primitive_types(DataType::UInt16, "uint16");
        assert_primitive_types(DataType::UInt32, "uint32");
        assert_primitive_types(DataType::UInt64, "uint64");
        assert_primitive_types(DataType::Float16, "halffloat");
        assert_primitive_types(DataType::Float32, "float");
        assert_primitive_types(DataType::Float64, "double");
        assert_primitive_types(DataType::Utf8, "string");
        assert_primitive_types(DataType::LargeUtf8, "large_string");
        assert_primitive_types(DataType::Utf8View, "string_view");
        assert_primitive_types(DataType::Binary, "binary");
        assert_primitive_types(DataType::LargeBinary, "large_binary");
        assert_primitive_types(DataType::BinaryView, "binary_view");
        assert_primitive_types(DataType::Date32, "date32:day");
        assert_primitive_types(DataType::Date64, "date64:ms");
        assert_primitive_types(DataType::Time32(TimeUnit::Second), "time32:s");
        assert_primitive_types(DataType::Decimal32(9, 2), "decimal:32:9:2");
        assert_primitive_types(DataType::Decimal64(18, 4), "decimal:64:18:4");
        assert_primitive_types(DataType::Decimal128(38, 10), "decimal:128:38:10");
        assert_primitive_types(DataType::Decimal256(76, 20), "decimal:256:76:20");
        assert_primitive_types(DataType::Decimal128(18, 6), "decimal:128:18:6");
        assert_primitive_types(DataType::Decimal256(50, 15), "decimal:256:50:15");
    }

    #[test]
    fn test_complex_types_to_json() {
        assert_type_json_str(
            DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
            json!(
                {
                    "type": "list",
                    "fields": [
                        {
                            "name": "item",
                            "type": {
                                "type": "float"
                            },
                            "nullable": false
                        }
                    ]
                }
            ),
        );

        assert_type_json_str(
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), 32),
            json!(
                {
                    "type": "fixed_size_list",
                    "fields": [
                        {
                            "name": "item",
                            "type": {
                                "type": "float"
                            },
                            "nullable": false
                        }
                    ],
                    "length": 32
                }
            ),
        );

        assert_type_json_str(
            DataType::FixedSizeBinary(32),
            json!({
                "type": "fixed_size_binary",
                "length": 32
            }),
        );

        assert_type_json_str(
            DataType::Struct(
                vec![
                    Field::new("a", DataType::Date32, false),
                    Field::new("b", DataType::Int32, true),
                ]
                .into(),
            ),
            json!({
                "type": "struct",
                "fields": [
                    {
                        "name": "a",
                        "type": {
                            "type": "date32:day"
                        },
                        "nullable": false
                    },
                    {
                        "name": "b",
                        "type": {
                            "type": "int32"
                        },
                        "nullable": true
                    }
                ]
            }),
        );
    }

    #[test]
    fn test_schema_to_json() {
        let schema = Schema::new(vec![
            Field::new("a", DataType::Date32, false),
            Field::new("b", DataType::Int32, true),
            Field::new(
                "s",
                DataType::Struct(vec![Field::new("str", DataType::Utf8, false)].into()),
                false,
            ),
        ]);

        let json_str = schema.to_json().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&json_str).unwrap(),
            json!({
                "fields": [
                    {
                        "name": "a",
                        "type": {
                            "type": "date32:day"
                        },
                        "nullable": false
                    },
                    {
                        "name": "b",
                        "type": {
                            "type": "int32"
                        },
                        "nullable": true
                    },
                    {
                        "name": "s",
                        "type": {
                            "type": "struct",
                            "fields": [
                                {
                                    "name": "str",
                                    "type": {
                                        "type": "string"
                                    },
                                    "nullable": false
                                }
                            ]
                        },
                        "nullable": false
                    },
                ]
            })
        );

        let actual = Schema::from_json(&json_str).unwrap();
        assert_eq!(schema, actual);
    }

    /// A list type names exactly one element field. Hand-edited JSON with
    /// none or several is an error, not a panic or a silently dropped field.
    #[rstest::rstest]
    #[case::list_without_field(json!({"type": "list", "fields": []}))]
    #[case::large_list_without_field(json!({"type": "large_list", "fields": []}))]
    #[case::fixed_size_list_without_field(json!({"type": "fixed_size_list", "fields": [], "length": 1}))]
    #[case::list_with_two_fields(json!({"type": "list", "fields": [
        {"name": "item", "type": {"type": "int32"}, "nullable": true},
        {"name": "extra", "type": {"type": "int32"}, "nullable": true}
    ]}))]
    fn test_list_type_requires_exactly_one_field(#[case] data_type: Value) {
        let json_str =
            json!({"fields": [{"name": "x", "type": data_type, "nullable": true}]}).to_string();
        let err = Schema::from_json(&json_str).unwrap_err();
        assert!(err.to_string().contains("exactly one field"), "{err}");
    }

    /// A width that does not fit an Arrow `i32` is an error, not a width
    /// that silently wraps to another value.
    #[rstest::rstest]
    #[case::fixed_size_binary_wraps_to_zero(
        json!({"type": "fixed_size_binary", "length": 4294967296u64})
    )]
    #[case::fixed_size_binary_wraps_negative(
        json!({"type": "fixed_size_binary", "length": 2147483648u64})
    )]
    #[case::fixed_size_list_wraps(json!({"type": "fixed_size_list", "fields": [
        {"name": "item", "type": {"type": "int32"}, "nullable": true}
    ], "length": 4294967299u64}))]
    fn test_fixed_size_length_must_fit_i32(#[case] data_type: Value) {
        let json_str =
            json!({"fields": [{"name": "x", "type": data_type, "nullable": true}]}).to_string();
        let err = Schema::from_json(&json_str).unwrap_err();
        assert!(err.to_string().contains("length"), "{err}");
    }

    #[test]
    fn test_metadata_roundtrip() {
        let mut schema_metadata = HashMap::new();
        schema_metadata.insert("sk_1".to_string(), "sv_1".to_string());

        let mut field1_metadata = HashMap::new();
        field1_metadata.insert("fk_1".to_string(), "fv_1".to_string());

        let field1 = Field::new("a", DataType::UInt8, false).with_metadata(field1_metadata.clone());
        let field2 = Field::new("b", DataType::Int32, true);

        let schema = Schema::new_with_metadata(vec![field1, field2], schema_metadata.clone());

        let json_str = schema.to_json().unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&json_str).unwrap(),
            json!({
                "fields": [
                    {
                        "name": "a",
                        "type": {
                            "type": "uint8"
                        },
                        "nullable": false,
                        "metadata": {
                            "fk_1": "fv_1"
                        }
                    },
                    {
                        "name": "b",
                        "type": {
                            "type": "int32"
                        },
                        "nullable": true
                    }
                ],
                "metadata": {
                    "sk_1": "sv_1"
                }
            })
        );

        let actual = Schema::from_json(&json_str).unwrap();
        assert_eq!(schema, actual);

        assert_eq!(actual.metadata, schema_metadata);

        assert_eq!(actual.field(0).metadata(), &field1_metadata);
        assert_eq!(actual.field(1).metadata(), &HashMap::new());
    }

    #[test]
    fn test_view_types_schema_roundtrip() {
        let ext_meta = |name: &str, meta: &str| {
            HashMap::from([
                (ARROW_EXT_NAME_KEY.to_string(), name.to_string()),
                (ARROW_EXT_META_KEY.to_string(), meta.to_string()),
            ])
        };

        let mut text_meta = ext_meta("example.text", r#"{"lang":"en"}"#);
        text_meta.insert("custom_key".to_string(), "custom_val".to_string());
        let bin_meta = ext_meta("example.blob", "v1");
        let list_item_meta = ext_meta("example.item", "list");
        let large_list_item_meta = HashMap::from([("ll_key".to_string(), "ll_val".to_string())]);
        let fixed_list_item_meta = HashMap::from([("fl_key".to_string(), "fl_val".to_string())]);
        let struct_text_meta = ext_meta("example.nested_text", "s1");
        let struct_bin_meta = HashMap::from([("sb_key".to_string(), "sb_val".to_string())]);
        let schema_meta = HashMap::from([("schema_key".to_string(), "schema_val".to_string())]);

        let schema = Schema::new_with_metadata(
            vec![
                Field::new("text_view", DataType::Utf8View, false).with_metadata(text_meta.clone()),
                Field::new("bin_view", DataType::BinaryView, true).with_metadata(bin_meta.clone()),
                Field::new(
                    "list_view",
                    DataType::List(Arc::new(
                        Field::new("item", DataType::Utf8View, false)
                            .with_metadata(list_item_meta.clone()),
                    )),
                    true,
                ),
                Field::new(
                    "large_list_view",
                    DataType::LargeList(Arc::new(
                        Field::new("item", DataType::BinaryView, true)
                            .with_metadata(large_list_item_meta.clone()),
                    )),
                    false,
                ),
                Field::new(
                    "fixed_list_view",
                    DataType::FixedSizeList(
                        Arc::new(
                            Field::new("item", DataType::Utf8View, false)
                                .with_metadata(fixed_list_item_meta.clone()),
                        ),
                        3,
                    ),
                    true,
                ),
                Field::new(
                    "nested_struct",
                    DataType::Struct(
                        vec![
                            Field::new("s_text", DataType::Utf8View, true)
                                .with_metadata(struct_text_meta.clone()),
                            Field::new("s_bin", DataType::BinaryView, false)
                                .with_metadata(struct_bin_meta.clone()),
                        ]
                        .into(),
                    ),
                    false,
                ),
            ],
            schema_meta.clone(),
        );

        let json_str = schema.to_json().unwrap();
        let json_val: Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(json_val["fields"][0]["type"]["type"], "string_view");
        assert_eq!(json_val["fields"][1]["type"]["type"], "binary_view");
        assert_eq!(
            json_val["fields"][2]["type"]["fields"][0]["type"]["type"],
            "string_view"
        );
        assert_eq!(
            json_val["fields"][3]["type"]["fields"][0]["type"]["type"],
            "binary_view"
        );
        assert_eq!(
            json_val["fields"][4]["type"]["fields"][0]["type"]["type"],
            "string_view"
        );
        assert_eq!(
            json_val["fields"][5]["type"]["fields"][0]["type"]["type"],
            "string_view"
        );
        assert_eq!(
            json_val["fields"][5]["type"]["fields"][1]["type"]["type"],
            "binary_view"
        );

        let roundtrip = Schema::from_json(&json_str).unwrap();
        assert_eq!(roundtrip, schema);
        assert_eq!(roundtrip.metadata, schema_meta);
        assert_eq!(roundtrip.field(0).metadata(), &text_meta);
        assert_eq!(roundtrip.field(1).metadata(), &bin_meta);
    }
}
