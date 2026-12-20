// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! JSON support for Apache Arrow.

use std::borrow::Cow;
use std::convert::TryFrom;
use std::sync::Arc;

use arrow_array::builder::{GenericStringBuilder, LargeBinaryBuilder};
use arrow_array::cast::AsArray;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericStringArray, LargeBinaryArray, LargeListArray,
    LargeStringArray, ListArray, MapArray, OffsetSizeTrait, RecordBatch, StringArray, StructArray,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{ArrowError, DataType, Field as ArrowField, Fields, Schema};
use lance_jsonb::jsonpath::{JsonPath, Selector};
use lance_jsonb::{OwnedJsonb, RawJsonb};

use crate::ARROW_EXT_NAME_KEY;

/// Arrow extension type name for JSON data (Lance internal)
pub const JSON_EXT_NAME: &str = "lance.json";

/// Arrow extension type name for JSON data (Arrow official)
pub const ARROW_JSON_EXT_NAME: &str = "arrow.json";

/// Check if a field is a JSON extension field (Lance internal JSONB storage)
pub fn is_json_field(field: &ArrowField) -> bool {
    field.data_type() == &DataType::LargeBinary
        && field
            .metadata()
            .get(ARROW_EXT_NAME_KEY)
            .map(|name| name == JSON_EXT_NAME)
            .unwrap_or_default()
}

/// Check if a field is an Arrow JSON extension field (PyArrow pa.json() type)
pub fn is_arrow_json_field(field: &ArrowField) -> bool {
    // Arrow JSON extension type uses Utf8, LargeUtf8 or Utf8View as storage type
    matches!(
        field.data_type(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
    ) && field
        .metadata()
        .get(ARROW_EXT_NAME_KEY)
        .map(|name| name == ARROW_JSON_EXT_NAME)
        .unwrap_or_default()
}

/// Check if a field or any of its descendants is a JSON field
pub fn has_json_fields(field: &ArrowField) -> bool {
    if is_json_field(field) {
        return true;
    }

    match field.data_type() {
        DataType::Struct(fields) => fields.iter().any(|f| has_json_fields(f)),
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            has_json_fields(f)
        }
        DataType::Map(f, _) => has_json_fields(f),
        _ => false,
    }
}

/// Check if a field or any of its descendants is an Arrow JSON field
pub fn has_arrow_json_fields(field: &ArrowField) -> bool {
    if is_arrow_json_field(field) {
        return true;
    }

    match field.data_type() {
        DataType::Struct(fields) => fields.iter().any(|f| has_arrow_json_fields(f)),
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            has_arrow_json_fields(f)
        }
        DataType::Map(f, _) => has_arrow_json_fields(f),
        _ => false,
    }
}

/// The Arrow representation holding a JSON field's values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonEncoding {
    /// JSONB bytes: [`JSON_EXT_NAME`] over `LargeBinary`. Lance stores JSON
    /// this way.
    Jsonb,
    /// JSON text: [`ARROW_JSON_EXT_NAME`] over `Utf8` or `LargeUtf8`. Callers
    /// write JSON this way, and reads return it this way by default.
    Text,
}

impl JsonEncoding {
    /// The encoding of `field`'s values, or `None` when `field` does not hold
    /// JSON.
    pub fn of_field(field: &ArrowField) -> Option<Self> {
        if is_json_field(field) {
            Some(Self::Jsonb)
        } else if is_arrow_json_field(field) {
            Some(Self::Text)
        } else {
            None
        }
    }
}

/// The values of a JSON column, readable as JSONB or as text whichever
/// encoding they arrived in.
///
/// Code that computes on JSON, such as tokenizers and indices, reads values
/// through this type, so its behavior does not depend on whether they come
/// from storage or from a caller.
#[derive(Debug, Clone, Copy)]
pub struct JsonValues<'a> {
    encoding: JsonEncoding,
    array: &'a ArrayRef,
}

impl<'a> JsonValues<'a> {
    /// Read `array` as the values of `field`, or `None` when `field` does not
    /// hold JSON.
    pub fn try_new(field: &ArrowField, array: &'a ArrayRef) -> Option<Self> {
        JsonEncoding::of_field(field).map(|encoding| Self { encoding, array })
    }

    pub fn encoding(&self) -> JsonEncoding {
        self.encoding
    }

    /// The values as JSONB. Text values are parsed, so invalid JSON fails.
    pub fn to_jsonb(&self) -> Result<LargeBinaryArray, ArrowError> {
        match self.encoding {
            JsonEncoding::Jsonb => Ok(self.array.as_binary::<i64>().clone()),
            JsonEncoding::Text => Ok(JsonArray::try_from(self.array.clone())?.into_inner()),
        }
    }

    /// The values as JSON text: the input array when it already holds text,
    /// otherwise `LargeUtf8` decoded from JSONB.
    ///
    /// A value stored as JSONB that is neither JSONB nor a complete JSON
    /// document is an error naming its row. Text input is returned unchanged.
    pub fn try_to_text(&self) -> Result<ArrayRef, ArrowError> {
        match self.encoding {
            JsonEncoding::Jsonb => Ok(Arc::new(
                decode_jsonb_array::<i64>(self.array.as_binary())
                    .map_err(|value| value.into_row_error("decode"))?,
            )),
            JsonEncoding::Text => Ok(self.array.clone()),
        }
    }

    /// The values as JSON text; bytes that are not a JSONB value render as text.
    #[deprecated(note = "use `try_to_text`, which fails on JSONB values that are not JSON")]
    pub fn to_text(&self) -> ArrayRef {
        match self.encoding {
            JsonEncoding::Jsonb => Arc::new(
                self.array
                    .as_binary::<i64>()
                    .iter()
                    .map(|value| value.map(decode_json_lossy))
                    .collect::<GenericStringArray<i64>>(),
            ),
            JsonEncoding::Text => self.array.clone(),
        }
    }
}

/// Create a JSON field with the appropriate extension metadata
pub fn json_field(name: &str, nullable: bool) -> ArrowField {
    let mut field = ArrowField::new(name, DataType::LargeBinary, nullable);
    let mut metadata = std::collections::HashMap::new();
    metadata.insert(ARROW_EXT_NAME_KEY.to_string(), JSON_EXT_NAME.to_string());
    field.set_metadata(metadata);
    field
}

/// A specialized array for JSON data stored as JSONB binary format
#[derive(Debug, Clone)]
pub struct JsonArray {
    inner: LargeBinaryArray,
}

impl JsonArray {
    /// Create a new JsonArray from an iterator of JSON strings
    pub fn try_from_iter<I, S>(iter: I) -> Result<Self, ArrowError>
    where
        I: IntoIterator<Item = Option<S>>,
        S: AsRef<str>,
    {
        let mut builder = LargeBinaryBuilder::new();

        for json_str in iter {
            match json_str {
                Some(s) => {
                    let encoded = encode_json(s.as_ref()).map_err(|e| {
                        ArrowError::InvalidArgumentError(format!("Failed to encode JSON: {}", e))
                    })?;
                    builder.append_value(&encoded);
                }
                None => builder.append_null(),
            }
        }

        Ok(Self {
            inner: builder.finish(),
        })
    }

    /// Get the underlying LargeBinaryArray
    pub fn into_inner(self) -> LargeBinaryArray {
        self.inner
    }

    /// Get a reference to the underlying LargeBinaryArray
    pub fn inner(&self) -> &LargeBinaryArray {
        &self.inner
    }

    /// Get the value at index i as decoded JSON string
    pub fn value(&self, i: usize) -> Result<String, ArrowError> {
        if self.inner.is_null(i) {
            return Err(ArrowError::InvalidArgumentError(
                "Value is null".to_string(),
            ));
        }

        let jsonb_bytes = self.inner.value(i);
        decode_json_value(jsonb_bytes).map_err(|e| {
            ArrowError::InvalidArgumentError(format!("Failed to decode JSON in row {i}: {e}"))
        })
    }

    /// Get the value at index i as raw JSONB bytes
    pub fn value_bytes(&self, i: usize) -> &[u8] {
        self.inner.value(i)
    }

    /// Get JSONPath value from the JSON at index i
    pub fn json_path(&self, i: usize, path: &str) -> Result<Option<String>, ArrowError> {
        if self.inner.is_null(i) {
            return Ok(None);
        }

        let path = parse_json_path(path)?;
        Ok(select_json_path(self.inner.value(i), &path)?.map(|value| value.to_string()))
    }

    /// Convert to an Arrow string array (JSON as UTF-8), or an error naming
    /// the row of a value that is neither JSONB nor a complete JSON document.
    pub fn try_to_arrow_json(&self) -> Result<ArrayRef, ArrowError> {
        Ok(Arc::new(
            decode_jsonb_array::<i32>(&self.inner)
                .map_err(|value| value.into_row_error("decode"))?,
        ))
    }

    /// Convert to Arrow string array (JSON as UTF-8); bytes that are not a
    /// JSONB value render as text.
    #[deprecated(note = "use `try_to_arrow_json`, which fails on values that are not JSON")]
    pub fn to_arrow_json(&self) -> ArrayRef {
        Arc::new(
            self.inner
                .iter()
                .map(|value| value.map(decode_json_lossy))
                .collect::<GenericStringArray<i32>>(),
        )
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn is_null(&self, i: usize) -> bool {
        self.inner.is_null(i)
    }
}

// TryFrom implementations for string arrays
impl TryFrom<StringArray> for JsonArray {
    type Error = ArrowError;

    fn try_from(array: StringArray) -> Result<Self, Self::Error> {
        Self::try_from(&array)
    }
}

impl TryFrom<&StringArray> for JsonArray {
    type Error = ArrowError;

    fn try_from(array: &StringArray) -> Result<Self, Self::Error> {
        encode_json_text_array(array).map_err(InvalidJsonValue::into_unlocated_error)
    }
}

impl TryFrom<LargeStringArray> for JsonArray {
    type Error = ArrowError;

    fn try_from(array: LargeStringArray) -> Result<Self, Self::Error> {
        Self::try_from(&array)
    }
}

impl TryFrom<&LargeStringArray> for JsonArray {
    type Error = ArrowError;

    fn try_from(array: &LargeStringArray) -> Result<Self, Self::Error> {
        encode_json_text_array(array).map_err(InvalidJsonValue::into_unlocated_error)
    }
}

fn encode_json_text_array<O: OffsetSizeTrait>(
    array: &GenericStringArray<O>,
) -> Result<JsonArray, InvalidJsonValue> {
    encode_json_text_values(array.iter(), array.value_data().len())
}

/// Encodes every JSON text value, or reports the first that is not JSON
/// along with its row.
fn encode_json_text_values<'a>(
    values: impl ExactSizeIterator<Item = Option<&'a str>>,
    text_len: usize,
) -> Result<JsonArray, InvalidJsonValue> {
    let mut builder = LargeBinaryBuilder::with_capacity(values.len(), text_len);
    for (index, value) in values.enumerate() {
        match value {
            Some(json_str) => {
                let encoded = encode_json(json_str).map_err(|e| InvalidJsonValue {
                    index: Some(index),
                    field_names: Vec::new(),
                    element_positions: Vec::new(),
                    parser_error: e.to_string(),
                })?;
                builder.append_value(&encoded);
            }
            None => builder.append_null(),
        }
    }
    Ok(JsonArray {
        inner: builder.finish(),
    })
}

/// Decodes every value, or reports the first that is not JSON along with its
/// row.
fn decode_jsonb_array<O: OffsetSizeTrait>(
    array: &LargeBinaryArray,
) -> Result<GenericStringArray<O>, InvalidJsonValue> {
    let mut builder =
        GenericStringBuilder::<O>::with_capacity(array.len(), array.value_data().len());
    for (index, value) in array.iter().enumerate() {
        match value {
            Some(jsonb_bytes) => {
                let text = decode_json_value(jsonb_bytes).map_err(|e| InvalidJsonValue {
                    index: Some(index),
                    field_names: Vec::new(),
                    element_positions: Vec::new(),
                    parser_error: format!("Invalid JSON value: {e}"),
                })?;
                builder.append_value(text);
            }
            None => builder.append_null(),
        }
    }
    Ok(builder.finish())
}

impl TryFrom<ArrayRef> for JsonArray {
    type Error = ArrowError;

    fn try_from(array_ref: ArrayRef) -> Result<Self, Self::Error> {
        match array_ref.data_type() {
            DataType::Utf8 => {
                // Downcast is guaranteed to succeed after matching on DataType::Utf8
                let string_array = array_ref
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .expect("DataType::Utf8 array must be StringArray");
                Self::try_from(string_array)
            }
            DataType::LargeUtf8 => {
                // Downcast is guaranteed to succeed after matching on DataType::LargeUtf8
                let large_string_array = array_ref
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("DataType::LargeUtf8 array must be LargeStringArray");
                Self::try_from(large_string_array)
            }
            DataType::Utf8View => {
                let view_array = array_ref.as_string_view();
                encode_json_text_values(view_array.iter(), view_array.total_bytes_len())
                    .map_err(InvalidJsonValue::into_unlocated_error)
            }
            dt => Err(ArrowError::InvalidArgumentError(format!(
                "Unsupported array type for JSON: {:?}. Expected Utf8, LargeUtf8 or Utf8View",
                dt
            ))),
        }
    }
}

/// Encode a JSON string as JSONB. JSON text can contain up to 127 nested
/// arrays and objects.
///
/// ```
/// use lance_arrow::json::{encode_json, try_decode_json};
/// let bytes = encode_json(r#"{"key":1}"#).unwrap();
/// assert_eq!(try_decode_json(&bytes).unwrap(), r#"{"key":1}"#);
/// ```
pub fn encode_json(json_str: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let value = lance_jsonb::parse_value(json_str.as_bytes())?;
    Ok(value.try_to_vec()?)
}

/// Decode JSONB bytes to a JSON string.
///
/// Bytes that are not a JSONB value render as text, so the result may not be
/// JSON. A caller that passes the result on as JSON uses [`try_decode_json`].
#[deprecated(
    since = "16.1.0",
    note = "renders bytes that are not JSONB as text; use `try_decode_json`, which rejects them"
)]
pub fn decode_json(jsonb_bytes: &[u8]) -> String {
    decode_json_lossy(jsonb_bytes)
}

fn decode_json_lossy(jsonb_bytes: &[u8]) -> String {
    lance_jsonb::RawJsonb::new(jsonb_bytes).to_string()
}

/// Decode one JSONB value to a JSON string.
///
/// Empty bytes decode to `null`: that is how a blank row is stored.
///
/// Some writers stored the JSON text itself where JSONB is expected. A
/// complete JSON document stored that way reads back unchanged, so tables
/// written by those writers stay readable. Bytes that are not a complete JSON
/// document keep the JSONB error.
fn decode_json_value(jsonb_bytes: &[u8]) -> std::result::Result<String, lance_jsonb::Error> {
    if jsonb_bytes.is_empty() {
        return Ok("null".to_string());
    }
    match RawJsonb::new(jsonb_bytes).try_to_string() {
        Ok(text) => Ok(text),
        Err(error) => decode_json_text(jsonb_bytes)
            .map(str::to_owned)
            .ok_or(error),
    }
}

/// The bytes as a single, complete JSON document stored as text, if they are one.
fn decode_json_text(bytes: &[u8]) -> Option<&str> {
    let text = std::str::from_utf8(bytes).ok()?;
    serde_json::from_str::<serde::de::IgnoredAny>(text).ok()?;
    Some(text)
}

/// Read a stored Lance JSON value as JSONB.
///
/// JSONB is borrowed after checking its root framing. Callers decode the
/// payloads they need. A complete JSON document stored as text is encoded as
/// JSONB, and empty bytes represent JSON null.
///
/// Returns an error if the input has neither JSONB framing nor convertible
/// JSON text. Text conversion supports up to 127 levels of nesting.
///
/// ```
/// use lance_arrow::json::{normalize_jsonb, try_decode_json};
///
/// let bytes = normalize_jsonb(br#"{"n": 1}"#).unwrap();
/// assert_eq!(try_decode_json(&bytes).unwrap(), r#"{"n":1}"#);
/// ```
pub fn normalize_jsonb(bytes: &[u8]) -> Result<Cow<'_, [u8]>, ArrowError> {
    if bytes.is_empty() {
        return Ok(Cow::Owned(lance_jsonb::Value::Null.to_vec()));
    }
    match RawJsonb::new(bytes).check_root_header() {
        Ok(()) => Ok(Cow::Borrowed(bytes)),
        Err(error) => {
            let text = decode_json_text(bytes).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!("Invalid JSON value: {error}"))
            })?;
            encode_json(text).map(Cow::Owned).map_err(|error| {
                ArrowError::InvalidArgumentError(format!("Invalid JSON value: {error}"))
            })
        }
    }
}

/// Decode stored JSONB to a JSON string or return complete JSON text unchanged.
/// Returns an error for bytes in neither format.
pub fn try_decode_json(jsonb_bytes: &[u8]) -> Result<String, ArrowError> {
    decode_json_value(jsonb_bytes)
        .map_err(|e| ArrowError::InvalidArgumentError(format!("Invalid JSON value: {e}")))
}

/// Parse a JSONPath expression.
pub fn parse_json_path(path: &str) -> Result<JsonPath<'_>, ArrowError> {
    lance_jsonb::jsonpath::parse_json_path(path.as_bytes())
        .map_err(|e| ArrowError::InvalidArgumentError(format!("Invalid JSONPath '{path}': {e}")))
}

/// Select the value at `path` in a stored Lance JSON value.
///
/// A path matching several values selects them together as one JSON array,
/// so no match is silently dropped.
pub fn select_json_path(
    bytes: &[u8],
    path: &JsonPath<'_>,
) -> Result<Option<OwnedJsonb>, ArrowError> {
    let jsonb = normalize_jsonb(bytes)?;
    Selector::new(RawJsonb::new(&jsonb))
        .select_value(path)
        .map_err(|e| {
            ArrowError::InvalidArgumentError(format!("Failed to select JSONPath {path}: {e}"))
        })
}

/// Whether `path` matches any value in a stored Lance JSON value.
pub fn json_path_exists(bytes: &[u8], path: &JsonPath<'_>) -> Result<bool, ArrowError> {
    let jsonb = normalize_jsonb(bytes)?;
    Selector::new(RawJsonb::new(&jsonb))
        .exists(path)
        .map_err(|e| {
            ArrowError::InvalidArgumentError(format!("Failed to match JSONPath {path}: {e}"))
        })
}

/// Select every value matched by `path` in a stored Lance JSON value.
pub fn select_json_path_values(
    bytes: &[u8],
    path: &JsonPath<'_>,
) -> Result<Vec<OwnedJsonb>, ArrowError> {
    let jsonb = normalize_jsonb(bytes)?;
    Selector::new(RawJsonb::new(&jsonb))
        .select_values(path)
        .map_err(|e| {
            ArrowError::InvalidArgumentError(format!("Failed to select JSONPath {path}: {e}"))
        })
}

/// Convert an Arrow JSON field to Lance JSON field (with JSONB storage)
pub fn arrow_json_to_lance_json(field: &ArrowField) -> ArrowField {
    if is_arrow_json_field(field) {
        return field_with_extension(field, DataType::LargeBinary, JSON_EXT_NAME);
    }

    let data_type = match field.data_type() {
        DataType::Struct(fields) => {
            let fields = fields
                .iter()
                .map(|field| Arc::new(arrow_json_to_lance_json(field)))
                .collect::<Vec<_>>();
            DataType::Struct(Fields::from(fields))
        }
        DataType::List(item) => DataType::List(Arc::new(arrow_json_to_lance_json(item))),
        DataType::LargeList(item) => DataType::LargeList(Arc::new(arrow_json_to_lance_json(item))),
        DataType::FixedSizeList(item, size) => {
            DataType::FixedSizeList(Arc::new(arrow_json_to_lance_json(item)), *size)
        }
        DataType::Map(entries, keys_sorted) => {
            DataType::Map(Arc::new(arrow_json_to_lance_json(entries)), *keys_sorted)
        }
        _ => return field.clone(),
    };

    field_with_data_type(field, data_type)
}

/// Convert a Lance JSON field to Arrow JSON field.
pub fn lance_json_to_arrow_json(field: &ArrowField) -> ArrowField {
    if is_json_field(field) {
        return field_with_extension(field, DataType::Utf8, ARROW_JSON_EXT_NAME);
    }

    let data_type = match field.data_type() {
        DataType::Struct(fields) => {
            let fields = fields
                .iter()
                .map(|field| Arc::new(lance_json_to_arrow_json(field)))
                .collect::<Vec<_>>();
            DataType::Struct(Fields::from(fields))
        }
        DataType::List(item) => DataType::List(Arc::new(lance_json_to_arrow_json(item))),
        DataType::LargeList(item) => DataType::LargeList(Arc::new(lance_json_to_arrow_json(item))),
        DataType::FixedSizeList(item, size) => {
            DataType::FixedSizeList(Arc::new(lance_json_to_arrow_json(item)), *size)
        }
        DataType::Map(entries, keys_sorted) => {
            DataType::Map(Arc::new(lance_json_to_arrow_json(entries)), *keys_sorted)
        }
        _ => return field.clone(),
    };

    field_with_data_type(field, data_type)
}

fn field_with_data_type(field: &ArrowField, data_type: DataType) -> ArrowField {
    ArrowField::new(field.name(), data_type, field.is_nullable())
        .with_metadata(field.metadata().clone())
}

fn field_with_extension(
    field: &ArrowField,
    data_type: DataType,
    extension_name: &str,
) -> ArrowField {
    let mut metadata = field.metadata().clone();
    metadata.insert(ARROW_EXT_NAME_KEY.to_string(), extension_name.to_string());
    ArrowField::new(field.name(), data_type, field.is_nullable()).with_metadata(metadata)
}

/// A JSON text value that failed to parse while converting a JSON column.
///
/// It is located relative to the array whose conversion failed, and each
/// enclosing struct, list or map adds its part of the location while the error
/// propagates up to the batch column.
#[derive(Debug)]
struct InvalidJsonValue {
    /// Index of the value's row in the array being converted. `None` when the
    /// value is a child value of a list or map that none of its rows reference,
    /// as in a sliced list.
    index: Option<usize>,
    /// Field names from the array being converted down to the JSON field,
    /// innermost first. List items and map entries add no name.
    field_names: Vec<String>,
    /// Position of the value within each enclosing list or map row, innermost
    /// first.
    element_positions: Vec<usize>,
    parser_error: String,
}

impl InvalidJsonValue {
    fn into_unlocated_error(self) -> ArrowError {
        ArrowError::InvalidArgumentError(format!("Failed to encode JSON: {}", self.parser_error))
    }

    /// Locate a value of a list's child array in the list's own rows.
    fn in_list<O: OffsetSizeTrait>(mut self, offsets: &OffsetBuffer<O>) -> Self {
        self.index = self.index.and_then(|value_index| {
            let value_index = O::usize_as(value_index);
            // The row holding a value is the last row starting at or before it;
            // empty rows before it start at the same offset.
            let row = offsets
                .partition_point(|offset| *offset <= value_index)
                .checked_sub(1)?;
            if row + 1 >= offsets.len() {
                return None;
            }
            self.element_positions
                .push((value_index - offsets[row]).as_usize());
            Some(row)
        });
        self
    }

    fn in_fixed_size_list(mut self, size: usize) -> Self {
        // A fixed-size list's child array holds exactly `size` values per row.
        self.index = self.index.map(|value_index| {
            self.element_positions.push(value_index % size);
            value_index / size
        });
        self
    }

    fn into_located_error(mut self, direction: &str, column_name: &str) -> ArrowError {
        self.field_names.push(column_name.to_string());
        let field_path = self
            .field_names
            .iter()
            .rev()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(".");
        let location = match self.index {
            Some(row) if self.element_positions.is_empty() => {
                format!("at input batch row {row}")
            }
            Some(row) => {
                self.element_positions.reverse();
                format!(
                    "at input batch row {row}, list element positions {:?}",
                    self.element_positions
                )
            }
            None => "in list values not referenced by any input batch row".to_string(),
        };
        ArrowError::InvalidArgumentError(format!(
            "Failed to {direction} JSON in field '{field_path}' {location}: {}",
            self.parser_error
        ))
    }

    /// The error for a value of a top-level column, which has a row but no
    /// enclosing field to name.
    fn into_row_error(self, direction: &str) -> ArrowError {
        let row = self
            .index
            .map_or(String::new(), |row| format!(" in row {row}"));
        ArrowError::InvalidArgumentError(format!(
            "Failed to {direction} JSON{row}: {}",
            self.parser_error
        ))
    }
}

#[derive(Debug)]
enum JsonConversionError {
    Arrow(ArrowError),
    InvalidJson(InvalidJsonValue),
}

impl From<ArrowError> for JsonConversionError {
    fn from(error: ArrowError) -> Self {
        Self::Arrow(error)
    }
}

impl From<InvalidJsonValue> for JsonConversionError {
    fn from(error: InvalidJsonValue) -> Self {
        Self::InvalidJson(error)
    }
}

impl JsonConversionError {
    fn map_invalid_json(self, f: impl FnOnce(InvalidJsonValue) -> InvalidJsonValue) -> Self {
        match self {
            Self::InvalidJson(value) => Self::InvalidJson(f(value)),
            error => error,
        }
    }

    fn in_struct_field(self, field_name: &str) -> Self {
        self.map_invalid_json(|mut value| {
            value.field_names.push(field_name.to_string());
            value
        })
    }

    fn into_arrow_error(self, direction: &str, column_name: &str) -> ArrowError {
        match self {
            Self::Arrow(error) => error,
            Self::InvalidJson(value) => value.into_located_error(direction, column_name),
        }
    }
}

fn convert_json_array<F>(
    field: &ArrowField,
    array: &ArrayRef,
    convert_leaf: &F,
) -> Result<(ArrowField, ArrayRef, bool), JsonConversionError>
where
    F: Fn(&ArrowField, &ArrayRef) -> Result<Option<(ArrowField, ArrayRef)>, JsonConversionError>,
{
    if let Some((field, array)) = convert_leaf(field, array)? {
        return Ok((field, array, true));
    }

    match field.data_type() {
        DataType::Struct(fields) => {
            let struct_array = array.as_struct();
            let mut new_fields = Vec::with_capacity(fields.len());
            let mut new_columns = Vec::with_capacity(fields.len());
            let mut changed = false;

            for (field, column) in fields.iter().zip(struct_array.columns()) {
                let (new_field, new_column, field_changed) =
                    convert_json_array(field, column, convert_leaf)
                        .map_err(|e| e.in_struct_field(field.name()))?;
                changed |= field_changed;
                new_fields.push(Arc::new(new_field));
                new_columns.push(new_column);
            }

            if changed {
                let fields = Fields::from(new_fields);
                let new_field = field_with_data_type(field, DataType::Struct(fields.clone()));
                let new_array =
                    StructArray::new(fields, new_columns, struct_array.nulls().cloned());
                Ok((new_field, Arc::new(new_array) as ArrayRef, true))
            } else {
                Ok((field.clone(), array.clone(), false))
            }
        }
        DataType::List(item) => {
            let list_array: &ListArray = array.as_list();
            let (new_item, new_values, changed) =
                convert_json_array(item, list_array.values(), convert_leaf)
                    .map_err(|e| e.map_invalid_json(|value| value.in_list(list_array.offsets())))?;
            if changed {
                let new_field =
                    field_with_data_type(field, DataType::List(Arc::new(new_item.clone())));
                let new_array = ListArray::new(
                    Arc::new(new_item),
                    list_array.offsets().clone(),
                    new_values,
                    list_array.nulls().cloned(),
                );
                Ok((new_field, Arc::new(new_array) as ArrayRef, true))
            } else {
                Ok((field.clone(), array.clone(), false))
            }
        }
        DataType::LargeList(item) => {
            let list_array: &LargeListArray = array.as_list();
            let (new_item, new_values, changed) =
                convert_json_array(item, list_array.values(), convert_leaf)
                    .map_err(|e| e.map_invalid_json(|value| value.in_list(list_array.offsets())))?;
            if changed {
                let new_field =
                    field_with_data_type(field, DataType::LargeList(Arc::new(new_item.clone())));
                let new_array = LargeListArray::new(
                    Arc::new(new_item),
                    list_array.offsets().clone(),
                    new_values,
                    list_array.nulls().cloned(),
                );
                Ok((new_field, Arc::new(new_array) as ArrayRef, true))
            } else {
                Ok((field.clone(), array.clone(), false))
            }
        }
        DataType::FixedSizeList(item, size) => {
            let list_array: &FixedSizeListArray = array.as_fixed_size_list();
            let (new_item, new_values, changed) =
                convert_json_array(item, list_array.values(), convert_leaf).map_err(|e| {
                    e.map_invalid_json(|value| value.in_fixed_size_list(*size as usize))
                })?;
            if changed {
                let new_field = field_with_data_type(
                    field,
                    DataType::FixedSizeList(Arc::new(new_item.clone()), *size),
                );
                let new_array = FixedSizeListArray::try_new_with_length(
                    Arc::new(new_item),
                    *size,
                    new_values,
                    list_array.nulls().cloned(),
                    list_array.len(),
                )?;
                Ok((new_field, Arc::new(new_array) as ArrayRef, true))
            } else {
                Ok((field.clone(), array.clone(), false))
            }
        }
        DataType::Map(entries, keys_sorted) => {
            let map_array = array
                .as_any()
                .downcast_ref::<MapArray>()
                .expect("DataType::Map array must be MapArray");
            let entries_array = Arc::new(map_array.entries().clone()) as ArrayRef;
            let (new_entries, new_entries_array, changed) =
                convert_json_array(entries, &entries_array, convert_leaf)
                    .map_err(|e| e.map_invalid_json(|value| value.in_list(map_array.offsets())))?;
            if changed {
                let entries_struct = new_entries_array
                    .as_any()
                    .downcast_ref::<StructArray>()
                    .expect("Map entries must be StructArray")
                    .clone();
                let new_field = field_with_data_type(
                    field,
                    DataType::Map(Arc::new(new_entries.clone()), *keys_sorted),
                );
                let new_array = MapArray::new(
                    Arc::new(new_entries),
                    map_array.offsets().clone(),
                    entries_struct,
                    map_array.nulls().cloned(),
                    *keys_sorted,
                );
                Ok((new_field, Arc::new(new_array) as ArrayRef, true))
            } else {
                Ok((field.clone(), array.clone(), false))
            }
        }
        _ => Ok((field.clone(), array.clone(), false)),
    }
}

fn convert_arrow_json_array(
    field: &ArrowField,
    array: &ArrayRef,
) -> Result<(ArrowField, ArrayRef, bool), JsonConversionError> {
    convert_json_array(field, array, &|field, array| {
        if is_arrow_json_field(field) {
            let json_array = match array.data_type() {
                DataType::Utf8 => encode_json_text_array(array.as_string::<i32>())?,
                DataType::LargeUtf8 => encode_json_text_array(array.as_string::<i64>())?,
                DataType::Utf8View => {
                    let view_array = array.as_string_view();
                    encode_json_text_values(view_array.iter(), view_array.total_bytes_len())?
                }
                _ => JsonArray::try_from(array.clone())?,
            };
            Ok(Some((
                arrow_json_to_lance_json(field),
                Arc::new(json_array.into_inner()) as ArrayRef,
            )))
        } else {
            Ok(None)
        }
    })
}

fn convert_lance_json_array(
    field: &ArrowField,
    array: &ArrayRef,
) -> Result<(ArrowField, ArrayRef, bool), JsonConversionError> {
    convert_json_array(field, array, &|field, array| {
        if is_json_field(field) {
            let decoded = decode_jsonb_array::<i32>(array.as_binary())?;
            Ok(Some((
                lance_json_to_arrow_json(field),
                Arc::new(decoded) as ArrayRef,
            )))
        } else {
            Ok(None)
        }
    })
}

/// Convert a RecordBatch with Lance JSON columns (JSONB) back to Arrow JSON format (strings)
pub fn convert_lance_json_to_arrow(
    batch: &arrow_array::RecordBatch,
) -> Result<arrow_array::RecordBatch, ArrowError> {
    let schema = batch.schema();
    let mut needs_conversion = false;
    let mut new_fields = Vec::with_capacity(schema.fields().len());
    let mut new_columns = Vec::with_capacity(batch.num_columns());

    for (i, field) in schema.fields().iter().enumerate() {
        let column = batch.column(i);
        let (new_field, new_column, changed) = convert_lance_json_array(field, column)
            .map_err(|e| e.into_arrow_error("decode", field.name()))?;

        needs_conversion |= changed;
        new_fields.push(new_field);
        new_columns.push(new_column);
    }

    if needs_conversion {
        let new_schema = Arc::new(Schema::new_with_metadata(
            new_fields,
            schema.metadata().clone(),
        ));
        RecordBatch::try_new(new_schema, new_columns)
    } else {
        // No conversion needed, return original batch
        Ok(batch.clone())
    }
}

/// Convert a RecordBatch with Arrow JSON columns to Lance JSON format (JSONB)
///
/// A value that is not valid JSON fails the conversion. The error names the
/// value's field path and its row index within `batch` (not a dataset row ID),
/// and, for a value inside lists or maps, its position in each of them,
/// outermost first, followed by the parser's error.
pub fn convert_json_columns(
    batch: &arrow_array::RecordBatch,
) -> Result<arrow_array::RecordBatch, ArrowError> {
    let schema = batch.schema();
    let mut needs_conversion = false;
    let mut new_fields = Vec::with_capacity(schema.fields().len());
    let mut new_columns = Vec::with_capacity(batch.num_columns());

    for (i, field) in schema.fields().iter().enumerate() {
        let column = batch.column(i);
        let (new_field, new_column, changed) = convert_arrow_json_array(field, column)
            .map_err(|e| e.into_arrow_error("encode", field.name()))?;

        needs_conversion |= changed;
        new_fields.push(new_field);
        new_columns.push(new_column);
    }

    if needs_conversion {
        let new_schema = Arc::new(Schema::new_with_metadata(
            new_fields,
            schema.metadata().clone(),
        ));
        RecordBatch::try_new(new_schema, new_columns)
    } else {
        // No conversion needed, return original batch
        Ok(batch.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use rstest::rstest;

    #[test]
    fn test_json_field_creation() {
        let field = json_field("data", true);
        assert_eq!(field.name(), "data");
        assert_eq!(field.data_type(), &DataType::LargeBinary);
        assert!(field.is_nullable());
        assert!(is_json_field(&field));
    }

    #[test]
    fn test_json_array_from_strings() {
        let json_strings = vec![
            Some(r#"{"name": "Alice", "age": 30}"#),
            None,
            Some(r#"{"name": "Bob", "age": 25}"#),
        ];

        let array = JsonArray::try_from_iter(json_strings).unwrap();
        assert_eq!(array.len(), 3);
        assert!(!array.is_null(0));
        assert!(array.is_null(1));
        assert!(!array.is_null(2));

        let decoded = array.value(0).unwrap();
        assert!(decoded.contains("Alice"));
    }

    #[test]
    fn test_json_array_from_string_array() {
        let string_array = StringArray::from(vec![
            Some(r#"{"name": "Alice"}"#),
            Some(r#"{"name": "Bob"}"#),
            None,
        ]);

        let json_array = JsonArray::try_from(string_array).unwrap();
        assert_eq!(json_array.len(), 3);
        assert!(!json_array.is_null(0));
        assert!(!json_array.is_null(1));
        assert!(json_array.is_null(2));
    }

    #[test]
    fn test_json_path_extraction() {
        let json_array = JsonArray::try_from_iter(vec![
            Some(r#"{"user": {"name": "Alice", "age": 30}}"#),
            Some(r#"{"user": {"name": "Bob"}}"#),
        ])
        .unwrap();

        let name = json_array.json_path(0, "$.user.name").unwrap();
        assert_eq!(name, Some("\"Alice\"".to_string()));

        let age = json_array.json_path(1, "$.user.age").unwrap();
        assert_eq!(age, None);

        // Several matches are selected together, as the SQL JSON functions do.
        let json_array =
            JsonArray::try_from_iter(vec![Some(r#"{"a": [{"b": 1}, {"b": 2}]}"#)]).unwrap();
        let bs = json_array.json_path(0, "$.a[*].b").unwrap();
        assert_eq!(bs, Some("[1,2]".to_string()));
    }

    #[test]
    fn test_json_values_read_either_encoding() {
        let docs = vec![Some(r#"{"a":1}"#), None];
        let text: ArrayRef = Arc::new(StringArray::from(docs.clone()));
        let jsonb: ArrayRef = Arc::new(JsonArray::try_from_iter(docs).unwrap().into_inner());
        let mut text_field = ArrowField::new("j", DataType::Utf8, true);
        text_field.set_metadata(std::collections::HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]));
        let jsonb_field = json_field("j", true);

        let from_text = JsonValues::try_new(&text_field, &text).unwrap();
        let from_jsonb = JsonValues::try_new(&jsonb_field, &jsonb).unwrap();
        assert_eq!(from_text.encoding(), JsonEncoding::Text);
        assert_eq!(from_jsonb.encoding(), JsonEncoding::Jsonb);

        assert_eq!(&from_text.to_jsonb().unwrap(), jsonb.as_binary::<i64>());
        assert_eq!(&from_jsonb.to_jsonb().unwrap(), jsonb.as_binary::<i64>());
        assert_eq!(&from_text.try_to_text().unwrap(), &text);
        let decoded = from_jsonb.try_to_text().unwrap();
        let decoded = decoded.as_string::<i64>();
        assert_eq!(decoded.value(0), r#"{"a":1}"#);
        assert!(decoded.is_null(1));

        let plain = ArrowField::new("j", DataType::Utf8, true);
        assert!(JsonValues::try_new(&plain, &text).is_none());
    }

    #[test]
    fn test_convert_json_columns() {
        // Create a batch with Arrow JSON column
        let json_strings = vec![Some(r#"{"name": "Alice"}"#), Some(r#"{"name": "Bob"}"#)];
        let json_arr = StringArray::from(json_strings);

        // Create field with arrow.json extension
        let mut field = ArrowField::new("data", DataType::Utf8, false);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        field.set_metadata(metadata);

        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(json_arr) as ArrayRef]).unwrap();

        // Convert the batch
        let converted = convert_json_columns(&batch).unwrap();

        // Check the converted schema
        assert_eq!(converted.num_columns(), 1);
        let converted_schema = converted.schema();
        let converted_field = converted_schema.field(0);
        assert_eq!(converted_field.data_type(), &DataType::LargeBinary);
        assert_eq!(
            converted_field.metadata().get(ARROW_EXT_NAME_KEY),
            Some(&JSON_EXT_NAME.to_string())
        );

        // Check the data was converted
        let converted_column = converted.column(0);
        assert_eq!(converted_column.data_type(), &DataType::LargeBinary);
        assert_eq!(converted_column.len(), 2);

        // Verify the data is valid JSONB
        let binary_array = converted_column
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        for i in 0..binary_array.len() {
            let jsonb_bytes = binary_array.value(i);
            let decoded = try_decode_json(jsonb_bytes).unwrap();
            assert!(decoded.contains("name"));
        }
    }

    #[test]
    fn test_convert_nested_json_columns() {
        use arrow_buffer::{OffsetBuffer, ScalarBuffer};

        let uri_field = Arc::new(ArrowField::new("uri", DataType::Utf8, false));
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let extra_field =
            Arc::new(ArrowField::new("extra", DataType::Utf8, true).with_metadata(metadata));
        let item_fields = Fields::from(vec![uri_field, extra_field]);

        let values = StructArray::new(
            item_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec![Some("a.jpg"), Some("b.jpg")])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some(r#"{"codec":"h264"}"#),
                    None::<&str>,
                ])) as ArrayRef,
            ],
            None,
        );
        let item = Arc::new(ArrowField::new("item", DataType::Struct(item_fields), true));
        let media = ListArray::new(
            item,
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 2])),
            Arc::new(values),
            None,
        );
        let schema = Arc::new(Schema::new(vec![ArrowField::new(
            "media",
            media.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(media) as ArrayRef]).unwrap();

        assert!(has_arrow_json_fields(batch.schema().field(0)));

        let converted = convert_json_columns(&batch).unwrap();
        let converted_schema = converted.schema();
        let DataType::List(item) = converted_schema.field(0).data_type() else {
            panic!("expected list field");
        };
        let DataType::Struct(fields) = item.data_type() else {
            panic!("expected struct item");
        };
        assert!(is_json_field(&fields[1]));

        let list_array: &ListArray = converted.column(0).as_list();
        let values = list_array.values().as_struct();
        let extra = values
            .column(1)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        assert!(try_decode_json(extra.value(0)).unwrap().contains("h264"));
        assert!(extra.is_null(1));

        let logical = convert_lance_json_to_arrow(&converted).unwrap();
        let logical_schema = logical.schema();
        let DataType::List(item) = logical_schema.field(0).data_type() else {
            panic!("expected list field");
        };
        let DataType::Struct(fields) = item.data_type() else {
            panic!("expected struct item");
        };
        assert!(is_arrow_json_field(&fields[1]));

        let list_array: &ListArray = logical.column(0).as_list();
        let values = list_array.values().as_struct();
        let extra = values
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(extra.value(0).contains("h264"));
        assert!(extra.is_null(1));
    }

    #[test]
    fn test_convert_fixed_size_list_zero_json_preserves_length() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let item = Arc::new(ArrowField::new("item", DataType::Utf8, true).with_metadata(metadata));
        let values = Arc::new(StringArray::from(Vec::<Option<&str>>::new())) as ArrayRef;
        let lists = FixedSizeListArray::try_new_with_length(item, 0, values, None, 3).unwrap();
        let schema = Arc::new(Schema::new(vec![ArrowField::new(
            "lists",
            lists.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(lists) as ArrayRef]).unwrap();

        let converted = convert_json_columns(&batch).unwrap();
        assert_eq!(converted.num_rows(), 3);
        assert_eq!(converted.column(0).len(), 3);

        let converted_schema = converted.schema();
        let DataType::FixedSizeList(item, size) = converted_schema.field(0).data_type() else {
            panic!("expected fixed size list field");
        };
        assert_eq!(*size, 0);
        assert!(is_json_field(item));

        let logical = convert_lance_json_to_arrow(&converted).unwrap();
        assert_eq!(logical.num_rows(), 3);
        assert_eq!(logical.column(0).len(), 3);

        let logical_schema = logical.schema();
        let DataType::FixedSizeList(item, size) = logical_schema.field(0).data_type() else {
            panic!("expected fixed size list field");
        };
        assert_eq!(*size, 0);
        assert!(is_arrow_json_field(item));
    }

    #[test]
    fn test_has_json_fields() {
        // Test direct JSON field
        let json_f = json_field("data", true);
        assert!(has_json_fields(&json_f));

        // Test non-JSON field
        let non_json = ArrowField::new("data", DataType::Utf8, true);
        assert!(!has_json_fields(&non_json));

        // Test struct containing JSON field
        let struct_field = ArrowField::new(
            "struct",
            DataType::Struct(vec![json_field("nested_json", true)].into()),
            true,
        );
        assert!(has_json_fields(&struct_field));

        // Test struct without JSON field
        let struct_no_json = ArrowField::new(
            "struct",
            DataType::Struct(vec![ArrowField::new("text", DataType::Utf8, true)].into()),
            true,
        );
        assert!(!has_json_fields(&struct_no_json));

        // Test List containing JSON field
        let list_field = ArrowField::new(
            "list",
            DataType::List(Arc::new(json_field("item", true))),
            true,
        );
        assert!(has_json_fields(&list_field));

        // Test LargeList containing JSON field
        let large_list_field = ArrowField::new(
            "large_list",
            DataType::LargeList(Arc::new(json_field("item", true))),
            true,
        );
        assert!(has_json_fields(&large_list_field));

        // Test FixedSizeList containing JSON field
        let fixed_list_field = ArrowField::new(
            "fixed_list",
            DataType::FixedSizeList(Arc::new(json_field("item", true)), 3),
            true,
        );
        assert!(has_json_fields(&fixed_list_field));

        // Test Map containing JSON field
        let map_field = ArrowField::new(
            "map",
            DataType::Map(
                Arc::new(ArrowField::new(
                    "entries",
                    DataType::Struct(
                        vec![
                            ArrowField::new("key", DataType::Utf8, false),
                            json_field("value", true),
                        ]
                        .into(),
                    ),
                    false,
                )),
                false,
            ),
            true,
        );
        assert!(has_json_fields(&map_field));
    }

    #[test]
    fn test_json_array_inner() {
        let json_array = JsonArray::try_from_iter(vec![Some(r#"{"a": 1}"#)]).unwrap();
        let inner = json_array.inner();
        assert_eq!(inner.len(), 1);
    }

    #[test]
    fn test_json_array_value_null_error() {
        let json_array = JsonArray::try_from_iter(vec![None::<&str>]).unwrap();
        let result = json_array.value(0);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("null"));
    }

    #[test]
    fn test_json_array_value_bytes() {
        let json_array = JsonArray::try_from_iter(vec![Some(r#"{"a": 1}"#)]).unwrap();
        let bytes = json_array.value_bytes(0);
        assert!(!bytes.is_empty());
    }

    #[test]
    fn test_json_path_with_null() {
        let json_array =
            JsonArray::try_from_iter(vec![Some(r#"{"user": {"name": "Alice"}}"#), None::<&str>])
                .unwrap();

        let result = json_array.json_path(1, "$.user.name").unwrap();
        assert_eq!(result, None);
    }

    #[test]
    fn test_to_arrow_json() {
        let json_array = JsonArray::try_from_iter(vec![
            Some(r#"{"name": "Alice"}"#),
            None::<&str>,
            Some(r#"{"name": "Bob"}"#),
        ])
        .unwrap();

        let arrow_json = json_array.try_to_arrow_json().unwrap();
        assert_eq!(arrow_json.len(), 3);
        assert!(!arrow_json.is_null(0));
        assert!(arrow_json.is_null(1));
        assert!(!arrow_json.is_null(2));

        let string_array = arrow_json.as_any().downcast_ref::<StringArray>().unwrap();
        assert!(string_array.value(0).contains("Alice"));
        assert!(string_array.value(2).contains("Bob"));
    }

    #[test]
    fn test_json_array_trait_methods() {
        let json_array =
            JsonArray::try_from_iter(vec![Some(r#"{"a": 1}"#), Some(r#"{"b": 2}"#)]).unwrap();

        // Wrapper methods
        assert_eq!(json_array.len(), 2);
        assert!(!json_array.is_empty());
        assert!(!json_array.is_null(0));

        // Underlying Arrow array
        assert_eq!(json_array.inner().data_type(), &DataType::LargeBinary);
        assert_eq!(json_array.inner().len(), 2);
    }

    #[test]
    fn test_json_array_empty() {
        let json_array = JsonArray::try_from_iter(Vec::<Option<&str>>::new()).unwrap();
        assert!(json_array.is_empty());
        assert_eq!(json_array.len(), 0);
    }

    #[test]
    fn test_try_from_large_string_array() {
        let large_string_array = LargeStringArray::from(vec![
            Some(r#"{"name": "Alice"}"#),
            Some(r#"{"name": "Bob"}"#),
            None,
        ]);

        // Test TryFrom<&LargeStringArray>
        let json_array = JsonArray::try_from(&large_string_array).unwrap();
        assert_eq!(json_array.len(), 3);
        assert!(!json_array.is_null(0));
        assert!(!json_array.is_null(1));
        assert!(json_array.is_null(2));

        // Test TryFrom<LargeStringArray> (owned)
        let large_string_array2 = LargeStringArray::from(vec![Some(r#"{"x": 1}"#)]);
        let json_array2 = JsonArray::try_from(large_string_array2).unwrap();
        assert_eq!(json_array2.len(), 1);
    }

    #[test]
    fn test_try_from_array_ref() {
        // Test with Utf8
        let string_array: ArrayRef = Arc::new(StringArray::from(vec![
            Some(r#"{"a": 1}"#),
            Some(r#"{"b": 2}"#),
        ]));
        let json_array = JsonArray::try_from(string_array).unwrap();
        assert_eq!(json_array.len(), 2);

        // Test with LargeUtf8
        let large_string_array: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some(r#"{"c": 3}"#),
            Some(r#"{"d": 4}"#),
        ]));
        let json_array2 = JsonArray::try_from(large_string_array).unwrap();
        assert_eq!(json_array2.len(), 2);

        // Test with unsupported type
        let int_array: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3]));
        let result = JsonArray::try_from(int_array);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Unsupported"));
    }

    #[test]
    fn test_arrow_json_to_lance_json_non_json_field() {
        // Test that non-JSON fields are returned unchanged
        let field = ArrowField::new("text", DataType::Utf8, true);
        let converted = arrow_json_to_lance_json(&field);
        assert_eq!(converted.data_type(), &DataType::Utf8);
        assert_eq!(converted.name(), "text");
    }

    #[test]
    fn test_convert_lance_json_to_arrow() {
        // Create a batch with Lance JSON column (JSONB)
        let json_array = JsonArray::try_from_iter(vec![
            Some(r#"{"name": "Alice"}"#),
            None::<&str>,
            Some(r#"{"name": "Bob"}"#),
        ])
        .unwrap();

        let lance_json_field = json_field("data", true);
        let schema = Arc::new(Schema::new(vec![lance_json_field]));
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(json_array.into_inner()) as ArrayRef])
                .unwrap();

        // Convert back to Arrow JSON
        let converted = convert_lance_json_to_arrow(&batch).unwrap();

        // Check schema
        let converted_schema = converted.schema();
        let converted_field = converted_schema.field(0);
        assert_eq!(converted_field.data_type(), &DataType::Utf8);
        assert_eq!(
            converted_field.metadata().get(ARROW_EXT_NAME_KEY),
            Some(&ARROW_JSON_EXT_NAME.to_string())
        );

        // Check data
        let string_array = converted
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert!(!string_array.is_null(0));
        assert!(string_array.is_null(1));
        assert!(!string_array.is_null(2));
        assert!(string_array.value(0).contains("Alice"));
        assert!(string_array.value(2).contains("Bob"));
    }

    #[test]
    fn test_convert_lance_json_to_arrow_empty_batch() {
        // Create an empty batch with Lance JSON column
        let lance_json_field = json_field("data", true);
        let schema = Arc::new(Schema::new(vec![lance_json_field]));
        let empty_binary = LargeBinaryBuilder::new().finish();
        let batch = RecordBatch::try_new(schema, vec![Arc::new(empty_binary) as ArrayRef]).unwrap();

        // Convert back to Arrow JSON
        let converted = convert_lance_json_to_arrow(&batch).unwrap();
        assert_eq!(converted.num_rows(), 0);
        assert_eq!(converted.schema().field(0).data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_convert_lance_json_to_arrow_no_json_columns() {
        // Create a batch without JSON columns
        let field = ArrowField::new("text", DataType::Utf8, true);
        let schema = Arc::new(Schema::new(vec![field]));
        let string_array = StringArray::from(vec![Some("hello"), Some("world")]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(string_array) as ArrayRef]).unwrap();

        // Convert - should return the same batch
        let converted = convert_lance_json_to_arrow(&batch).unwrap();
        assert_eq!(converted.num_columns(), 1);
        assert_eq!(converted.schema().field(0).data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_convert_json_columns_empty_batch() {
        // Create an empty batch with Arrow JSON column
        let mut field = ArrowField::new("data", DataType::Utf8, false);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        field.set_metadata(metadata);

        let schema = Arc::new(Schema::new(vec![field]));
        let empty_strings = arrow_array::builder::StringBuilder::new().finish();
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(empty_strings) as ArrayRef]).unwrap();

        let converted = convert_json_columns(&batch).unwrap();
        assert_eq!(converted.num_rows(), 0);
        assert_eq!(
            converted.schema().field(0).data_type(),
            &DataType::LargeBinary
        );
    }

    #[test]
    fn test_convert_json_columns_large_string() {
        // Create a batch with Arrow JSON column using LargeUtf8
        let json_strings = LargeStringArray::from(vec![
            Some(r#"{"name": "Alice"}"#),
            Some(r#"{"name": "Bob"}"#),
        ]);

        let mut field = ArrowField::new("data", DataType::LargeUtf8, false);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        field.set_metadata(metadata);

        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(json_strings) as ArrayRef]).unwrap();

        let converted = convert_json_columns(&batch).unwrap();
        assert_eq!(converted.num_columns(), 1);
        assert_eq!(
            converted.schema().field(0).data_type(),
            &DataType::LargeBinary
        );
        assert_eq!(converted.num_rows(), 2);
    }

    #[test]
    fn test_convert_json_columns_string_view() {
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        let json_field =
            Arc::new(ArrowField::new("data", DataType::Utf8View, true).with_metadata(metadata));
        assert!(is_arrow_json_field(&json_field));
        let json_values: ArrayRef = Arc::new(arrow_array::StringViewArray::from(vec![
            Some(r#"{"name": "a long enough name to be stored out of line"}"#),
            None,
        ]));

        // At the top level and inside a struct.
        let nested = StructArray::new(
            Fields::from(vec![json_field.clone()]),
            vec![json_values.clone()],
            None,
        );
        let schema = Arc::new(Schema::new(vec![
            json_field.as_ref().clone(),
            ArrowField::new("nested", nested.data_type().clone(), true),
        ]));
        let batch =
            RecordBatch::try_new(schema, vec![json_values, Arc::new(nested) as ArrayRef]).unwrap();

        let converted = convert_json_columns(&batch).unwrap();
        let nested = converted.column(1).as_struct();
        for (field, column) in [
            (converted.schema().field(0).clone(), converted.column(0)),
            (nested.fields()[0].as_ref().clone(), nested.column(0)),
        ] {
            assert!(is_json_field(&field));
            let values = column.as_binary::<i64>();
            assert!(
                try_decode_json(values.value(0))
                    .unwrap()
                    .contains("long enough")
            );
            assert!(values.is_null(1));
        }
    }

    #[test]
    fn test_convert_json_columns_no_json_columns() {
        // Create a batch without JSON columns
        let field = ArrowField::new("text", DataType::Utf8, true);
        let schema = Arc::new(Schema::new(vec![field]));
        let string_array = StringArray::from(vec![Some("hello"), Some("world")]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(string_array) as ArrayRef]).unwrap();

        // Convert - should return the same batch
        let converted = convert_json_columns(&batch).unwrap();
        assert_eq!(converted.num_columns(), 1);
        assert_eq!(converted.schema().field(0).data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_convert_json_columns_mixed_columns() {
        // Create a batch with both JSON and non-JSON columns
        let json_strings = StringArray::from(vec![
            Some(r#"{"name": "Alice"}"#),
            Some(r#"{"name": "Bob"}"#),
        ]);
        let text_strings = StringArray::from(vec![Some("hello"), Some("world")]);

        let mut json_field = ArrowField::new("json_data", DataType::Utf8, false);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        json_field.set_metadata(metadata);

        let text_field = ArrowField::new("text_data", DataType::Utf8, true);

        let schema = Arc::new(Schema::new(vec![json_field, text_field]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(json_strings) as ArrayRef,
                Arc::new(text_strings) as ArrayRef,
            ],
        )
        .unwrap();

        let converted = convert_json_columns(&batch).unwrap();
        assert_eq!(converted.num_columns(), 2);
        assert_eq!(
            converted.schema().field(0).data_type(),
            &DataType::LargeBinary
        );
        assert_eq!(converted.schema().field(1).data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_is_arrow_json_field_large_utf8() {
        // Test with LargeUtf8 storage type
        let mut field = ArrowField::new("data", DataType::LargeUtf8, true);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        field.set_metadata(metadata);

        assert!(is_arrow_json_field(&field));
    }

    #[test]
    fn test_encode_json_invalid() {
        // Test encoding invalid JSON
        let result = encode_json("not valid json {");
        assert!(result.is_err());
    }

    #[test]
    fn test_json_array_from_invalid_json() {
        // Test creating JsonArray from invalid JSON strings
        let result = JsonArray::try_from_iter(vec![Some("invalid json {")]);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Failed to encode"));
    }

    #[test]
    fn test_try_from_string_array_invalid_json() {
        let string_array = StringArray::from(vec![Some("invalid json {")]);
        let result = JsonArray::try_from(string_array);
        assert!(result.is_err());
    }

    #[test]
    fn test_try_from_large_string_array_invalid_json() {
        let large_string_array = LargeStringArray::from(vec![Some("invalid json {")]);
        let result = JsonArray::try_from(large_string_array);
        assert!(result.is_err());
    }

    #[test]
    fn test_convert_lance_json_to_arrow_mixed_columns() {
        // Create a batch with both JSON and non-JSON columns
        let json_array = JsonArray::try_from_iter(vec![
            Some(r#"{"name": "Alice"}"#),
            Some(r#"{"name": "Bob"}"#),
        ])
        .unwrap();
        let text_strings = StringArray::from(vec![Some("hello"), Some("world")]);

        let json_f = json_field("json_data", true);
        let text_field = ArrowField::new("text_data", DataType::Utf8, true);

        let schema = Arc::new(Schema::new(vec![json_f, text_field]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(json_array.into_inner()) as ArrayRef,
                Arc::new(text_strings) as ArrayRef,
            ],
        )
        .unwrap();

        let converted = convert_lance_json_to_arrow(&batch).unwrap();
        assert_eq!(converted.num_columns(), 2);
        assert_eq!(converted.schema().field(0).data_type(), &DataType::Utf8);
        assert_eq!(converted.schema().field(1).data_type(), &DataType::Utf8);
    }

    #[test]
    fn test_json_path_invalid_path() {
        let json_array = JsonArray::try_from_iter(vec![Some(r#"{"a": 1}"#)]).unwrap();
        // Invalid JSONPath syntax should return error
        let result = json_array.json_path(0, "invalid path without $");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Invalid JSONPath"));
    }

    #[test]
    fn test_convert_json_columns_invalid_storage_type() {
        // Create a batch with Arrow JSON field but wrong storage type (Int32 instead of Utf8)
        let int_array = arrow_array::Int32Array::from(vec![1, 2, 3]);

        let mut field = ArrowField::new("data", DataType::Int32, false);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        );
        field.set_metadata(metadata);

        let schema = Arc::new(Schema::new(vec![field]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(int_array) as ArrayRef]).unwrap();

        // This should succeed since Int32 doesn't match is_arrow_json_field check
        // (is_arrow_json_field requires a string storage type)
        let result = convert_json_columns(&batch);
        assert!(result.is_ok());
    }

    #[test]
    fn test_is_json_field_wrong_extension() {
        // LargeBinary field without the correct extension metadata
        let field = ArrowField::new("data", DataType::LargeBinary, true);
        assert!(!is_json_field(&field));

        // LargeBinary field with wrong extension name
        let mut field2 = ArrowField::new("data", DataType::LargeBinary, true);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            "other.extension".to_string(),
        );
        field2.set_metadata(metadata);
        assert!(!is_json_field(&field2));
    }

    #[test]
    fn test_is_arrow_json_field_wrong_extension() {
        // Utf8 field without extension metadata
        let field = ArrowField::new("data", DataType::Utf8, true);
        assert!(!is_arrow_json_field(&field));

        // Utf8 field with wrong extension name
        let mut field2 = ArrowField::new("data", DataType::Utf8, true);
        let mut metadata = std::collections::HashMap::new();
        metadata.insert(
            ARROW_EXT_NAME_KEY.to_string(),
            "other.extension".to_string(),
        );
        field2.set_metadata(metadata);
        assert!(!is_arrow_json_field(&field2));

        // Wrong type entirely
        let field3 = ArrowField::new("data", DataType::Int32, true);
        assert!(!is_arrow_json_field(&field3));
    }

    fn arrow_json_field(name: &str, data_type: DataType) -> ArrowField {
        ArrowField::new(name, data_type, true).with_metadata(std::collections::HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]))
    }

    fn single_column_batch(field: ArrowField, column: ArrayRef) -> RecordBatch {
        RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![column]).unwrap()
    }

    fn top_level_utf8_batch() -> RecordBatch {
        let values: ArrayRef = Arc::new(StringArray::from(vec![
            Some("{}"),
            None,
            Some("invalid json {"),
        ]));
        let schema = Arc::new(Schema::new(vec![
            ArrowField::new("id", DataType::Int32, false),
            arrow_json_field("data", DataType::Utf8),
        ]));
        let ids: ArrayRef = Arc::new(arrow_array::Int32Array::from(vec![1, 2, 3]));
        RecordBatch::try_new(schema, vec![ids, values]).unwrap()
    }

    fn top_level_large_utf8_batch() -> RecordBatch {
        let values: ArrayRef = Arc::new(LargeStringArray::from(vec![None, Some("invalid json {")]));
        single_column_batch(arrow_json_field("data", DataType::LargeUtf8), values)
    }

    fn struct_batch() -> RecordBatch {
        let doc = Arc::new(arrow_json_field("doc", DataType::Utf8));
        let values: ArrayRef =
            Arc::new(StringArray::from(vec![Some("{}"), Some("invalid json {")]));
        let meta = StructArray::new(Fields::from(vec![doc]), vec![values], None);
        single_column_batch(
            ArrowField::new("meta", meta.data_type().clone(), true),
            Arc::new(meta),
        )
    }

    fn list_of_struct_batch() -> RecordBatch {
        let item_fields = Fields::from(vec![
            ArrowField::new("uri", DataType::Utf8, true),
            arrow_json_field("extra", DataType::Utf8),
        ]);
        let items = StructArray::new(
            item_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
                Arc::new(StringArray::from(vec![
                    Some("{}"),
                    None,
                    Some("invalid json {"),
                ])),
            ],
            None,
        );
        // Row 1 is an empty list, so the failing value is the second element of row 2.
        let media = ListArray::new(
            Arc::new(ArrowField::new("item", DataType::Struct(item_fields), true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 1, 1, 3])),
            Arc::new(items),
            None,
        );
        single_column_batch(
            ArrowField::new("media", media.data_type().clone(), true),
            Arc::new(media),
        )
    }

    fn nested_large_list_batch() -> RecordBatch {
        let leaf = Arc::new(arrow_json_field("item", DataType::Utf8));
        let inner = LargeListArray::new(
            leaf,
            OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 1, 3])),
            Arc::new(StringArray::from(vec!["1", "2", "invalid json {"])),
            None,
        );
        let outer = LargeListArray::new(
            Arc::new(ArrowField::new("item", inner.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i64, 0, 2])),
            Arc::new(inner),
            None,
        );
        single_column_batch(
            ArrowField::new("matrix", outer.data_type().clone(), true),
            Arc::new(outer),
        )
    }

    fn fixed_size_list_batch() -> RecordBatch {
        let pairs = FixedSizeListArray::new(
            Arc::new(arrow_json_field("item", DataType::Utf8)),
            2,
            Arc::new(StringArray::from(vec!["1", "2", "3", "invalid json {"])),
            None,
        );
        single_column_batch(
            ArrowField::new("pairs", pairs.data_type().clone(), true),
            Arc::new(pairs),
        )
    }

    fn map_batch() -> RecordBatch {
        let entry_fields = Fields::from(vec![
            ArrowField::new("key", DataType::Utf8, false),
            arrow_json_field("value", DataType::Utf8),
        ]);
        let entries = StructArray::new(
            entry_fields.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["1", "2", "invalid json {"])),
            ],
            None,
        );
        let attrs = MapArray::new(
            Arc::new(ArrowField::new(
                "entries",
                DataType::Struct(entry_fields),
                false,
            )),
            OffsetBuffer::new(ScalarBuffer::from(vec![0, 2, 3])),
            entries,
            None,
            false,
        );
        single_column_batch(
            ArrowField::new("attrs", attrs.data_type().clone(), true),
            Arc::new(attrs),
        )
    }

    fn unreferenced_list_value_batch() -> RecordBatch {
        // A sliced list keeps every child value, including ones no row references.
        let tags = ListArray::new(
            Arc::new(arrow_json_field("item", DataType::Utf8)),
            OffsetBuffer::new(ScalarBuffer::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["invalid json {", "1", "2"])),
            None,
        );
        single_column_batch(
            ArrowField::new("tags", tags.data_type().clone(), true),
            Arc::new(tags),
        )
    }

    #[rstest]
    #[case::top_level_utf8(top_level_utf8_batch(), "field 'data' at input batch row 2")]
    #[case::top_level_large_utf8(top_level_large_utf8_batch(), "field 'data' at input batch row 1")]
    #[case::struct_child(struct_batch(), "field 'meta.doc' at input batch row 1")]
    #[case::list_of_struct(
        list_of_struct_batch(),
        "field 'media.extra' at input batch row 2, list element positions [1]"
    )]
    #[case::nested_large_list(
        nested_large_list_batch(),
        "field 'matrix' at input batch row 1, list element positions [1, 1]"
    )]
    #[case::fixed_size_list(
        fixed_size_list_batch(),
        "field 'pairs' at input batch row 1, list element positions [1]"
    )]
    #[case::map_value(
        map_batch(),
        "field 'attrs.value' at input batch row 1, list element positions [0]"
    )]
    #[case::unreferenced_list_value(
        unreferenced_list_value_batch(),
        "field 'tags' in list values not referenced by any input batch row"
    )]
    fn test_convert_json_columns_invalid_json_location(
        #[case] batch: RecordBatch,
        #[case] location: &str,
    ) {
        let parser_error = encode_json("invalid json {").unwrap_err().to_string();

        let error = convert_json_columns(&batch).unwrap_err();

        assert!(
            matches!(error, ArrowError::InvalidArgumentError(_)),
            "unexpected error: {error:?}"
        );
        assert_eq!(
            error.to_string(),
            format!("Invalid argument error: Failed to encode JSON in {location}: {parser_error}")
        );
    }

    #[test]
    fn test_json_array_invalid_json_keeps_parser_error() {
        let parser_error = encode_json("invalid json {").unwrap_err().to_string();
        let error = JsonArray::try_from(StringArray::from(vec!["invalid json {"])).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!("Invalid argument error: Failed to encode JSON: {parser_error}")
        );
    }

    #[test]
    fn test_json_path_on_corrupted_jsonb() {
        // Create corrupted JSONB bytes directly
        let corrupted_bytes: &[u8] = &[0xFF, 0xFE, 0x00, 0x01, 0x02];
        let corrupted_binary = LargeBinaryArray::from(vec![Some(corrupted_bytes)]);

        // Wrap in JsonArray
        let corrupted_json = JsonArray {
            inner: corrupted_binary,
        };

        // Try to use json_path on corrupted data - the selector might fail or return unexpected results
        // This exercises the code path but may not produce an error depending on jsonb library behavior
        let _result = corrupted_json.json_path(0, "$.a");
        // We don't assert on the result as the behavior depends on the jsonb library
    }

    /// Bytes that are not a JSONB value fail the Result-returning read paths
    /// with the field and row named, instead of coming back as a cell that is
    /// not JSON. A blank value stays `null`.
    #[test]
    fn test_convert_lance_json_to_arrow_rejects_invalid_jsonb() {
        let good = encode_json(r#"{"a":"hello world"}"#).unwrap();
        let truncated = good[..12].to_vec();
        let unreadable = [0xFFu8, 0xFE, 0x00];
        let batch_of = |values: Vec<Option<&[u8]>>| {
            let schema = Arc::new(Schema::new(vec![json_field("j", true)]));
            RecordBatch::try_new(
                schema,
                vec![Arc::new(LargeBinaryArray::from(values)) as ArrayRef],
            )
            .unwrap()
        };

        let converted =
            convert_lance_json_to_arrow(&batch_of(vec![Some(good.as_slice()), Some(&[])])).unwrap();
        let texts = converted.column(0).as_string::<i32>();
        assert_eq!(texts.value(0), r#"{"a":"hello world"}"#);
        assert_eq!(texts.value(1), "null");

        for (values, row) in [
            (
                vec![Some(good.as_slice()), Some(truncated.as_slice())],
                "row 1",
            ),
            (vec![Some(unreadable.as_slice())], "row 0"),
        ] {
            let err = convert_lance_json_to_arrow(&batch_of(values)).unwrap_err();
            assert!(
                matches!(err, ArrowError::InvalidArgumentError(_)),
                "{err:?}"
            );
            let message = err.to_string();
            assert!(
                message.contains("field 'j'") && message.contains(row),
                "{message}"
            );
        }

        // Inside a list, the error also names the element's position.
        let item = json_field("item", true);
        let schema = Arc::new(Schema::new(vec![ArrowField::new(
            "docs",
            DataType::List(Arc::new(item.clone())),
            true,
        )]));
        let list = ListArray::new(
            Arc::new(item),
            OffsetBuffer::from_lengths([2]),
            Arc::new(LargeBinaryArray::from(vec![
                Some(good.as_slice()),
                Some(truncated.as_slice()),
            ])) as ArrayRef,
            None,
        );
        let batch = RecordBatch::try_new(schema, vec![Arc::new(list) as ArrayRef]).unwrap();
        let message = convert_lance_json_to_arrow(&batch).unwrap_err().to_string();
        assert!(
            message.contains("field 'docs'")
                && message.contains("row 0")
                && message.contains("[1]"),
            "{message}"
        );
    }

    #[test]
    fn test_decode_json_on_various_inputs() {
        let valid_jsonb = encode_json(r#"{"key": "value"}"#).unwrap();
        assert!(try_decode_json(&valid_jsonb).unwrap().contains("key"));
        assert!(decode_json_lossy(&valid_jsonb).contains("key"));

        // Empty bytes are a blank row.
        assert_eq!(try_decode_json(&[]).unwrap(), "null");
        assert_eq!(decode_json_lossy(&[]), "null");

        // A complete JSON document stored as text instead of JSONB reads back
        // unchanged; this is what earlier writers put in a `lance.json` column.
        assert_eq!(try_decode_json(br#"{"key": 1}"#).unwrap(), r#"{"key": 1}"#);
        assert_eq!(try_decode_json(b"[1, 2]").unwrap(), "[1, 2]");
        // A leading `"` or digit falls in the JSONB scalar tag range, but
        // neither forms a valid scalar header.
        assert_eq!(
            try_decode_json(br#""2024-01-01""#).unwrap(),
            r#""2024-01-01""#
        );
        assert_eq!(try_decode_json(b"12345678").unwrap(), "12345678");

        // Text that is not a complete JSON document is still an error.
        for invalid in [br#"{"key": 1"#.as_slice(), b"not json".as_slice()] {
            let error = try_decode_json(invalid).unwrap_err();
            assert!(
                matches!(error, ArrowError::InvalidArgumentError(_)),
                "{error:?}"
            );
            assert!(error.to_string().contains("Invalid"), "{error}");
        }

        // Bytes that are neither JSONB nor JSON text: an error, or the bytes
        // as text.
        let random = [0xFF, 0xFE, 0x00];
        assert!(matches!(
            try_decode_json(&random),
            Err(ArrowError::InvalidArgumentError(_))
        ));
        assert_eq!(decode_json_lossy(&random), "\u{FFFD}\u{FFFD}\u{0}");
    }

    #[test]
    fn test_normalize_jsonb() {
        // Valid JSONB is borrowed unchanged: the fast path readers rely on.
        let jsonb = encode_json(r#"{"key": "value"}"#).unwrap();
        match normalize_jsonb(&jsonb) {
            Ok(Cow::Borrowed(bytes)) => assert_eq!(bytes, &jsonb[..]),
            _ => panic!("valid JSONB must be borrowed"),
        }

        // A complete JSON document stored as text is encoded to the JSONB
        // the same document encodes to, and round-trips through
        // `try_decode_json` as the document itself.
        let normalized = normalize_jsonb(br#"{"key": 1}"#).unwrap();
        assert_eq!(
            normalized.as_ref(),
            &encode_json(r#"{"key": 1}"#).unwrap()[..]
        );
        assert_eq!(try_decode_json(&normalized).unwrap(), r#"{"key":1}"#);
        assert_eq!(
            normalize_jsonb(b"[1, 2]").unwrap().as_ref(),
            &encode_json("[1, 2]").unwrap()[..]
        );
        // A document whose bytes land in the JSONB scalar header range
        // (leading `"` or digit) normalizes as the document, not a boolean.
        assert_eq!(
            normalize_jsonb(b"12345678").unwrap().as_ref(),
            &encode_json("12345678").unwrap()[..]
        );

        // Empty bytes are a blank row: JSON null.
        let null = normalize_jsonb(b"").unwrap();
        assert_eq!(try_decode_json(&null).unwrap(), "null");

        // Nesting limits protect recursive conversion. Brackets and escaped
        // quotes inside strings do not count as containers.
        let string_value = format!(r#""\"{}""#, "[".repeat(128));
        assert!(normalize_jsonb(string_value.as_bytes()).is_ok());
        let supported = format!("{}0{}", "[".repeat(127), "]".repeat(127));
        assert_eq!(
            normalize_jsonb(supported.as_bytes()).unwrap().as_ref(),
            encode_json(&supported).unwrap()
        );
        let nested = format!("{}0{}", "[".repeat(128), "]".repeat(128));
        assert!(encode_json(&nested).is_err());
        let error = normalize_jsonb(nested.as_bytes()).unwrap_err();
        assert!(
            matches!(&error, ArrowError::InvalidArgumentError(message) if message.contains("maximum JSONB conversion depth of 127")),
            "{error}"
        );
        assert_eq!(try_decode_json(nested.as_bytes()).unwrap(), nested);

        // Text that is not a complete JSON document is an error.
        for invalid in [br#"{"key": 1"#.as_slice(), b"not json".as_slice()] {
            let error = normalize_jsonb(invalid).unwrap_err();
            assert!(
                matches!(error, ArrowError::InvalidArgumentError(_)),
                "{error:?}"
            );
        }
    }

    #[test]
    fn test_select_json_path_skips_unselected_payload() {
        let mut jsonb = encode_json(r#"{"a":1,"z":{"label":"x"}}"#).unwrap();
        assert_eq!(jsonb.last(), Some(&b'x'));
        *jsonb.last_mut().unwrap() = 0xff;

        let path = parse_json_path("$.a").unwrap();
        let value = select_json_path(&jsonb, &path).unwrap().unwrap();
        assert_eq!(value.to_string(), "1");

        let bad_path = parse_json_path("$.z.label").unwrap();
        let error = select_json_path(&jsonb, &bad_path).unwrap_err();
        assert!(
            matches!(&error, ArrowError::InvalidArgumentError(message) if message.contains("InvalidUtf8")),
            "{error}"
        );
    }

    /// A `lance.json` column that holds JSON text, as writers before the
    /// column was documented as JSONB produced, reads back as that text.
    /// Incomplete JSON still fails.
    #[test]
    fn test_convert_lance_json_to_arrow_reads_json_text() {
        let jsonb = encode_json(r#"{"a":1}"#).unwrap();
        let deep_text = format!(" {}0{}\n", "[".repeat(256), "]".repeat(256));
        let batch_of = |values: Vec<Option<&[u8]>>| {
            let schema = Arc::new(Schema::new(vec![json_field("j", true)]));
            RecordBatch::try_new(
                schema,
                vec![Arc::new(LargeBinaryArray::from(values)) as ArrayRef],
            )
            .unwrap()
        };

        let converted = convert_lance_json_to_arrow(&batch_of(vec![
            Some(jsonb.as_slice()),
            Some(br#"{"b": 2}"#),
            Some(b"[1, 2]"),
            Some(br#""2024-01-01""#),
            Some(&[]),
            Some(deep_text.as_bytes()),
            None,
        ]))
        .unwrap();
        let texts = converted.column(0).as_string::<i32>();
        assert_eq!(texts.value(0), r#"{"a":1}"#);
        assert_eq!(texts.value(1), r#"{"b": 2}"#);
        assert_eq!(texts.value(2), "[1, 2]");
        assert_eq!(texts.value(3), r#""2024-01-01""#);
        assert_eq!(texts.value(4), "null");
        assert_eq!(texts.value(5), deep_text);
        assert!(texts.is_null(6));

        // Text that is not a complete JSON document keeps failing.
        let err = convert_lance_json_to_arrow(&batch_of(vec![Some(br#"{"b": 2"#)])).unwrap_err();
        assert!(
            err.to_string().contains("field 'j'") && err.to_string().contains("row 0"),
            "{err}"
        );
    }
}
