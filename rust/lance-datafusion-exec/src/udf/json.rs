// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::builder::{
    BooleanBuilder, Float64Builder, Int64Builder, LargeBinaryBuilder, StringBuilder,
};
use arrow_array::{Array, ArrayRef, LargeBinaryArray, StringArray};
use arrow_schema::DataType;
use datafusion_common::{DataFusionError, Result, ScalarValue};
use datafusion_expr::{ColumnarValue, ScalarUDF, Volatility, create_udf};
use lance_arrow::json::{
    json_path_exists, normalize_jsonb, select_json_path, select_json_path_values,
};
use lance_jsonb::jsonpath::JsonPath;
use std::sync::{Arc, LazyLock};

/// Represents the type of a JSONB value
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonbType {
    Null = 0,
    Boolean = 1,
    Int64 = 2,
    Float64 = 3,
    String = 4,
    Array = 5,
    Object = 6,
}

impl JsonbType {
    /// Convert from u8 value
    pub fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::Null),
            1 => Some(Self::Boolean),
            2 => Some(Self::Int64),
            3 => Some(Self::Float64),
            4 => Some(Self::String),
            5 => Some(Self::Array),
            6 => Some(Self::Object),
            _ => None,
        }
    }

    /// Convert to u8 value for storage in Arrow arrays
    pub fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Common helper functions and types for JSON UDFs
mod common {
    use super::*;

    /// Broadcast arguments for array evaluation, preserving scalar results for scalar-only calls.
    pub(super) fn invoke_columnar(
        args: &[ColumnarValue],
        implementation: fn(&[ArrayRef]) -> Result<ArrayRef>,
    ) -> Result<ColumnarValue> {
        let arrays = ColumnarValue::values_to_arrays(args)?;
        let result = implementation(&arrays)?;
        if args
            .iter()
            .all(|arg| matches!(arg, ColumnarValue::Scalar(_)))
        {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(result))
        }
    }

    /// Create DataFusionError for execution failures (simplified error wrapping)
    pub fn execution_error(msg: impl Into<String>) -> DataFusionError {
        DataFusionError::Execution(msg.into())
    }

    /// Validate argument count for UDF
    pub fn validate_arg_count(
        args: &[ArrayRef],
        expected: usize,
        function_name: &str,
    ) -> Result<()> {
        if args.len() != expected {
            return Err(execution_error(format!(
                "{} requires exactly {} arguments",
                function_name, expected
            )));
        }
        Ok(())
    }

    /// Extract and validate LargeBinaryArray from first argument
    pub fn extract_jsonb_array(args: &[ArrayRef]) -> Result<&LargeBinaryArray> {
        args[0]
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .ok_or_else(|| execution_error("First argument must be LargeBinary"))
    }

    /// Extract and validate StringArray from specified argument
    pub fn extract_string_array(args: &[ArrayRef], arg_index: usize) -> Result<&StringArray> {
        args[arg_index]
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or_else(|| execution_error(format!("Argument {} must be String", arg_index + 1)))
    }

    /// Get string value at index, handling scalar broadcast case
    /// When a scalar is converted to an array, it becomes a single-element array
    /// This function handles accessing that value repeatedly for all rows
    pub fn get_string_value_at(string_array: &StringArray, index: usize) -> Option<&str> {
        // Handle scalar broadcast case: if array has only 1 element, always use index 0
        let actual_index = if string_array.len() == 1 { 0 } else { index };

        if string_array.is_null(actual_index) {
            None
        } else {
            Some(string_array.value(actual_index))
        }
    }

    /// Get a JSON field or array element by key.
    pub fn get_json_value_by_key(
        bytes: &[u8],
        key: &str,
    ) -> Result<Option<lance_jsonb::OwnedJsonb>> {
        let jsonb = normalize_jsonb(bytes)?;
        let raw_jsonb = lance_jsonb::RawJsonb::new(&jsonb);
        if raw_jsonb.is_object().unwrap_or(false) {
            raw_jsonb
                .get_by_name(key, false)
                .map_err(|e| execution_error(format!("Failed to get field '{}': {}", key, e)))
        } else if raw_jsonb.is_array().unwrap_or(false) {
            match key.parse::<usize>() {
                Ok(index) => raw_jsonb.get_by_index(index).map_err(|e| {
                    execution_error(format!("Failed to get array element [{}]: {}", index, e))
                }),
                Err(_) => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    /// Parse JSONPath with proper error handling (no false returns)
    pub fn parse_json_path(path: &str) -> Result<JsonPath<'_>> {
        #[cfg(test)]
        PARSE_CALLS.with(|calls| calls.set(calls.get() + 1));
        lance_arrow::json::parse_json_path(path).map_err(|e| execution_error(e.to_string()))
    }

    /// Caches the parse of the previous row's JSONPath string.
    ///
    /// A scalar path argument reaches the row loops as a 1-element array that
    /// [`get_string_value_at`] broadcasts to every row, so a row whose path
    /// equals the previous row's reuses that parse. Parsing stays lazy, so an
    /// invalid path still errors only at the first row that uses it.
    #[derive(Default)]
    pub struct PathCache<'a> {
        last: Option<(&'a str, JsonPath<'a>)>,
    }

    impl<'a> PathCache<'a> {
        pub fn get(&mut self, path: &'a str) -> Result<&JsonPath<'a>> {
            let last = match self.last.take() {
                Some(last) if last.0 == path => last,
                _ => (path, parse_json_path(path)?),
            };
            Ok(&self.last.insert(last).1)
        }
    }

    // Test-only count of parse_json_path invocations, used to assert that a
    // repeated path is parsed once per run of equal paths instead of once per row.
    // Thread-local so parallel test threads do not pollute each other's
    // counts (the row loops are synchronous, so one test stays on one thread).
    #[cfg(test)]
    thread_local! {
        static PARSE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[cfg(test)]
    pub fn reset_parse_calls() {
        PARSE_CALLS.with(|calls| calls.set(0));
    }

    #[cfg(test)]
    pub fn parse_calls() -> usize {
        PARSE_CALLS.with(|calls| calls.get())
    }
}

/// Convert JSONB value to string using jsonb's built-in serde (strict mode)
///
/// Values that cannot be represented as a string (arrays, objects) are null,
/// per the documented "null if conversion fails" contract for the
/// `json_get_string` UDF family.
fn json_value_to_string(value: lance_jsonb::OwnedJsonb) -> Result<Option<String>> {
    let raw_jsonb = value.as_raw();

    // Check for null first
    if raw_jsonb
        .is_null()
        .map_err(|e| common::execution_error(format!("Failed to check null: {}", e)))?
    {
        return Ok(None);
    }

    // Use jsonb's built-in to_str() method - strict conversion
    match raw_jsonb.to_str() {
        Ok(s) => Ok(Some(s)),
        Err(lance_jsonb::Error::InvalidCast) => Ok(None),
        Err(e) => Err(common::execution_error(format!(
            "Failed to convert to string: {}",
            e
        ))),
    }
}

/// Convert JSONB value to integer using jsonb's built-in serde (strict mode)
///
/// Values that cannot be represented as an integer (non-numeric strings,
/// arrays, objects) are null, per the documented "null if conversion fails"
/// contract for the `json_get_int` UDF family.
fn json_value_to_int(value: lance_jsonb::OwnedJsonb) -> Result<Option<i64>> {
    let raw_jsonb = value.as_raw();

    // Check for null first
    if raw_jsonb
        .is_null()
        .map_err(|e| common::execution_error(format!("Failed to check null: {}", e)))?
    {
        return Ok(None);
    }

    // Use jsonb's built-in to_i64() method - strict conversion
    match raw_jsonb.to_i64() {
        Ok(v) => Ok(Some(v)),
        Err(lance_jsonb::Error::InvalidCast) => Ok(None),
        Err(e) => Err(common::execution_error(format!(
            "Failed to convert to integer: {}",
            e
        ))),
    }
}

/// Convert JSONB value to float using jsonb's built-in serde (strict mode)
///
/// Values that cannot be represented as a float (non-numeric strings, arrays,
/// objects) are null, per the documented "null if conversion fails" contract
/// for the `json_get_float` UDF family.
fn json_value_to_float(value: lance_jsonb::OwnedJsonb) -> Result<Option<f64>> {
    let raw_jsonb = value.as_raw();

    // Check for null first
    if raw_jsonb
        .is_null()
        .map_err(|e| common::execution_error(format!("Failed to check null: {}", e)))?
    {
        return Ok(None);
    }

    // Use jsonb's built-in to_f64() method - strict conversion
    match raw_jsonb.to_f64() {
        Ok(v) => Ok(Some(v)),
        Err(lance_jsonb::Error::InvalidCast) => Ok(None),
        Err(e) => Err(common::execution_error(format!(
            "Failed to convert to float: {}",
            e
        ))),
    }
}

/// Convert JSONB value to boolean using jsonb's built-in serde (strict mode)
///
/// Numbers coerce per the documented contract (0 -> false, non-zero -> true).
/// Other values that cannot be represented as a boolean (arrays, objects,
/// unrecognized strings) are null, per the documented "null if conversion
/// fails" contract for the `json_get_bool` UDF family.
fn json_value_to_bool(value: lance_jsonb::OwnedJsonb) -> Result<Option<bool>> {
    let raw_jsonb = value.as_raw();

    // Check for null first
    if raw_jsonb
        .is_null()
        .map_err(|e| common::execution_error(format!("Failed to check null: {}", e)))?
    {
        return Ok(None);
    }

    if let Some(number) = raw_jsonb
        .as_number()
        .map_err(|e| common::execution_error(format!("Failed to convert to boolean: {}", e)))?
    {
        return Ok(Some(number != lance_jsonb::Number::Int64(0)));
    }

    // Use jsonb's built-in to_bool() method - strict conversion
    match raw_jsonb.to_bool() {
        Ok(v) => Ok(Some(v)),
        Err(lance_jsonb::Error::InvalidCast) => Ok(None),
        Err(e) => Err(common::execution_error(format!(
            "Failed to convert to boolean: {}",
            e
        ))),
    }
}

/// Create the json_extract UDF for extracting JSONPath from JSON data
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath expression as string (Utf8)
///
/// # Returns
/// String representation of the extracted value, or null if path not found
pub fn json_extract_udf() -> ScalarUDF {
    // The planner matches this UDF by identity. SimpleScalarUDF equality
    // includes the implementation pointer, so share it across registrations.
    static UDF: LazyLock<ScalarUDF> = LazyLock::new(|| {
        create_udf(
            "json_extract",
            vec![DataType::LargeBinary, DataType::Utf8],
            DataType::Utf8,
            Volatility::Immutable,
            Arc::new(json_extract_columnar_impl),
        )
    });
    UDF.clone()
}

/// Create the json_extract_with_type UDF that returns JSONB bytes with type information
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath expression as string (Utf8)
///
/// # Returns
/// A struct with two fields:
/// - value: LargeBinary (the extracted JSONB value)
/// - type_tag: UInt8 (type information: 0=null, 1=bool, 2=int64, 3=float64, 4=string, 5=array, 6=object)
pub fn json_extract_with_type_udf() -> ScalarUDF {
    use arrow_schema::Fields;

    let return_type = DataType::Struct(Fields::from(vec![
        arrow_schema::Field::new("value", DataType::LargeBinary, true),
        arrow_schema::Field::new("type_tag", DataType::UInt8, false),
    ]));

    create_udf(
        "json_extract_with_type",
        vec![DataType::LargeBinary, DataType::Utf8],
        return_type,
        Volatility::Immutable,
        Arc::new(json_extract_with_type_columnar_impl),
    )
}

/// Implementation of json_extract function with ColumnarValue
fn json_extract_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_extract_impl)
}

/// Implementation of json_extract_with_type function with ColumnarValue
fn json_extract_with_type_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_extract_with_type_impl)
}

/// Implementation of json_extract function
fn json_extract_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_extract")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;
    let mut builder = StringBuilder::with_capacity(jsonb_array.len(), 1024);

    let mut paths = common::PathCache::default();

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(path) = common::get_string_value_at(path_array, i) {
            let json_path = paths.get(path)?;
            let jsonb_bytes = jsonb_array.value(i);
            match extract_json_path(jsonb_bytes, path, json_path)? {
                Some(value) => builder.append_value(&value),
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Implementation of json_extract_with_type function
fn json_extract_with_type_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    use arrow_array::StructArray;
    use arrow_array::builder::{LargeBinaryBuilder, UInt8Builder};

    common::validate_arg_count(args, 2, "json_extract_with_type")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;

    let mut value_builder = LargeBinaryBuilder::with_capacity(jsonb_array.len(), 1024);
    let mut type_builder = UInt8Builder::with_capacity(jsonb_array.len());

    let mut paths = common::PathCache::default();

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            value_builder.append_null();
            type_builder.append_value(JsonbType::Null.as_u8());
        } else if let Some(path) = common::get_string_value_at(path_array, i) {
            let json_path = paths.get(path)?;
            let jsonb_bytes = jsonb_array.value(i);
            match extract_json_path_with_type(jsonb_bytes, path, json_path)? {
                Some((value_bytes, type_tag)) => {
                    value_builder.append_value(&value_bytes);
                    type_builder.append_value(type_tag);
                }
                None => {
                    value_builder.append_null();
                    type_builder.append_value(JsonbType::Null.as_u8());
                }
            }
        } else {
            value_builder.append_null();
            type_builder.append_value(JsonbType::Null.as_u8());
        }
    }

    // Create struct array with two fields
    let value_array = Arc::new(value_builder.finish()) as ArrayRef;
    let type_array = Arc::new(type_builder.finish()) as ArrayRef;

    let struct_array = StructArray::from(vec![
        (
            Arc::new(arrow_schema::Field::new(
                "value",
                DataType::LargeBinary,
                true,
            )),
            value_array,
        ),
        (
            Arc::new(arrow_schema::Field::new("type_tag", DataType::UInt8, false)),
            type_array,
        ),
    ]);

    Ok(Arc::new(struct_array))
}

/// Extract value from JSONB using JSONPath and return with type information
/// Returns (JSONB bytes, type_tag) where type_tag represents the JsonbType
fn extract_json_path_with_type(
    jsonb_bytes: &[u8],
    path: &str,
    json_path: &JsonPath,
) -> Result<Option<(Vec<u8>, u8)>> {
    match select_json_path(jsonb_bytes, json_path) {
        Ok(Some(owned_value)) => {
            let raw = owned_value.as_raw();

            // Determine type using JsonbType enum. A probe that fails means
            // the selected bytes are not the JSONB value its header claims;
            // swallowed, such a value would be tagged and handed to index
            // training as a value no reader can decode.
            let failed = |e: lance_jsonb::Error| {
                common::execution_error(format!(
                    "Failed to determine the type of the value at path '{}': {}",
                    path, e
                ))
            };
            let jsonb_type = if raw.is_null().map_err(failed)? {
                JsonbType::Null
            } else if raw.is_boolean().map_err(failed)? {
                JsonbType::Boolean
            } else if raw.is_number().map_err(failed)? {
                let number = raw.as_number().map_err(failed)?;
                let is_float_storage = matches!(number, Some(lance_jsonb::Number::Float64(_)));
                if !is_float_storage && raw.is_i64().map_err(failed)? {
                    JsonbType::Int64
                } else {
                    JsonbType::Float64
                }
            } else if raw.is_string().map_err(failed)? {
                JsonbType::String
            } else if raw.is_array().map_err(failed)? {
                JsonbType::Array
            } else if raw.is_object().map_err(failed)? {
                JsonbType::Object
            } else {
                JsonbType::String // default to string
            };

            // Return the JSONB bytes and type tag as u8
            Ok(Some((owned_value.to_vec(), jsonb_type.as_u8())))
        }
        Ok(None) => Ok(None),
        Err(e) => Err(common::execution_error(format!(
            "Failed to select value from path '{}': {}",
            path, e
        ))),
    }
}

/// Extract value from JSONB using JSONPath
///
/// Note: Uses `select_value` so JSONPath expressions matching multiple values
/// return a JSON array instead of silently dropping all but the first match.
fn extract_json_path(
    jsonb_bytes: &[u8],
    path: &str,
    json_path: &JsonPath,
) -> Result<Option<String>> {
    match select_json_path(jsonb_bytes, json_path) {
        Ok(value) => Ok(value.map(|value| value.to_string())),
        Err(e) => Err(common::execution_error(format!(
            "Failed to select value from path '{}': {}",
            path, e
        ))),
    }
}

/// Create the json_extract_string UDF for extracting a string by JSONPath
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath expression as string (Utf8)
///
/// # Returns
/// The value at the path with the `json_get_string` conversion rules, or null
/// if the path is not found, the value is JSON `null` or it cannot be
/// converted. A path matching several values selects them as one JSON array,
/// which converts to null for every typed function.
pub fn json_extract_string_udf() -> ScalarUDF {
    json_extract_typed_udf(
        "json_extract_string",
        DataType::Utf8,
        json_extract_string_impl,
    )
}

/// Implementation of json_extract_string function
fn json_extract_string_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    let mut builder = StringBuilder::new();
    visit_json_path_values(args, "json_extract_string", |value| {
        match value.map(json_value_to_string).transpose()?.flatten() {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
        Ok(())
    })?;
    Ok(Arc::new(builder.finish()))
}

/// Create the json_extract_int UDF for extracting an integer by JSONPath
///
/// Same arguments and null rules as [`json_extract_string_udf`], with the
/// `json_get_int` conversion rules.
pub fn json_extract_int_udf() -> ScalarUDF {
    json_extract_typed_udf("json_extract_int", DataType::Int64, json_extract_int_impl)
}

/// Implementation of json_extract_int function
fn json_extract_int_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    let mut builder = Int64Builder::new();
    visit_json_path_values(args, "json_extract_int", |value| {
        match value.map(json_value_to_int).transpose()?.flatten() {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
        Ok(())
    })?;
    Ok(Arc::new(builder.finish()))
}

/// Create the json_extract_float UDF for extracting a float by JSONPath
///
/// Same arguments and null rules as [`json_extract_string_udf`], with the
/// `json_get_float` conversion rules.
pub fn json_extract_float_udf() -> ScalarUDF {
    json_extract_typed_udf(
        "json_extract_float",
        DataType::Float64,
        json_extract_float_impl,
    )
}

/// Implementation of json_extract_float function
fn json_extract_float_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    let mut builder = Float64Builder::new();
    visit_json_path_values(args, "json_extract_float", |value| {
        match value.map(json_value_to_float).transpose()?.flatten() {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
        Ok(())
    })?;
    Ok(Arc::new(builder.finish()))
}

/// Create the json_extract_bool UDF for extracting a boolean by JSONPath
///
/// Same arguments and null rules as [`json_extract_string_udf`], with the
/// `json_get_bool` conversion rules.
pub fn json_extract_bool_udf() -> ScalarUDF {
    json_extract_typed_udf(
        "json_extract_bool",
        DataType::Boolean,
        json_extract_bool_impl,
    )
}

/// Implementation of json_extract_bool function
fn json_extract_bool_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    let mut builder = BooleanBuilder::new();
    visit_json_path_values(args, "json_extract_bool", |value| {
        match value.map(json_value_to_bool).transpose()?.flatten() {
            Some(v) => builder.append_value(v),
            None => builder.append_null(),
        }
        Ok(())
    })?;
    Ok(Arc::new(builder.finish()))
}

fn json_extract_typed_udf(
    name: &str,
    return_type: DataType,
    extract: fn(&[ArrayRef]) -> Result<ArrayRef>,
) -> ScalarUDF {
    create_udf(
        name,
        vec![DataType::LargeBinary, DataType::Utf8],
        return_type,
        Volatility::Immutable,
        Arc::new(move |args: &[ColumnarValue]| common::invoke_columnar(args, extract)),
    )
}

/// Select the value at each row's JSONPath and pass it to `visit`.
///
/// A row with a null document or path, or whose path matches nothing, visits
/// `None`. The path is parsed again only when it differs from the previous
/// row's, so a constant path is parsed once per batch.
fn visit_json_path_values(
    args: &[ArrayRef],
    function_name: &str,
    mut visit: impl FnMut(Option<lance_jsonb::OwnedJsonb>) -> Result<()>,
) -> Result<()> {
    common::validate_arg_count(args, 2, function_name)?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;
    let mut parsed: Option<(&str, lance_jsonb::jsonpath::JsonPath<'_>)> = None;

    for i in 0..jsonb_array.len() {
        let path = common::get_string_value_at(path_array, i);
        let Some(path) = path.filter(|_| !jsonb_array.is_null(i)) else {
            visit(None)?;
            continue;
        };
        let (path, json_path) = match parsed.take() {
            Some(cached) if cached.0 == path => cached,
            _ => (path, common::parse_json_path(path)?),
        };
        let value = select_json_path(jsonb_array.value(i), &json_path).map_err(|e| {
            common::execution_error(format!(
                "Failed to select value from path '{}': {}",
                path, e
            ))
        })?;
        parsed = Some((path, json_path));
        visit(value)?;
    }
    Ok(())
}

/// Create the json_exists UDF for checking if a JSONPath exists
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath expression as string (Utf8)
///
/// # Returns
/// Boolean indicating whether the path exists in the JSON data
pub fn json_exists_udf() -> ScalarUDF {
    create_udf(
        "json_exists",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Boolean,
        Volatility::Immutable,
        Arc::new(json_exists_columnar_impl),
    )
}

/// Implementation of json_exists function with ColumnarValue
fn json_exists_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_exists_impl)
}

/// Implementation of json_exists function
fn json_exists_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_exists")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;

    let mut builder = BooleanBuilder::with_capacity(jsonb_array.len());

    let mut paths = common::PathCache::default();

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(path) = common::get_string_value_at(path_array, i) {
            let json_path = paths.get(path)?;
            let jsonb_bytes = jsonb_array.value(i);
            let exists = check_json_path_exists(jsonb_bytes, path, json_path)?;
            builder.append_value(exists);
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Check if a JSONPath exists in JSONB
fn check_json_path_exists(jsonb_bytes: &[u8], path: &str, json_path: &JsonPath) -> Result<bool> {
    match json_path_exists(jsonb_bytes, json_path) {
        Ok(exists) => Ok(exists),
        Err(e) => Err(common::execution_error(format!(
            "Failed to check existence of path '{}': {}",
            path, e
        ))),
    }
}

/// Create the json_get UDF for getting a field value as JSON string
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: Field name or array index as string (Utf8)
///
/// # Returns
/// Raw JSONB bytes of the field value, or null if not found
pub fn json_get_udf() -> ScalarUDF {
    create_udf(
        "json_get",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::LargeBinary,
        Volatility::Immutable,
        Arc::new(json_get_columnar_impl),
    )
}

/// Implementation of json_get function with ColumnarValue
fn json_get_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_get_impl)
}

/// Implementation of json_get function
fn json_get_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_get")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let key_array = common::extract_string_array(args, 1)?;

    let mut builder = LargeBinaryBuilder::with_capacity(jsonb_array.len(), 0);

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(key) = common::get_string_value_at(key_array, i) {
            let jsonb_bytes = jsonb_array.value(i);
            match common::get_json_value_by_key(jsonb_bytes, key)? {
                Some(value) => builder.append_value(value.as_raw().as_ref()),
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Create the json_get_string UDF for getting a string value
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: Field name or array index as string (Utf8)
///
/// # Returns
/// String value with type coercion (numbers/booleans converted to strings)
pub fn json_get_string_udf() -> ScalarUDF {
    create_udf(
        "json_get_string",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Utf8,
        Volatility::Immutable,
        Arc::new(json_get_string_columnar_impl),
    )
}

/// Implementation of json_get_string function with ColumnarValue
fn json_get_string_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_get_string_impl)
}

/// Implementation of json_get_string function
fn json_get_string_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_get_string")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let key_array = common::extract_string_array(args, 1)?;

    let mut builder = StringBuilder::with_capacity(jsonb_array.len(), 1024);

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(key) = common::get_string_value_at(key_array, i) {
            let jsonb_bytes = jsonb_array.value(i);
            match common::get_json_value_by_key(jsonb_bytes, key)? {
                Some(value) => match json_value_to_string(value)? {
                    Some(string_val) => builder.append_value(&string_val),
                    None => builder.append_null(),
                },
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Create the json_get_int UDF for getting an integer value
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: Field name or array index as string (Utf8)
///
/// # Returns
/// Integer value with type coercion (strings/floats/booleans converted to int)
pub fn json_get_int_udf() -> ScalarUDF {
    create_udf(
        "json_get_int",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(json_get_int_columnar_impl),
    )
}

/// Implementation of json_get_int function with ColumnarValue
fn json_get_int_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_get_int_impl)
}

/// Implementation of json_get_int function
fn json_get_int_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_get_int")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let key_array = common::extract_string_array(args, 1)?;

    let mut builder = Int64Builder::with_capacity(jsonb_array.len());

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(key) = common::get_string_value_at(key_array, i) {
            let jsonb_bytes = jsonb_array.value(i);
            match common::get_json_value_by_key(jsonb_bytes, key)? {
                Some(value) => match json_value_to_int(value)? {
                    Some(int_val) => builder.append_value(int_val),
                    None => builder.append_null(),
                },
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Create the json_get_float UDF for getting a float value
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: Field name or array index as string (Utf8)
///
/// # Returns
/// Float value with type coercion (strings/integers/booleans converted to float)
pub fn json_get_float_udf() -> ScalarUDF {
    create_udf(
        "json_get_float",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Float64,
        Volatility::Immutable,
        Arc::new(json_get_float_columnar_impl),
    )
}

/// Implementation of json_get_float function with ColumnarValue
fn json_get_float_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_get_float_impl)
}

/// Implementation of json_get_float function
fn json_get_float_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_get_float")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let key_array = common::extract_string_array(args, 1)?;

    let mut builder = Float64Builder::with_capacity(jsonb_array.len());

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(key) = common::get_string_value_at(key_array, i) {
            let jsonb_bytes = jsonb_array.value(i);
            match common::get_json_value_by_key(jsonb_bytes, key)? {
                Some(value) => match json_value_to_float(value)? {
                    Some(float_val) => builder.append_value(float_val),
                    None => builder.append_null(),
                },
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Create the json_get_bool UDF for getting a boolean value
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: Field name or array index as string (Utf8)
///
/// # Returns
/// Boolean value with flexible type coercion (strings like 'true'/'yes' become true, numbers follow 0 -> false / non-zero -> true, other values null)
pub fn json_get_bool_udf() -> ScalarUDF {
    create_udf(
        "json_get_bool",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Boolean,
        Volatility::Immutable,
        Arc::new(json_get_bool_columnar_impl),
    )
}

/// Implementation of json_get_bool function with ColumnarValue
fn json_get_bool_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_get_bool_impl)
}

/// Implementation of json_get_bool function
fn json_get_bool_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_get_bool")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let key_array = common::extract_string_array(args, 1)?;

    let mut builder = BooleanBuilder::with_capacity(jsonb_array.len());

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(key) = common::get_string_value_at(key_array, i) {
            let jsonb_bytes = jsonb_array.value(i);
            match common::get_json_value_by_key(jsonb_bytes, key)? {
                Some(value) => match json_value_to_bool(value)? {
                    Some(bool_val) => builder.append_value(bool_val),
                    None => builder.append_null(),
                },
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Create the json_array_contains UDF for checking if array contains a value
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath to array location (Utf8)
/// * Third parameter: Value to search for as string (Utf8)
///
/// # Returns
/// Boolean indicating whether the array contains the specified value
pub fn json_array_contains_udf() -> ScalarUDF {
    create_udf(
        "json_array_contains",
        vec![DataType::LargeBinary, DataType::Utf8, DataType::Utf8],
        DataType::Boolean,
        Volatility::Immutable,
        Arc::new(json_array_contains_columnar_impl),
    )
}

/// Implementation of json_array_contains function with ColumnarValue
fn json_array_contains_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_array_contains_impl)
}

/// Implementation of json_array_contains function
fn json_array_contains_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 3, "json_array_contains")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;
    let value_array = common::extract_string_array(args, 2)?;

    let mut builder = BooleanBuilder::with_capacity(jsonb_array.len());

    let mut paths = common::PathCache::default();

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else {
            let path = common::get_string_value_at(path_array, i);
            let value = common::get_string_value_at(value_array, i);

            match (path, value) {
                (Some(p), Some(v)) => {
                    let json_path = paths.get(p)?;
                    let jsonb_bytes = jsonb_array.value(i);
                    let contains = check_array_contains(jsonb_bytes, p, json_path, v)?;
                    builder.append_value(contains);
                }
                _ => builder.append_null(),
            }
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Check if a JSON array at path contains a value
fn check_array_contains(
    jsonb_bytes: &[u8],
    path: &str,
    json_path: &JsonPath,
    value: &str,
) -> Result<bool> {
    match select_json_path_values(jsonb_bytes, json_path) {
        Ok(values) => {
            for v in values {
                // Convert to raw JSONB for direct access
                let raw = v.as_raw();
                let elements = raw.array_elements().map_err(|e| {
                    common::execution_error(format!(
                        "Failed to check array contains at path '{}': {}",
                        path, e
                    ))
                })?;
                let Some(elements) = elements else {
                    continue; // Not an array
                };
                for elem in elements {
                    let elem = elem.map_err(|e| {
                        common::execution_error(format!(
                            "Failed to check array contains at path '{}': {}",
                            path, e
                        ))
                    })?;
                    // A needle matches an element's JSON text (`"python"`,
                    // `2`) or its content: to_str() returns strings
                    // unquoted and unescaped, so `say "hi"` matches the
                    // element serialized as `"say \"hi\""`.
                    let matched = elem.to_string() == value
                        || elem.as_raw().to_str().is_ok_and(|s| s == value);
                    if matched {
                        return Ok(true);
                    }
                }
            }
            Ok(false)
        }
        Err(e) => Err(common::execution_error(format!(
            "Failed to check array contains at path '{}': {}",
            path, e
        ))),
    }
}

/// Create the json_array_length UDF for getting array length
///
/// # Arguments
/// * First parameter: JSONB binary data (LargeBinary)
/// * Second parameter: JSONPath to array location (Utf8)
///
/// # Returns
/// Integer length of the JSON array, or null if path doesn't point to an array.
/// A path that matches several arrays counts the matches, which is the length
/// of the array `json_extract` returns for the same path.
pub fn json_array_length_udf() -> ScalarUDF {
    create_udf(
        "json_array_length",
        vec![DataType::LargeBinary, DataType::Utf8],
        DataType::Int64,
        Volatility::Immutable,
        Arc::new(json_array_length_columnar_impl),
    )
}

/// Implementation of json_array_length function with ColumnarValue
fn json_array_length_columnar_impl(args: &[ColumnarValue]) -> Result<ColumnarValue> {
    common::invoke_columnar(args, json_array_length_impl)
}

/// Implementation of json_array_length function
fn json_array_length_impl(args: &[ArrayRef]) -> Result<ArrayRef> {
    common::validate_arg_count(args, 2, "json_array_length")?;

    let jsonb_array = common::extract_jsonb_array(args)?;
    let path_array = common::extract_string_array(args, 1)?;

    let mut builder = Int64Builder::with_capacity(jsonb_array.len());

    let mut paths = common::PathCache::default();

    for i in 0..jsonb_array.len() {
        if jsonb_array.is_null(i) {
            builder.append_null();
        } else if let Some(path) = common::get_string_value_at(path_array, i) {
            let json_path = paths.get(path)?;
            let jsonb_bytes = jsonb_array.value(i);
            match get_array_length(jsonb_bytes, path, json_path)? {
                Some(len) => builder.append_value(len),
                None => builder.append_null(),
            }
        } else {
            builder.append_null();
        }
    }

    Ok(Arc::new(builder.finish()))
}

/// Get the length of a JSON array at path
fn get_array_length(jsonb_bytes: &[u8], path: &str, json_path: &JsonPath) -> Result<Option<i64>> {
    match select_json_path_values(jsonb_bytes, json_path) {
        Ok(values) => {
            if values.is_empty() {
                return Ok(None);
            }
            // A path matching several values selects them as one array, the
            // one `json_extract` returns, so its length is the number of matches.
            if values.len() > 1 {
                return Ok(Some(values.len() as i64));
            }
            let first = &values[0];
            let raw = first.as_raw();

            // Read the length from the array container header in O(1). A path
            // that resolves to a non-array is null, indistinguishable from a
            // missing path.
            let len = raw.array_len().map_err(|e| {
                common::execution_error(format!(
                    "Failed to get array length at path '{}': {}",
                    path, e
                ))
            })?;
            Ok(len.map(|len| len as i64))
        }
        Err(e) => Err(common::execution_error(format!(
            "Failed to get array length at path '{}': {}",
            path, e
        ))),
    }
}

#[cfg(test)]
mod tests {
    #[rstest::rstest]
    #[case::changing_keys(vec!["a", "b", "c"], vec![1, 2, 3])]
    #[case::empty_column(vec![], vec![])]
    fn scalar_document_column_keys(#[case] keys: Vec<&str>, #[case] expected: Vec<i64>) {
        let doc = lance_arrow::json::encode_json(r#"{"a":1,"b":2,"c":3}"#).unwrap();
        let result = super::json_get_int_columnar_impl(&[
            ColumnarValue::Scalar(datafusion_common::ScalarValue::LargeBinary(Some(doc))),
            ColumnarValue::Array(Arc::new(StringArray::from(keys))),
        ])
        .unwrap();
        let ColumnarValue::Array(result) = result else {
            panic!("expected array")
        };
        assert_eq!(
            result.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(expected)
        );
    }
    #[test]
    fn all_scalar_and_null_json_arguments() {
        let doc = lance_arrow::json::encode_json(r#"{"a":1}"#).unwrap();
        for (document, expected) in [(Some(doc), Some(1)), (None, None)] {
            let result = json_get_int_columnar_impl(&[
                ColumnarValue::Scalar(datafusion_common::ScalarValue::LargeBinary(document)),
                ColumnarValue::Scalar(datafusion_common::ScalarValue::Utf8(Some("a".into()))),
            ])
            .unwrap();
            let ColumnarValue::Scalar(datafusion_common::ScalarValue::Int64(actual)) = result
            else {
                panic!("expected scalar integer")
            };
            assert_eq!(actual, expected);
        }
    }
    use super::*;
    use arrow_array::builder::LargeBinaryBuilder;
    use arrow_array::cast::AsArray;
    use arrow_array::{BooleanArray, Float64Array, Int64Array};

    fn create_test_jsonb(json_str: &str) -> Vec<u8> {
        lance_jsonb::parse_value(json_str.as_bytes())
            .unwrap()
            .try_to_vec()
            .unwrap()
    }

    /// Stored JSON text (as v15.0.0 wrote it) reads as the document, not as a
    /// JSONB misread: a document starting with `"` or a digit lands inside the
    /// JSONB scalar header range and used to decode as `false` or `null`, and
    /// an object or array document used to error with `InvalidJsonb`. Valid
    /// JSONB still round-trips unchanged.
    #[test]
    fn test_udfs_read_legacy_json_text_values() {
        let text_docs: [&[u8]; 5] = [
            br#"{"x":1}"#,
            b"[1, 2, 3]",
            br#""2024-01-01""#,
            b"12345678",
            b"1234\n\n\n\n",
        ];
        let mut builder = LargeBinaryBuilder::new();
        for doc in text_docs {
            builder.append_value(doc);
        }
        // A regular JSONB value, to pin that the fast path is unchanged.
        builder.append_value(create_test_jsonb(r#"{"x":2}"#));
        builder.append_value(b"");
        builder.append_null();
        let docs = Arc::new(builder.finish()) as ArrayRef;

        let paths = |path: &str| Arc::new(StringArray::from(vec![path])) as ArrayRef;

        // json_extract('$') returns the whole document.
        let extracted = json_extract_impl(&[docs.clone(), paths("$")]).unwrap();
        let extracted = extracted.as_string::<i32>();
        let documents = [
            r#"{"x":1}"#,
            "[1,2,3]",
            r#""2024-01-01""#,
            "12345678",
            "1234",
            r#"{"x":2}"#,
            "null",
        ];
        for (index, document) in documents.iter().enumerate() {
            assert_eq!(extracted.value(index), *document, "row {index}");
        }
        assert!(extracted.is_null(7));

        // json_extract and json_get_int see the field on the object rows only.
        let extracted = json_extract_impl(&[docs.clone(), paths("$.x")]).unwrap();
        let extracted = extracted.as_string::<i32>();
        assert_eq!(extracted.value(0), "1");
        assert_eq!(extracted.value(5), "2");
        for index in [1, 2, 3, 4, 6, 7] {
            assert!(extracted.is_null(index), "row {index}");
        }

        let got = json_get_int_impl(&[docs.clone(), paths("x")]).unwrap();
        let got = got.as_primitive::<arrow_array::types::Int64Type>();
        assert_eq!(got.value(0), 1);
        assert_eq!(got.value(5), 2);
        for index in [1, 2, 3, 4, 6, 7] {
            assert!(got.is_null(index), "row {index}");
        }

        // json_get returns the selected value as JSONB, as before.
        let got = json_get_impl(&[docs.clone(), paths("x")]).unwrap();
        let got = got.as_binary::<i64>();
        assert_eq!(got.value(0), create_test_jsonb("1").as_slice());
        assert_eq!(got.value(5), create_test_jsonb("2").as_slice());
        for index in [1, 2, 3, 4, 6, 7] {
            assert!(got.is_null(index), "row {index}");
        }

        // json_exists sees the path on the object rows only.
        let exists = json_exists_impl(&[docs.clone(), paths("$.x")]).unwrap();
        let exists = exists.as_boolean();
        assert!(exists.value(0));
        assert!(exists.value(5));
        for index in [1, 2, 3, 4, 6] {
            assert!(
                exists.is_valid(index) && !exists.value(index),
                "row {index}"
            );
        }
        assert!(exists.is_null(7));

        // json_array_length('$') sees the array row only.
        let lengths = json_array_length_impl(&[docs, paths("$")]).unwrap();
        let lengths = lengths.as_primitive::<arrow_array::types::Int64Type>();
        assert!(lengths.is_null(0));
        assert_eq!(lengths.value(1), 3);
        for index in 2..8 {
            assert!(lengths.is_null(index), "row {index}");
        }
    }

    #[test]
    fn test_jsonb_type_enum() {
        // Test enum conversion to/from u8
        assert_eq!(JsonbType::Null.as_u8(), 0);
        assert_eq!(JsonbType::Boolean.as_u8(), 1);
        assert_eq!(JsonbType::Int64.as_u8(), 2);
        assert_eq!(JsonbType::Float64.as_u8(), 3);
        assert_eq!(JsonbType::String.as_u8(), 4);
        assert_eq!(JsonbType::Array.as_u8(), 5);
        assert_eq!(JsonbType::Object.as_u8(), 6);

        // Test from_u8 conversion
        assert_eq!(JsonbType::from_u8(0), Some(JsonbType::Null));
        assert_eq!(JsonbType::from_u8(1), Some(JsonbType::Boolean));
        assert_eq!(JsonbType::from_u8(2), Some(JsonbType::Int64));
        assert_eq!(JsonbType::from_u8(3), Some(JsonbType::Float64));
        assert_eq!(JsonbType::from_u8(4), Some(JsonbType::String));
        assert_eq!(JsonbType::from_u8(5), Some(JsonbType::Array));
        assert_eq!(JsonbType::from_u8(6), Some(JsonbType::Object));
        assert_eq!(JsonbType::from_u8(7), None); // Invalid value
    }

    #[tokio::test]
    async fn test_json_extract_udf() -> Result<()> {
        let json = r#"{"user": {"name": "Alice", "age": 30}, "tags": ["python", "ml"]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_null();

        let jsonb_array = Arc::new(binary_builder.finish());
        let path_array = Arc::new(StringArray::from(vec![
            Some("$.user.name"),
            Some("$.user.age"),
            Some("$.tags[*]"),
            Some("$.user.name"),
        ]));

        let result = json_extract_impl(&[jsonb_array, path_array])?;
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(string_array.len(), 4);
        assert_eq!(string_array.value(0), "\"Alice\"");
        assert_eq!(string_array.value(1), "30");
        assert_eq!(string_array.value(2), "[\"python\",\"ml\"]");
        assert!(string_array.is_null(3));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_extract_typed_udfs() -> Result<()> {
        let json = r#"{
            "user": {
                "profile": {"name": "Alice"},
                "age": 30,
                "score": 9.5,
                "active": true,
                "a.b": 1,
                "nick": null,
                "tags": ["x", "y"]
            },
            "items": [{"n": 1}, {"n": 2}],
            "single": [{"n": 7}]
        }"#;
        let jsonb_bytes = create_test_jsonb(json);

        // Each case is (path, string, int, float, bool).
        #[allow(clippy::type_complexity)]
        let cases: Vec<(&str, Option<&str>, Option<i64>, Option<f64>, Option<bool>)> = vec![
            ("$.user.profile.name", Some("Alice"), None, None, None),
            ("$.user.age", Some("30"), Some(30), Some(30.0), Some(true)),
            // Floats convert to integers as `json_get_int` does.
            ("$.user.score", Some("9.5"), Some(10), Some(9.5), Some(true)),
            (
                "$.user.active",
                Some("true"),
                Some(1),
                Some(1.0),
                Some(true),
            ),
            // A literal key containing a dot is addressed by a quoted path segment.
            ("$.user[\"a.b\"]", Some("1"), Some(1), Some(1.0), Some(true)),
            ("$.user.tags[1]", Some("y"), None, None, None),
            ("$.items[0].n", Some("1"), Some(1), Some(1.0), Some(true)),
            // A single match is the value itself.
            ("$.single[*].n", Some("7"), Some(7), Some(7.0), Some(true)),
            // Missing paths, JSON null, containers and multiple matches are null.
            ("$.user.missing", None, None, None, None),
            ("$.user.nick", None, None, None, None),
            ("$.user.tags", None, None, None, None),
            ("$.user", None, None, None, None),
            ("$.items[*].n", None, None, None, None),
        ];

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in &cases {
            binary_builder.append_value(&jsonb_bytes);
        }
        // A null document and a null path.
        binary_builder.append_null();
        binary_builder.append_value(&jsonb_bytes);
        let jsonb_array = Arc::new(binary_builder.finish());
        let mut paths: Vec<Option<&str>> = cases.iter().map(|case| Some(case.0)).collect();
        paths.extend([Some("$.user.age"), None]);
        let path_array = Arc::new(StringArray::from(paths));
        let args: [ArrayRef; 2] = [jsonb_array, path_array];

        let strings = json_extract_string_impl(&args)?;
        let strings = strings.as_any().downcast_ref::<StringArray>().unwrap();
        let ints = json_extract_int_impl(&args)?;
        let ints = ints.as_any().downcast_ref::<Int64Array>().unwrap();
        let floats = json_extract_float_impl(&args)?;
        let floats = floats.as_any().downcast_ref::<Float64Array>().unwrap();
        let bools = json_extract_bool_impl(&args)?;
        let bools = bools.as_any().downcast_ref::<BooleanArray>().unwrap();

        for (i, (path, string, int, float, boolean)) in cases.iter().enumerate() {
            assert_eq!(
                (!strings.is_null(i)).then(|| strings.value(i)),
                *string,
                "{path}"
            );
            assert_eq!((!ints.is_null(i)).then(|| ints.value(i)), *int, "{path}");
            assert_eq!(
                (!floats.is_null(i)).then(|| floats.value(i)),
                *float,
                "{path}"
            );
            assert_eq!(
                (!bools.is_null(i)).then(|| bools.value(i)),
                *boolean,
                "{path}"
            );
        }
        for i in cases.len()..cases.len() + 2 {
            assert!(strings.is_null(i) && ints.is_null(i) && floats.is_null(i) && bools.is_null(i));
        }
        Ok(())
    }

    fn invoke_udf(
        udf: &ScalarUDF,
        args: Vec<ColumnarValue>,
        number_rows: usize,
    ) -> Result<ColumnarValue> {
        let arg_fields = args
            .iter()
            .map(|arg| Arc::new(arrow_schema::Field::new("arg", arg.data_type(), true)))
            .collect();
        udf.invoke_with_args(datafusion_expr::ScalarFunctionArgs {
            args,
            arg_fields,
            number_rows,
            return_field: Arc::new(arrow_schema::Field::new(
                "result",
                udf.return_type(&[DataType::LargeBinary, DataType::Utf8])?,
                true,
            )),
            config_options: Arc::new(Default::default()),
        })
    }

    #[rstest::rstest]
    #[case::string(json_extract_string_udf(), DataType::Utf8)]
    #[case::int(json_extract_int_udf(), DataType::Int64)]
    #[case::float(json_extract_float_udf(), DataType::Float64)]
    #[case::bool(json_extract_bool_udf(), DataType::Boolean)]
    fn test_json_extract_typed_udfs_columnar_shapes(
        #[case] udf: ScalarUDF,
        #[case] expected_type: DataType,
    ) -> Result<()> {
        let doc = create_test_jsonb(r#"{"a":1,"b":2,"c":3}"#);
        let scalar_doc = || ColumnarValue::Scalar(ScalarValue::LargeBinary(Some(doc.clone())));

        // A scalar document with a path column yields one value per path.
        let paths = ColumnarValue::Array(Arc::new(StringArray::from(vec!["$.a", "$.b", "$.c"])));
        let ColumnarValue::Array(result) = invoke_udf(&udf, vec![scalar_doc(), paths], 3)? else {
            panic!("expected array")
        };
        assert_eq!(result.len(), 3);
        assert_eq!(result.data_type(), &expected_type);

        // Two scalar arguments yield a scalar of the declared type.
        let path = ColumnarValue::Scalar(ScalarValue::Utf8(Some("$.a".into())));
        let ColumnarValue::Scalar(result) = invoke_udf(&udf, vec![scalar_doc(), path], 1)? else {
            panic!("expected scalar")
        };
        assert_eq!(result.data_type(), expected_type);
        Ok(())
    }

    #[test]
    fn test_json_extract_int_scalar_document_changing_paths() -> Result<()> {
        let doc = create_test_jsonb(r#"{"a":1,"b":2,"c":3}"#);
        let paths = ColumnarValue::Array(Arc::new(StringArray::from(vec!["$.a", "$.b", "$.c"])));
        let ColumnarValue::Array(result) = invoke_udf(
            &json_extract_int_udf(),
            vec![
                ColumnarValue::Scalar(ScalarValue::LargeBinary(Some(doc))),
                paths,
            ],
            3,
        )?
        else {
            panic!("expected array")
        };
        assert_eq!(
            result.as_any().downcast_ref::<Int64Array>().unwrap(),
            &Int64Array::from(vec![1, 2, 3])
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_json_extract_typed_udfs_scalar_path_and_errors() -> Result<()> {
        let jsonb_bytes = create_test_jsonb(r#"{"a": {"b": 5}}"#);
        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..3 {
            binary_builder.append_value(&jsonb_bytes);
        }
        let jsonb_array = Arc::new(binary_builder.finish());

        // A scalar path reaches the function as a one-element array.
        let path_array = Arc::new(StringArray::from(vec![Some("$.a.b")]));
        let result = json_extract_int_impl(&[jsonb_array.clone(), path_array])?;
        let ints = result.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(ints.len(), 3);
        assert!((0..3).all(|i| ints.value(i) == 5));

        let bad_path = Arc::new(StringArray::from(vec![Some("$.[")]));
        let err = json_extract_int_impl(&[jsonb_array.clone(), bad_path]).unwrap_err();
        assert!(err.to_string().contains("Invalid JSONPath"), "{err}");

        let err = json_extract_string_impl(&[jsonb_array]).unwrap_err();
        assert!(
            err.to_string().contains("requires exactly 2 arguments"),
            "{err}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn test_json_exists_udf() -> Result<()> {
        let json = r#"{"user": {"name": "Alice", "age": 30}, "tags": ["rust", "json"]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_null();

        let jsonb_array = Arc::new(binary_builder.finish());
        let path_array = Arc::new(StringArray::from(vec![
            Some("$.user.name"),
            Some("$.user.email"),
            Some("$.tags"),
            Some("$.any"),
        ]));

        let result = json_exists_impl(&[jsonb_array, path_array])?;
        let bool_array = result.as_any().downcast_ref::<BooleanArray>().unwrap();

        assert_eq!(bool_array.len(), 4);
        assert!(bool_array.value(0));
        assert!(!bool_array.value(1));
        assert!(bool_array.value(2));
        assert!(bool_array.is_null(3));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_get_string_udf() -> Result<()> {
        // Test valid string conversions
        let json = r#"{"str": "hello", "num": 123, "bool": true, "null": null, "obj": {"a": 1}, "arr": [1]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..6 {
            binary_builder.append_value(&jsonb_bytes);
        }

        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("str"),
            Some("num"),
            Some("bool"),
            Some("null"),
            Some("obj"),
            Some("arr"),
        ]));

        let result = json_get_string_impl(&[jsonb_array, key_array])?;
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(string_array.len(), 6);
        assert_eq!(string_array.value(0), "hello");
        assert_eq!(string_array.value(1), "123");
        assert_eq!(string_array.value(2), "true");
        assert!(string_array.is_null(3));
        // Containers do not convert to a string, so they are null.
        assert!(string_array.is_null(4));
        assert!(string_array.is_null(5));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_get_int_udf() -> Result<()> {
        let json =
            r#"{"int": 42, "str_num": "99", "bool": true, "0": 7, "str_bad": "abc", "arr": [1]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..6 {
            binary_builder.append_value(&jsonb_bytes);
        }

        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("int"),
            Some("str_num"),
            Some("bool"),
            Some("0"),
            Some("str_bad"),
            Some("arr"),
        ]));

        let result = json_get_int_impl(&[jsonb_array, key_array])?;
        let int_array = result.as_any().downcast_ref::<Int64Array>().unwrap();

        assert_eq!(int_array.len(), 6);
        assert_eq!(int_array.value(0), 42);
        assert_eq!(int_array.value(1), 99);
        assert_eq!(int_array.value(2), 1); // jsonb converts true to 1
        assert_eq!(int_array.value(3), 7);
        // Non-castable values are null per the documented "null if conversion
        // fails" contract, instead of failing the whole query.
        assert!(int_array.is_null(4));
        assert!(int_array.is_null(5));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_get_float_udf() -> Result<()> {
        let json = r#"{
            "float_decimal": 1.5,
            "float_neg": -2.5,
            "float_int_value": 1.0,
            "float_exp": 1e2,
            "int_pos": 42,
            "int_neg": -7,
            "big_int": 9223372036854775808,
            "str_num": "3.5",
            "str_bad": "not_a_number",
            "bool_true": true,
            "null_val": null
        }"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..12 {
            binary_builder.append_value(&jsonb_bytes);
        }
        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("float_decimal"),
            Some("float_neg"),
            Some("float_int_value"),
            Some("float_exp"),
            Some("int_pos"),
            Some("int_neg"),
            Some("big_int"),
            Some("str_num"),
            Some("str_bad"),
            Some("bool_true"),
            Some("null_val"),
            Some("missing"),
        ]));

        let result = json_get_float_impl(&[jsonb_array, key_array])?;
        let float_array = result.as_any().downcast_ref::<Float64Array>().unwrap();

        assert_eq!(float_array.len(), 12);
        assert_eq!(float_array.value(0), 1.5);
        assert_eq!(float_array.value(1), -2.5);
        assert_eq!(float_array.value(2), 1.0);
        assert_eq!(float_array.value(3), 100.0);
        assert_eq!(float_array.value(4), 42.0);
        assert_eq!(float_array.value(5), -7.0);
        // 2^63 is exactly representable in f64.
        assert_eq!(float_array.value(6), 9223372036854775808.0);
        assert_eq!(float_array.value(7), 3.5);
        // Non-castable strings are null, not a query-fatal error.
        assert!(float_array.is_null(8));
        assert_eq!(float_array.value(9), 1.0); // jsonb converts true to 1.0
        assert!(float_array.is_null(10));
        assert!(float_array.is_null(11));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_get_bool_udf() -> Result<()> {
        let json = r#"{"bool_true": true, "bool_false": false, "str_true": "true", "str_false": "false", "num_one": 1, "num_zero": 0, "num_float": 2.5, "str_one": "1", "str_maybe": "maybe", "float_zero": 0.0}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..10 {
            binary_builder.append_value(&jsonb_bytes);
        }

        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("bool_true"),
            Some("bool_false"),
            Some("str_true"),
            Some("str_false"),
            Some("num_one"),
            Some("num_zero"),
            Some("num_float"),
            Some("str_one"),
            Some("str_maybe"),
            Some("float_zero"),
        ]));

        let result = json_get_bool_impl(&[jsonb_array, key_array])?;
        let bool_array = result.as_any().downcast_ref::<BooleanArray>().unwrap();

        assert_eq!(bool_array.len(), 10);
        assert!(bool_array.value(0));
        assert!(!bool_array.value(1));
        assert!(bool_array.value(2)); // "true" string converts to true
        assert!(!bool_array.value(3)); // "false" string converts to false
        // Numbers coerce per the documented contract: 0 -> false, non-zero -> true.
        assert!(bool_array.value(4));
        assert!(!bool_array.value(5));
        assert!(bool_array.value(6));
        // Non-boolean strings are null, not a query-fatal error.
        assert!(bool_array.is_null(7));
        assert!(bool_array.is_null(8));
        // A float zero is zero too, not only the integer 0.
        assert!(!bool_array.value(9));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_array_contains_udf() -> Result<()> {
        let json = r#"{"tags": ["rust", "json", "database"], "nums": [1, 2, 3], "esc": ["say \"hi\"", "a\\b"]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let cases = [
            ("$.tags", "rust", true),
            ("$.tags", "python", false),
            ("$.nums", "2", true),
            // A needle written as JSON text, with its quotes, still matches.
            ("$.tags", "\"rust\"", true),
            // Needles containing quotes or backslashes match by content, not
            // only by their re-quoted serialization.
            ("$.esc", "say \"hi\"", true),
            ("$.esc", "a\\b", true),
        ];
        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in &cases {
            binary_builder.append_value(&jsonb_bytes);
        }
        binary_builder.append_null();

        let jsonb_array = Arc::new(binary_builder.finish());
        let path_array = Arc::new(StringArray::from_iter(
            cases.iter().map(|c| Some(c.0)).chain([Some("$.tags")]),
        ));
        let value_array = Arc::new(StringArray::from_iter(
            cases.iter().map(|c| Some(c.1)).chain([Some("any")]),
        ));

        let result = json_array_contains_impl(&[jsonb_array, path_array, value_array])?;
        let bool_array = result.as_any().downcast_ref::<BooleanArray>().unwrap();

        assert_eq!(bool_array.len(), cases.len() + 1);
        for (i, (path, needle, expected)) in cases.iter().enumerate() {
            assert_eq!(bool_array.value(i), *expected, "{path} contains {needle}");
        }
        assert!(bool_array.is_null(cases.len()));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_array_length_udf() -> Result<()> {
        let json =
            r#"{"empty": [], "tags": ["a", "b", "c"], "nested": {"arr": [1, 2]}, "name": "x"}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..5 {
            binary_builder.append_value(&jsonb_bytes);
        }
        binary_builder.append_null();

        let jsonb_array = Arc::new(binary_builder.finish());
        let path_array = Arc::new(StringArray::from(vec![
            Some("$.empty"),
            Some("$.tags"),
            Some("$.nested.arr"),
            Some("$.nested"),
            Some("$.name"),
            Some("$.any"),
        ]));

        let result = json_array_length_impl(&[jsonb_array, path_array])?;
        let int_array = result.as_any().downcast_ref::<Int64Array>().unwrap();

        assert_eq!(int_array.len(), 6);
        assert_eq!(int_array.value(0), 0);
        assert_eq!(int_array.value(1), 3);
        assert_eq!(int_array.value(2), 2);
        // A path that resolves to a non-array (object or scalar) is null, not
        // 0, so `json_array_length(...) = 0` only matches empty arrays.
        assert!(int_array.is_null(3));
        assert!(int_array.is_null(4));
        assert!(int_array.is_null(5));

        Ok(())
    }

    /// A path that matches several values selects them as one array, the one
    /// `json_extract` returns, so its length is the number of matches.
    #[tokio::test]
    async fn test_json_array_length_of_a_multi_match_path() -> Result<()> {
        let cases = [
            (r#"{"a":[1,2,3],"b":[4]}"#, "$.*", "[[1,2,3],[4]]"),
            (
                r#"{"items":[{"price":1},{"price":2}]}"#,
                "$.items[*].price",
                "[1,2]",
            ),
        ];
        for (json, path, extracted) in cases {
            let bytes = create_test_jsonb(json);
            let jsonb_array: ArrayRef =
                Arc::new(LargeBinaryArray::from(vec![Some(bytes.as_slice())]));
            let path_array: ArrayRef = Arc::new(StringArray::from(vec![Some(path)]));

            let values = json_extract_impl(&[jsonb_array.clone(), path_array.clone()])?;
            let values = values.as_any().downcast_ref::<StringArray>().unwrap();
            assert_eq!(values.value(0), extracted);

            let lengths = json_array_length_impl(&[jsonb_array, path_array])?;
            let lengths = lengths.as_any().downcast_ref::<Int64Array>().unwrap();
            assert_eq!(lengths.value(0), 2, "path: {path}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn test_json_extract_with_type() -> Result<()> {
        use arrow_array::StructArray;
        use arrow_array::UInt8Array;

        let cases: &[(&str, JsonbType)] = &[
            (r#"{"v": 1}"#, JsonbType::Int64),
            (r#"{"v": 0}"#, JsonbType::Int64),
            (r#"{"v": -42}"#, JsonbType::Int64),
            (r#"{"v": 9223372036854775807}"#, JsonbType::Int64), // i64::MAX
            (r#"{"v": 9223372036854775808}"#, JsonbType::Float64), // i64::MAX + 1
            (r#"{"v": 1.0}"#, JsonbType::Float64),
            (r#"{"v": 2.7}"#, JsonbType::Float64),
            (r#"{"v": 1.5}"#, JsonbType::Float64),
            (r#"{"v": -1.5}"#, JsonbType::Float64),
            (r#"{"v": 1e2}"#, JsonbType::Float64),
        ];

        for (json, expected) in cases {
            let jsonb = create_test_jsonb(json);
            let documents: ArrayRef = Arc::new(LargeBinaryArray::from(vec![
                Some(jsonb.as_slice()),
                Some(json.as_bytes()),
            ]));
            let path: ArrayRef = Arc::new(StringArray::from(vec!["$.v"]));

            let result = json_extract_with_type_impl(&[documents, path])?;
            let struct_array = result.as_any().downcast_ref::<StructArray>().unwrap();
            let type_tags = struct_array
                .column_by_name("type_tag")
                .unwrap()
                .as_any()
                .downcast_ref::<UInt8Array>()
                .unwrap();
            assert_eq!(type_tags.value(0), expected.as_u8(), "{json}");
            assert_eq!(type_tags.value(1), expected.as_u8(), "{json}");
            let values = struct_array
                .column_by_name("value")
                .unwrap()
                .as_binary::<i64>();
            assert!(values.is_valid(0) && values.is_valid(1), "{json}");
            assert_eq!(values.value(0), values.value(1), "{json}");
        }

        Ok(())
    }

    /// A selected value whose bytes do not decode is an error. Returned with
    /// a type tag, index training would pick a target type from bytes that
    /// no reader can read.
    #[rstest::rstest]
    #[case::unknown_number_type(0x80)]
    #[case::truncated_float(0x60)]
    #[case::zero_with_payload(0x00)]
    fn test_json_extract_with_type_rejects_undecodable_value(#[case] number_type: u8) {
        // {"v": X}. X sits behind a container jentry, so the selector hands
        // it over unread. The typed reader must report the malformed number.
        let mut document = vec![
            0x40, 0x00, 0x00, 0x01, // object header, one entry
            0x10, 0x00, 0x00, 0x01, // key jentry: a string of one byte
            0x50, 0x00, 0x00, 0x0A, // value jentry: a container of ten bytes
            b'v', 0x20, 0x00, 0x00, 0x00, // X: scalar header
            0x20, 0x00, 0x00, 0x02, // X: number jentry of two bytes
        ];
        document.extend_from_slice(&[number_type, 0x01]);
        let jsonb_array: ArrayRef =
            Arc::new(LargeBinaryArray::from(vec![Some(document.as_slice())]));
        let path_array: ArrayRef = Arc::new(StringArray::from(vec![Some("$.v")]));

        let result = json_extract_with_type_impl(&[jsonb_array.clone(), path_array]).unwrap_err();
        let message = result.to_string();
        assert!(
            message.contains("$.v") && message.contains("InvalidJsonbNumber"),
            "{message}"
        );
        // The typed getter reads the same value by key.
        let key_array: ArrayRef = Arc::new(StringArray::from(vec![Some("v")]));
        let result = json_get_float_impl(&[jsonb_array, key_array]).unwrap_err();
        assert!(
            result.to_string().contains("InvalidJsonbNumber"),
            "{result}"
        );
    }

    #[tokio::test]
    async fn test_json_extract_with_wildcard() -> Result<()> {
        use arrow_array::StructArray;
        use arrow_array::UInt8Array;

        let json = r#"{"items": [{"price": 1}, {"price": 2}]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&jsonb_bytes);

        let jsonb_array: ArrayRef = Arc::new(binary_builder.finish());
        let path_array: ArrayRef = Arc::new(StringArray::from(vec![Some("$.items[*].price")]));

        let result = json_extract_with_type_impl(&[jsonb_array, path_array])?;
        let struct_array = result.as_any().downcast_ref::<StructArray>().unwrap();
        let values = struct_array
            .column_by_name("value")
            .unwrap()
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();
        let type_tags = struct_array
            .column_by_name("type_tag")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt8Array>()
            .unwrap();

        assert_eq!(
            lance_jsonb::RawJsonb::new(values.value(0)).to_string(),
            "[1,2]"
        );
        assert_eq!(type_tags.value(0), JsonbType::Array.as_u8());

        Ok(())
    }

    #[tokio::test]
    async fn test_json_array_access() -> Result<()> {
        let json = r#"["first", "second", "third"]"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_value(&jsonb_bytes);

        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("0"),
            Some("1"),
            Some("10"), // Out of bounds
        ]));

        let result = json_get_string_impl(&[jsonb_array, key_array])?;
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(string_array.len(), 3);
        assert_eq!(string_array.value(0), "first");
        assert_eq!(string_array.value(1), "second");
        assert!(string_array.is_null(2));

        Ok(())
    }

    #[tokio::test]
    async fn test_json_get_numeric_object_key() -> Result<()> {
        let obj_bytes = create_test_jsonb(r#"{"0": "from_object", "1": 42}"#);
        let arr_bytes = create_test_jsonb(r#"["zero", "one", "two"]"#);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&obj_bytes);
        binary_builder.append_value(&arr_bytes);
        binary_builder.append_value(&arr_bytes);

        let jsonb_array = Arc::new(binary_builder.finish());
        let key_array = Arc::new(StringArray::from(vec![
            Some("0"),   // Numeric key on object: looks up the "0" field.
            Some("0"),   // Numeric key on array: looks up index 0.
            Some("foo"), // Non-numeric key on array: no match.
        ]));

        let result = json_get_string_impl(&[jsonb_array, key_array])?;
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(string_array.len(), 3);
        assert_eq!(string_array.value(0), "from_object");
        assert_eq!(string_array.value(1), "zero");
        assert!(string_array.is_null(2));

        Ok(())
    }

    #[test]
    fn test_scalar_path_parsed_once_per_batch() {
        // A scalar path argument arrives as a 1-element array that
        // get_string_value_at broadcasts to every row, so all five JSONPath
        // row loops must parse it once per batch.
        let json = r#"{"user": {"name": "Alice"}, "tags": ["a", "b"]}"#;
        let jsonb_bytes = create_test_jsonb(json);
        const ROWS: usize = 32;

        let mut binary_builder = LargeBinaryBuilder::new();
        for _ in 0..ROWS {
            binary_builder.append_value(&jsonb_bytes);
        }
        // A trailing null row exercises the null-skipping branch without a parse.
        binary_builder.append_null();
        let jsonb_array: ArrayRef = Arc::new(binary_builder.finish());
        let scalar_path: ArrayRef = Arc::new(StringArray::from(vec![Some("$.tags")]));
        let needle: ArrayRef = Arc::new(StringArray::from(vec![Some("a")]));

        common::reset_parse_calls();
        json_extract_impl(&[jsonb_array.clone(), scalar_path.clone()]).unwrap();
        assert_eq!(
            common::parse_calls(),
            1,
            "json_extract must parse a broadcast path once per batch"
        );

        common::reset_parse_calls();
        json_extract_with_type_impl(&[jsonb_array.clone(), scalar_path.clone()]).unwrap();
        assert_eq!(common::parse_calls(), 1, "json_extract_with_type");

        common::reset_parse_calls();
        json_exists_impl(&[jsonb_array.clone(), scalar_path.clone()]).unwrap();
        assert_eq!(common::parse_calls(), 1, "json_exists");

        common::reset_parse_calls();
        json_array_contains_impl(&[jsonb_array.clone(), scalar_path.clone(), needle]).unwrap();
        assert_eq!(common::parse_calls(), 1, "json_array_contains");

        common::reset_parse_calls();
        json_array_length_impl(&[jsonb_array.clone(), scalar_path]).unwrap();
        assert_eq!(common::parse_calls(), 1, "json_array_length");

        // A path column parses again only where the path changes.
        let column_path: ArrayRef = Arc::new(StringArray::from_iter(
            (0..=ROWS).map(|i| Some(if i < ROWS / 2 { "$.tags" } else { "$.user" })),
        ));
        common::reset_parse_calls();
        json_array_length_impl(&[jsonb_array, column_path]).unwrap();
        assert_eq!(common::parse_calls(), 2);
    }

    #[test]
    fn test_json_udfs_broadcast_scalar_path() -> Result<()> {
        // Results with a broadcast scalar path (1-element array) must be
        // identical to the equivalent per-row path column, including null
        // rows, and a null scalar path must null every output row.
        let json = r#"{"user": {"name": "Alice"}, "tags": ["a", "b"]}"#;
        let jsonb_bytes = create_test_jsonb(json);

        let mut binary_builder = LargeBinaryBuilder::new();
        binary_builder.append_value(&jsonb_bytes);
        binary_builder.append_null();
        binary_builder.append_value(&jsonb_bytes);
        let jsonb_array = Arc::new(binary_builder.finish());

        let broadcast: ArrayRef = Arc::new(StringArray::from(vec![Some("$.user.name")]));
        let per_row: ArrayRef = Arc::new(StringArray::from(vec![
            Some("$.user.name"),
            Some("$.user.name"),
            Some("$.user.name"),
        ]));

        let from_broadcast = json_extract_impl(&[jsonb_array.clone(), broadcast])?;
        let from_column = json_extract_impl(&[jsonb_array.clone(), per_row])?;
        let broadcast_strings = from_broadcast
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let column_strings = from_column.as_any().downcast_ref::<StringArray>().unwrap();

        assert_eq!(broadcast_strings.len(), 3);
        assert_eq!(broadcast_strings.value(0), "\"Alice\"");
        assert!(broadcast_strings.is_null(1));
        assert_eq!(broadcast_strings.value(2), "\"Alice\"");
        for i in 0..broadcast_strings.len() {
            assert_eq!(
                broadcast_strings.is_null(i),
                column_strings.is_null(i),
                "row {i} nullness differs"
            );
            if !broadcast_strings.is_null(i) {
                assert_eq!(
                    broadcast_strings.value(i),
                    column_strings.value(i),
                    "row {i}"
                );
            }
        }

        // A null scalar path broadcasts null to every row.
        let null_path: ArrayRef = Arc::new(StringArray::from(vec![None::<&str>]));
        let result = json_extract_impl(&[jsonb_array, null_path])?;
        let string_array = result.as_any().downcast_ref::<StringArray>().unwrap();
        for i in 0..string_array.len() {
            assert!(string_array.is_null(i));
        }

        Ok(())
    }

    #[test]
    fn test_invalid_broadcast_path_error_timing() {
        // Path errors keep per-row timing: an all-null batch never parses the
        // path (Ok), while the first usable row surfaces the same parse error.
        let jsonb_bytes = create_test_jsonb(r#"{"a": 1}"#);

        let mut nulls = LargeBinaryBuilder::new();
        nulls.append_null();
        nulls.append_null();
        let all_null_jsonb: ArrayRef = Arc::new(nulls.finish());

        let mut mixed = LargeBinaryBuilder::new();
        mixed.append_null();
        mixed.append_value(&jsonb_bytes);
        let mixed_jsonb: ArrayRef = Arc::new(mixed.finish());

        let bad_path: ArrayRef = Arc::new(StringArray::from(vec![Some("user name")]));

        assert!(json_extract_impl(&[all_null_jsonb, bad_path.clone()]).is_ok());

        let err = json_extract_impl(&[mixed_jsonb, bad_path]).unwrap_err();
        assert!(
            err.to_string().contains("Invalid JSONPath"),
            "unexpected error: {err}"
        );
    }
}
