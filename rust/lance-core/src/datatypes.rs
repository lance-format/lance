// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Lance data types, [Schema] and [Field]

use std::collections::HashMap;
use std::fmt::{self, Debug, Formatter};
use std::sync::{Arc, LazyLock};

use crate::deepsize::DeepSizeOf;
use arrow_array::ArrayRef;
use arrow_array::types::{
    Decimal32Type, Decimal64Type, DecimalType, validate_decimal_precision_and_scale,
};
use arrow_schema::{DataType, Field as ArrowField, Fields, TimeUnit, UnionMode};
use lance_arrow::bfloat16::{BFLOAT16_EXT_NAME, is_bfloat16_field};
use lance_arrow::{ARROW_EXT_META_KEY, ARROW_EXT_NAME_KEY};

mod field;
mod schema;

use crate::{Error, Result};
pub use field::{
    BlobVersion, Encoding, Field, LANCE_FIELD_ID_KEY, LANCE_UNENFORCED_CLUSTERING_KEY_POSITION,
    LANCE_UNENFORCED_PRIMARY_KEY, LANCE_UNENFORCED_PRIMARY_KEY_POSITION, NullabilityComparison,
    OnTypeMismatch, SchemaCompareOptions, stamp_field_id,
};
pub use schema::{
    BlobHandling, FieldRef, NEW_TABLE_FIELD_ID_LIMIT, OnMissing, Projectable, Projection, Schema,
    escape_field_path_for_project, format_field_path, format_field_path_minimal, parse_field_path,
    validate_fixed_size_list_dimensions,
};

pub static BLOB_DESC_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    Fields::from(vec![
        ArrowField::new("position", DataType::UInt64, true),
        ArrowField::new("size", DataType::UInt64, true),
    ])
});

pub static BLOB_DESC_TYPE: LazyLock<DataType> =
    LazyLock::new(|| DataType::Struct(BLOB_DESC_FIELDS.clone()));

pub static BLOB_DESC_FIELD: LazyLock<ArrowField> = LazyLock::new(|| {
    ArrowField::new("description", BLOB_DESC_TYPE.clone(), true).with_metadata(HashMap::from([(
        lance_arrow::BLOB_META_KEY.to_string(),
        "true".to_string(),
    )]))
});

pub static BLOB_DESC_LANCE_FIELD: LazyLock<Field> =
    LazyLock::new(|| Field::try_from(&*BLOB_DESC_FIELD).unwrap());

/// The minimal logical blob v2 fields accepted from writers.
///
/// Logical values may also use [`BLOB_V2_LOGICAL_FIELDS`] when an external
/// object range is present.
pub static BLOB_V2_LOGICAL_MINIMAL_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    Fields::from(vec![
        ArrowField::new("data", DataType::LargeBinary, true),
        ArrowField::new("uri", DataType::Utf8, true),
    ])
});

/// The complete logical blob v2 fields used for writer input and rewrite output.
///
/// `position` and `size` are an optional range within the external object named
/// by `uri`; when present, `size` must be greater than zero. Every non-null row
/// must set exactly one of `data` and `uri`. These fields do not describe
/// Lance-managed data, packed, or dedicated storage.
pub static BLOB_V2_LOGICAL_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    let mut fields = BLOB_V2_LOGICAL_MINIMAL_FIELDS
        .iter()
        .cloned()
        .collect::<Vec<_>>();
    fields.extend([
        Arc::new(ArrowField::new("position", DataType::UInt64, true)),
        Arc::new(ArrowField::new("size", DataType::UInt64, true)),
    ]);
    Fields::from(fields)
});

/// The complete logical blob v2 struct type.
pub static BLOB_V2_LOGICAL_TYPE: LazyLock<DataType> =
    LazyLock::new(|| DataType::Struct(BLOB_V2_LOGICAL_FIELDS.clone()));

/// Writer-prepared blob v2 fields consumed by the structural encoder.
///
/// The populated fields depend on [`BlobKind`]:
///
/// - [`BlobKind::Inline`] carries `data`; the encoder derives the stored
///   `position` and `size` from the out-of-line buffer it creates.
/// - [`BlobKind::Packed`] carries `blob_id`, `position`, and `blob_size`.
/// - [`BlobKind::Dedicated`] carries `blob_id` and `blob_size`; its stored
///   `position` is zero.
/// - [`BlobKind::Managed`] carries `uri`, `position`, and `blob_size`, with
///   a null `blob_id` for the writer's table base. [`BlobKind::ManagedWithBase`]
///   additionally carries an exact registered `blob_id`.
/// - [`BlobKind::External`] carries `uri`, optional `blob_id`, `position`, and
///   `blob_size`. A zero `blob_size` is resolved to the complete external object
///   length when read.
///
/// `blob_size` is distinct from the logical `size`, which is only an optional
/// external-object range before preparation. For external blobs, `uri` is
/// normalized into the stable stored `blob_uri` field.
pub static BLOB_V2_PREPARED_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    Fields::from(vec![
        ArrowField::new("kind", DataType::UInt8, true),
        ArrowField::new("data", DataType::LargeBinary, true),
        ArrowField::new("uri", DataType::Utf8, true),
        ArrowField::new("blob_id", DataType::UInt32, true),
        ArrowField::new("blob_size", DataType::UInt64, true),
        ArrowField::new("position", DataType::UInt64, true),
    ])
});

/// The writer-prepared blob v2 struct type.
pub static BLOB_V2_PREPARED_TYPE: LazyLock<DataType> =
    LazyLock::new(|| DataType::Struct(BLOB_V2_PREPARED_FIELDS.clone()));

/// Stored blob v2 descriptor fields.
///
/// These field names are part of the stable file format. Their meaning depends
/// on `kind`:
///
/// - [`BlobKind::Inline`]: `position` and `size` locate an out-of-line buffer in
///   the Lance data file.
/// - [`BlobKind::Packed`]: `blob_id` identifies a shared packed blob file, and
///   `position` and `size` locate a range within it.
/// - [`BlobKind::Dedicated`]: `blob_id` identifies a dedicated raw blob file,
///   `position` is zero, and `size` is the complete file length.
/// - [`BlobKind::Managed`]: `blob_uri` is relative to the data file's table base;
///   `blob_id` is unused (zero). [`BlobKind::ManagedWithBase`] instead selects an
///   exact registered base using `blob_id`. Both store a known byte range.
/// - [`BlobKind::External`]: `blob_uri` and `blob_id` identify the object, while
///   `position` and `size` select a range. A zero `size` is resolved to the
///   object's complete length when read.
pub static BLOB_V2_DESC_FIELDS: LazyLock<Fields> = LazyLock::new(|| {
    Fields::from(vec![
        ArrowField::new("kind", DataType::UInt8, false),
        ArrowField::new("position", DataType::UInt64, false),
        ArrowField::new("size", DataType::UInt64, false),
        ArrowField::new("blob_id", DataType::UInt32, false),
        ArrowField::new("blob_uri", DataType::Utf8, false),
    ])
});

pub static BLOB_V2_DESC_TYPE: LazyLock<DataType> =
    LazyLock::new(|| DataType::Struct(BLOB_V2_DESC_FIELDS.clone()));

pub static BLOB_V2_DESC_FIELD: LazyLock<ArrowField> = LazyLock::new(|| {
    ArrowField::new("description", BLOB_V2_DESC_TYPE.clone(), false).with_metadata(HashMap::from([
        (lance_arrow::BLOB_META_KEY.to_string(), "true".to_string()),
        ("lance-encoding:packed".to_string(), "true".to_string()),
    ]))
});

pub static BLOB_V2_DESC_LANCE_FIELD: LazyLock<Field> =
    LazyLock::new(|| Field::try_from(&*BLOB_V2_DESC_FIELD).unwrap());

/// The in-memory representation of a blob v2 struct.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlobV2Layout {
    /// Writer input or rewrite output.
    ///
    /// Both the minimal `data, uri` fields and the complete
    /// `data, uri, position, size` fields have this layout.
    Logical,
    /// Kind-aware writer intermediate consumed by the structural encoder.
    Prepared,
    /// Stable descriptor stored in Lance files and returned by descriptor scans.
    Descriptor,
}

impl BlobV2Layout {
    /// Classify blob v2 child fields by name, type, order, and layout-specific
    /// nullability requirements.
    ///
    /// Child metadata is not part of the representation. The complete logical
    /// layout also accepts non-nullable `position` and `size` fields, matching
    /// the existing writer-input contract. Descriptor child nullability is
    /// ignored because it changed across released schemas; row nullness has
    /// been represented by either parent struct validity or a nullable `kind`
    /// child.
    pub fn classify(fields: &Fields) -> Option<Self> {
        if logical_blob_v2_fields_match(fields) {
            Some(Self::Logical)
        } else if blob_v2_fields_match(fields, &BLOB_V2_PREPARED_FIELDS, true) {
            Some(Self::Prepared)
        } else if blob_v2_fields_match(fields, &BLOB_V2_DESC_FIELDS, false) {
            Some(Self::Descriptor)
        } else {
            None
        }
    }
}

impl fmt::Display for BlobV2Layout {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Logical => write!(f, "logical"),
            Self::Prepared => write!(f, "prepared"),
            Self::Descriptor => write!(f, "descriptor"),
        }
    }
}

fn blob_v2_field_matches(
    actual: &ArrowField,
    expected: &ArrowField,
    compare_nullability: bool,
) -> bool {
    actual.name() == expected.name()
        && actual.data_type() == expected.data_type()
        && (!compare_nullability || actual.is_nullable() == expected.is_nullable())
}

fn blob_v2_fields_match(actual: &Fields, expected: &Fields, compare_nullability: bool) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected.iter())
            .all(|(actual, expected)| {
                blob_v2_field_matches(actual.as_ref(), expected.as_ref(), compare_nullability)
            })
}

fn logical_blob_v2_fields_match(fields: &Fields) -> bool {
    if blob_v2_fields_match(fields, &BLOB_V2_LOGICAL_MINIMAL_FIELDS, true) {
        return true;
    }
    fields.len() == BLOB_V2_LOGICAL_FIELDS.len()
        && fields
            .iter()
            .zip(BLOB_V2_LOGICAL_FIELDS.iter())
            .enumerate()
            .all(|(index, (actual, expected))| {
                blob_v2_field_matches(actual.as_ref(), expected.as_ref(), index < 2)
            })
}

/// Deprecated name for [`BLOB_V2_LOGICAL_FIELDS`].
#[deprecated(note = "use BLOB_V2_LOGICAL_FIELDS")]
pub use self::BLOB_V2_LOGICAL_FIELDS as BLOB_V2_USER_FIELDS;

/// Deprecated name for [`BLOB_V2_LOGICAL_TYPE`].
#[deprecated(note = "use BLOB_V2_LOGICAL_TYPE")]
pub use self::BLOB_V2_LOGICAL_TYPE as BLOB_V2_USER_TYPE;

pub const BLOB_LOGICAL_TYPE: &str = "blob";

const UNION_LOGICAL_TYPE_PREFIX: &str = "union:";

/// LogicalType is a string presentation of arrow type.
/// to be serialized into protobuf.
#[derive(Debug, Clone, PartialEq, DeepSizeOf)]
pub struct LogicalType(String);

impl fmt::Display for LogicalType {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl LogicalType {
    /// The logical type as a string, e.g. `int32` or `fixed_size_list:struct:3`.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_list(&self) -> bool {
        self.0 == "list" || self.0 == "list.struct"
    }

    pub fn is_large_list(&self) -> bool {
        self.0 == "large_list" || self.0 == "large_list.struct"
    }

    pub fn is_fixed_size_list_struct(&self) -> bool {
        self.0.starts_with("fixed_size_list:struct:")
    }

    pub fn is_struct(&self) -> bool {
        self.0 == "struct"
    }

    fn is_blob(&self) -> bool {
        self.0 == BLOB_LOGICAL_TYPE
    }

    pub fn is_map(&self) -> bool {
        self.0 == "map"
    }

    /// Whether this is `decimal:32` or `decimal:64`, or a `fixed_size_list` of one,
    /// possibly nested. These logical types need format version 2.3 or later.
    ///
    /// Reads the stored string instead of building a `DataType`, so manifest
    /// loads can call it on every field cheaply.
    ///
    /// ```
    /// use lance_core::datatypes::LogicalType;
    ///
    /// assert!(LogicalType::from("decimal:32:9:2").is_decimal32_or_decimal64());
    /// assert!(LogicalType::from("fixed_size_list:decimal:64:18:2:4").is_decimal32_or_decimal64());
    /// assert!(!LogicalType::from("decimal:128:10:2").is_decimal32_or_decimal64());
    /// ```
    pub fn is_decimal32_or_decimal64(&self) -> bool {
        let mut inner = self.0.as_str();
        while let Some(rest) = inner.strip_prefix("fixed_size_list:") {
            inner = rest;
        }
        inner.starts_with("decimal:32:") || inner.starts_with("decimal:64:")
    }

    pub fn is_union(&self) -> bool {
        self.0.starts_with(UNION_LOGICAL_TYPE_PREFIX)
    }

    /// Parse a `union:{sparse|dense}:{type_ids}` logical type into its mode and
    /// the comma separated type ids, one per child field in child order.
    ///
    /// The type ids are not checked for uniqueness or range here because that
    /// needs the children; [`arrow_schema::UnionFields::try_new`] does it.
    pub fn parse_union(&self) -> Result<(UnionMode, Vec<i8>)> {
        let invalid = || {
            Error::schema(format!(
                "Invalid union logical type \"{}\": expected \"union:sparse:<type ids>\" or \"union:dense:<type ids>\"",
                self.0
            ))
        };
        let spec = self
            .0
            .strip_prefix(UNION_LOGICAL_TYPE_PREFIX)
            .ok_or_else(invalid)?;
        let (mode, type_ids) = spec.split_once(':').ok_or_else(invalid)?;
        let mode = match mode {
            "sparse" => UnionMode::Sparse,
            "dense" => UnionMode::Dense,
            _ => return Err(invalid()),
        };
        let type_ids = type_ids
            .split(',')
            .map(|type_id| type_id.parse::<i8>().map_err(|_| invalid()))
            .collect::<Result<Vec<_>>>()?;
        Ok((mode, type_ids))
    }
}

impl From<&str> for LogicalType {
    fn from(s: &str) -> Self {
        Self(s.to_string())
    }
}

fn timeunit_to_str(unit: &TimeUnit) -> &'static str {
    match unit {
        TimeUnit::Second => "s",
        TimeUnit::Millisecond => "ms",
        TimeUnit::Microsecond => "us",
        TimeUnit::Nanosecond => "ns",
    }
}

fn is_supported_fixed_size_list_child(data_type: &DataType, nested: bool) -> bool {
    match data_type {
        DataType::Struct(_) => !nested,
        DataType::List(_) | DataType::LargeList(_) | DataType::Map(_, _) => false,
        DataType::FixedSizeList(field, _) => {
            is_supported_fixed_size_list_child(field.data_type(), true)
        }
        _ => true,
    }
}

fn parse_timeunit(unit: &str) -> Result<TimeUnit> {
    match unit {
        "s" => Ok(TimeUnit::Second),
        "ms" => Ok(TimeUnit::Millisecond),
        "us" => Ok(TimeUnit::Microsecond),
        "ns" => Ok(TimeUnit::Nanosecond),
        _ => Err(Error::arrow(format!("Unsupported TimeUnit: {unit}"))),
    }
}

/// The first field, in pre-order, whose logical type is `decimal:32` or
/// `decimal:64`, or a `fixed_size_list` of them, possibly nested. These logical
/// types need format version 2.3 or later. See
/// [`LogicalType::is_decimal32_or_decimal64`].
pub fn first_decimal32_or_decimal64_field(schema: &Schema) -> Option<&Field> {
    schema
        .fields_pre_order()
        .find(|field| field.logical_type.is_decimal32_or_decimal64())
}

/// Rejects a `Decimal32` or `Decimal64` type outside the schema spec's
/// `1 <= P <= max` and `0 <= S <= P`. Arrow's own check accepts a negative
/// scale, on which DataFusion's cast unwrapping overflows.
fn validate_narrow_decimal<T: DecimalType>(dt: &DataType, precision: u8, scale: i8) -> Result<()> {
    validate_decimal_precision_and_scale::<T>(precision, scale)
        .map_err(|err| Error::schema(format!("Unsupported data type {dt}: {err}")))?;
    if scale < 0 {
        return Err(Error::schema(format!(
            "Unsupported data type {dt}: scale {scale} is negative"
        )));
    }
    Ok(())
}

impl TryFrom<&DataType> for LogicalType {
    type Error = Error;

    fn try_from(dt: &DataType) -> Result<Self> {
        let type_str = match dt {
            DataType::Null => "null".to_string(),
            DataType::Boolean => "bool".to_string(),
            DataType::Int8 => "int8".to_string(),
            DataType::UInt8 => "uint8".to_string(),
            DataType::Int16 => "int16".to_string(),
            DataType::UInt16 => "uint16".to_string(),
            DataType::Int32 => "int32".to_string(),
            DataType::UInt32 => "uint32".to_string(),
            DataType::Int64 => "int64".to_string(),
            DataType::UInt64 => "uint64".to_string(),
            DataType::Float16 => "halffloat".to_string(),
            DataType::Float32 => "float".to_string(),
            DataType::Float64 => "double".to_string(),
            DataType::Decimal32(precision, scale) => {
                validate_narrow_decimal::<Decimal32Type>(dt, *precision, *scale)?;
                format!("decimal:32:{precision}:{scale}")
            }
            DataType::Decimal64(precision, scale) => {
                validate_narrow_decimal::<Decimal64Type>(dt, *precision, *scale)?;
                format!("decimal:64:{precision}:{scale}")
            }
            DataType::Decimal128(precision, scale) => format!("decimal:128:{precision}:{scale}"),
            DataType::Decimal256(precision, scale) => format!("decimal:256:{precision}:{scale}"),
            DataType::Utf8 | DataType::Utf8View => "string".to_string(),
            DataType::Binary | DataType::BinaryView => "binary".to_string(),
            DataType::LargeUtf8 => "large_string".to_string(),
            DataType::LargeBinary => "large_binary".to_string(),
            DataType::Date32 => "date32:day".to_string(),
            DataType::Date64 => "date64:ms".to_string(),
            DataType::Time32(tu) => format!("time32:{}", timeunit_to_str(tu)),
            DataType::Time64(tu) => format!("time64:{}", timeunit_to_str(tu)),
            DataType::Timestamp(tu, tz) => format!(
                "timestamp:{}:{}",
                timeunit_to_str(tu),
                tz.as_ref()
                    .map(|v| v.to_string())
                    .unwrap_or("-".to_string())
            ),
            DataType::Duration(tu) => format!("duration:{}", timeunit_to_str(tu)),
            DataType::Struct(_) => "struct".to_string(),
            DataType::Dictionary(key_type, value_type) => {
                let value_logical = Self::try_from(value_type.as_ref())?.0;
                let index_logical = Self::try_from(key_type.as_ref())?.0;
                let logical_type = format!("dict:{value_logical}:{index_logical}:false");
                // `dict:{value}:{index}:false` inlines both component strings, but
                // the parser splits on ':', requires exactly four segments, and
                // resolves only leaf types - so a component carrying ':' of its own
                // (decimal, timestamp, ...) or a struct/list value composes a string
                // it can never parse back. `Field::data_type` unwraps that parse, so
                // without this check `Schema::try_from` panics instead of erroring.
                if DataType::try_from(&Self::from(logical_type.as_str())).is_err() {
                    return Err(Error::schema(format!(
                        "Cannot encode dictionary type {dt:?}: the logical type \"{logical_type}\" does not parse back"
                    )));
                }
                logical_type
            }
            DataType::List(elem) => match elem.data_type() {
                DataType::Struct(_) => "list.struct".to_string(),
                _ => "list".to_string(),
            },
            DataType::LargeList(elem) => match elem.data_type() {
                DataType::Struct(_) => "large_list.struct".to_string(),
                _ => "large_list".to_string(),
            },
            DataType::FixedSizeList(field, len) => {
                if is_bfloat16_field(field) {
                    // Don't want to directly use `bfloat16`, in case a built-in type is added
                    // that isn't identical to our extension type.
                    format!("fixed_size_list:lance.bfloat16:{}", *len)
                } else if !is_supported_fixed_size_list_child(field.data_type(), false) {
                    return Err(Error::schema(format!("Unsupported data type: {:?}", dt)));
                } else {
                    format!(
                        "fixed_size_list:{}:{}",
                        Self::try_from(field.data_type())?.0,
                        *len
                    )
                }
            }
            DataType::FixedSizeBinary(len) => format!("fixed_size_binary:{}", *len),
            DataType::Map(_, keys_sorted) => {
                // TODO: We only support keys_sorted=false for now,
                //  because converting a rust arrow map field to the python arrow field will
                //  lose the keys_sorted property.
                if *keys_sorted {
                    return Err(Error::schema(format!(
                        "Unsupported map data type with keys_sorted=true: {:?}",
                        dt
                    )));
                }
                "map".to_string()
            }
            DataType::Union(fields, mode) => {
                // A union without variants has no value a row could hold, and the
                // logical type would carry an empty type id list that cannot be parsed.
                if fields.is_empty() {
                    return Err(Error::schema(format!(
                        "Unsupported union data type without any child fields: {:?}",
                        dt
                    )));
                }
                let mode = match mode {
                    UnionMode::Sparse => "sparse",
                    UnionMode::Dense => "dense",
                };
                let type_ids = fields
                    .iter()
                    .map(|(type_id, _)| type_id.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{UNION_LOGICAL_TYPE_PREFIX}{mode}:{type_ids}")
            }
            _ => {
                return Err(Error::schema(format!("Unsupported data type: {:?}", dt)));
            }
        };

        Ok(Self(type_str))
    }
}

impl TryFrom<&LogicalType> for DataType {
    type Error = Error;

    fn try_from(lt: &LogicalType) -> Result<Self> {
        use DataType::*;
        if let Some(t) = match lt.0.as_str() {
            "null" => Some(Null),
            "bool" => Some(Boolean),
            "int8" => Some(Int8),
            "uint8" => Some(UInt8),
            "int16" => Some(Int16),
            "uint16" => Some(UInt16),
            "int32" => Some(Int32),
            "uint32" => Some(UInt32),
            "int64" => Some(Int64),
            "uint64" => Some(UInt64),
            "halffloat" => Some(Float16),
            "float" => Some(Float32),
            "double" => Some(Float64),
            "string" => Some(Utf8),
            "binary" => Some(Binary),
            "large_string" => Some(LargeUtf8),
            "large_binary" => Some(LargeBinary),
            BLOB_LOGICAL_TYPE => Some(LargeBinary),
            "json" => Some(LargeBinary),
            "date32:day" => Some(Date32),
            "date64:ms" => Some(Date64),
            "time32:s" => Some(Time32(TimeUnit::Second)),
            "time32:ms" => Some(Time32(TimeUnit::Millisecond)),
            "time64:us" => Some(Time64(TimeUnit::Microsecond)),
            "time64:ns" => Some(Time64(TimeUnit::Nanosecond)),
            "duration:s" => Some(Duration(TimeUnit::Second)),
            "duration:ms" => Some(Duration(TimeUnit::Millisecond)),
            "duration:us" => Some(Duration(TimeUnit::Microsecond)),
            "duration:ns" => Some(Duration(TimeUnit::Nanosecond)),
            _ => None,
        } {
            Ok(t)
        } else {
            let splits = lt.0.split(':').collect::<Vec<_>>();
            match splits[0] {
                "fixed_size_list" => {
                    if splits.len() < 3 {
                        return Err(Error::schema(format!("Unsupported logical type: {}", lt)));
                    }

                    let size: i32 = splits
                        .last()
                        .unwrap()
                        .parse::<i32>()
                        .map_err(|e: _| Error::schema(e.to_string()))?;

                    let inner_type = splits[1..splits.len() - 1].join(":");

                    match inner_type.as_str() {
                        BFLOAT16_EXT_NAME => {
                            let field = ArrowField::new("item", Self::FixedSizeBinary(2), true)
                                .with_metadata(HashMap::from([
                                    (
                                        ARROW_EXT_NAME_KEY.to_string(),
                                        BFLOAT16_EXT_NAME.to_string(),
                                    ),
                                    (ARROW_EXT_META_KEY.to_string(), String::new()),
                                ]));
                            Ok(FixedSizeList(Arc::new(field), size))
                        }
                        data_type => {
                            let elem_type = (&LogicalType(data_type.to_string())).try_into()?;

                            Ok(FixedSizeList(
                                Arc::new(ArrowField::new("item", elem_type, true)),
                                size,
                            ))
                        }
                    }
                }
                "fixed_size_binary" => {
                    if splits.len() != 2 {
                        Err(Error::schema(format!("Unsupported logical type: {}", lt)))
                    } else {
                        let size: i32 = splits[1]
                            .parse::<i32>()
                            .map_err(|e: _| Error::schema(e.to_string()))?;
                        Ok(FixedSizeBinary(size))
                    }
                }
                "dict" => {
                    if splits.len() != 4 {
                        Err(Error::schema(format!(
                            "Unsupported dictionary type: {}",
                            lt
                        )))
                    } else {
                        let value_type: Self = (&LogicalType::from(splits[1])).try_into()?;
                        let index_type: Self = (&LogicalType::from(splits[2])).try_into()?;
                        Ok(Dictionary(Box::new(index_type), Box::new(value_type)))
                    }
                }
                "decimal" => {
                    if splits.len() != 4 {
                        Err(Error::schema(format!("Unsupported decimal type: {}", lt)))
                    } else {
                        let bits: i16 = splits[1]
                            .parse::<i16>()
                            .map_err(|err| Error::schema(err.to_string()))?;
                        let precision: u8 = splits[2]
                            .parse::<u8>()
                            .map_err(|err| Error::schema(err.to_string()))?;
                        let scale: i8 = splits[3]
                            .parse::<i8>()
                            .map_err(|err| Error::schema(err.to_string()))?;

                        match bits {
                            // `is_decimal32_or_decimal64` matches the literal width, so
                            // `decimal:032:...` or `decimal:+32:...` would load as a
                            // narrow decimal that the format checks cannot see.
                            32 | 64 if !matches!(splits[1], "32" | "64") => Err(Error::schema(
                                format!("Unsupported decimal type {lt}: write its width as {bits}"),
                            )),
                            // Stored schemas can come from other writers; reject the
                            // same out-of-range types the Arrow direction refuses.
                            32 => {
                                let dt = Decimal32(precision, scale);
                                validate_narrow_decimal::<Decimal32Type>(&dt, precision, scale)?;
                                Ok(dt)
                            }
                            64 => {
                                let dt = Decimal64(precision, scale);
                                validate_narrow_decimal::<Decimal64Type>(&dt, precision, scale)?;
                                Ok(dt)
                            }
                            128 => Ok(Decimal128(precision, scale)),
                            256 => Ok(Decimal256(precision, scale)),
                            _ => Err(Error::schema(format!(
                                "Only Decimal32, Decimal64, Decimal128 and Decimal256 are supported. Found {bits}"
                            ))),
                        }
                    }
                }
                "timestamp" => {
                    if splits.len() < 3 {
                        Err(Error::schema(format!("Unsupported timestamp type: {}", lt)))
                    } else {
                        let timeunit = parse_timeunit(splits[1])?;
                        // A fixed-offset timezone such as "+08:00" contains a colon, so the
                        // trailing segments must be rejoined instead of read as a single one.
                        let tz_str = splits[2..].join(":");
                        let tz: Option<Arc<str>> = if tz_str == "-" {
                            None
                        } else {
                            Some(tz_str.into())
                        };
                        Ok(Timestamp(timeunit, tz))
                    }
                }
                _ => Err(Error::schema(format!("Unsupported logical type: {}", lt))),
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Dictionary {
    pub offset: usize,

    pub length: usize,

    pub values: Option<ArrayRef>,
}

impl DeepSizeOf for Dictionary {
    fn deep_size_of_children(&self, context: &mut crate::deepsize::Context) -> usize {
        self.values
            .as_ref()
            .map(|v| (v.as_ref() as &dyn arrow_array::Array).deep_size_of_children(context))
            .unwrap_or(0)
    }
}

impl PartialEq for Dictionary {
    fn eq(&self, other: &Self) -> bool {
        // Compare the values when both sides have them: the write path leaves
        // offset/length at 0 until the dictionary is persisted, so one append
        // can legitimately hold the same dictionary at two positions.
        // `From<&pb::Dictionary>` yields no values at all, and comparing only
        // the values made that case non-reflexive, so there offset and length
        // stand in for the content.
        match (&self.values, &other.values) {
            (Some(a), Some(b)) => a == b,
            (None, None) => self.offset == other.offset && self.length == other.length,
            _ => false,
        }
    }
}

/// Physical storage mode for blob v2 descriptors (one byte, stored in the packed struct column).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlobKind {
    /// Stored in the main data file’s out-of-line buffer; `position`/`size` point into that file.
    Inline = 0,
    /// Stored in a shared packed blob file; `position`/`size` locate the slice, `blob_id` selects the file.
    Packed = 1,
    /// Stored in a dedicated raw blob file; `blob_id` identifies the file, `size` is the full file length.
    Dedicated = 2,
    /// Not stored by Lance data files.
    ///
    /// For external blobs:
    /// - `blob_id == 0` means `blob_uri` is an absolute external URI.
    /// - `blob_id > 0` means `blob_uri` is a path relative to `manifest.base_paths[blob_id]`.
    ///
    /// External blobs can have a position and a size. If the position is not set,
    /// it defaults to 0, which points to the beginning of the blob.
    External = 3,
    /// A Lance-owned immutable object, independent of the descriptor's data file.
    /// `blob_uri` is relative to the data file's table base; `blob_id` is unused.
    /// A local table base moves with the dataset, including its Managed objects.
    /// `position`/`size` select a known range, and
    /// zero size is an empty value rather than a request to discover its length.
    /// Tables containing this kind require the Managed Blob reader and writer feature flags.
    Managed = 4,
    /// A Managed object relative to an explicitly registered table base.
    /// `blob_id` is the exact base ID, including zero and `u32::MAX`.
    /// This wire variant preserves the non-nullable descriptor layout while
    /// distinguishing an explicit base from the implicit table base.
    ManagedWithBase = 5,
}

impl TryFrom<u8> for BlobKind {
    type Error = Error;

    fn try_from(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Inline),
            1 => Ok(Self::Packed),
            2 => Ok(Self::Dedicated),
            3 => Ok(Self::External),
            4 => Ok(Self::Managed),
            5 => Ok(Self::ManagedWithBase),
            other => Err(Error::invalid_input_source(
                format!("Unknown blob kind {other:?}").into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::Schema as ArrowSchema;
    use rstest::rstest;

    fn dict(offset: usize, length: usize, values: Option<Vec<&str>>) -> Dictionary {
        Dictionary {
            offset,
            length,
            values: values.map(|v| Arc::new(arrow_array::StringArray::from(v)) as ArrayRef),
        }
    }

    /// The manifest schema stores a dictionary as offset/length with no attached
    /// values, so equality has to be reflexive over value-less dictionaries and
    /// still separate different positions. `set_dictionary_values` leaves
    /// offset/length at 0 until the dictionary is persisted, so for an in-memory
    /// pair the values array is all there is to compare.
    #[rstest]
    #[case::reflexive_default(Dictionary::default(), Dictionary::default(), true)]
    #[case::same_position_no_values(dict(4, 2, None), dict(4, 2, None), true)]
    #[case::different_offset(dict(4, 2, None), dict(8, 2, None), false)]
    #[case::different_length(dict(4, 2, None), dict(4, 3, None), false)]
    #[case::same_values(dict(0, 0, Some(vec!["a", "b"])), dict(0, 0, Some(vec!["a", "b"])), true)]
    #[case::different_values(dict(0, 0, Some(vec!["a", "b"])), dict(0, 0, Some(vec!["a", "c"])), false)]
    #[case::values_on_one_side_only(dict(4, 2, Some(vec!["a", "b"])), dict(4, 2, None), false)]
    // One side of a V1 append holds the incoming dictionary at 0/0 and the other
    // holds the persisted one at its real position, so equal values must win
    // over the differing offsets.
    #[case::same_values_different_offset(
        dict(0, 0, Some(vec!["a", "b"])),
        dict(8, 2, Some(vec!["a", "b"])),
        true
    )]
    fn test_dictionary_partial_eq_contract(
        #[case] left: Dictionary,
        #[case] right: Dictionary,
        #[case] is_equal: bool,
    ) {
        assert_eq!(left == right, is_equal, "{left:?} vs {right:?}");
        assert_eq!(right == left, is_equal, "equality must be symmetric");
    }

    /// `From<&pb::Dictionary>` restores offset and length with no values, so two
    /// schemas read back from a manifest have to compare equal. Otherwise merge
    /// validation reports a phantom dictionary change for every such field.
    #[test]
    fn test_manifest_derived_dictionary_schemas_compare_equal() {
        let arrow = ArrowSchema::new(vec![ArrowField::new(
            "d",
            DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
            true,
        )]);
        let mut left = Schema::try_from(&arrow).unwrap();
        left.fields[0].dictionary = Some(dict(12, 2, None));
        let right = left.clone();

        assert_eq!(left, right);
        let compare_dictionary = SchemaCompareOptions {
            compare_dictionary: true,
            ..Default::default()
        };
        assert!(left.compare_with_options(&right, &compare_dictionary));
        assert_eq!(left.explain_difference(&right, &compare_dictionary), None);
    }

    #[test]
    fn test_classify_blob_v2_layouts() {
        assert_eq!(
            BlobV2Layout::classify(&BLOB_V2_LOGICAL_MINIMAL_FIELDS),
            Some(BlobV2Layout::Logical)
        );
        assert_eq!(
            BlobV2Layout::classify(&BLOB_V2_LOGICAL_FIELDS),
            Some(BlobV2Layout::Logical)
        );
        assert_eq!(
            BlobV2Layout::classify(&BLOB_V2_PREPARED_FIELDS),
            Some(BlobV2Layout::Prepared)
        );
        assert_eq!(
            BlobV2Layout::classify(&BLOB_V2_DESC_FIELDS),
            Some(BlobV2Layout::Descriptor)
        );
    }

    #[test]
    fn test_classify_blob_v2_layout_uses_structural_contract() {
        let logical_with_required_range = Fields::from(vec![
            ArrowField::new("data", DataType::LargeBinary, true),
            ArrowField::new("uri", DataType::Utf8, true),
            ArrowField::new("position", DataType::UInt64, false),
            ArrowField::new("size", DataType::UInt64, false),
        ]);
        assert_eq!(
            BlobV2Layout::classify(&logical_with_required_range),
            Some(BlobV2Layout::Logical)
        );

        let prepared_with_child_metadata =
            Fields::from(
                BLOB_V2_PREPARED_FIELDS
                    .iter()
                    .map(|field| {
                        Arc::new(field.as_ref().clone().with_metadata(HashMap::from([(
                            "source".to_string(),
                            "test".to_string(),
                        )])))
                    })
                    .collect::<Vec<_>>(),
            );
        assert_eq!(
            BlobV2Layout::classify(&prepared_with_child_metadata),
            Some(BlobV2Layout::Prepared)
        );

        let nullable_descriptor = Fields::from(
            BLOB_V2_DESC_FIELDS
                .iter()
                .map(|field| Arc::new(field.as_ref().clone().with_nullable(true)))
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            BlobV2Layout::classify(&nullable_descriptor),
            Some(BlobV2Layout::Descriptor)
        );

        let malformed_descriptor = Fields::from(vec![
            ArrowField::new("kind", DataType::UInt8, false),
            ArrowField::new("position", DataType::UInt64, false),
            ArrowField::new("size", DataType::UInt32, false),
            ArrowField::new("blob_id", DataType::UInt32, false),
            ArrowField::new("blob_uri", DataType::Utf8, false),
        ]);
        assert_eq!(BlobV2Layout::classify(&malformed_descriptor), None);
    }

    /// The `timestamp:<unit>:<timezone>` encoding embeds the timezone verbatim, so a
    /// fixed-offset zone such as `+08:00` contributes a colon of its own. Round-tripping
    /// every timezone shape guards the parser against splitting on that colon.
    #[rstest]
    #[case::second_no_timezone(TimeUnit::Second, None)]
    #[case::millisecond_no_timezone(TimeUnit::Millisecond, None)]
    #[case::microsecond_no_timezone(TimeUnit::Microsecond, None)]
    #[case::nanosecond_no_timezone(TimeUnit::Nanosecond, None)]
    #[case::named_utc(TimeUnit::Microsecond, Some("UTC"))]
    #[case::named_region(TimeUnit::Nanosecond, Some("America/Los_Angeles"))]
    #[case::offset_without_colon(TimeUnit::Microsecond, Some("+0800"))]
    #[case::offset_positive(TimeUnit::Microsecond, Some("+08:00"))]
    #[case::offset_negative(TimeUnit::Millisecond, Some("-05:00"))]
    #[case::offset_half_hour(TimeUnit::Nanosecond, Some("+05:30"))]
    #[case::offset_zero(TimeUnit::Second, Some("+00:00"))]
    fn test_timestamp_logical_type_round_trip(
        #[case] timeunit: TimeUnit,
        #[case] timezone: Option<&str>,
    ) {
        let data_type = DataType::Timestamp(timeunit, timezone.map(Arc::from));
        let logical_type = LogicalType::try_from(&data_type).unwrap();
        assert_eq!(
            DataType::try_from(&logical_type).unwrap(),
            data_type,
            "logical type: {logical_type}"
        );
    }

    /// The `dict:{value}:{index}:false` encoding inlines both component logical
    /// strings, but the parser splits on ':' and requires exactly four segments.
    /// These value types keep the count at four, so they must keep working.
    #[rstest]
    #[case::string(DataType::Utf8, DataType::Utf8)]
    #[case::large_string(DataType::LargeUtf8, DataType::LargeUtf8)]
    #[case::binary(DataType::Binary, DataType::Binary)]
    #[case::large_binary(DataType::LargeBinary, DataType::LargeBinary)]
    #[case::int32(DataType::Int32, DataType::Int32)]
    #[case::double(DataType::Float64, DataType::Float64)]
    // The View variants share the `string` and `binary` logical types, so they
    // parse back as their non-View counterparts. That normalization is why the
    // encoder checks whether the composed string parses, not whether it round
    // trips to the same `DataType`.
    #[case::utf8_view(DataType::Utf8View, DataType::Utf8)]
    #[case::binary_view(DataType::BinaryView, DataType::Binary)]
    fn test_dictionary_logical_type_round_trip(
        #[case] value_type: DataType,
        #[case] parsed_value_type: DataType,
    ) {
        let key = Box::new(DataType::UInt8);
        let logical_type =
            LogicalType::try_from(&DataType::Dictionary(key.clone(), Box::new(value_type)))
                .unwrap();
        assert_eq!(
            DataType::try_from(&logical_type).unwrap(),
            DataType::Dictionary(key, Box::new(parsed_value_type)),
            "logical type: {logical_type}"
        );
    }

    /// Every integer index type has a colon-free logical string, so none of them
    /// may be caught by the rejection above.
    #[rstest]
    fn test_dictionary_logical_type_accepts_every_integer_index(
        #[values(
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::UInt8,
            DataType::UInt16,
            DataType::UInt32,
            DataType::UInt64
        )]
        key_type: DataType,
    ) {
        let data_type = DataType::Dictionary(Box::new(key_type), Box::new(DataType::Utf8));
        let logical_type = LogicalType::try_from(&data_type).unwrap();
        assert_eq!(DataType::try_from(&logical_type).unwrap(), data_type);
    }

    #[rstest]
    #[case::decimal(DataType::Decimal128(10, 2))]
    #[case::date32(DataType::Date32)]
    #[case::time32(DataType::Time32(TimeUnit::Second))]
    #[case::timestamp(DataType::Timestamp(TimeUnit::Microsecond, None))]
    #[case::timestamp_with_zone(DataType::Timestamp(
        TimeUnit::Microsecond,
        Some(Arc::from("+08:00"))
    ))]
    #[case::duration(DataType::Duration(TimeUnit::Second))]
    #[case::fixed_size_binary(DataType::FixedSizeBinary(16))]
    #[case::nested_dict(DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8)))]
    // `struct` and `list` keep the segment count at four, but the parser has no
    // arm for them: they only become a `DataType` through a field's children,
    // which this encoding cannot carry.
    #[case::struct_value(DataType::Struct(Fields::from(vec![ArrowField::new(
        "x",
        DataType::Int32,
        true
    )])))]
    #[case::list_value(DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))))]
    fn test_dictionary_logical_type_rejects_unparsable_value(#[case] value_type: DataType) {
        let data_type = DataType::Dictionary(Box::new(DataType::UInt8), Box::new(value_type));
        let err = LogicalType::try_from(&data_type)
            .expect_err("a dictionary whose logical type cannot parse back must not encode");
        assert!(
            matches!(err, Error::Schema { .. }),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("does not parse back"),
            "unexpected error: {err}"
        );
    }

    /// The index type is inlined in the same string, so an index type carrying
    /// ':' is just as unparsable as such a value type.
    #[rstest]
    #[case::decimal_index(DataType::Decimal128(10, 2))]
    #[case::dict_index(DataType::Dictionary(Box::new(DataType::UInt8), Box::new(DataType::Utf8)))]
    fn test_dictionary_logical_type_rejects_unparsable_index(#[case] key_type: DataType) {
        let data_type = DataType::Dictionary(Box::new(key_type), Box::new(DataType::Utf8));
        let err = LogicalType::try_from(&data_type)
            .expect_err("a dictionary whose logical type cannot parse back must not encode");
        assert!(
            matches!(err, Error::Schema { .. }),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("does not parse back"),
            "unexpected error: {err}"
        );
    }

    /// Pins the on-disk spelling of each decimal width and parses it back.
    #[rstest]
    #[case::decimal32(DataType::Decimal32(9, 2), "decimal:32:9:2")]
    #[case::decimal64(DataType::Decimal64(18, 3), "decimal:64:18:3")]
    #[case::decimal128(DataType::Decimal128(38, 10), "decimal:128:38:10")]
    #[case::decimal256(DataType::Decimal256(76, 0), "decimal:256:76:0")]
    #[case::fixed_size_list_decimal32(
        DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Decimal32(9, 2), true)),
            4
        ),
        "fixed_size_list:decimal:32:9:2:4"
    )]
    fn test_decimal_logical_type_encoding(#[case] data_type: DataType, #[case] expected: &str) {
        let logical_type = LogicalType::try_from(&data_type).unwrap();
        assert_eq!(logical_type.to_string(), expected);
        assert_eq!(DataType::try_from(&logical_type).unwrap(), data_type);
    }

    /// Types outside the spec's precision and scale ranges must not reach storage:
    /// later filters index DataFusion's tables by precision, and a negative scale
    /// overflows its cast unwrapping.
    #[rstest]
    #[case::decimal32_precision_too_large(
        DataType::Decimal32(10, 2),
        "precision 10 is greater than max 9"
    )]
    #[case::decimal32_zero_precision(DataType::Decimal32(0, 0), "precision cannot be 0")]
    #[case::decimal32_scale_above_precision(
        DataType::Decimal32(4, 5),
        "scale 5 is greater than precision 4"
    )]
    #[case::decimal64_precision_too_large(
        DataType::Decimal64(19, 2),
        "precision 19 is greater than max 18"
    )]
    #[case::decimal32_negative_scale(DataType::Decimal32(5, -2), "scale -2 is negative")]
    #[case::decimal64_negative_scale(DataType::Decimal64(18, -5), "scale -5 is negative")]
    fn test_decimal_logical_type_rejects_invalid_precision(
        #[case] data_type: DataType,
        #[case] expected: &str,
    ) {
        let err = LogicalType::try_from(&data_type).unwrap_err();
        assert!(
            matches!(err, Error::Schema { .. }),
            "unexpected error: {err}"
        );
        let message = err.to_string();
        assert!(
            message.contains(&data_type.to_string()) && message.contains(expected),
            "unexpected error: {message}"
        );
    }

    #[rstest]
    #[case::bits_16("decimal:16:4:2", 16)]
    #[case::bits_512("decimal:512:10:2", 512)]
    fn test_decimal_logical_type_rejects_unknown_bit_width(
        #[case] encoded: &str,
        #[case] bits: i16,
    ) {
        let err = DataType::try_from(&LogicalType::from(encoded)).unwrap_err();
        assert!(
            matches!(err, Error::Schema { .. }),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains(&format!(
                "Only Decimal32, Decimal64, Decimal128 and Decimal256 are supported. Found {bits}"
            )),
            "unexpected error: {err}"
        );
    }

    /// Stored schemas can come from other writers, so parsing applies the schema
    /// spec's bounds for `decimal:32` and `decimal:64` instead of trusting the string,
    /// and accepts only the width spelling `is_decimal32_or_decimal64` recognizes.
    #[rstest]
    #[case::decimal32_padded_width("decimal:032:9:2", "write its width as 32")]
    #[case::decimal64_signed_width("decimal:+64:18:2", "write its width as 64")]
    #[case::fixed_size_list_signed_width(
        "fixed_size_list:decimal:+32:9:2:4",
        "write its width as 32"
    )]
    #[case::decimal32_precision_too_large("decimal:32:10:2", "precision 10 is greater than max 9")]
    #[case::decimal32_zero_precision("decimal:32:0:0", "precision cannot be 0")]
    #[case::decimal32_scale_above_precision(
        "decimal:32:4:5",
        "scale 5 is greater than precision 4"
    )]
    #[case::decimal64_precision_too_large("decimal:64:19:2", "precision 19 is greater than max 18")]
    #[case::decimal64_negative_scale("decimal:64:18:-5", "scale -5 is negative")]
    fn test_decimal_logical_type_parse_rejects_out_of_range(
        #[case] encoded: &str,
        #[case] expected: &str,
    ) {
        let err = DataType::try_from(&LogicalType::from(encoded)).unwrap_err();
        assert!(
            matches!(err, Error::Schema { .. }),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains(expected),
            "unexpected error: {err}"
        );
    }

    #[rstest]
    #[case::decimal32("decimal:32:9:2", true)]
    #[case::decimal64("decimal:64:18:0", true)]
    #[case::fixed_size_list("fixed_size_list:decimal:32:9:2:4", true)]
    #[case::nested_fixed_size_list("fixed_size_list:fixed_size_list:decimal:64:18:2:2:3", true)]
    #[case::decimal128("decimal:128:10:2", false)]
    #[case::fixed_size_list_struct("fixed_size_list:struct:3", false)]
    #[case::fixed_size_list_bfloat16("fixed_size_list:lance.bfloat16:4", false)]
    #[case::fixed_size_list_decimal128("fixed_size_list:decimal:128:10:2:4", false)]
    #[case::int32("int32", false)]
    fn test_logical_type_is_decimal32_or_decimal64(#[case] encoded: &str, #[case] expected: bool) {
        assert_eq!(
            LogicalType::from(encoded).is_decimal32_or_decimal64(),
            expected
        );
    }

    /// Pins the on-disk spelling as well as the round trip: the timezone is written
    /// verbatim, which is why the parser cannot assume a fixed segment count.
    #[rstest]
    #[case::no_timezone(TimeUnit::Second, None, "timestamp:s:-")]
    #[case::named_utc(TimeUnit::Millisecond, Some("UTC"), "timestamp:ms:UTC")]
    #[case::offset_positive(TimeUnit::Microsecond, Some("+08:00"), "timestamp:us:+08:00")]
    #[case::offset_negative(TimeUnit::Nanosecond, Some("-05:00"), "timestamp:ns:-05:00")]
    fn test_timestamp_logical_type_encoding(
        #[case] timeunit: TimeUnit,
        #[case] timezone: Option<&str>,
        #[case] expected: &str,
    ) {
        let data_type = DataType::Timestamp(timeunit, timezone.map(Arc::from));
        assert_eq!(
            LogicalType::try_from(&data_type).unwrap().to_string(),
            expected
        );
    }

    /// Opening an existing dataset parses the stored string directly, so cover that
    /// direction on its own rather than only as half of a round trip.
    #[rstest]
    #[case::offset_positive("timestamp:us:+08:00", TimeUnit::Microsecond, Some("+08:00"))]
    #[case::offset_negative("timestamp:ms:-05:00", TimeUnit::Millisecond, Some("-05:00"))]
    #[case::offset_half_hour("timestamp:ns:+05:30", TimeUnit::Nanosecond, Some("+05:30"))]
    #[case::named_utc("timestamp:s:UTC", TimeUnit::Second, Some("UTC"))]
    #[case::no_timezone("timestamp:us:-", TimeUnit::Microsecond, None)]
    fn test_parse_timestamp_logical_type(
        #[case] encoded: &str,
        #[case] timeunit: TimeUnit,
        #[case] timezone: Option<&str>,
    ) {
        assert_eq!(
            DataType::try_from(&LogicalType::from(encoded)).unwrap(),
            DataType::Timestamp(timeunit, timezone.map(Arc::from))
        );
    }

    /// `Field::data_type` unwraps the parse, so a timezone it cannot read surfaces as a
    /// panic instead of an error. Walk the Arrow -> Lance -> Arrow trip end to end.
    #[test]
    fn test_field_round_trip_with_fixed_offset_timezone() {
        let data_type = DataType::Timestamp(TimeUnit::Microsecond, Some("+08:00".into()));
        let arrow_field = ArrowField::new("ts", data_type.clone(), true);
        let field = Field::try_from(&arrow_field).unwrap();
        assert_eq!(field.data_type(), data_type);
        assert_eq!(ArrowField::from(&field), arrow_field);
    }

    /// The conversion a write performs, mixing both timezone spellings in one schema.
    #[test]
    fn test_schema_round_trip_with_fixed_offset_timezone() {
        let arrow_schema = ArrowSchema::new(vec![
            ArrowField::new(
                "ts_offset",
                DataType::Timestamp(TimeUnit::Microsecond, Some("+08:00".into())),
                true,
            ),
            ArrowField::new(
                "ts_named",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                true,
            ),
        ]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        assert_eq!(ArrowSchema::from(&schema), arrow_schema);
    }

    /// A timezone cannot be recovered from fewer than three segments, and an unknown
    /// time unit is still an error, so neither becomes collateral damage of the rejoin.
    #[rstest]
    #[case::unit_and_timezone_missing("timestamp")]
    #[case::timezone_missing("timestamp:us")]
    #[case::unknown_timeunit("timestamp:decade:UTC")]
    #[case::unknown_timeunit_with_offset("timestamp:decade:+08:00")]
    fn test_malformed_timestamp_logical_type_is_rejected(#[case] encoded: &str) {
        assert!(
            DataType::try_from(&LogicalType::from(encoded)).is_err(),
            "expected {encoded} to be rejected"
        );
    }

    fn union_type(mode: UnionMode) -> DataType {
        DataType::Union(
            arrow_schema::UnionFields::try_new(
                [5, 0],
                [
                    ArrowField::new("int", DataType::Int32, true),
                    ArrowField::new(
                        "point",
                        DataType::Struct(Fields::from(vec![ArrowField::new(
                            "x",
                            DataType::Float64,
                            false,
                        )])),
                        false,
                    ),
                ],
            )
            .unwrap(),
            mode,
        )
    }

    #[rstest]
    #[case::sparse(UnionMode::Sparse, "union:sparse:5,0")]
    #[case::dense(UnionMode::Dense, "union:dense:5,0")]
    fn test_union_field_round_trip(#[case] mode: UnionMode, #[case] logical_type: &str) {
        let data_type = union_type(mode);
        let arrow_field = ArrowField::new("u", data_type.clone(), true);
        let field = Field::try_from(&arrow_field).unwrap();
        assert_eq!(field.logical_type.as_str(), logical_type);
        assert_eq!(
            field.logical_type.parse_union().unwrap(),
            (mode, vec![5, 0])
        );
        assert_eq!(field.children.len(), 2);
        assert_eq!(field.data_type(), data_type);
        assert_eq!(ArrowField::from(&field), arrow_field);
    }

    #[test]
    fn test_union_without_children_is_rejected() {
        let data_type = DataType::Union(arrow_schema::UnionFields::empty(), UnionMode::Sparse);
        let error = LogicalType::try_from(&data_type).unwrap_err();
        assert!(
            error.to_string().contains("without any child fields"),
            "{error}"
        );
    }

    #[rstest]
    #[case::no_mode("union:")]
    #[case::unknown_mode("union:packed:0")]
    #[case::missing_type_ids("union:sparse")]
    #[case::empty_type_ids("union:sparse:")]
    #[case::type_id_out_of_range("union:dense:0,300")]
    fn test_malformed_union_logical_type_is_rejected(#[case] encoded: &str) {
        let error = LogicalType::from(encoded).parse_union().unwrap_err();
        assert!(error.to_string().contains(encoded), "{error}");
        // A union needs its children, so it never parses as a standalone type.
        assert!(DataType::try_from(&LogicalType::from(encoded)).is_err());
    }
}
