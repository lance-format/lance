// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Extension to arrow schema

use std::collections::HashMap;

use arrow_schema::{ArrowError, DataType, Field, FieldRef, Schema};

use crate::{ARROW_EXT_NAME_KEY, BLOB_META_KEY, BLOB_V2_EXT_NAME};

/// Metadata configuration for storing a struct as a single packed column.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldEncodingConfig {
    /// Whether either packed metadata key enables packed struct encoding.
    pub is_packed: bool,
}

impl FieldEncodingConfig {
    /// Parse the packed struct options shared by readers and writers.
    ///
    /// Either `packed` or `lance-encoding:packed` enables packing with a value
    /// of `1`, `true`, `on`, `yes`, or `y` (case-insensitive). A truthy value
    /// under either key takes precedence over a false value under the other.
    /// Missing keys and all other values leave packing disabled.
    ///
    /// ```
    /// use std::collections::HashMap;
    /// use lance_arrow::FieldEncodingConfig;
    ///
    /// let metadata = HashMap::from([("packed".to_owned(), "YES".to_owned())]);
    /// assert!(FieldEncodingConfig::from_metadata(&metadata).is_packed);
    /// ```
    pub fn from_metadata(metadata: &HashMap<String, String>) -> Self {
        let is_packed = ["packed", "lance-encoding:packed"].iter().any(|key| {
            metadata.get(*key).is_some_and(|value| {
                ["1", "true", "on", "yes", "y"]
                    .iter()
                    .any(|truthy| value.eq_ignore_ascii_case(truthy))
            })
        });
        Self { is_packed }
    }
}

pub enum Indentation {
    OneLine,
    MultiLine(u8),
}

impl Indentation {
    fn value(&self) -> String {
        match self {
            Self::OneLine => "".to_string(),
            Self::MultiLine(spaces) => " ".repeat(*spaces as usize),
        }
    }

    fn deepen(&self) -> Self {
        match self {
            Self::OneLine => Self::OneLine,
            Self::MultiLine(spaces) => Self::MultiLine(spaces + 2),
        }
    }
}

/// Extends the functionality of [arrow_schema::Field].
pub trait FieldExt {
    /// Create a compact string representation of the field
    ///
    /// This is intended for display purposes and not for serialization
    fn to_compact_string(&self, indent: Indentation) -> String;

    /// Check if the field is a struct marked as a packed struct.
    ///
    /// The packed key has no effect on any other data type.
    ///
    /// See [`FieldEncodingConfig::from_metadata`] for accepted keys and values.
    fn is_packed_struct(&self) -> bool;

    /// Check if the field is marked as a blob
    fn is_blob(&self) -> bool;

    /// Check if the field is marked as a blob
    fn is_blob_v2(&self) -> bool;
}

impl FieldExt for Field {
    fn to_compact_string(&self, indent: Indentation) -> String {
        let mut result = format!("{}: ", self.name().clone());
        match self.data_type() {
            DataType::Struct(fields) => {
                result += "{";
                result += &indent.value();
                for (field_idx, field) in fields.iter().enumerate() {
                    result += field.to_compact_string(indent.deepen()).as_str();
                    if field_idx < fields.len() - 1 {
                        result += ",";
                    }
                    result += indent.value().as_str();
                }
                result += "}";
            }
            DataType::List(field)
            | DataType::LargeList(field)
            | DataType::ListView(field)
            | DataType::LargeListView(field) => {
                result += "[";
                result += field.to_compact_string(indent.deepen()).as_str();
                result += "]";
            }
            DataType::FixedSizeList(child, dimension) => {
                result += &format!(
                    "[{}; {}]",
                    child.to_compact_string(indent.deepen()),
                    dimension
                );
            }
            DataType::Dictionary(key_type, value_type) => {
                result += &value_type.to_string();
                result += "@";
                result += &key_type.to_string();
            }
            _ => {
                result += &self.data_type().to_string();
            }
        }
        if self.is_nullable() {
            result += "?";
        }
        result
    }

    fn is_packed_struct(&self) -> bool {
        matches!(self.data_type(), DataType::Struct(_))
            && FieldEncodingConfig::from_metadata(self.metadata()).is_packed
    }

    fn is_blob(&self) -> bool {
        let field_metadata = self.metadata();
        field_metadata.get(BLOB_META_KEY).is_some()
            || field_metadata
                .get(ARROW_EXT_NAME_KEY)
                .map(|value| value == BLOB_V2_EXT_NAME)
                .unwrap_or(false)
    }

    fn is_blob_v2(&self) -> bool {
        let field_metadata = self.metadata();
        field_metadata
            .get(ARROW_EXT_NAME_KEY)
            .map(|value| value == BLOB_V2_EXT_NAME)
            .unwrap_or(false)
    }
}

/// Extends the functionality of [arrow_schema::Schema].
pub trait SchemaExt {
    /// Create a new [`Schema`] with one extra field.
    fn try_with_column(&self, field: Field) -> std::result::Result<Schema, ArrowError>;

    fn try_with_column_at(
        &self,
        index: usize,
        field: Field,
    ) -> std::result::Result<Schema, ArrowError>;

    fn field_names(&self) -> Vec<&String>;

    fn without_column(&self, column_name: &str) -> Schema;

    /// Create a compact string representation of the schema
    ///
    /// This is intended for display purposes and not for serialization
    fn to_compact_string(&self, indent: Indentation) -> String;
}

impl SchemaExt for Schema {
    fn try_with_column(&self, field: Field) -> std::result::Result<Schema, ArrowError> {
        if self.column_with_name(field.name()).is_some() {
            return Err(ArrowError::SchemaError(format!(
                "Can not append column {} on schema: {:?}",
                field.name(),
                self
            )));
        };
        let mut fields: Vec<FieldRef> = self.fields().iter().cloned().collect();
        fields.push(FieldRef::new(field));
        Ok(Self::new_with_metadata(fields, self.metadata.clone()))
    }

    fn try_with_column_at(
        &self,
        index: usize,
        field: Field,
    ) -> std::result::Result<Schema, ArrowError> {
        if self.column_with_name(field.name()).is_some() {
            return Err(ArrowError::SchemaError(format!(
                "Failed to modify schema: Inserting column {} would create a duplicate column in schema: {:?}",
                field.name(),
                self
            )));
        };
        let mut fields: Vec<FieldRef> = self.fields().iter().cloned().collect();
        fields.insert(index, FieldRef::new(field));
        Ok(Self::new_with_metadata(fields, self.metadata.clone()))
    }

    /// Project the schema to remove the given column.
    ///
    /// This only works on top-level fields right now. If a field does not exist,
    /// the schema will be returned as is.
    fn without_column(&self, column_name: &str) -> Schema {
        let fields: Vec<FieldRef> = self
            .fields()
            .iter()
            .filter(|f| f.name() != column_name)
            .cloned()
            .collect();
        Self::new_with_metadata(fields, self.metadata.clone())
    }

    fn field_names(&self) -> Vec<&String> {
        self.fields().iter().map(|f| f.name()).collect()
    }

    fn to_compact_string(&self, indent: Indentation) -> String {
        let mut result = "{".to_string();
        result += &indent.value();
        for (field_idx, field) in self.fields.iter().enumerate() {
            result += field.to_compact_string(indent.deepen()).as_str();
            if field_idx < self.fields.len() - 1 {
                result += ",";
            }
            result += indent.value().as_str();
        }
        result += "}";
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    fn test_packed_struct_metadata(
        #[values("packed", "lance-encoding:packed")] key: &str,
        #[values("1", "true", "TRUE", "on", "ON", "yes", "YES", "y", "Y")] value: &str,
    ) {
        let field = Field::new("s", DataType::Struct(Default::default()), false)
            .with_metadata(HashMap::from([(key.to_owned(), value.to_owned())]));
        assert!(field.is_packed_struct());
    }

    #[test]
    fn test_packed_metadata_on_non_struct() {
        let item = Field::new("item", DataType::Struct(Default::default()), true);
        let field = Field::new("l", DataType::List(std::sync::Arc::new(item)), true).with_metadata(
            HashMap::from([("lance-encoding:packed".to_owned(), "true".to_owned())]),
        );
        assert!(!field.is_packed_struct());
    }

    #[rstest]
    fn test_disabled_packed_struct_metadata(
        #[values("packed", "lance-encoding:packed")] key: &str,
        #[values("0", "false", "FALSE", "off", "no", "n", "", "unknown")] value: &str,
    ) {
        let metadata = HashMap::from([(key.to_owned(), value.to_owned())]);
        assert_eq!(
            FieldEncodingConfig::from_metadata(&metadata),
            FieldEncodingConfig::default()
        );
    }

    #[rstest]
    #[case::absent(&[], false)]
    #[case::both_false(&[("packed", "false"), ("lance-encoding:packed", "false")], false)]
    #[case::legacy_truthy(&[("packed", "yes"), ("lance-encoding:packed", "false")], true)]
    #[case::namespaced_truthy(&[("packed", "false"), ("lance-encoding:packed", "1")], true)]
    fn test_packed_struct_aliases(#[case] metadata: &[(&str, &str)], #[case] is_packed: bool) {
        let metadata = metadata
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        assert_eq!(
            FieldEncodingConfig::from_metadata(&metadata).is_packed,
            is_packed
        );
    }
}
