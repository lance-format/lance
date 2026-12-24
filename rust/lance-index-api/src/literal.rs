// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::io::Cursor;
use std::sync::Arc;

use arrow_array::{Array, ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_ipc::{reader::StreamReader, writer::StreamWriter};
use arrow_schema::{Field, Schema};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de, ser};

use crate::{Error, Result};

/// A constant argument.
///
/// The field carries what the array cannot, such as the coordinate reference
/// system of a geometry. A list argument, such as the values of `IN`, is an
/// array with one row per value.
///
/// ```
/// use std::sync::Arc;
/// use arrow_array::Int32Array;
/// use lance_index_api::Literal;
///
/// let literal = Literal::new(Arc::new(Int32Array::from(vec![7])));
/// let bytes = serde_json::to_vec(&literal).unwrap();
/// assert_eq!(serde_json::from_slice::<Literal>(&bytes).unwrap(), literal);
/// ```
#[derive(Debug, Clone)]
pub struct Literal {
    pub field: Field,
    pub value: ArrayRef,
}

impl PartialEq for Literal {
    fn eq(&self, other: &Self) -> bool {
        self.field == other.field && self.value.as_ref() == other.value.as_ref()
    }
}

impl Literal {
    /// A literal that needs no extension metadata.
    pub fn new(value: ArrayRef) -> Self {
        Self {
            field: Field::new("literal", value.data_type().clone(), true),
            value,
        }
    }

    fn to_ipc(&self) -> Result<Vec<u8>> {
        let schema = Arc::new(Schema::new(vec![self.field.clone()]));
        let batch = RecordBatch::try_new_with_options(
            schema.clone(),
            vec![self.value.clone()],
            &RecordBatchOptions::new().with_row_count(Some(self.value.len())),
        )?;
        let mut bytes = Vec::new();
        let mut writer = StreamWriter::try_new(&mut bytes, &schema)?;
        writer.write(&batch)?;
        writer.finish()?;
        drop(writer);
        Ok(bytes)
    }

    fn from_ipc(bytes: &[u8]) -> Result<Self> {
        let batch = StreamReader::try_new(Cursor::new(bytes), None)?
            .next()
            .ok_or_else(|| Error::Corrupt("a literal without a value".to_string()))??;
        if batch.num_columns() != 1 {
            return Err(Error::Corrupt(format!(
                "a literal with {} columns",
                batch.num_columns()
            )));
        }
        Ok(Self {
            field: batch.schema().field(0).clone(),
            value: batch.column(0).clone(),
        })
    }
}

impl Serialize for Literal {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_ipc()
            .map_err(ser::Error::custom)?
            .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Literal {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Self::from_ipc(&Vec::<u8>::deserialize(deserializer)?).map_err(de::Error::custom)
    }
}
