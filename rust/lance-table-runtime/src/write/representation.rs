// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Converts caller string and binary columns to the representation a table
//! stores.
//!
//! A table column records one Arrow representation, such as `Utf8`, while
//! callers may hold the same values as `LargeUtf8`, `Utf8View` or a
//! dictionary of either. Writes to an existing table convert those columns to
//! the table's representation before anything else sees them, so the table
//! schema, the existing files and what reads return stay unchanged.
//!
//! List item and map entries names also vary between Arrow producers. Align
//! those single-child fields with the table, including inside nested types;
//! struct members continue to match by name.
//!
//! Only conversions within one family are made: the string types (`Utf8`,
//! `LargeUtf8`, `Utf8View`), the binary types (`Binary`, `LargeBinary`,
//! `BinaryView`), and dictionaries whose values are of the same family. A
//! field whose extension type differs from the table's, or that is a blob, is
//! left as it is, for the schema check to report.
//!
//! The one conversion across families is Arrow JSON text, which a table
//! stores as Lance JSON (JSONB). A write encodes it in its schema adapter, so
//! [`TableRepresentation::try_new`] leaves it alone; a merge joins its source
//! against the table before that, and asks for it with
//! [`TableRepresentation::try_new_with_json`].
//!
//! ```text
//! input                              table
//! Utf8 | LargeUtf8 | Utf8View    --> Utf8 | LargeUtf8
//! Dictionary(_, any of these)    --> Dictionary(K, Utf8 | LargeUtf8)
//! (and the same for Binary, LargeBinary and BinaryView)
//! arrow.json Utf8 | LargeUtf8    --> lance.json LargeBinary   (try_new_with_json)
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::UInt64Type;
use arrow_array::{
    AnyDictionaryArray, Array, ArrayRef, DictionaryArray, FixedSizeListArray, GenericListArray,
    MapArray, OffsetSizeTrait, RecordBatch, RecordBatchOptions, StructArray, UInt64Array,
};
use arrow_buffer::NullBuffer;
use arrow_cast::{CastOptions, cast_with_options};
use arrow_schema::{DataType, Field as ArrowField, FieldRef, Schema as ArrowSchema, SchemaRef};
use arrow_select::take::take;
use futures::StreamExt;
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_arrow::json::{
    ARROW_JSON_EXT_NAME, arrow_json_to_lance_json, convert_json_columns, is_arrow_json_field,
    is_json_field,
};
use lance_arrow::schema::FieldExt;
use lance_core::{Error, Result, datatypes::Schema};
use lance_file::version::ConcreteFileVersion;
use lance_io::stream::{RecordBatchStreamAdapter, SendableRecordBatchStream};

/// Largest number of value bytes an array with 32-bit offsets can address.
const MAX_SMALL_OFFSET_BYTES: usize = i32::MAX as usize;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    String,
    Binary,
}

fn flat_family(data_type: &DataType) -> Option<Family> {
    match data_type {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Some(Family::String),
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => Some(Family::Binary),
        _ => None,
    }
}

fn family(data_type: &DataType) -> Option<Family> {
    match data_type {
        DataType::Dictionary(_, value_type) => flat_family(value_type),
        other => flat_family(other),
    }
}

/// The type with 64-bit offsets that holds the same values as `data_type`.
fn with_large_offsets(data_type: &DataType) -> DataType {
    match data_type {
        DataType::Utf8 => DataType::LargeUtf8,
        DataType::Binary => DataType::LargeBinary,
        other => other.clone(),
    }
}

fn same_extension(input: &ArrowField, table: &ArrowField) -> bool {
    input.extension_type_name() == table.extension_type_name()
        && input.extension_type_metadata() == table.extension_type_metadata()
}

/// The caller's field with the table's string or binary representation, or
/// `None` when nothing in it needs converting.
///
/// Dictionary targets are skipped unless `convert_dictionaries`: a converted
/// batch carries dictionary keys of its own, and Legacy V1 files store the
/// table's dictionary instead, so its keys would decode to other values.
///
/// With `encode_json`, Arrow JSON text becomes the table's Lance JSON field.
fn target_field(
    input: &ArrowField,
    table: &ArrowField,
    convert_dictionaries: bool,
    encode_json: bool,
) -> Option<ArrowField> {
    // Another family and extension, encoded rather than cast; so it comes
    // before the checks that leave such a field to the schema check.
    if encode_json && is_arrow_json_field(input) && is_json_field(table) {
        return Some(arrow_json_to_lance_json(input));
    }
    if input.data_type() == table.data_type() || !same_extension(input, table) || table.is_blob() {
        return None;
    }
    let data_type = match (input.data_type(), table.data_type()) {
        (DataType::Struct(input_children), DataType::Struct(table_children)) => {
            let mut changed = false;
            let children = input_children
                .iter()
                .map(|input_child| {
                    let converted = table_children
                        .iter()
                        .find(|table_child| table_child.name() == input_child.name())
                        .and_then(|table_child| {
                            target_field(
                                input_child,
                                table_child,
                                convert_dictionaries,
                                encode_json,
                            )
                        });
                    changed |= converted.is_some();
                    converted
                        .map(Arc::new)
                        .unwrap_or_else(|| input_child.clone())
                })
                .collect::<Vec<_>>();
            if !changed {
                return None;
            }
            DataType::Struct(children.into())
        }
        (DataType::List(input_item), DataType::List(table_item)) => DataType::List(Arc::new(
            target_container_child(input_item, table_item, convert_dictionaries, encode_json)?,
        )),
        (DataType::LargeList(input_item), DataType::LargeList(table_item)) => {
            DataType::LargeList(Arc::new(target_container_child(
                input_item,
                table_item,
                convert_dictionaries,
                encode_json,
            )?))
        }
        (
            DataType::FixedSizeList(input_item, input_size),
            DataType::FixedSizeList(table_item, table_size),
        ) if input_size == table_size => {
            // Only struct items have their names stored in the table schema.
            let converted = if matches!(table_item.data_type(), DataType::Struct(_)) {
                target_container_child(input_item, table_item, convert_dictionaries, encode_json)
            } else {
                target_field(input_item, table_item, convert_dictionaries, encode_json)
            }?;
            DataType::FixedSizeList(Arc::new(converted), *input_size)
        }
        (DataType::Map(input_entries, sorted), DataType::Map(table_entries, _)) => DataType::Map(
            Arc::new(target_container_child(
                input_entries,
                table_entries,
                convert_dictionaries,
                encode_json,
            )?),
            *sorted,
        ),
        (input_type, table_type)
            if family(input_type).is_some()
                && family(input_type) == family(table_type)
                && !matches!(table_type, DataType::Utf8View | DataType::BinaryView)
                && (convert_dictionaries || !matches!(table_type, DataType::Dictionary(_, _))) =>
        {
            table_type.clone()
        }
        _ => return None,
    };
    Some(input.clone().with_data_type(data_type))
}

/// Lists and maps identify their sole child by position. Keep its input
/// metadata and nullability while adopting the table's name and recursively
/// adapting its representation.
fn target_container_child(
    input: &ArrowField,
    table: &ArrowField,
    convert_dictionaries: bool,
    encode_json: bool,
) -> Option<ArrowField> {
    let converted = target_field(input, table, convert_dictionaries, encode_json);
    if input.name() != table.name() {
        Some(
            converted
                .unwrap_or_else(|| input.clone())
                .with_name(table.name()),
        )
    } else {
        converted
    }
}

/// Converts equivalent Arrow representations and list/map child names in a
/// write to those the existing table stores.
#[derive(Debug, Clone)]
pub struct TableRepresentation {
    schema: SchemaRef,
}

impl TableRepresentation {
    /// Plan the conversion of `input` columns to the representations of
    /// `table`, matching columns by name.
    ///
    /// Returns `None` when no column needs converting. Columns that the table
    /// does not have, or whose types differ in any other way, are left as they
    /// are for the schema check to report. `version` is the file version the
    /// write produces: Legacy V1 files keep the table's dictionaries, so no
    /// column is converted into a dictionary for them.
    pub fn try_new(
        input: &ArrowSchema,
        table: &Schema,
        version: ConcreteFileVersion,
    ) -> Option<Self> {
        Self::plan(input, table, version, false)
    }

    /// Like [`Self::try_new`], and also encodes Arrow JSON text columns as
    /// the table's stored JSON.
    ///
    /// A write encodes them later, in its schema adapter. A merge joins its
    /// source against the table first, and the table side of that join is
    /// read in the stored form; given as text, a JSON key never compared
    /// equal to a stored document.
    pub fn try_new_with_json(
        input: &ArrowSchema,
        table: &Schema,
        version: ConcreteFileVersion,
    ) -> Option<Self> {
        Self::plan(input, table, version, true)
    }

    fn plan(
        input: &ArrowSchema,
        table: &Schema,
        version: ConcreteFileVersion,
        encode_json: bool,
    ) -> Option<Self> {
        let table = ArrowSchema::from(table);
        let convert_dictionaries = version != ConcreteFileVersion::V1;
        let mut changed = false;
        let fields = input
            .fields()
            .iter()
            .map(|input_field| {
                let converted =
                    table
                        .field_with_name(input_field.name())
                        .ok()
                        .and_then(|table_field| {
                            target_field(
                                input_field,
                                table_field,
                                convert_dictionaries,
                                encode_json,
                            )
                        });
                changed |= converted.is_some();
                converted
                    .map(Arc::new)
                    .unwrap_or_else(|| input_field.clone())
            })
            .collect::<Vec<_>>();
        changed.then(|| Self {
            schema: Arc::new(ArrowSchema::new_with_metadata(
                fields,
                input.metadata().clone(),
            )),
        })
    }

    /// The input schema with the table's representations.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Convert one batch of the input.
    ///
    /// Fails, naming the field, when a value does not fit the table's
    /// representation: more value bytes than 32-bit offsets address, or more
    /// distinct values than the dictionary key type addresses.
    pub fn convert_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let columns = batch
            .columns()
            .iter()
            .zip(self.schema.fields())
            .map(|(column, field)| convert_array(column, field, field.name()))
            .collect::<Result<Vec<_>>>()?;
        Ok(RecordBatch::try_new_with_options(
            self.schema.clone(),
            columns,
            &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
        )?)
    }

    /// Convert every batch of `stream`.
    pub fn convert_stream(self, stream: SendableRecordBatchStream) -> SendableRecordBatchStream {
        let schema = self.schema.clone();
        let converted = stream.map(move |batch| batch.and_then(|batch| self.convert_batch(&batch)));
        Box::pin(RecordBatchStreamAdapter::new(schema, converted))
    }
}

fn convert_array(array: &ArrayRef, target: &FieldRef, path: &str) -> Result<ArrayRef> {
    if array.data_type() == target.data_type() {
        return Ok(array.clone());
    }
    // A cast to the stored type would only take the bytes of the text; the
    // documents have to be encoded.
    if is_json_field(target)
        && matches!(
            array.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        )
    {
        return encode_json(array, path);
    }
    let child_path = |child: &ArrowField| format!("{path}.{}", child.name());
    Ok(match target.data_type() {
        DataType::Struct(children) => {
            let array = array.as_struct();
            let columns = array
                .columns()
                .iter()
                .zip(children.iter())
                .map(|(column, child)| convert_array(column, child, &child_path(child)))
                .collect::<Result<Vec<_>>>()?;
            Arc::new(StructArray::try_new(
                children.clone(),
                columns,
                array.nulls().cloned(),
            )?)
        }
        DataType::List(item) => convert_list::<i32>(array, item, &child_path(item))?,
        DataType::LargeList(item) => convert_list::<i64>(array, item, &child_path(item))?,
        DataType::FixedSizeList(item, size) => {
            let array = array.as_fixed_size_list();
            let values = convert_array(array.values(), item, &child_path(item))?;
            Arc::new(FixedSizeListArray::try_new(
                item.clone(),
                *size,
                values,
                array.nulls().cloned(),
            )?)
        }
        DataType::Map(entries, sorted) => {
            let array = array.as_map();
            let values: ArrayRef = Arc::new(array.entries().clone());
            let converted = convert_array(&values, entries, &child_path(entries))?;
            Arc::new(MapArray::try_new(
                entries.clone(),
                array.offsets().clone(),
                converted.as_struct().clone(),
                array.nulls().cloned(),
                *sorted,
            )?)
        }
        target_type => convert_values(array, target_type, path)?,
    })
}

fn convert_list<O: OffsetSizeTrait>(
    array: &ArrayRef,
    item: &FieldRef,
    item_path: &str,
) -> Result<ArrayRef> {
    let array = array.as_list::<O>();
    let values = convert_array(array.values(), item, item_path)?;
    Ok(Arc::new(GenericListArray::<O>::try_new(
        item.clone(),
        array.offsets().clone(),
        values,
        array.nulls().cloned(),
    )?))
}

/// Encode a column of Arrow JSON text as the stored JSON, through the
/// conversion a write uses, so a value that is not valid JSON fails the same
/// way.
fn encode_json(array: &ArrayRef, path: &str) -> Result<ArrayRef> {
    let text =
        ArrowField::new("", array.data_type().clone(), true).with_metadata(HashMap::from([(
            ARROW_EXT_NAME_KEY.to_string(),
            ARROW_JSON_EXT_NAME.to_string(),
        )]));
    let batch = RecordBatch::try_new(Arc::new(ArrowSchema::new(vec![text])), vec![array.clone()])?;
    convert_json_columns(&batch)
        .map(|batch| batch.column(0).clone())
        .map_err(|error| {
            Error::invalid_input(format!(
                "cannot convert field `{path}` to the table's JSON: {error}"
            ))
        })
}

/// Convert a string or binary array, or a dictionary of one, to `target`.
fn convert_values(array: &ArrayRef, target: &DataType, path: &str) -> Result<ArrayRef> {
    let cast = |array: &dyn Array, to: &DataType| {
        // `safe: false` turns values that do not fit into an error instead of
        // nulls.
        let options = CastOptions {
            safe: false,
            ..Default::default()
        };
        cast_with_options(array, to, &options).map_err(|error| {
            Error::invalid_input(format!(
                "cannot convert field `{path}` from {} to the table's {target}: {error}",
                array.data_type()
            ))
        })
    };
    match target {
        // A dictionary holds each distinct value once, so its values can fit
        // 32-bit offsets when the rows would not. Build it with 64-bit offsets
        // and narrow only the values.
        DataType::Dictionary(key_type, value_type) => {
            let wide_type = with_large_offsets(value_type);
            // A values array the table's key type addresses is kept as it is:
            // the keys are cast and each value is converted once. A larger one
            // may hold entries the rows never use, so keep just the referenced
            // ones then.
            let compacted;
            let array = match array.as_any_dictionary_opt() {
                Some(dictionary) if !values_fit(dictionary, key_type) => {
                    compacted = referenced_entries(dictionary)?;
                    &compacted
                }
                _ => array,
            };
            let wide = cast(
                array.as_ref(),
                &DataType::Dictionary(key_type.clone(), Box::new(wide_type.clone())),
            )?;
            if &wide_type == value_type.as_ref() {
                return Ok(wide);
            }
            let dictionary = wide.as_any_dictionary();
            check_small_offsets(dictionary.values().as_ref(), target, path)?;
            let values = cast(dictionary.values().as_ref(), value_type)?;
            Ok(dictionary.with_values(values))
        }
        // Arrow builds view and dictionary conversions with the target's own
        // offsets, which panics on overflow, so go through 64-bit offsets and
        // check the total first.
        _ => {
            let wide_type = with_large_offsets(target);
            if &wide_type != target {
                check_small_offsets(array.as_ref(), target, path)?;
            }
            let wide = cast(array.as_ref(), &wide_type)?;
            cast(wide.as_ref(), target)
        }
    }
}

/// Whether `dictionary`'s values array fits the keys of `key_type`. Keys
/// index the values, and the writer numbers every non-null entry whether rows
/// reference it or not, so a values array the key type cannot address has to
/// be compacted even when the row keys themselves fit.
fn values_fit(dictionary: &dyn AnyDictionaryArray, key_type: &DataType) -> bool {
    let max_key = match key_type {
        DataType::Int8 => i8::MAX as u64,
        DataType::Int16 => i16::MAX as u64,
        DataType::Int32 => i32::MAX as u64,
        DataType::UInt8 => u8::MAX as u64,
        DataType::UInt16 => u16::MAX as u64,
        DataType::UInt32 => u32::MAX as u64,
        _ => u64::MAX,
    };
    dictionary.values().len() as u64 <= max_key.saturating_add(1)
}

/// `dictionary` rebuilt from the values its valid rows reference: equal values
/// share one entry, and an entry holding null becomes a null key. Only the
/// referenced entries are taken, each once, so memory stays proportional to
/// the keys and those values.
fn referenced_entries(dictionary: &dyn AnyDictionaryArray) -> Result<ArrayRef> {
    let nulls = dictionary.keys().logical_nulls();
    let mut slots = HashMap::new();
    let mut referenced = Vec::new();
    let keys = dictionary
        .normalized_keys()
        .iter()
        .enumerate()
        .map(|(row, &key)| {
            if nulls.as_ref().is_some_and(|nulls| nulls.is_null(row)) {
                return None;
            }
            Some(*slots.entry(key).or_insert_with(|| {
                referenced.push(key as u64);
                referenced.len() as u64 - 1
            }))
        })
        .collect::<UInt64Array>();
    let values = take(
        dictionary.values().as_ref(),
        &UInt64Array::from(referenced),
        None,
    )?;
    // Casting the referenced entries to a dictionary interns them: each
    // distinct value is kept once, and a null entry gets a null key.
    let interned = arrow_cast::cast(
        &values,
        &DataType::Dictionary(
            Box::new(DataType::UInt64),
            Box::new(values.data_type().clone()),
        ),
    )?;
    let interned = interned.as_dictionary::<UInt64Type>();
    let keys = take(interned.keys(), &keys, None)?;
    Ok(Arc::new(DictionaryArray::<UInt64Type>::try_new(
        keys.as_primitive::<UInt64Type>().clone(),
        interned.values().clone(),
    )?))
}

fn check_small_offsets(array: &dyn Array, target: &DataType, path: &str) -> Result<()> {
    let bytes = referenced_value_bytes(array);
    if bytes > MAX_SMALL_OFFSET_BYTES {
        return Err(Error::invalid_input(format!(
            "cannot convert field `{path}` from {} to the table's {target}: its {bytes} value \
             bytes exceed the {MAX_SMALL_OFFSET_BYTES} bytes 32-bit offsets address",
            array.data_type()
        )));
    }
    Ok(())
}

/// The number of value bytes the valid rows of a string or binary array, or a
/// dictionary of one, refer to.
fn referenced_value_bytes(array: &dyn Array) -> usize {
    match array.data_type() {
        DataType::Dictionary(_, _) => {
            let dictionary = array.as_any_dictionary();
            // Only an all-null dictionary has no values, and it references no
            // bytes. `normalized_keys` rejects an empty values array.
            if dictionary.values().is_empty() {
                return 0;
            }
            let lengths = value_lengths(dictionary.values().as_ref());
            // The keys of null rows are arbitrary, and may index an empty
            // values array.
            let keys = dictionary.normalized_keys();
            sum_valid(
                dictionary.keys().nulls(),
                keys.into_iter()
                    .map(|key| lengths.get(key).copied().unwrap_or_default()),
            )
        }
        _ => value_lengths(array).into_iter().sum(),
    }
}

/// The length of every row, zero for null rows.
fn value_lengths(array: &dyn Array) -> Vec<usize> {
    fn offset_lengths<O: OffsetSizeTrait>(offsets: &[O]) -> Vec<usize> {
        offsets
            .windows(2)
            .map(|window| (window[1] - window[0]).as_usize())
            .collect()
    }
    let lengths = match array.data_type() {
        DataType::Utf8 => offset_lengths(array.as_string::<i32>().value_offsets()),
        DataType::LargeUtf8 => offset_lengths(array.as_string::<i64>().value_offsets()),
        DataType::Binary => offset_lengths(array.as_binary::<i32>().value_offsets()),
        DataType::LargeBinary => offset_lengths(array.as_binary::<i64>().value_offsets()),
        DataType::Utf8View => view_lengths(array.as_string_view().views()),
        DataType::BinaryView => view_lengths(array.as_binary_view().views()),
        _ => vec![0; array.len()],
    };
    match array.nulls() {
        Some(nulls) => lengths
            .into_iter()
            .zip(nulls.iter())
            .map(|(length, is_valid)| if is_valid { length } else { 0 })
            .collect(),
        None => lengths,
    }
}

fn view_lengths(views: &[u128]) -> Vec<usize> {
    // The low 32 bits of a view hold the value's length.
    views.iter().map(|view| *view as u32 as usize).collect()
}

fn sum_valid(nulls: Option<&NullBuffer>, lengths: impl Iterator<Item = usize>) -> usize {
    match nulls {
        Some(nulls) => lengths
            .zip(nulls.iter())
            .filter_map(|(length, is_valid)| is_valid.then_some(length))
            .sum(),
        None => lengths.sum(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Int32Array, ListArray};
    use arrow_buffer::OffsetBuffer;
    use lance_core::datatypes::SchemaCompareOptions;
    use rstest::rstest;

    #[test]
    fn primitive_fixed_size_list_names_need_no_conversion() {
        let input = ArrowSchema::new(vec![ArrowField::new(
            "vector",
            DataType::FixedSizeList(
                Arc::new(ArrowField::new("element", DataType::Int32, true)),
                2,
            ),
            true,
        )]);
        let table = Schema::try_from(&input).unwrap();
        let DataType::FixedSizeList(item, _) = table.fields[0].data_type() else {
            panic!("expected a fixed-size list");
        };
        assert_eq!(item.name(), "item");
        assert!(TableRepresentation::try_new(&input, &table, ConcreteFileVersion::V2_3).is_none());
        Schema::try_from(&input)
            .unwrap()
            .check_compatible(&table, &SchemaCompareOptions::default())
            .unwrap();
    }

    #[test]
    fn renames_list_item_without_copying_values() {
        let item = Arc::new(
            ArrowField::new("element", DataType::Int32, true).with_metadata(HashMap::from([(
                "source".to_string(),
                "retained".to_string(),
            )])),
        );
        let list = ListArray::new(
            item.clone(),
            OffsetBuffer::new(vec![0, 1, 1, 2].into()),
            Arc::new(Int32Array::from(vec![Some(7), None])),
            Some(NullBuffer::from(vec![true, false, true])),
        )
        .slice(1, 2);
        let input =
            RecordBatch::try_from_iter([("values", Arc::new(list.clone()) as ArrayRef)]).unwrap();
        let table = Schema::try_from(&ArrowSchema::new(vec![ArrowField::new(
            "values",
            DataType::List(Arc::new(ArrowField::new("item", DataType::Int32, true))),
            true,
        )]))
        .unwrap();
        let plan =
            TableRepresentation::try_new(input.schema_ref(), &table, ConcreteFileVersion::V2_3)
                .unwrap();
        let output = plan.convert_batch(&input).unwrap();
        let actual = output["values"].as_list::<i32>();
        assert_eq!(
            actual.data_type(),
            &DataType::List(Arc::new(item.as_ref().clone().with_name("item")))
        );
        assert!(Arc::ptr_eq(actual.values(), list.values()));
        assert_eq!(
            actual.value_offsets().as_ptr(),
            list.value_offsets().as_ptr()
        );
        assert_eq!(actual.nulls(), list.nulls());
        assert_eq!(actual.len(), list.len());
    }

    #[rstest]
    #[case::struct_member("other", DataType::Int32, 1, "unexpected=[values.item.other]")]
    #[case::item_type("value", DataType::Int64, 1, "should have type int32")]
    #[case::list_size("value", DataType::Int32, 2, "fixed_size_list:struct:1")]
    fn container_names_preserve_schema_validation(
        #[case] member_name: &str,
        #[case] member_type: DataType,
        #[case] size: i32,
        #[case] expected_error: &str,
    ) {
        let schema = |item_name, member_name, member_type, size| {
            ArrowSchema::new(vec![ArrowField::new(
                "values",
                DataType::FixedSizeList(
                    Arc::new(ArrowField::new(
                        item_name,
                        DataType::Struct(
                            vec![ArrowField::new(member_name, member_type, true)].into(),
                        ),
                        true,
                    )),
                    size,
                ),
                true,
            )])
        };
        let table = Schema::try_from(&schema("item", "value", DataType::Int32, 1)).unwrap();
        let input = schema("element", member_name, member_type, size);
        let converted = TableRepresentation::try_new(&input, &table, ConcreteFileVersion::V2_3);
        let actual = converted
            .as_ref()
            .map_or(&input, |plan| plan.schema().as_ref());
        let error = Schema::try_from(actual)
            .unwrap()
            .check_compatible(&table, &SchemaCompareOptions::default())
            .unwrap_err();
        assert!(matches!(error, Error::SchemaMismatch { .. }), "{error}");
        assert!(error.to_string().contains(expected_error), "{error}");
    }
}
