// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Structural encoding for Arrow unions.
//!
//! A union is stored as a non-nullable struct whose first child holds the
//! type id of each row and whose remaining children are the variants, in the
//! union's field order:
//!
//! ```text
//! Union<a: A, b: B>          Struct<type_ids: Int8, a: A, b: B>
//!   type_ids [0, 1, 0]  -->    type_ids [0, 1, 0]
//!                              a        [a0, ., a2]
//!                              b        [., b1, .]
//! ```
//!
//! Every variant is row aligned with the type ids. A sparse union already has
//! this shape. A dense union is scattered into it on write, with null in every
//! row that selects another variant, and gathered back into dense children on
//! read, so its offsets are rebuilt as the running count per variant.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, Int8Array, Int32Array, StructArray, UInt32Array, UnionArray, cast::AsArray,
    types::Int8Type,
};
use arrow_buffer::ScalarBuffer;
use arrow_schema::{DataType, Field as ArrowField, Fields, UnionFields, UnionMode};
use arrow_select::take::take;
use futures::future::BoxFuture;
use lance_core::{Error, Result};

use super::r#struct::{StructStructuralEncoder, StructuralStructDecoder};
use crate::{
    decoder::{
        DecodedArray, DrainLimit, LoadedPageShard, StructuralDecodeArrayTask,
        StructuralFieldDecoder,
    },
    encoder::{EncodeTask, EncodedColumn, FieldEncoder, OutOfLineBuffers},
    repdef::RepDefBuilder,
};

/// Name of the stored struct child that holds the type ids.
pub const UNION_TYPE_IDS_FIELD_NAME: &str = "type_ids";

/// The fields of the struct a union of `fields` is stored as.
///
/// Every variant is nullable in storage: dense unions store null in the rows
/// that select another variant, and a null parent pushes its nulls into the
/// variants of either mode.
pub fn union_storage_fields(fields: &UnionFields) -> Fields {
    std::iter::once(Arc::new(ArrowField::new(
        UNION_TYPE_IDS_FIELD_NAME,
        DataType::Int8,
        false,
    )))
    .chain(
        fields
            .iter()
            .map(|(_, field)| Arc::new(field.as_ref().clone().with_nullable(true))),
    )
    .collect()
}

fn union_to_storage(union: &UnionArray, storage_fields: Fields) -> Result<StructArray> {
    let DataType::Union(union_fields, _) = union.data_type() else {
        return Err(Error::internal(format!(
            "Union encoder received a non-union array of type {}",
            union.data_type()
        )));
    };
    let type_ids = union.type_ids();
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(union_fields.len() + 1);
    columns.push(Arc::new(Int8Array::new(type_ids.clone(), None)));
    match union.offsets() {
        // A sliced sparse union slices its children too, so they are already
        // aligned with the type ids.
        None => columns.extend(
            union_fields
                .iter()
                .map(|(type_id, _)| union.child(type_id).clone()),
        ),
        Some(offsets) => {
            for (type_id, _) in union_fields.iter() {
                let indices = type_ids
                    .iter()
                    .zip(offsets.iter())
                    .map(|(row_type_id, offset)| (*row_type_id == type_id).then_some(*offset))
                    .collect::<Int32Array>();
                columns.push(take(union.child(type_id).as_ref(), &indices, None)?);
            }
        }
    }
    StructArray::try_new(storage_fields, columns, None).map_err(|error| {
        Error::invalid_input(format!(
            "Cannot store union of type {} as a struct: {error}",
            union.data_type()
        ))
    })
}

fn storage_to_union(
    storage: &StructArray,
    fields: &UnionFields,
    mode: UnionMode,
) -> Result<UnionArray> {
    let type_ids = storage
        .column(0)
        .as_primitive_opt::<Int8Type>()
        .ok_or_else(|| {
            Error::invalid_input(format!(
                "Union type ids were decoded as {} instead of Int8",
                storage.column(0).data_type()
            ))
        })?
        .values()
        .clone();
    let variants = &storage.columns()[1..];
    let (offsets, children) = match mode {
        UnionMode::Sparse => (None, variants.to_vec()),
        UnionMode::Dense => {
            // Position of each union field by type id, so every row's variant
            // is found without searching the fields.
            let mut variant_by_type_id = [None; 128];
            for (variant, (type_id, _)) in fields.iter().enumerate() {
                variant_by_type_id[type_id as usize] = Some(variant);
            }
            let mut selected_rows = vec![Vec::<u32>::new(); fields.len()];
            let mut offsets = Vec::with_capacity(type_ids.len());
            for (row, type_id) in type_ids.iter().enumerate() {
                let variant = usize::try_from(*type_id)
                    .ok()
                    .and_then(|type_id| variant_by_type_id.get(type_id).copied().flatten())
                    .ok_or_else(|| {
                        Error::invalid_input(format!(
                            "Union row {row} has type id {type_id}, which is not one of the union's type ids {:?}",
                            fields.iter().map(|(type_id, _)| type_id).collect::<Vec<_>>()
                        ))
                    })?;
                offsets.push(selected_rows[variant].len() as i32);
                selected_rows[variant].push(row as u32);
            }
            let children = variants
                .iter()
                .zip(selected_rows)
                .map(|(variant, rows)| {
                    let rows = UInt32Array::from(rows);
                    Ok(take(variant.as_ref(), &rows, None)?)
                })
                .collect::<Result<Vec<_>>>()?;
            (Some(ScalarBuffer::from(offsets)), children)
        }
    };
    UnionArray::try_new(fields.clone(), type_ids, offsets, children)
        .map_err(|error| Error::invalid_input(format!("Decoded union data is invalid: {error}")))
}

/// A structural encoder for union fields.
///
/// The union is converted to its storage struct (see the module docs) and
/// handed to a struct encoder whose first child encodes the type ids.
pub struct UnionStructuralEncoder {
    storage_fields: Fields,
    inner: StructStructuralEncoder,
}

impl UnionStructuralEncoder {
    /// `children` must start with the type id encoder, followed by one
    /// encoder per union field in field order.
    pub fn new(
        keep_original_array: bool,
        fields: &UnionFields,
        children: Vec<Box<dyn FieldEncoder>>,
    ) -> Self {
        Self {
            storage_fields: union_storage_fields(fields),
            inner: StructStructuralEncoder::new(keep_original_array, children),
        }
    }
}

impl FieldEncoder for UnionStructuralEncoder {
    fn maybe_encode(
        &mut self,
        array: ArrayRef,
        external_buffers: &mut OutOfLineBuffers,
        repdef: RepDefBuilder,
        row_number: u64,
        num_rows: u64,
    ) -> Result<Vec<EncodeTask>> {
        let union = array.as_union_opt().ok_or_else(|| {
            Error::internal(format!(
                "Union encoder received a non-union array of type {}",
                array.data_type()
            ))
        })?;
        let storage = union_to_storage(union, self.storage_fields.clone())?;
        self.inner.maybe_encode(
            Arc::new(storage),
            external_buffers,
            repdef,
            row_number,
            num_rows,
        )
    }

    fn flush(&mut self, external_buffers: &mut OutOfLineBuffers) -> Result<Vec<EncodeTask>> {
        self.inner.flush(external_buffers)
    }

    fn num_columns(&self) -> u32 {
        self.inner.num_columns()
    }

    fn finish(
        &mut self,
        external_buffers: &mut OutOfLineBuffers,
    ) -> BoxFuture<'_, Result<Vec<EncodedColumn>>> {
        self.inner.finish(external_buffers)
    }
}

/// A structural decoder for union fields.
///
/// The scheduler side is a plain struct scheduler over the storage fields,
/// so this decoder decodes the storage struct and rebuilds the union.
#[derive(Debug)]
pub struct StructuralUnionDecoder {
    inner: StructuralStructDecoder,
    fields: UnionFields,
    mode: UnionMode,
    data_type: DataType,
}

impl StructuralUnionDecoder {
    pub fn new(fields: UnionFields, mode: UnionMode, should_validate: bool) -> Result<Self> {
        let inner = StructuralStructDecoder::new(
            union_storage_fields(&fields),
            should_validate,
            false,
            false,
        )?;
        Ok(Self {
            inner,
            data_type: DataType::Union(fields.clone(), mode),
            fields,
            mode,
        })
    }
}

impl StructuralFieldDecoder for StructuralUnionDecoder {
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        self.inner.max_rows_to_drain(num_rows, byte_budget)
    }

    fn accept_page(&mut self, child: LoadedPageShard) -> Result<()> {
        self.inner.accept_page(child)
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>> {
        Ok(Box::new(StructuralUnionDecodeTask {
            storage: self.inner.drain(num_rows)?,
            fields: self.fields.clone(),
            mode: self.mode,
        }))
    }

    fn data_type(&self) -> &DataType {
        &self.data_type
    }

    fn plan_decoded_bytes(&self, rows_remaining: u64) -> Result<[u64; 8]> {
        self.inner.plan_decoded_bytes(rows_remaining)
    }
}

#[derive(Debug)]
struct StructuralUnionDecodeTask {
    storage: Box<dyn StructuralDecodeArrayTask>,
    fields: UnionFields,
    mode: UnionMode,
}

impl StructuralDecodeArrayTask for StructuralUnionDecodeTask {
    fn decode(self: Box<Self>) -> Result<DecodedArray> {
        let DecodedArray {
            array,
            repdef,
            data_size,
        } = self.storage.decode()?;
        let storage = array.as_struct_opt().ok_or_else(|| {
            Error::internal(format!(
                "Union storage was decoded as {} instead of a struct",
                array.data_type()
            ))
        })?;
        let union = storage_to_union(storage, &self.fields, self.mode)?;
        Ok(DecodedArray {
            array: Arc::new(union),
            repdef,
            data_size,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use arrow_array::{
        Array, ArrayRef, Float64Array, Int32Array, ListArray, StringArray, StructArray, UnionArray,
    };
    use arrow_buffer::{OffsetBuffer, ScalarBuffer};
    use arrow_schema::{DataType, Field, Fields, UnionFields, UnionMode};
    use rstest::rstest;

    use crate::testing::{TestCases, TestEncoding, check_round_trip_encoding_of_data};

    const NUM_ROWS: usize = 300;
    // Not contiguous and not in ascending order, so type ids are never
    // confused with child positions.
    const TYPE_IDS: [i8; 3] = [7, 2, 4];

    fn union_fields() -> UnionFields {
        UnionFields::try_new(
            TYPE_IDS,
            [
                Field::new("int", DataType::Int32, true),
                Field::new("str", DataType::Utf8, true),
                Field::new(
                    "point",
                    DataType::Struct(Fields::from(vec![Field::new(
                        "x",
                        DataType::Float64,
                        false,
                    )])),
                    // Dense storage has to make this variant nullable.
                    false,
                ),
            ],
        )
        .unwrap()
    }

    fn variant_values(variant: usize, len: usize) -> ArrayRef {
        match variant {
            0 => Arc::new(Int32Array::from_iter(
                (0..len as i32).map(|i| (i % 5 != 0).then_some(i)),
            )),
            1 => Arc::new(StringArray::from_iter(
                (0..len).map(|i| (i % 7 != 3).then(|| format!("value-{i}"))),
            )),
            2 => Arc::new(StructArray::new(
                Fields::from(vec![Field::new("x", DataType::Float64, false)]),
                vec![Arc::new(Float64Array::from_iter_values(
                    (0..len).map(|i| i as f64 / 2.0),
                ))],
                None,
            )),
            _ => unreachable!(),
        }
    }

    /// A union whose rows cycle through the variants unevenly, so dense
    /// children have different lengths.
    fn make_union(mode: UnionMode, num_rows: usize) -> UnionArray {
        let variants = (0..num_rows)
            .map(|row| [0, 1, 0, 2, 1, 0][row % 6])
            .collect::<Vec<usize>>();
        let type_ids = variants
            .iter()
            .map(|variant| TYPE_IDS[*variant])
            .collect::<ScalarBuffer<i8>>();
        match mode {
            UnionMode::Sparse => {
                let children = (0..TYPE_IDS.len())
                    .map(|variant| variant_values(variant, num_rows))
                    .collect();
                UnionArray::try_new(union_fields(), type_ids, None, children).unwrap()
            }
            UnionMode::Dense => {
                let mut lengths = [0usize; 3];
                let offsets = variants
                    .iter()
                    .map(|variant| {
                        lengths[*variant] += 1;
                        lengths[*variant] as i32 - 1
                    })
                    .collect::<ScalarBuffer<i32>>();
                let children = (0..TYPE_IDS.len())
                    .map(|variant| variant_values(variant, lengths[variant]))
                    .collect();
                UnionArray::try_new(union_fields(), type_ids, Some(offsets), children).unwrap()
            }
        }
    }

    fn union_test_cases() -> TestCases {
        TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_range(0..NUM_ROWS as u64)
            .with_range(17..123)
            .with_indices(vec![0, 3, 5, 150, NUM_ROWS as u64 - 1])
    }

    #[rstest]
    #[case::sparse(UnionMode::Sparse)]
    #[case::dense(UnionMode::Dense)]
    #[test_log::test(tokio::test)]
    async fn test_union_round_trip(#[case] mode: UnionMode) {
        let union: ArrayRef = Arc::new(make_union(mode, NUM_ROWS));
        check_round_trip_encoding_of_data(vec![union], &union_test_cases(), HashMap::new()).await;
    }

    #[rstest]
    #[case::sparse(UnionMode::Sparse)]
    #[case::dense(UnionMode::Dense)]
    #[test_log::test(tokio::test)]
    async fn test_sliced_union_round_trip(#[case] mode: UnionMode) {
        // Slicing a dense union keeps its children whole while slicing a
        // sparse union slices them, so both have to be written from the
        // visible rows only.
        let union = make_union(mode, NUM_ROWS + 40);
        let sliced: ArrayRef = Arc::new(union.slice(25, NUM_ROWS));
        check_round_trip_encoding_of_data(vec![sliced], &union_test_cases(), HashMap::new()).await;
    }

    #[rstest]
    #[case::sparse(UnionMode::Sparse)]
    #[case::dense(UnionMode::Dense)]
    #[test_log::test(tokio::test)]
    async fn test_union_in_nullable_list_round_trip(#[case] mode: UnionMode) {
        let union: ArrayRef = Arc::new(make_union(mode, NUM_ROWS));
        // Lists of 0..=4 items, with every eleventh list null.
        let lengths = (0..).map(|row: usize| row % 5);
        let mut offsets = vec![0i32];
        let mut validity = Vec::new();
        for (row, length) in lengths.enumerate() {
            let end = *offsets.last().unwrap() as usize + length;
            if end > NUM_ROWS {
                break;
            }
            let is_null = row % 11 == 10;
            // A null list must not cover any items.
            offsets.push(if is_null { end - length } else { end } as i32);
            validity.push(!is_null);
        }
        let num_items = *offsets.last().unwrap() as usize;
        let list = ListArray::new(
            // Arrow reports a union row as null when its variant value is.
            Arc::new(Field::new("item", union.data_type().clone(), true)),
            OffsetBuffer::new(ScalarBuffer::from(offsets)),
            union.slice(0, num_items),
            Some(validity.into()),
        );
        let test_cases = TestCases::default()
            .with_encoding(TestEncoding::StructuralSparse)
            .with_range(0..list.len() as u64)
            .with_range(3..40)
            .with_indices(vec![0, 10, 21, list.len() as u64 - 1]);
        check_round_trip_encoding_of_data(vec![Arc::new(list)], &test_cases, HashMap::new()).await;
    }

    #[rstest]
    #[case::sparse(UnionMode::Sparse)]
    #[case::dense(UnionMode::Dense)]
    #[test_log::test(tokio::test)]
    async fn test_union_in_nullable_struct_round_trip(#[case] mode: UnionMode) {
        let union: ArrayRef = Arc::new(make_union(mode, NUM_ROWS));
        let ids: ArrayRef = Arc::new(Int32Array::from_iter_values(0..NUM_ROWS as i32));
        let fields = Fields::from(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("value", union.data_type().clone(), true),
        ]);
        let validity = (0..NUM_ROWS).map(|row| row % 9 != 4).collect::<Vec<_>>();
        let parent = StructArray::new(fields, vec![ids, union], Some(validity.into()));
        check_round_trip_encoding_of_data(
            vec![Arc::new(parent)],
            &union_test_cases(),
            HashMap::new(),
        )
        .await;
    }
}
