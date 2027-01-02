// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Converts the right side of a merge or update join to the string and binary
//! types the table stores.

use arrow_array::{RecordBatchIterator, RecordBatchReader};
use lance_core::datatypes::Schema;
use lance_file::version::ConcreteFileVersion;
use lance_table_runtime::write::representation::TableRepresentation;

/// Convert the string and binary columns of `reader` to the types in `table`, as an append does.
///
/// Columns are matched by name, except for the join key `right_on`, which takes the type of
/// `left_on`. Columns that differ in any other way are left for the caller to report.
pub(super) fn to_table_representation(
    reader: Box<dyn RecordBatchReader + Send>,
    table: &Schema,
    left_on: &str,
    right_on: &str,
    version: ConcreteFileVersion,
) -> Box<dyn RecordBatchReader + Send> {
    let key = table.fields.iter().find(|field| field.name == left_on);
    let key = key.cloned().map(|mut key| {
        key.name = right_on.to_string();
        key
    });
    let mut table = table.clone();
    table.fields.retain(|field| field.name != right_on);
    table.fields.extend(key);

    let Some(representation) =
        TableRepresentation::try_new(reader.schema().as_ref(), &table, version)
    else {
        return reader;
    };
    let schema = representation.schema().clone();
    Box::new(RecordBatchIterator::new(
        reader.map(move |batch| Ok(representation.convert_batch(&batch?)?)),
        schema,
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::cast::AsArray;
    use arrow_array::{ArrayRef, Int32Array, RecordBatch, StringArray};
    use arrow_cast::cast;
    use arrow_schema::{ArrowError, DataType};
    use lance_core::ROW_ADDR;
    use rstest::rstest;

    use super::*;
    use crate::Dataset;
    use crate::dataset::fragment::FileFragment;
    use crate::dataset::{UpdateJoinOptions, UpdateJoinStrategy};

    fn dictionary(values: DataType) -> DataType {
        DataType::Dictionary(Box::new(DataType::Int8), Box::new(values))
    }

    fn texts(values: &[Option<&str>], data_type: &DataType) -> ArrayRef {
        cast(&StringArray::from(values.to_vec()), data_type).unwrap()
    }

    fn reader(columns: Vec<(&str, ArrayRef)>) -> Box<dyn RecordBatchReader + Send> {
        let batch = RecordBatch::try_from_iter_with_nullable(
            columns.into_iter().map(|(name, array)| (name, array, true)),
        )
        .unwrap();
        let schema = batch.schema();
        Box::new(RecordBatchIterator::new(
            [Ok::<_, ArrowError>(batch)],
            schema,
        ))
    }

    /// Rows a, b, null, c of a key and a value column, both of type `stored`.
    async fn dataset(stored: &DataType) -> Dataset {
        let rows = reader(vec![
            (
                "key",
                texts(&[Some("a"), Some("b"), None, Some("c")], stored),
            ),
            (
                "value",
                texts(&[Some("1"), Some("2"), Some("3"), None], stored),
            ),
        ]);
        Dataset::write(rows, "memory://", None).await.unwrap()
    }

    fn assert_texts(column: &ArrayRef, stored: &DataType, expected: &[Option<&str>]) {
        assert_eq!(column.data_type(), stored);
        let column = cast(column, &DataType::Utf8).unwrap();
        assert_eq!(
            column.as_string::<i32>(),
            &StringArray::from(expected.to_vec())
        );
    }

    #[rstest]
    #[case::large_string(DataType::Utf8, DataType::LargeUtf8)]
    #[case::string(DataType::LargeUtf8, DataType::Utf8)]
    #[case::string_view(DataType::Utf8, DataType::Utf8View)]
    #[case::dictionary(DataType::Utf8, dictionary(DataType::Utf8))]
    #[case::to_dictionary(dictionary(DataType::Utf8), DataType::LargeUtf8)]
    #[case::large_binary(DataType::Binary, DataType::LargeBinary)]
    #[tokio::test]
    async fn test_join_converts_strings_to_stored_type(
        #[case] stored: DataType,
        #[case] supplied: DataType,
        #[values("key", "other")] right_on: &str,
        #[values(UpdateJoinStrategy::Hash, UpdateJoinStrategy::SortMerge)]
        strategy: UpdateJoinStrategy,
    ) {
        let mut dataset = dataset(&stored).await;
        let keys = texts(&[Some("c"), None, Some("a"), Some("x")], &supplied);

        // New columns keep the type they are given.
        let added = texts(&[Some("C"), Some("N"), Some("A"), Some("X")], &supplied);
        let source = || reader(vec![(right_on, keys.clone()), ("added", added.clone())]);
        let mut fragment = dataset.get_fragments().pop().unwrap();
        fragment
            .merge_columns(source(), "key", right_on)
            .await
            .unwrap();
        dataset.merge(source(), "key", right_on).await.unwrap();
        let merged = dataset.scan().try_into_batch().await.unwrap();
        let expected = [Some("A"), None, Some("N"), Some("C")];
        let read_type = match &supplied {
            DataType::Utf8View => &DataType::Utf8,
            other => other,
        };
        assert_texts(&merged["added"], read_type, &expected);

        let source = reader(vec![
            (right_on, keys.clone()),
            (
                "value",
                texts(&[Some("30"), None, Some("10"), Some("0")], &supplied),
            ),
        ]);
        let mut fragment = dataset.get_fragments().pop().unwrap();
        let options = UpdateJoinOptions::default().with_strategy(strategy);
        let updated = fragment
            .update_columns_with_options(source, "key", right_on, options)
            .await
            .unwrap()
            .fragment;
        let updated = FileFragment::new(Arc::new(dataset), updated)
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        assert_texts(
            &updated["value"],
            &stored,
            &[Some("10"), Some("2"), None, Some("30")],
        );
    }

    #[rstest]
    #[case::large_string(DataType::Utf8, DataType::LargeUtf8)]
    #[case::to_dictionary(dictionary(DataType::Utf8), DataType::LargeUtf8)]
    #[tokio::test]
    async fn test_aligned_update_converts_strings_to_stored_type(
        #[case] stored: DataType,
        #[case] supplied: DataType,
    ) {
        let dataset = dataset(&stored).await;
        let mut scan = dataset.scan();
        let addresses = scan.with_row_address().try_into_batch().await.unwrap();
        let values = [Some("5"), None, Some("7"), Some("8")];
        let source = reader(vec![
            (ROW_ADDR, addresses[ROW_ADDR].clone()),
            ("value", texts(&values, &supplied)),
        ]);
        let fragment = dataset.get_fragments().pop().unwrap();
        let updated = fragment
            .update_columns_from_stream(source, None)
            .await
            .unwrap()
            .fragment;
        let updated = FileFragment::new(Arc::new(dataset), updated)
            .scan()
            .try_into_batch()
            .await
            .unwrap();
        assert_texts(&updated["value"], &stored, &values);
    }

    /// Only the representation of strings and binaries is converted.
    #[tokio::test]
    async fn test_join_still_rejects_other_key_types() {
        let mut dataset = dataset(&DataType::Utf8).await;
        for keys in [
            Arc::new(Int32Array::from(vec![1])) as ArrayRef,
            texts(&[Some("a")], &DataType::Binary),
        ] {
            let source = || {
                let numbers = Arc::new(Int32Array::from(vec![1])) as ArrayRef;
                reader(vec![("key", keys.clone()), ("added", numbers)])
            };
            let error = dataset.merge(source(), "key", "key").await.unwrap_err();
            assert!(error.to_string().contains("type mismatch"), "{error}");
        }
    }
}
