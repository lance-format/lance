// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Which rows need a value for a required field that one side does not have.

use arrow_array::{Array, ArrayRef, GenericListArray, OffsetSizeTrait, cast::AsArray};
use arrow_schema::{DataType, Fields};

use crate::{adjust_child_validity, trim_list};

/// The type of the items if `list` is a list.
fn items_type(list: &DataType) -> Option<&DataType> {
    match list {
        DataType::List(item) | DataType::LargeList(item) | DataType::FixedSizeList(item, _) => {
            Some(item.data_type())
        }
        _ => None,
    }
}

/// The type of the field at `path`, which names it as
/// [`ListMergeCheck`](super::ListMergeCheck) does.
fn type_at<'a>(fields: &'a Fields, path: &[String]) -> Option<&'a DataType> {
    let (column, below) = path.split_first()?;
    let mut data_type = fields.find(column)?.1.data_type();
    for name in below {
        let holder = items_type(data_type).unwrap_or(data_type);
        data_type = match holder {
            DataType::Struct(fields) => fields.find(name)?.1.data_type(),
            // A list of lists adds the name of the item field.
            nested => nested,
        };
    }
    Some(data_type)
}

/// The type of the items of the list at `path`.
pub(super) fn list_items_type<'a>(fields: &'a Fields, path: &[String]) -> Option<&'a DataType> {
    items_type(type_at(fields, path)?)
}

/// The fields of the struct at `path`, or of the struct items of the list there.
pub(super) fn struct_fields<'a>(fields: &'a Fields, path: &[String]) -> Option<&'a Fields> {
    let data_type = type_at(fields, path)?;
    match items_type(data_type).unwrap_or(data_type) {
        DataType::Struct(fields) => Some(fields),
        _ => None,
    }
}

/// Whether a struct in `data_type` has a required field.
pub(super) fn holds_required_field(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| !field.is_nullable() || holds_required_field(field.data_type())),
        _ => items_type(data_type).is_some_and(holds_required_field),
    }
}

/// Whether merging `items` with nulls of type `absent` shows a null in a required
/// field that only `absent` has, as the merge does for a list that is null in every
/// row. That field sits in a struct that both sides have and that is valid in
/// `items`.
fn reveals_required_field(absent: &DataType, items: &ArrayRef) -> bool {
    match (absent, items.data_type()) {
        (DataType::Struct(fields), DataType::Struct(_)) => {
            if items.null_count() == items.len() {
                return false;
            }
            let items = items.as_struct();
            fields
                .iter()
                .any(|field| match items.column_by_name(field.name()) {
                    Some(column) => {
                        let column = adjust_child_validity(column, items.nulls());
                        reveals_required_field(field.data_type(), &column)
                    }
                    None => !field.is_nullable(),
                })
        }
        (DataType::List(absent), DataType::List(_)) => {
            let lists = trim_list::<i32>(items.as_list());
            reveals_required_field(absent.data_type(), lists.values())
        }
        (DataType::LargeList(absent), DataType::LargeList(_)) => {
            let lists = trim_list::<i64>(items.as_list());
            reveals_required_field(absent.data_type(), lists.values())
        }
        (DataType::FixedSizeList(absent, size), DataType::FixedSizeList(_, _)) => {
            let nulls = items.nulls().map(|nulls| nulls.expand(*size as usize));
            let values = items.as_fixed_size_list().values();
            let values = adjust_child_validity(values, nulls.as_ref());
            reveals_required_field(absent.data_type(), &values)
        }
        _ => false,
    }
}

/// The first of `rows` whose list in `lists` cannot be merged with a list that is
/// null in every row and has items of type `absent`.
pub(super) fn first_unfilled_row<T: OffsetSizeTrait>(
    absent: &DataType,
    lists: &GenericListArray<T>,
    rows: &[(usize, usize)],
) -> Option<usize> {
    let fails = |start: usize, end: usize| {
        let lists = trim_list(&lists.slice(start, end - start));
        reveals_required_field(absent, lists.values())
    };
    let &(start, end) = rows.iter().find(|(start, end)| fails(*start, *end))?;
    (start..end).find(|row| fails(*row, row + 1))
}
