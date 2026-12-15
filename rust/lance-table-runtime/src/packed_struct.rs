// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::{HashMap, HashSet};

use lance_core::datatypes::Field;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ChildLayout {
    /// The requested children occupy the same slots throughout the stored tree.
    SameOrder,
    /// A replacement footer uses its own field IDs for the same ordered tree.
    Remapped,
    /// Decoding must retain the old slots before projecting the requested tree.
    Projected,
}

pub fn validate_children(requested: &Field, stored: &Field) -> Result<ChildLayout, String> {
    fn match_by_id(requested: &[Field], stored: &[Field]) -> Result<bool, String> {
        let mut same_order = requested.len() == stored.len();
        let stored_by_id: HashMap<_, _> = stored
            .iter()
            .enumerate()
            .map(|(index, field)| (field.id, (index, field)))
            .collect();
        for (index, child) in requested.iter().enumerate() {
            let &(stored_index, source) = stored_by_id.get(&child.id).ok_or_else(|| {
                format!(
                    "child field ID {} is missing from the stored parent",
                    child.id
                )
            })?;
            if source.logical_type != child.logical_type {
                return Err(format!(
                    "child field ID {} has stored type {} but requested type {}",
                    child.id,
                    source.data_type(),
                    child.data_type()
                ));
            }
            same_order &= index == stored_index;
            same_order &= match_by_id(&child.children, &source.children)?;
        }
        Ok(same_order)
    }

    fn validate_ids(children: &[Field], ids: &mut HashSet<i32>, label: &str) -> Result<(), String> {
        for child in children {
            if !ids.insert(child.id) {
                return Err(format!("duplicate {label} child field ID {}", child.id));
            }
            validate_ids(&child.children, ids, label)?;
        }
        Ok(())
    }

    fn same_named_layout(requested: &[Field], stored: &[Field]) -> bool {
        requested.len() == stored.len()
            && requested.iter().zip(stored).all(|(child, source)| {
                child.name == source.name
                    && child.logical_type == source.logical_type
                    && same_named_layout(&child.children, &source.children)
            })
    }

    if !stored.is_packed_struct() || stored.is_blob() {
        return Err("stored parent is not an ordinary packed struct".into());
    }
    validate_ids(&stored.children, &mut HashSet::from([stored.id]), "stored")?;
    validate_ids(
        &requested.children,
        &mut HashSet::from([requested.id]),
        "requested",
    )?;

    // A replacement can assign its own IDs. Only use ordinal identity for a
    // complete tree with matching names, types, and order, as required by
    // create_data_file. Schema evolution within a dataset keeps child IDs.
    if stored.id != requested.id {
        return if same_named_layout(&requested.children, &stored.children) {
            Ok(ChildLayout::Remapped)
        } else {
            Err("replacement footer does not match the requested packed children".into())
        };
    }
    match match_by_id(&requested.children, &stored.children) {
        Ok(true) => Ok(ChildLayout::SameOrder),
        Ok(false) => Ok(ChildLayout::Projected),
        Err(_) if same_named_layout(&requested.children, &stored.children) => {
            Ok(ChildLayout::Remapped)
        }
        Err(detail) => Err(detail),
    }
}
