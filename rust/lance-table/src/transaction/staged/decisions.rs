// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What a staged step resolved from its inputs, kept so two plans can be compared.

use std::collections::{HashMap, HashSet};

use crate::transaction::action::FieldRef;

/// How a staged step uses a column it was given by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldRole {
    /// Appended rows carry a value for it.
    AppendInput,
    /// The WHERE clause reads it.
    Predicate,
    /// A SET clause assigns it.
    SetTarget,
    /// The value of a SET clause reads it.
    SetInput,
    Added,
    Altered,
    Dropped,
}

/// The fields one staged step resolved, whether or not a guard names them.
///
/// A step planned on two versions of a table chose the same fields both times
/// if its decisions are equal. A field the transaction added is held by its
/// token, because its id depends on the version planned against.
///
/// Reading or appending a nested field counts as using its top-level column, so
/// two nested fields that swap names go unnoticed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepDecisions {
    /// The field that each given name resolved to, or `None` if the schema has
    /// no such field. The name keeps two fields that swapped names apart.
    pub named: HashMap<(FieldRole, String), Option<FieldRef>>,
    /// Fields the step uses, recorded without a name: those an update copies,
    /// and every field of a column that is appended, added, or dropped. That
    /// includes the column itself, which is also in `named`.
    pub unnamed: HashSet<FieldRef>,
}
