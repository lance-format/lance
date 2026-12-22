// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What a staged step resolved from its inputs, kept so two plans can be compared.

use std::collections::HashSet;

use crate::transaction::action::FieldRef;

/// How a staged step uses a field.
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
    /// An update carries its value into the rewritten row.
    Copied,
    Added,
    Altered,
    Dropped,
}

/// The fields one staged step resolved, whether or not a guard names them.
///
/// A step planned twice, on two versions of a table, did the same thing both
/// times if its decisions are equal. A field the transaction added is held by
/// its token, because its id depends on the version planned against.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepDecisions {
    pub fields: HashSet<(FieldRole, FieldRef)>,
    /// The WHERE clause names a column that is neither in the schema nor a
    /// system column whose value cannot change.
    pub has_unresolved_predicate: bool,
}
