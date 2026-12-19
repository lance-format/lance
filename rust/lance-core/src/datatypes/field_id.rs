// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use crate::deepsize::DeepSizeOf;

/// An identifier for a schema field or a reserved system field.
///
/// Nonnegative values identify schema fields. Negative values are reserved for
/// system use, including unassigned fields, tombstones, and hidden row lineage
/// columns. Unknown negative values are preserved so introducing this type does
/// not change how existing readers handle reserved values they do not recognize.
///
/// Wrapping a raw value does not validate it for a particular context. Schema,
/// transaction, data-file, and index APIs remain responsible for accepting only
/// the field ID kinds they support.
///
/// ```
/// use lance_core::FieldId;
///
/// let schema_field = FieldId::from(7);
/// assert!(schema_field.is_schema());
/// assert_eq!(schema_field.get(), 7);
/// assert!(FieldId::TOMBSTONE.is_tombstone());
/// assert!(FieldId::ROW_ID.is_row_lineage());
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, DeepSizeOf)]
#[repr(transparent)]
pub struct FieldId(i32);

impl FieldId {
    /// No field ID has been assigned, or no field is present in contexts that
    /// use the `-1` sentinel.
    pub const UNASSIGNED: Self = Self(-1);
    /// A tombstoned field superseded by a later data file.
    pub const TOMBSTONE: Self = Self(-2);
    /// The hidden `_rowid` column containing a spilled row ID sequence.
    pub const ROW_ID: Self = Self(-3);
    /// The hidden `_row_created_at_version` column containing a spilled sequence.
    pub const ROW_CREATED_AT_VERSION: Self = Self(-4);
    /// The hidden `_row_last_updated_at_version` column containing a spilled sequence.
    pub const ROW_LAST_UPDATED_AT_VERSION: Self = Self(-5);

    /// Returns the raw integer representation used at serialization boundaries.
    pub const fn get(self) -> i32 {
        self.0
    }

    /// Whether this identifies a dataset schema field rather than a reserved ID.
    pub const fn is_schema(self) -> bool {
        self.0 >= 0
    }

    /// Whether this is the tombstone sentinel for an obsolete field.
    pub const fn is_tombstone(self) -> bool {
        self.0 == Self::TOMBSTONE.0
    }

    /// Whether this identifies one of the hidden row lineage columns.
    pub const fn is_row_lineage(self) -> bool {
        matches!(
            self,
            Self::ROW_ID | Self::ROW_CREATED_AT_VERSION | Self::ROW_LAST_UPDATED_AT_VERSION
        )
    }
}

// Python's format_schema and lance-tools rely on Debug printing bare integer IDs.
impl std::fmt::Debug for FieldId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

impl std::fmt::Display for FieldId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl From<i32> for FieldId {
    fn from(id: i32) -> Self {
        Self(id)
    }
}

impl From<FieldId> for i32 {
    fn from(id: FieldId) -> Self {
        id.0
    }
}

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::unassigned(-1, false, false, false)]
    #[case::tombstone(-2, false, true, false)]
    #[case::row_id(-3, false, false, true)]
    #[case::row_created_at_version(-4, false, false, true)]
    #[case::row_last_updated_at_version(-5, false, false, true)]
    #[case::unknown_reserved(-6, false, false, false)]
    #[case::minimum(i32::MIN, false, false, false)]
    #[case::zero(0, true, false, false)]
    #[case::positive(42, true, false, false)]
    #[case::maximum(i32::MAX, true, false, false)]
    fn test_field_id_kinds(
        #[case] raw: i32,
        #[case] is_schema: bool,
        #[case] is_tombstone: bool,
        #[case] is_row_lineage: bool,
    ) {
        let id = FieldId::from(raw);
        assert_eq!(id.is_schema(), is_schema);
        assert_eq!(id.is_tombstone(), is_tombstone);
        assert_eq!(id.is_row_lineage(), is_row_lineage);
    }

    #[test]
    fn test_raw_conversions_and_formatting() {
        for raw in [-5, -1, 0, 42, i32::MIN, i32::MAX] {
            let id = FieldId::from(raw);
            assert_eq!(id.get(), raw);
            assert_eq!(i32::from(id), raw);
            assert_eq!(id.to_string(), raw.to_string());
            assert_eq!(format!("{id:?}"), format!("{raw:?}"));
            assert_eq!(format!("{id:#?}"), format!("{raw:#?}"));
        }
    }

    #[test]
    fn test_reserved_values() {
        assert_eq!(FieldId::UNASSIGNED.get(), -1);
        assert_eq!(FieldId::TOMBSTONE.get(), -2);
        assert_eq!(FieldId::ROW_ID.get(), -3);
        assert_eq!(FieldId::ROW_CREATED_AT_VERSION.get(), -4);
        assert_eq!(FieldId::ROW_LAST_UPDATED_AT_VERSION.get(), -5);
    }

    #[test]
    fn test_order_and_hash() {
        assert!(FieldId::ROW_ID < FieldId::UNASSIGNED);
        assert!(FieldId::UNASSIGNED < FieldId::from(0));
        assert!(FieldId::from(7) < FieldId::from(8));

        let mut first = DefaultHasher::new();
        let mut second = DefaultHasher::new();
        FieldId::from(7).hash(&mut first);
        FieldId::from(7).hash(&mut second);
        assert_eq!(first.finish(), second.finish());
    }
}
