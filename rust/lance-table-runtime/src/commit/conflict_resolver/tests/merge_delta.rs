// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! MergeDelta must be judged like Merge by the conflict guards: it can widen
//! the schema (e.g. add a non-nullable column) and therefore invalidates data
//! staged against an earlier schema.

use super::*;
use arrow_schema::{DataType, Field, Schema};

fn rebase(operation: Operation) -> TransactionRebase<'static> {
    TransactionRebase {
        row_history: None,
        transaction: Transaction::new(0, operation, None),
        initial_fragments: HashMap::new(),
        modified_fragment_ids: HashSet::new(),
        affected_rows: None,
        frag_reuse_base: None,
        conflicting_mem_wal_compacted_sstables: Vec::new(),
        current_lineage: None,
        untagged_reuse: None,
        current_live: None,
        current_schema: None,
        read_fragments: None,
        read_schema: None,
        reuse: Default::default(),
        staged_replay: false,
        delete_row_overlap_requires_retry: false,
    }
}

#[test]
fn merge_delta_non_nullable_schema_change_blocks_stale_append() {
    let schema: lance_core::datatypes::Schema = (&Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("required", DataType::Int64, false),
    ]))
        .try_into()
        .unwrap();
    let append = Operation::Append {
        fragments: vec![Fragment {
            files: vec![DataFile::new_legacy_from_fields(
                "append.lance",
                vec![0],
                None,
            )],
            ..Fragment::new(1)
        }],
    };

    // A MergeDelta that adds a non-nullable column invalidates a stale append:
    // the append's fragments would read the new column as null.
    let widening = Operation::MergeDelta {
        fragments: vec![Fragment::new(0)],
        schema: schema.clone(),
        preserves_nullability: false,
    };
    let mut append_rebase = rebase(append.clone());
    let error = append_rebase
        .check_txn(&Transaction::new(0, widening.clone(), None), 1)
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );

    // A MergeDelta that claims to preserve nullability accepts the append when
    // every field the append wrote still exists.
    let preserving = Operation::MergeDelta {
        fragments: vec![Fragment::new(0)],
        schema,
        preserves_nullability: true,
    };
    append_rebase
        .check_txn(&Transaction::new(0, preserving, None), 1)
        .unwrap();

    // In the reverse order a MergeDelta replaces the fragment list and always
    // conflicts with a concurrent append.
    let mut delta_rebase = rebase(widening);
    let error = delta_rebase
        .check_txn(&Transaction::new(0, append, None), 1)
        .unwrap_err();
    assert!(
        matches!(error, Error::RetryableCommitConflict { .. }),
        "{error}"
    );
}

#[test]
fn merge_delta_schema_identity_change_is_refused_for_clustering_allocation() {
    let read_schema: lance_core::datatypes::Schema =
        (&Schema::new(vec![Field::new("id", DataType::Int64, true)]))
            .try_into()
            .unwrap();
    let mut changed_schema = read_schema.clone();
    changed_schema.fields[0].name = "renamed".to_string();
    let changed = Transaction::new(
        0,
        Operation::MergeDelta {
            fragments: vec![],
            schema: changed_schema,
            preserves_nullability: true,
        },
        None,
    );
    let error = refuse_field_identity_change(&read_schema, &changed, 4).unwrap_err();
    assert!(
        matches!(error, Error::IncompatibleTransaction { .. }),
        "{error}"
    );

    // Keeping every read field's identity still rebases.
    let unchanged = Transaction::new(
        0,
        Operation::MergeDelta {
            fragments: vec![],
            schema: read_schema.clone(),
            preserves_nullability: true,
        },
        None,
    );
    refuse_field_identity_change(&read_schema, &unchanged, 4).unwrap();
}
