// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_core::Error;

use crate::format::pb;
use crate::transaction::Transaction;

/// A reader that scans history decodes transactions it may not need, so a
/// malformed one must be an error the reader can skip past, not a panic.
#[test]
fn test_update_with_invalid_compacted_sstable_is_an_error() {
    let message = pb::Transaction {
        operation: Some(pb::transaction::Operation::Update(
            pb::transaction::Update {
                compacted_sstables: vec![pb::CompactedSsTable {
                    shard_id: None,
                    generation: 1,
                }],
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    let error = Transaction::try_from(message).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    assert!(error.to_string().contains("Missing shard_id"), "{error}");
}
