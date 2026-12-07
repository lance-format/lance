// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Protobuf transaction carrier for the manifest write path.
//!
//! [`Transaction`] holds a [`pb::Transaction`] message in memory so commit
//! handlers and the [`crate::io::commit::ManifestWriter`] can pass it without
//! depending on the higher-level transaction builder. A commit path passes it
//! as an `Option` after deciding whether the manifest should include an inline
//! copy; `None` leaves the transaction section empty.
//!
//! The manifest writer serializes the message into wire bytes with
//! `write_protobuf`. Callers can also construct the wrapper directly through
//! [`Transaction::inner`] or `From<pb::Transaction>`, so the wrapper itself does
//! not establish how the message was built or that it was validated.

use crate::format::pb;

#[derive(Clone, Debug, PartialEq)]
pub struct Transaction {
    /// The protobuf message carried to the manifest writer.
    pub inner: pb::Transaction,
}

impl Transaction {
    /// Accessor for testing or internal inspection if needed.
    pub fn as_pb(&self) -> &pb::Transaction {
        &self.inner
    }

    /// Whether this transaction can change the schema, and so can introduce or
    /// worsen an invalid primary key.
    ///
    /// The rest leave the key exactly as they found it, so a table that already
    /// carries an invalid one stays writable through them -- including the
    /// deletes needed to repair it. An unrecognized operation counts as
    /// schema-changing: an unknown write is not a safe one to exempt.
    pub fn may_change_schema(&self) -> bool {
        operation_may_change_schema(&self.inner)
    }
}

/// The same classification for a protobuf that has not been wrapped yet.
///
/// The commit path has to classify the operation before it knows whether the
/// encoded bytes are small enough to inline into the manifest. Reading the
/// disposition off the inline copy instead would tie it to the payload size,
/// so the identical operation would be classified one way under the inline
/// limit and the other way above it.
pub fn operation_may_change_schema(transaction: &pb::Transaction) -> bool {
    use pb::transaction::Operation;
    match transaction.operation.as_ref() {
        Some(Operation::UpdateConfig(update)) => {
            !update.field_metadata_updates.is_empty() || !update.field_metadata.is_empty()
        }
        Some(
            Operation::Append(_)
            | Operation::Delete(_)
            | Operation::CreateIndex(_)
            | Operation::Rewrite(_)
            | Operation::DataReplacement(_)
            | Operation::ReserveFragments(_)
            | Operation::Update(_)
            | Operation::MixedUpdate(_)
            | Operation::UpdateMemWalState(_)
            | Operation::UpdateBases(_)
            | Operation::DataOverlay(_),
        ) => false,
        _ => true,
    }
}

/// Write-boundary conversion: move the protobuf message out without another
/// conversion.
impl From<Transaction> for pb::Transaction {
    fn from(tx: Transaction) -> Self {
        tx.inner
    }
}

impl From<pb::Transaction> for Transaction {
    fn from(pb_tx: pb::Transaction) -> Self {
        Self { inner: pb_tx }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::pb_actions;
    use prost::Message;

    /// The classification that must never depend on payload size. A MemWAL
    /// table's transactions carry mem-table state and routinely outgrow the
    /// inline limit, so an exempt operation has to stay exempt while large --
    /// otherwise the deletes that repair an invalid key are blocked on exactly
    /// the tables most likely to have one.
    #[rstest::rstest]
    #[case::delete(pb::transaction::Operation::Delete(Default::default()))]
    #[case::mixed_update(pb::transaction::Operation::MixedUpdate(Default::default()))]
    fn an_exempt_operation_is_classified_the_same_at_any_size(
        #[case] operation: pb::transaction::Operation,
    ) {
        let small = pb::Transaction {
            operation: Some(operation),
            ..Default::default()
        };
        let mut large = small.clone();
        large.tag = "x".repeat(4 * 1024 * 1024);

        assert!(large.encoded_len() > small.encoded_len() * 100);
        assert!(!operation_may_change_schema(&small));
        assert!(!operation_may_change_schema(&large));
    }

    /// An overlay attaches files to existing fragments and supplies new cell
    /// values; it carries no schema. Omitting it left a legacy nullable-key
    /// dataset unable to commit one, which is the upgrade path this exemption
    /// exists to keep open.
    #[test]
    fn a_data_overlay_is_exempt() {
        let overlay = pb::Transaction {
            operation: Some(pb::transaction::Operation::DataOverlay(
                pb::transaction::DataOverlay::default(),
            )),
            ..Default::default()
        };
        assert!(!operation_may_change_schema(&overlay));
    }

    #[test]
    fn field_metadata_updates_change_schema() {
        let mut update = pb::transaction::UpdateConfig {
            config_updates: Some(pb_actions::UpdateMap::default()),
            ..Default::default()
        };
        let config_only = pb::Transaction {
            operation: Some(pb::transaction::Operation::UpdateConfig(update.clone())),
            ..Default::default()
        };
        assert!(!operation_may_change_schema(&config_only));

        update
            .field_metadata_updates
            .insert(0, pb_actions::UpdateMap::default());
        let field_update = pb::Transaction {
            operation: Some(pb::transaction::Operation::UpdateConfig(update)),
            ..Default::default()
        };
        assert!(operation_may_change_schema(&field_update));
    }

    /// And the converse, so the exemption cannot silently widen to everything.
    #[test]
    fn a_schema_carrying_operation_is_never_exempt() {
        let overwrite = pb::Transaction {
            operation: Some(pb::transaction::Operation::Overwrite(
                pb::transaction::Overwrite::default(),
            )),
            ..Default::default()
        };
        assert!(operation_may_change_schema(&overwrite));

        // An operation this build does not recognise must not be exempt
        // either: an unknown write is not a safe one to skip.
        let unknown = pb::Transaction::default();
        assert!(operation_may_change_schema(&unknown));
    }
}
