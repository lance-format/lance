// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Immutable dataset revision identity for snapshot-bound reads and cursor pagination.

use std::fmt;

use sha2::{Digest, Sha256};

use super::Dataset;

/// An opaque revision identity for a native Lance dataset snapshot.
///
/// Includes the non-reused transaction UUID and manifest timestamp so that
/// dropping and recreating a table at the same URI and numeric version cannot
/// silently match an earlier snapshot.
///
/// The format (`v1:<64 lowercase hex chars>`) matches LanceDB Enterprise's
/// `x-lancedb-query-snapshot` header byte-for-byte.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SnapshotIdentity(String);

impl SnapshotIdentity {
    /// Compute the revision identity for an opened [`Dataset`] snapshot.
    ///
    /// Returns `None` for historical manifests that lack a `<read-version>-<uuid>.txn`
    /// transaction filename with a non-nil UUID or a non-zero commit timestamp.
    pub fn for_dataset(dataset: &Dataset) -> Option<Self> {
        let manifest = dataset.manifest();
        let transaction = manifest.transaction_file.as_deref()?;
        // Native commits name their transaction `<read-version>-<uuid>.txn`.
        // Historical manifests without this non-reused identity cannot safely
        // bind cross-request cursors or deferred row reads.
        let (read_version, uuid) = transaction.strip_suffix(".txn")?.split_once('-')?;
        if read_version.is_empty() || !read_version.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let uuid = uuid::Uuid::parse_str(uuid).ok()?;
        if uuid.is_nil() || manifest.timestamp_nanos == 0 {
            return None;
        }
        let revision = serde_json::to_vec(&(
            "lancedb-query-snapshot-v1",
            dataset.uri(),
            dataset.manifest_location().path.to_string(),
            manifest.version,
            transaction,
            manifest.timestamp_nanos.to_string(),
        ))
        .expect("snapshot identity contains only strings and integers");
        Some(Self(format!("v1:{:x}", Sha256::digest(revision))))
    }

    /// Parse and validate a `v1:<64-lowercase-hex>` snapshot identity string.
    pub fn parse(value: &str) -> Option<Self> {
        value.strip_prefix("v1:").filter(|digest| {
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })?;
        Some(Self(value.to_owned()))
    }

    /// Return the wire representation (`v1:<hex>`).
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for SnapshotIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for SnapshotIdentity {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Int32Array, RecordBatch, RecordBatchIterator};
    use arrow_schema::{DataType, Field, Schema};

    use super::*;
    use crate::dataset::WriteParams;

    fn sample_batch(values: &[i32]) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(values.to_vec()))]).unwrap()
    }

    #[tokio::test]
    async fn snapshot_identity_changes_on_drop_and_recreate_same_version() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::from_secs(
            1_700_000_000,
        ));
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("tbl").to_string_lossy().to_string();

        let batch = sample_batch(&[1, 2, 3]);
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds_a = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        let id_a = ds_a
            .snapshot_identity()
            .expect("native commit has identity");
        assert_eq!(SnapshotIdentity::parse(id_a.as_str()), Some(id_a.clone()));
        assert_eq!(ds_a.version().version, 1);

        std::fs::remove_dir_all(&uri).unwrap();
        let reader = RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema());
        let ds_b = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        let id_b = ds_b
            .snapshot_identity()
            .expect("native commit has identity");
        assert_eq!(ds_b.version().version, 1);
        assert_ne!(id_a, id_b);
    }

    #[tokio::test]
    async fn snapshot_identity_returns_none_when_timestamp_is_zero() {
        mock_instant::thread_local::MockClock::set_system_time(std::time::Duration::ZERO);
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("zero_ts").to_string_lossy().to_string();
        let batch = sample_batch(&[1, 2, 3]);
        let schema = batch.schema();
        let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
        let ds = Dataset::write(reader, &uri, Some(WriteParams::default()))
            .await
            .unwrap();
        assert_eq!(ds.manifest().timestamp_nanos, 0);
        assert!(ds.snapshot_identity().is_none());
    }

    #[test]
    fn parse_validates_strict_format() {
        let valid = format!("v1:{}", "a".repeat(64));
        assert!(SnapshotIdentity::parse(&valid).is_some());
        assert!(SnapshotIdentity::parse(&format!("v1:{}", "A".repeat(64))).is_none());
        assert!(SnapshotIdentity::parse(&format!("v1:{}", "a".repeat(63))).is_none());
        assert!(SnapshotIdentity::parse(&format!("v2:{}", "a".repeat(64))).is_none());
        assert!(SnapshotIdentity::parse("broken").is_none());
    }
}
