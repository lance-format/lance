// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Cloud-independent inventory input for cleanup.

use super::external_merge::{DescriptorQueue, PayloadMerge};
use super::{CleanupFile, CleanupFileKind};
use chrono::{DateTime, TimeDelta, Utc};
use futures::{TryStreamExt, stream::BoxStream};
use lance_core::{Error, Result};
use lance_io::object_store::ObjectStore;
use object_store::path::Path;
use std::sync::Mutex;
use tokio::sync::OnceCell;

// A symlink can leave the table and re-enter it further down the path.
// Check every component from the owning table, including data/ itself.
pub(super) async fn is_local_table_entry(
    store: &ObjectStore,
    base: &Path,
    path: &Path,
) -> Result<bool> {
    let Some(mut expected) = store.canonicalize_local_path(base).await? else {
        return Ok(false);
    };
    let Some(parts) = path.prefix_match(base) else {
        return Ok(false);
    };
    let mut component = base.clone();
    for part in parts {
        expected.push(part.as_ref());
        component.extend([part]);
        if store.canonicalize_local_path(&component).await?.as_ref() != Some(&expected) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// One object in a storage inventory. Use the same path spelling as object store LIST.
#[derive(Clone, Debug)]
pub struct InventoryEntry {
    /// Full object key, including the dataset root.
    pub path: Path,
    /// Object length in bytes.
    pub size: u64,
    /// Modification time reported by storage. Missing timestamps exclude the object.
    pub last_modified: Option<DateTime<Utc>>,
}

/// A snapshot of immutable object keys, with one entry per object.
/// Include the data and payload roots of any branches to clean as well.
/// See [`super::CleanupOperation::with_inventory`].
pub trait InventoryStream: Send {
    /// Latest time through which the inventory is complete.
    fn completion_watermark(&self) -> DateTime<Utc>;
    /// Errors abort the entire cleanup, including cascaded deletes.
    fn into_stream(self: Box<Self>) -> BoxStream<'static, Result<InventoryEntry>>;
}

// Consume once before any branch can delete. Replay the same bounded snapshot
// for explain, cascade previews and execution. Never replay a partial stream.
#[derive(Default)]
pub(super) struct Inventory {
    source: Mutex<Option<Box<dyn InventoryStream>>>,
    entries: OnceCell<Snapshot>,
}

struct Snapshot {
    age: TimeDelta,
    entries: DescriptorQueue,
    spill_bytes: u64,
}

impl std::fmt::Debug for Inventory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inventory").finish_non_exhaustive()
    }
}

impl Inventory {
    pub(super) fn new(source: Box<dyn InventoryStream>) -> Self {
        Self {
            source: Mutex::new(Some(source)),
            ..Default::default()
        }
    }

    pub(super) async fn entries(
        &self,
        age: TimeDelta,
        discovery_start: DateTime<Utc>,
        merge: &mut PayloadMerge,
    ) -> Result<BoxStream<'static, Result<(CleanupFile, Option<DateTime<Utc>>)>>> {
        let mut initialized = false;
        let entries = self
            .entries
            .get_or_try_init(|| async {
                let source = self.source.lock().unwrap().take().ok_or_else(|| {
                    Error::invalid_input("Inventory read previously failed or was cancelled")
                })?;
                let watermark = source.completion_watermark().min(discovery_start);
                let threshold = watermark.checked_sub_signed(age).ok_or_else(|| {
                    Error::invalid_input("Inventory minimum age exceeds timestamp range")
                })?;
                let mut stream = source.into_stream();
                let mut entries = DescriptorQueue::default();
                let start = merge.spill_bytes();
                while let Some(entry) = stream.try_next().await? {
                    let Some(last_modified) = entry
                        .last_modified
                        .filter(|&time| time < threshold && time <= watermark)
                    else {
                        super::telemetry::record_inventory("excluded");
                        continue;
                    };
                    let file = CleanupFile {
                        path: entry.path,
                        size_bytes: entry.size,
                        kind: CleanupFileKind::Data,
                        unverified: false,
                    };
                    if file.path.parts().any(|part| part.as_ref() == "_blobs") {
                        entries
                            .push_with_modified(file, last_modified, merge)
                            .await?;
                    } else {
                        entries.push(file, merge).await?;
                    }
                    super::telemetry::record_inventory("admitted");
                }
                initialized = true;
                Ok::<_, Error>(Snapshot {
                    age,
                    entries,
                    spill_bytes: merge.spill_bytes() - start,
                })
            })
            .await
            .inspect_err(|_| super::telemetry::record_inventory("failed"))?;
        if entries.age != age {
            return Err(Error::invalid_input(
                "Changing the minimum age after reading an inventory requires a new inventory",
            ));
        }
        // Each replay has its own dataset merge. Include the shared snapshot
        // in its cumulative limit, without charging the initializer twice.
        if !initialized {
            merge.charge_replay(entries.spill_bytes)?;
        }
        Ok(entries.entries.clone().stream_with_modified())
    }
}
