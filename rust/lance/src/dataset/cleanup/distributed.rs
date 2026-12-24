// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Composable cleanup for a trusted scheduler and a lossless shuffle.
//!
//! Broadcast the header, dispatch each work item once and drain every scan.
//! Send controls to the coordinator and group facts by [`CleanupRecord::partition`].
//! Broadcast the completed summary, drain each reducer, and materialize its output
//! by stage, including one [`CleanupMergeSummary`] per partition, **before**
//! starting a single fenced finalizer. Discard the attempt on
//! any error. The scheduler must exclude concurrent writers during finalization
//! and preserve the ordered barriers, including across retries. Frames detect
//! corruption and mixed attempts, but do not authenticate untrusted workers.
//!
//! ```
//! # use std::num::NonZeroU32;
//! # use lance::{Dataset, Result, dataset::cleanup::{CleanupPolicy, distributed::*}};
//! # use futures::TryStreamExt;
//! # async fn dispatch(dataset: &Dataset, send: impl Fn(Vec<u8>) -> Result<()>) -> Result<()> {
//! let plan = dataset.cleanup(CleanupPolicy::default())
//!     .plan_distributed(NonZeroU32::new(8).unwrap(), None).await?;
//! let header = plan.header().encode()?;
//! let mut work = plan.work();
//! while let Some(item) = work.try_next().await? {
//!     send(item.encode()?)?;
//! }
//! # Ok(()) }
//! ```

mod execute;
mod merge;
mod plan;
mod scan;
mod wire;

pub use execute::execute_delete_plan;
pub use merge::merge_partition;
pub use scan::scan_partition;

use super::*;
use async_trait::async_trait;
use futures::{
    StreamExt,
    stream::{self, BoxStream},
};
use lance_table::io::commit::ManifestLocation;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU32,
};
use uuid::Uuid;

/// All shards describe the same inventory snapshot. Supply each shard once,
/// including empty shards. Its stream must report the same watermark.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct InventoryLayout {
    /// Number of independently readable shards, numbered from zero.
    pub shards: NonZeroU32,
    /// Latest time through which this inventory is complete.
    pub completion_watermark: DateTime<Utc>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum Mode {
    Listing,
    FastPath,
    Inventory(InventoryLayout),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Owner {
    id: Uuid,
    branch: Option<String>,
    base: String,
    read_version: u64,
    mode: Mode,
    delete_unverified: bool,
    verification_threshold: DateTime<Utc>,
    mem_wal_dir_id: Option<String>,
    mem_wal_blobs_watermark: Option<DateTime<Utc>>,
    mem_wal_skip_blobs_orphan_gc: bool,
}

/// Small, immutable broadcast state. Manifest locations and per-version
/// retention decisions travel separately in [`CleanupWork`].
#[derive(Clone, Debug)]
pub struct CleanupPlanHeader {
    id: Uuid,
    owners: Vec<Owner>,
    options: PlanOptions,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PlanOptions {
    work_count: usize,
    protection: [u8; 32],
    discovery_start: DateTime<Utc>,
    age: Duration,
    partitions: NonZeroU32,
    merge: PayloadMergeConfig,
    concurrency: usize,
    rate: Option<u64>,
    payload_limit: u64,
}

impl CleanupPlanHeader {
    /// Version of the dataset handle used to plan the root sweep.
    pub fn read_version(&self) -> u64 {
        self.owners[0].read_version
    }
    /// Number of independent reduce partitions.
    pub fn partitions(&self) -> NonZeroU32 {
        self.options.partitions
    }

    fn owner(&self, id: Uuid) -> Result<&Owner> {
        self.owners
            .iter()
            .find(|o| o.id == id)
            .ok_or_else(|| Error::invalid_input("Unknown cleanup owner"))
    }

    fn validate_id(&self, id: Uuid) -> Result<()> {
        if self.id != id {
            return Err(Error::invalid_input("Mismatched cleanup plan ID"));
        }
        Ok(())
    }

    fn task<'a>(&self, dataset: TableView<'a>, owner: &Owner) -> Result<CleanupTask<'a>> {
        owner.validate(dataset)?;
        let operation = CleanupOperation::new(
            dataset,
            CleanupPolicy {
                delete_unverified: owner.delete_unverified,
                ..Default::default()
            },
            // The plan already carries each owner's bound.
            None,
        )
        .with_unverified_min_age(self.options.age)
        .with_payload_merge_config(self.options.merge)?
        .with_max_isolated_payload_delete_failures(self.options.payload_limit)
        .fast_path(matches!(owner.mode, Mode::FastPath));
        let mut task = CleanupTask::new(&operation, CleanupAction::DistributedScan)?;
        if matches!(owner.mode, Mode::Inventory(_)) {
            task.inventory = Some(Arc::default());
        }
        task.discovery_start = self.options.discovery_start;
        Ok(task)
    }
}

/// Coordinator state for one attempt. Retain this until all controls arrive.
pub struct DistributedCleanupPlan {
    header: CleanupPlanHeader,
    work: Vec<(Uuid, Scan)>,
    tags: Arc<RetentionTags>,
    error_if_tagged: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Scan {
    Manifest {
        #[serde(with = "wire::location")]
        location: ManifestLocation,
        #[serde(
            serialize_with = "wire::write_expiry",
            deserialize_with = "wire::read_expiry"
        )]
        expiry: Arc<VersionExpiry>,
        survivor: bool,
    },
    Lineage {
        #[serde(with = "wire::path")]
        root: Path,
        #[serde(with = "wire::location")]
        location: ManifestLocation,
        version: u64,
        inspect: bool,
    },
    List(#[serde(with = "wire::path")] Path),
    Inventory(u32),
    Staging,
}

/// An independent unit of inspection. Retrying a scan replaces all of its output.
#[derive(Clone, Debug)]
pub struct CleanupWork {
    plan: Uuid,
    owner: Uuid,
    index: usize,
    scan: Scan,
}
impl CleanupWork {
    /// Supply the corresponding inventory stream only for these tasks. Each
    /// branch consumes the same inventory and applies its own scope check.
    pub fn inventory_shard(&self) -> Option<u32> {
        if let Scan::Inventory(i) = self.scan {
            Some(i)
        } else {
            None
        }
    }
}

/// A shuffle fact or an end-of-scan control carrying all vetoes for one task.
#[derive(Debug, Clone)]
pub struct CleanupRecord {
    plan: Uuid,
    owner: Uuid,
    body: Body,
}
#[derive(Debug, Clone)]
enum Body {
    Complete(Box<Completion>),
    Fact(Fact),
}

#[derive(Debug, Clone)]
struct Fact {
    group: String,
    member: Member,
    flags: u8,
    path: String,
    size: u64,
    modified: Option<DateTime<Utc>>,
}

// Group markers sort before members. A producer can protect every sidecar
// in a directory, while a managed reference protects just one physical key.
#[derive(Debug, Clone, Serialize, Deserialize)]
enum Member {
    Group,
    Sidecars,
    Payload(String),
    File(CleanupFileKind),
    Manifest(ManifestRecord),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ManifestRecord {
    version: u64,
    identity: Option<String>,
}

impl CleanupRecord {
    /// Stable owner, domain and canonical join key. Controls have no key.
    pub fn partition_key(&self) -> Option<&[u8]> {
        match &self.body {
            Body::Complete(_) => None,
            Body::Fact(f) => Some(f.group.as_bytes()),
        }
    }
    /// Destination in this plan's shuffle, or `None` for [`DistributedCleanupPlan::finish_scan`].
    pub fn partition(&self, header: &CleanupPlanHeader) -> Result<Option<u32>> {
        header.validate_id(self.plan)?;
        header.owner(self.owner)?;
        Ok(self.partition_key().map(|key| {
            let hash = Sha256::digest(key);
            u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]) % header.partitions().get()
        }))
    }
}

// Commutative checksums catch missing or replayed facts even when an entire
// scan completed successfully and the shuffle subsequently lost a LIVE key.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct Fingerprint {
    count: u64,
    sum: [u64; 4],
}
impl Fingerprint {
    fn add(&mut self, fact: &Fact) -> Result<()> {
        self.add_bytes(&fact.bytes()?)
    }
    fn add_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let digest = Sha256::digest(bytes);
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| Error::invalid_input("Cleanup record count overflow"))?;
        for (word, bytes) in self.sum.iter_mut().zip(digest.as_chunks::<8>().0) {
            *word = word.wrapping_add(u64::from_le_bytes(*bytes));
        }
        Ok(())
    }
    fn combine(&mut self, other: &Self) -> Result<()> {
        self.count = self
            .count
            .checked_add(other.count)
            .ok_or_else(|| Error::invalid_input("Cleanup record count overflow"))?;
        for (word, value) in self.sum.iter_mut().zip(other.sum) {
            *word = word.wrapping_add(value);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Completion {
    index: usize,
    tagged: Option<u64>,
    safety: Safety,
    partitions: BTreeMap<u32, Fingerprint>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct Safety {
    unresolved: bool,
    skip_fri: bool,
    skip_local: bool,
    skip_descriptors: bool,
    skip_mem_wal_blobs_orphan_gc: bool,
    earliest_retained: Option<DateTime<Utc>>,
    latest_deleted: Option<DateTime<Utc>>,
    // Only local stores prune materialized directories.
    skip_empty_dir_prune: bool,
    data_dirs: BTreeSet<String>,
    index_dirs: BTreeSet<String>,
}

impl Safety {
    // If either directory set cannot travel in a control frame, skip pruning
    // for this owner. File retention still uses the full set of shuffle facts.
    fn retain_dirs(
        &mut self,
        data: impl IntoIterator<Item = String>,
        indices: impl IntoIterator<Item = String>,
    ) {
        fn extend(dirs: &mut BTreeSet<String>, paths: impl IntoIterator<Item = String>) -> bool {
            for path in paths {
                dirs.insert(path);
                if dirs.len() > wire::MAX_ITEMS {
                    return false;
                }
            }
            true
        }
        if self.skip_empty_dir_prune
            || !extend(&mut self.data_dirs, data)
            || !extend(&mut self.index_dirs, indices)
        {
            self.skip_empty_dir_prune = true;
            self.data_dirs.clear();
            self.index_dirs.clear();
        }
    }
}

/// Global scan barriers and owner-specific vetoes, required by every reducer
/// and by the finalizer.
#[derive(Clone, Debug)]
pub struct CleanupScanSummary {
    plan: Uuid,
    owners: BTreeMap<Uuid, Safety>,
    partitions: BTreeMap<u32, Fingerprint>,
}

impl CleanupScanSummary {
    fn validate(&self, header: &CleanupPlanHeader) -> Result<()> {
        header.validate_id(self.plan)?;
        if self.owners.len() != header.owners.len()
            || header
                .owners
                .iter()
                .any(|o| !self.owners.contains_key(&o.id))
            || self
                .partitions
                .keys()
                .any(|p| *p >= header.partitions().get())
        {
            return Err(Error::invalid_input(
                "Invalid cleanup summary owner or partition",
            ));
        }
        Ok(())
    }
}

impl DistributedCleanupPlan {
    /// Broadcast this header once per worker.
    pub fn header(&self) -> &CleanupPlanHeader {
        &self.header
    }
    /// Stream descriptors independently of the broadcast header.
    pub fn work(&self) -> BoxStream<'_, Result<CleanupWork>> {
        stream::iter(self.work.iter().enumerate().map(|(index, (owner, scan))| {
            let mut scan = scan.clone();
            if let Scan::Manifest {
                location, expiry, ..
            } = &mut scan
            {
                *expiry = Arc::new(expiry.for_version(location.version));
            }
            Ok(CleanupWork {
                plan: self.header.id,
                owner: *owner,
                index,
                scan,
            })
        }))
        .boxed()
    }
    /// Accept exactly one completion from every planned scan. A failed or
    /// cancelled scan never emits a completion.
    pub async fn finish_scan(
        &self,
        mut controls: BoxStream<'_, Result<CleanupRecord>>,
    ) -> Result<CleanupScanSummary> {
        let mut summary = CleanupScanSummary {
            plan: self.header.id,
            owners: self
                .header
                .owners
                .iter()
                .map(|o| {
                    (
                        o.id,
                        Safety {
                            skip_mem_wal_blobs_orphan_gc: o.mem_wal_skip_blobs_orphan_gc,
                            ..Default::default()
                        },
                    )
                })
                .collect(),
            partitions: BTreeMap::new(),
        };
        let mut seen = vec![false; self.work.len()];
        let mut tagged = HashSet::new();
        while let Some(record) = controls.try_next().await? {
            self.header.validate_id(record.plan)?;
            let Body::Complete(c) = record.body else {
                return Err(Error::invalid_input("Expected cleanup scan control"));
            };
            if self
                .work
                .get(c.index)
                .is_none_or(|(owner, _)| *owner != record.owner)
                || std::mem::replace(&mut seen[c.index], true)
            {
                return Err(Error::invalid_input(
                    "Duplicate or unknown cleanup work completion",
                ));
            }
            if record.owner == self.header.owners[0].id {
                tagged.extend(c.tagged);
            }
            let s = summary
                .owners
                .get_mut(&record.owner)
                .ok_or_else(|| Error::invalid_input("Missing cleanup owner"))?;
            s.unresolved |= c.safety.unresolved;
            s.skip_local |= c.safety.skip_local;
            s.skip_descriptors |= c.safety.skip_descriptors;
            s.skip_fri |= c.safety.skip_fri;
            s.skip_mem_wal_blobs_orphan_gc |= c.safety.skip_mem_wal_blobs_orphan_gc;
            s.earliest_retained = s
                .earliest_retained
                .into_iter()
                .chain(c.safety.earliest_retained)
                .min();
            s.latest_deleted = s.latest_deleted.max(c.safety.latest_deleted);
            s.skip_empty_dir_prune |= c.safety.skip_empty_dir_prune;
            s.retain_dirs(c.safety.data_dirs, c.safety.index_dirs);
            for (part, digest) in c.partitions {
                summary
                    .partitions
                    .entry(part)
                    .or_default()
                    .combine(&digest)?;
            }
        }
        if seen.contains(&false) {
            return Err(Error::invalid_input("Incomplete cleanup scan"));
        }
        if self.error_if_tagged && !tagged.is_empty() {
            return Err(tagged_old_versions_cleanup_error(
                self.tags.on_branch(self.header.owners[0].branch.as_deref()),
                &tagged,
            ));
        }
        summary.validate(&self.header)?;
        for safety in summary.owners.values() {
            if safety.unresolved {
                telemetry::record_blob_skip();
            }
        }
        Ok(summary)
    }
}

/// All owners must finish each stage before any owner starts the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeleteStage {
    /// Managed payloads and ordinary sidecars.
    Payloads,
    /// Data descriptors, transactions, indices, row maps and staging files.
    DescriptorsAndAux,
    /// Expired manifests and retirement of their commit records.
    Manifests,
}

/// A single typed deletion, including the commit handler's identity when present.
#[derive(Debug, Clone)]
pub struct CleanupDeleteRecord {
    partition: u32,
    plan: Uuid,
    owner: Uuid,
    stage: DeleteStage,
    kind: CleanupFileKind,
    path: String,
    size: u64,
    unverified: bool,
    manifest: Option<ManifestRecord>,
}
impl CleanupDeleteRecord {
    /// Reducer whose receipt covers this deletion.
    pub fn partition(&self) -> u32 {
        self.partition
    }
    /// Barrier at which the record must be consumed.
    pub fn stage(&self) -> DeleteStage {
        self.stage
    }
    /// Object-store path within the owner's store.
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// A reducer emits its receipt only after all its deletions, even for an empty partition.
#[derive(Debug, Clone)]
pub enum CleanupMergeOutput {
    /// Route this record to its delete stage.
    Delete(CleanupDeleteRecord),
    /// Forward the final receipt to the coordinator.
    Complete(CleanupMergeSummary),
}

/// Counts and order-independent SHA-256 fingerprints for the three delete stages.
#[derive(Debug, Clone)]
pub struct CleanupMergeSummary {
    plan: Uuid,
    partition: u32,
    stages: [Fingerprint; 3],
}

impl CleanupMergeSummary {
    /// Partition whose complete output this receipt covers.
    pub fn partition(&self) -> u32 {
        self.partition
    }
}

/// Complete outputs from all reducers, split by stage. Each stream may be unordered.
pub struct CleanupDeleteStreams<'a> {
    /// Exactly one completion per scheduled partition, including empty ones.
    pub receipts: BoxStream<'a, Result<CleanupMergeSummary>>,
    /// All [`DeleteStage::Payloads`] records.
    pub payloads: BoxStream<'a, Result<CleanupDeleteRecord>>,
    /// All [`DeleteStage::DescriptorsAndAux`] records.
    pub descriptors_and_aux: BoxStream<'a, Result<CleanupDeleteRecord>>,
    /// All [`DeleteStage::Manifests`] records.
    pub manifests: BoxStream<'a, Result<CleanupDeleteRecord>>,
}

/// Caller-owned exclusive authority to perform maintenance. Implementations must
/// keep writers and competing finalizers excluded throughout each in-flight request.
#[async_trait]
pub trait CleanupDeleteFence: Send + Sync {
    /// Fail if this attempt has lost authority. Errors terminate execution immediately.
    async fn check(&self) -> Result<()>;
}
