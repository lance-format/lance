// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Attempt-local binary frames. The version covers both framing and the
//! typed metadata encoding. There is no compatibility promise across versions.
use super::*;
use lance_table::io::commit::ManifestNamingScheme;
use prost::Message;
use serde::{Deserializer, Serializer, de::DeserializeOwned};

const VERSION: u8 = 4;
// Bound transport allocations independently of the worker's spill budget.
pub(super) const MAX_FRAME_BYTES: usize = 16 << 20;
const MAX_STRING_BYTES: usize = 1 << 20;
const MAX_OWNERS: usize = 4096;
pub(super) const MAX_ITEMS: usize = 65_536;

pub(super) fn validate_layout(
    partitions: NonZeroU32,
    inventory: Option<InventoryLayout>,
) -> Result<()> {
    if partitions.get() as usize > MAX_ITEMS
        || inventory.is_some_and(|i| i.shards.get() as usize > MAX_ITEMS)
    {
        return Err(Error::invalid_input(
            "Too many cleanup partitions or inventory shards",
        ));
    }
    Ok(())
}

// Check variable-length JSON fields before serde allocates the typed maps,
// vectors and sets. The frame limit also bounds escaped string scratch space.
struct Bounded;
impl<'de> Deserialize<'de> for Bounded {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        d.deserialize_any(Self)
    }
}
impl<'de> serde::de::Visitor<'de> for Bounded {
    type Value = Self;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bounded cleanup metadata")
    }
    fn visit_unit<E>(self) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_bool<E>(self, _: bool) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_i64<E>(self, _: i64) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_u64<E>(self, _: u64) -> std::result::Result<Self, E> {
        Ok(self)
    }
    fn visit_str<E: serde::de::Error>(self, value: &str) -> std::result::Result<Self, E> {
        if value.len() > MAX_STRING_BYTES {
            return Err(E::custom("cleanup string too long"));
        }
        Ok(self)
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(
        self,
        mut seq: A,
    ) -> std::result::Result<Self, A::Error> {
        for _ in 0..=MAX_ITEMS {
            if seq.next_element::<Self>()?.is_none() {
                return Ok(self);
            }
        }
        Err(serde::de::Error::custom("too many cleanup items"))
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self, A::Error> {
        for _ in 0..=MAX_ITEMS {
            if map.next_entry::<Self, Self>()?.is_none() {
                return Ok(self);
            }
        }
        Err(serde::de::Error::custom("too many cleanup items"))
    }
}

const DIGEST: usize = 32;
// Version, type, two UUIDs, then the byte count excluding the trailing SHA-256.
const PREFIX: usize = 2 + 2 * 16 + 8;
#[repr(u8)]
enum Kind {
    Header = 1,
    Work,
    Fact,
    Completion,
    Summary,
    Delete,
    Receipt,
}

fn encode(kind: Kind, plan: Uuid, owner: Uuid, value: &impl Serialize) -> Result<Vec<u8>> {
    let body = serde_json::to_vec(value)?;
    validate_bounds(&body)?;
    frame(kind, plan, owner, &body)
}

fn validate_bounds(body: &[u8]) -> Result<()> {
    serde_json::from_slice::<Bounded>(body)
        .map_err(|e| Error::invalid_input(format!("Invalid cleanup frame: {e}")))?;
    Ok(())
}

fn frame(kind: Kind, plan: Uuid, owner: Uuid, body: &[u8]) -> Result<Vec<u8>> {
    let size = PREFIX
        .checked_add(body.len())
        .ok_or_else(|| Error::invalid_input("Cleanup frame length overflow"))?;
    if size > MAX_FRAME_BYTES - DIGEST {
        return Err(Error::invalid_input("Cleanup frame too large"));
    }
    let mut bytes = Vec::with_capacity(size + DIGEST);
    bytes.extend_from_slice(&[VERSION, kind as u8]);
    bytes.extend_from_slice(plan.as_bytes());
    bytes.extend_from_slice(owner.as_bytes());
    bytes.extend_from_slice(&(size as u64).to_le_bytes());
    bytes.extend_from_slice(body);
    bytes.extend_from_slice(&Sha256::digest(&bytes));
    Ok(bytes)
}

fn decode<T: DeserializeOwned>(
    bytes: &[u8],
    kind: Kind,
    header: Option<&CleanupPlanHeader>,
) -> Result<(Uuid, Uuid, T)> {
    let (plan, owner, body) = unframe(bytes, kind, header)?;
    validate_bounds(body)?;
    let value = serde_json::from_slice(body)
        .map_err(|e| Error::invalid_input(format!("Invalid cleanup frame: {e}")))?;
    Ok((plan, owner, value))
}

fn unframe<'a>(
    bytes: &'a [u8],
    kind: Kind,
    header: Option<&CleanupPlanHeader>,
) -> Result<(Uuid, Uuid, &'a [u8])> {
    let invalid = || Error::invalid_input("Invalid cleanup frame length, type or checksum");
    if bytes.first() != Some(&VERSION) {
        return Err(Error::invalid_input("Unsupported cleanup wire version"));
    }
    if !(PREFIX + DIGEST..=MAX_FRAME_BYTES).contains(&bytes.len()) || bytes[1] != kind as u8 {
        return Err(invalid());
    }
    let (data, checksum) = bytes.split_at(bytes.len() - DIGEST);
    if u64::from_le_bytes(data[34..PREFIX].try_into().map_err(|_| invalid())?) != data.len() as u64
        || Sha256::digest(data)[..] != *checksum
    {
        return Err(invalid());
    }
    let plan = Uuid::from_slice(&data[2..18]).map_err(|_| invalid())?;
    let owner = Uuid::from_slice(&data[18..34]).map_err(|_| invalid())?;
    if let Some(header) = header {
        header.validate_id(plan)?;
        header.owner(owner)?;
    }
    Ok((plan, owner, &data[PREFIX..]))
}

pub(super) fn write_expiry<S: Serializer>(
    expiry: &VersionExpiry,
    s: S,
) -> std::result::Result<S::Ok, S::Error> {
    expiry.serialize(s)
}
pub(super) fn read_expiry<'de, D: Deserializer<'de>>(
    d: D,
) -> std::result::Result<Arc<VersionExpiry>, D::Error> {
    VersionExpiry::deserialize(d).map(Arc::new)
}

pub(super) mod path {
    use super::*;
    pub fn serialize<S: Serializer>(path: &Path, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(path.as_ref())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Path, D::Error> {
        Path::parse(String::deserialize(d)?).map_err(serde::de::Error::custom)
    }
}
pub(super) mod location {
    use super::*;
    #[derive(Serialize, Deserialize)]
    struct Location {
        version: u64,
        #[serde(with = "path")]
        path: Path,
        size: Option<u64>,
        v2: bool,
        e_tag: Option<String>,
        identity: Option<String>,
        last_modified: Option<DateTime<Utc>>,
    }
    pub fn serialize<S: Serializer>(
        loc: &ManifestLocation,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        Location {
            version: loc.version,
            path: loc.path.clone(),
            size: loc.size,
            v2: loc.naming_scheme == ManifestNamingScheme::V2,
            e_tag: loc.e_tag.clone(),
            identity: loc.identity.clone(),
            last_modified: loc.last_modified,
        }
        .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<ManifestLocation, D::Error> {
        let loc = Location::deserialize(d)?;
        Ok(ManifestLocation {
            version: loc.version,
            path: loc.path,
            size: loc.size,
            naming_scheme: if loc.v2 {
                ManifestNamingScheme::V2
            } else {
                ManifestNamingScheme::V1
            },
            e_tag: loc.e_tag,
            identity: loc.identity,
            last_modified: loc.last_modified,
        })
    }
}

impl CleanupPlanHeader {
    /// Encode the broadcast header without the manifest inventory.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(
            Kind::Header,
            self.id,
            self.owners[0].id,
            &(&self.owners, &self.options),
        )
    }
    /// Decode and validate the version, framing and owner bindings.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (id, root, (owners, options)) = decode(bytes, Kind::Header, None)?;
        let h = Self {
            id,
            owners,
            options,
        };
        h.validate()?;
        if h.owners[0].id != root {
            return Err(Error::invalid_input("Mismatched cleanup root owner"));
        }
        Ok(h)
    }
    pub(super) fn validate(&self) -> Result<()> {
        let mut owners = HashSet::new();
        if self.id.is_nil()
            || self.owners.is_empty()
            || self.owners.len() > MAX_OWNERS
            || self.options.work_count < self.owners.len()
        {
            return Err(Error::invalid_input("Invalid cleanup header owner count"));
        }
        let age = TimeDelta::from_std(self.options.age)
            .map_err(|_| Error::invalid_input("Invalid cleanup age"))?;
        for o in &self.owners {
            if o.id.is_nil()
                || !owners.insert(o.id)
                || Path::parse(&o.base).is_err()
                || o.read_version == 0
                || is_detached_version(o.read_version)
                || Some(o.verification_threshold)
                    != self.options.discovery_start.checked_sub_signed(age)
                || o.mem_wal_blobs_watermark
                    .is_some_and(|w| w > self.options.discovery_start)
                || (matches!(o.mode, Mode::FastPath) && o.delete_unverified)
            {
                return Err(Error::invalid_input("Invalid cleanup header owner"));
            }
            validate_layout(
                self.partitions(),
                if let Mode::Inventory(i) = o.mode {
                    Some(i)
                } else {
                    None
                },
            )?;
        }
        validate_delete_concurrency(self.options.concurrency)?;
        if let Some(rate) = self.options.rate {
            validate_delete_rate_limit(rate)?;
        }
        self.options.merge.validate()
    }
}
impl CleanupWork {
    /// Encode one independently schedulable descriptor.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(Kind::Work, self.plan, self.owner, &(self.index, &self.scan))
    }
    /// Reject descriptors from a different attempt or owner.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, (index, scan)) = decode(bytes, Kind::Work, Some(header))?;
        let binding = header.owner(owner)?;
        let base = Path::parse(&binding.base)?;
        let valid = match &scan {
            Scan::Inventory(n) => {
                matches!(binding.mode, Mode::Inventory(layout) if *n < layout.shards.get())
            }
            Scan::List(path) => path.prefix_matches(&base) && path != &base,
            Scan::Staging => !matches!(binding.mode, Mode::FastPath),
            Scan::Manifest {
                location,
                expiry,
                survivor,
            } => {
                location.version != 0
                    && location.path.filename().is_some()
                    && expiry.valid_for(location.version, binding.read_version)
                    && (!survivor || expiry.needs_thinning())
            }
            Scan::Lineage {
                root,
                location,
                version,
                ..
            } => {
                *version != 0
                    && location.version != 0
                    && root != &base
                    && location.path.filename().is_some()
            }
        };
        if !valid || index >= header.options.work_count {
            return Err(Error::invalid_input("Invalid cleanup work descriptor"));
        }
        Ok(Self {
            plan,
            owner,
            index,
            scan,
        })
    }
}
// The high-volume shuffle carries keys and sizes as binary fields. Only the
// small typed member tag and control-plane metadata use JSON.
#[derive(prost::Message)]
struct WireFact {
    #[prost(string, tag = "1")]
    group: String,
    #[prost(bytes, tag = "2")]
    member: Vec<u8>,
    #[prost(uint32, tag = "3")]
    flags: u32,
    #[prost(string, tag = "4")]
    path: String,
    #[prost(uint64, tag = "5")]
    size: u64,
    #[prost(message, optional, tag = "6")]
    modified: Option<prost_types::Timestamp>,
}

impl Fact {
    pub(super) fn bytes(&self) -> Result<Vec<u8>> {
        Ok(WireFact {
            group: self.group.clone(),
            member: serde_json::to_vec(&self.member)?,
            flags: self.flags.into(),
            path: self.path.clone(),
            size: self.size,
            modified: self.modified.map(|t| prost_types::Timestamp {
                seconds: t.timestamp(),
                nanos: t.timestamp_subsec_nanos() as i32,
            }),
        }
        .encode_to_vec())
    }
    fn decode(owner: Uuid, bytes: &[u8]) -> Result<Self> {
        let invalid = || Error::invalid_input("Invalid cleanup fact");
        let f = WireFact::decode(bytes).map_err(|_| invalid())?;
        if !f.group.starts_with(&owner.simple().to_string())
            || f.group.contains('\0')
            || f.group.len() <= 33
            || f.group.len() > MAX_STRING_BYTES
            || f.path.len() > MAX_STRING_BYTES
            || serde_json::from_slice::<Bounded>(&f.member).is_err()
            || f.flags == 0
            || f.flags > crate::dataset::cleanup::external_merge::ALL_FLAGS.into()
            || Path::parse(&f.path).is_err()
        {
            return Err(invalid());
        }
        let modified = f
            .modified
            .map(|t| DateTime::from_timestamp(t.seconds, t.nanos as u32).ok_or_else(invalid))
            .transpose()?;
        Ok(Self {
            group: f.group,
            member: serde_json::from_slice(&f.member).map_err(|_| invalid())?,
            flags: f.flags as u8,
            path: f.path,
            size: f.size,
            modified,
        })
    }
}

impl CleanupRecord {
    /// Encode a scan fact or completion.
    pub fn encode(&self) -> Result<Vec<u8>> {
        match &self.body {
            Body::Fact(fact) => frame(Kind::Fact, self.plan, self.owner, &fact.bytes()?),
            Body::Complete(control) => encode(Kind::Completion, self.plan, self.owner, control),
        }
    }
    /// Decode a fact for its expected partition or a control with `None`.
    pub fn decode(
        header: &CleanupPlanHeader,
        partition: Option<u32>,
        bytes: &[u8],
    ) -> Result<Self> {
        let (plan, owner, body) = if partition.is_some() {
            let (plan, owner, value) = unframe(bytes, Kind::Fact, Some(header))?;
            (plan, owner, Body::Fact(Fact::decode(owner, value)?))
        } else {
            let (plan, owner, control) =
                decode::<Box<Completion>>(bytes, Kind::Completion, Some(header))?;
            if control.index >= header.options.work_count
                || control
                    .partitions
                    .keys()
                    .any(|&p| p >= header.partitions().get())
            {
                return Err(Error::invalid_input(
                    "Invalid cleanup completion index or partition",
                ));
            }
            (plan, owner, Body::Complete(control))
        };
        let record = Self { plan, owner, body };
        if record.partition(header)? != partition {
            return Err(Error::invalid_input("Wrong cleanup partition"));
        }
        Ok(record)
    }
}
impl CleanupScanSummary {
    /// Encode all owner vetoes and partition checksums.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(
            Kind::Summary,
            self.plan,
            Uuid::nil(),
            &(&self.owners, &self.partitions),
        )
    }
    /// Validate the attempt and the complete set of owners.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, (owners, partitions)) = decode(bytes, Kind::Summary, None)?;
        let summary = Self {
            plan,
            owners,
            partitions,
        };
        header.validate_id(plan)?;
        if !owner.is_nil() {
            return Err(Error::invalid_input("Unexpected summary owner"));
        }
        summary.validate(header)?;
        Ok(summary)
    }
}
impl CleanupDeleteRecord {
    /// Encode an object deletion or manifest record retirement.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(
            Kind::Delete,
            self.plan,
            self.owner,
            &(
                self.partition,
                self.stage,
                self.kind,
                &self.path,
                self.size,
                self.unverified,
                &self.manifest,
            ),
        )
    }
    /// Validate the plan, owner and delete stage before dispatch.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, (partition, stage, kind, path, size, unverified, manifest)) =
            decode(bytes, Kind::Delete, Some(header))?;
        let record = Self {
            plan,
            owner,
            partition,
            stage,
            kind,
            path,
            size,
            unverified,
            manifest,
        };
        record.validate(header)?;
        Ok(record)
    }
    pub(super) fn validate(&self, header: &CleanupPlanHeader) -> Result<()> {
        header.validate_id(self.plan)?;
        let owner = header.owner(self.owner)?;
        let path = Path::parse(&self.path)?;
        let base = Path::parse(&owner.base)?;
        let payload = self.kind == CleanupFileKind::Data
            && matches!(path.extension(), Some("blob" | "payload"));
        if self.partition >= header.partitions().get()
            || !path.prefix_matches(&base)
            || path == base
            || self.stage == DeleteStage::Payloads && !payload
            || self.stage != DeleteStage::Payloads && payload
            || (self.stage == DeleteStage::Manifests) != self.manifest.is_some()
            || (self.kind == CleanupFileKind::Manifest) != self.manifest.is_some()
            || self
                .manifest
                .as_ref()
                .is_some_and(|m| m.version == 0 || m.version >= owner.read_version)
        {
            return Err(Error::invalid_input("Invalid cleanup delete path or stage"));
        }
        Ok(())
    }
}

impl CleanupMergeSummary {
    /// Encode this partition's completion, including empty stages.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(
            Kind::Receipt,
            self.plan,
            Uuid::nil(),
            &(self.partition, &self.stages),
        )
    }
    /// Validate the attempt, partition and all three stage checksums.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, (partition, stages)) = decode(bytes, Kind::Receipt, None)?;
        if !owner.is_nil() {
            return Err(Error::invalid_input("Unexpected receipt owner"));
        }
        let receipt = Self {
            plan,
            partition,
            stages,
        };
        receipt.validate(header)?;
        Ok(receipt)
    }
    pub(super) fn validate(&self, header: &CleanupPlanHeader) -> Result<()> {
        header.validate_id(self.plan)?;
        if self.partition >= header.partitions().get()
            || self.stages.iter().any(|f| f.count == 0 && f.sum != [0; 4])
        {
            return Err(Error::invalid_input("Invalid cleanup reducer receipt"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lance_testing::datagen::some_batch;

    fn invalid<T: std::fmt::Debug>(result: Result<T>, message: &str) {
        let error = result.unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains(message), "{error}");
    }

    #[tokio::test]
    async fn directory_overflow_disables_pruning_across_workers() -> Result<()> {
        let dataset = Dataset::write(some_batch(), "memory://", None).await?;
        let plan = dataset
            .cleanup(Default::default())
            .plan_distributed(NonZeroU32::MIN, None)
            .await?;
        let header = plan.header();
        let owner = header.owners[0].id;
        let mut controls = Vec::new();
        for index in 0..header.options.work_count {
            let mut control = Completion {
                index,
                ..Default::default()
            };
            if index == 0 {
                control
                    .safety
                    .retain_dirs((0..MAX_ITEMS).map(|i| i.to_string()), []);
                assert_eq!(control.safety.data_dirs.len(), MAX_ITEMS);
            } else {
                control
                    .safety
                    .retain_dirs([index.to_string(), "extra".into()], []);
            }
            let record = CleanupRecord {
                plan: header.id,
                owner,
                body: Body::Complete(Box::new(control)),
            };
            controls.push(CleanupRecord::decode(header, None, &record.encode()?)?);
        }
        let summary = plan
            .finish_scan(stream::iter(controls.into_iter().map(Ok)).boxed())
            .await?;
        let summary = CleanupScanSummary::decode(header, &summary.encode()?)?;
        let safety = &summary.owners[&owner];
        assert!(safety.skip_empty_dir_prune);
        assert!(safety.data_dirs.is_empty());

        let mut worker = Safety::default();
        worker.retain_dirs((0..=MAX_ITEMS).map(|i| i.to_string()), []);
        assert!(worker.skip_empty_dir_prune);
        assert!(worker.data_dirs.is_empty());
        Ok(())
    }

    #[tokio::test]
    async fn checksummed_frames_still_require_valid_bindings_and_limits() -> Result<()> {
        let dataset = Dataset::write(some_batch(), "memory://", None).await?;
        let plan = dataset
            .cleanup(Default::default())
            .plan_distributed(NonZeroU32::MIN, None)
            .await?;
        let h = plan.header();
        let owner = &h.owners[0];
        for n in [0, MAX_OWNERS + 1] {
            let bytes = encode(Kind::Header, h.id, owner.id, &(vec![owner; n], &h.options))?;
            invalid(CleanupPlanHeader::decode(&bytes), "owner count");
        }
        let mut oversized = h.encode()?;
        oversized.resize(MAX_FRAME_BYTES + 1, 0);
        invalid(CleanupPlanHeader::decode(&oversized), "frame length");
        let mut long = owner.clone();
        long.base = "a".repeat(MAX_STRING_BYTES + 1);
        let long = ([long], &h.options);
        let bytes = frame(Kind::Header, h.id, owner.id, &serde_json::to_vec(&long)?)?;
        invalid(CleanupPlanHeader::decode(&bytes), "string too long");
        invalid(
            encode(Kind::Header, h.id, owner.id, &long),
            "string too long",
        );
        let items = vec![0; MAX_ITEMS + 1];
        invalid(
            encode(Kind::Summary, h.id, Uuid::nil(), &items),
            "too many cleanup items",
        );
        let bytes = frame(
            Kind::Summary,
            h.id,
            Uuid::nil(),
            &serde_json::to_vec(&items)?,
        )?;
        invalid(
            CleanupScanSummary::decode(h, &bytes),
            "too many cleanup items",
        );
        let mut work = plan.work().try_next().await?.unwrap();
        work.index = h.options.work_count;
        invalid(CleanupWork::decode(h, &work.encode()?), "work descriptor");
        work.owner = Uuid::nil();
        invalid(
            CleanupWork::decode(h, &work.encode()?),
            "Unknown cleanup owner",
        );
        let receipt = CleanupMergeSummary {
            plan: h.id,
            partition: 1,
            stages: Default::default(),
        };
        invalid(
            CleanupMergeSummary::decode(h, &receipt.encode()?),
            "reducer receipt",
        );
        let mut control = Completion::default();
        control.partitions.insert(1, Fingerprint::default());
        let bytes = encode(Kind::Completion, h.id, owner.id, &control)?;
        invalid(CleanupRecord::decode(h, None, &bytes), "partition");
        Ok(())
    }
}
