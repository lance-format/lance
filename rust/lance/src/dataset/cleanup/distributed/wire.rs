// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Attempt-local binary frames. The version covers both framing and the
//! typed metadata encoding. There is no compatibility promise across versions.
use super::*;
use prost::Message;
use serde::{Deserializer, Serializer, de::DeserializeOwned};

const VERSION: u8 = 1;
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
}

fn encode(kind: Kind, plan: Uuid, owner: Uuid, value: &impl Serialize) -> Result<Vec<u8>> {
    frame(kind, plan, owner, &serde_json::to_vec(value)?)
}

fn frame(kind: Kind, plan: Uuid, owner: Uuid, body: &[u8]) -> Result<Vec<u8>> {
    let size = PREFIX
        .checked_add(body.len())
        .ok_or_else(|| Error::invalid_input("Cleanup frame length overflow"))?;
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
    if bytes.len() < PREFIX + DIGEST || bytes[1] != kind as u8 {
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
        encode(Kind::Header, self.id, self.owners[0].id, self)
    }
    /// Decode and validate the version, framing and owner bindings.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let (id, root, h) = decode::<Self>(bytes, Kind::Header, None)?;
        h.validate_id(id)?;
        let mut owners = HashSet::new();
        if id.is_nil()
            || h.owners.first().map(|o| o.id) != Some(root)
            || h.owners
                .iter()
                .any(|o| o.id.is_nil() || !owners.insert(o.id) || Path::parse(&o.base).is_err())
        {
            return Err(Error::invalid_input("Invalid cleanup header owner"));
        }
        validate_delete_concurrency(h.concurrency)?;
        h.merge.validate()?;
        Ok(h)
    }
}
impl CleanupWork {
    /// Encode one independently schedulable descriptor.
    pub fn encode(&self) -> Result<Vec<u8>> {
        encode(Kind::Work, self.plan, self.owner, self)
    }
    /// Reject descriptors from a different attempt or owner.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, work) = decode::<Self>(bytes, Kind::Work, Some(header))?;
        if work.plan != plan || work.owner != owner {
            return Err(Error::invalid_input(
                "Mismatched cleanup work owner or plan",
            ));
        }
        Ok(work)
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
            || f.flags == 0
            || f.flags > 15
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
            let (plan, owner, control) = decode(bytes, Kind::Completion, Some(header))?;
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
        encode(Kind::Summary, self.plan, Uuid::nil(), self)
    }
    /// Validate the attempt and the complete set of owners.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, summary) = decode::<Self>(bytes, Kind::Summary, None)?;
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
        encode(Kind::Delete, self.plan, self.owner, self)
    }
    /// Validate the plan, owner and delete stage before dispatch.
    pub fn decode(header: &CleanupPlanHeader, bytes: &[u8]) -> Result<Self> {
        let (plan, owner, record) = decode::<Self>(bytes, Kind::Delete, Some(header))?;
        if record.plan != plan || record.owner != owner {
            return Err(Error::invalid_input("Mismatched delete owner or plan"));
        }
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
        if !path.prefix_matches(&base)
            || path == base
            || self.stage == DeleteStage::Payloads && !payload
            || self.stage != DeleteStage::Payloads && payload
            || (self.stage == DeleteStage::Manifests) != self.manifest.is_some()
            || (self.kind == CleanupFileKind::Manifest) != self.manifest.is_some()
            || self.manifest.as_ref().is_some_and(|m| {
                m.version >= owner.read_version || (m.absent && m.identity.is_none())
            })
        {
            return Err(Error::invalid_input("Invalid cleanup delete path or stage"));
        }
        Ok(())
    }
}
