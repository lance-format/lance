// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The fragment reuse history as one value, with the rules of its format.
//!
//! [`FragReuseHistory`] holds the records of an FRI entry in serialized order,
//! each with its exact wire bytes, and answers the maintenance questions every
//! writer must answer the same way: which records some index still needs, and
//! what the history keeps once the rest is trimmed. The rules differ by
//! [`HistoryFormat`]; each format implements them in its own module under
//! `impls`, and callers never branch on the format themselves.
//!
//! ```
//! use lance_table::system_index::frag_reuse::history::{
//!     FragReuseHistory, HistoryFormat, RetentionContext,
//! };
//! use lance_table::system_index::frag_reuse::{FragDigest, FragReuseGroup, FragReuseVersion};
//! use roaring::RoaringBitmap;
//!
//! # fn main() -> lance_core::Result<()> {
//! let digest = |id| FragDigest { id, physical_rows: 10, num_deleted_rows: 0 };
//! let version = FragReuseVersion {
//!     dataset_version: 2,
//!     groups: vec![FragReuseGroup {
//!         changed_row_addrs: Vec::new(),
//!         old_frags: vec![digest(0)],
//!         new_frags: vec![digest(1)],
//!     }],
//! };
//! let history = FragReuseHistory::from_legacy_versions(HistoryFormat::Legacy, [&version])?;
//! // No index covers the rewritten fragments, so nothing needs the record.
//! let live = RoaringBitmap::from_iter([1]);
//! let trimmed = history.trim(&RetentionContext::new(&[], &live))?;
//! assert!(trimmed.is_some_and(|history| history.is_empty()));
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::sync::Arc;

use bytes::{Buf, Bytes, BytesMut};
use lance_core::{Error, Result};
use prost::Message;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use roaring::RoaringBitmap;

use super::FragReuseVersion;
use super::impls::{self, FriImpl};
use crate::format::IndexMetadata;
use crate::format::pb::fragment_reuse_index_details as pb;

/// `InlineContent.legacy_versions`.
pub(super) const LEGACY_VERSION_FIELD: u32 = 1;
/// `InlineContent.transitions`.
pub(super) const TRANSITION_FIELD: u32 = 2;
/// `Transition.sources` and `Transition.destinations`.
const TRANSITION_DIGEST_FIELDS: [u32; 2] = [1, 2];
/// `Transition.ordered_compaction` and `Transition.stable_partition`.
const TRANSITION_MAPPING_FIELDS: [u32; 2] = [3, 4];

/// How an FRI entry's records are interpreted and maintained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryFormat {
    /// `index_version` 0 on a table without stable row ids: compaction
    /// versions only, which every released reader and writer understands. A
    /// trim keeps each version some index still needs, and every version
    /// downstream of it.
    Legacy,
    /// `index_version` 0 on a table with stable row ids. A trim removes only
    /// the oldest versions, up to the first one an index still needs, so the
    /// kept versions stay a complete suffix of the history.
    LegacyStableRowIds,
    /// `index_version` 1: compaction versions and tagged transitions. A trim
    /// walks each logical index's translation paths back from the live
    /// fragments it does not cover directly.
    Tagged,
}

impl HistoryFormat {
    /// The format an FRI entry stamped `index_version` is maintained under, on
    /// a table that does or does not use stable row ids. A version this build
    /// does not know is refused with `NotSupported`: only a newer Lance can
    /// maintain it.
    pub fn of(index_version: i32, uses_stable_row_ids: bool) -> Result<Self> {
        match (index_version, uses_stable_row_ids) {
            (0, false) => Ok(Self::Legacy),
            (0, true) => Ok(Self::LegacyStableRowIds),
            (1, _) => Ok(Self::Tagged),
            _ => Err(Error::not_supported(format!(
                "the fragment reuse history is at index_version {index_version}, which this \
                 version of Lance cannot maintain; supported versions are 0 and 1. Upgrade to a \
                 newer version of Lance"
            ))),
        }
    }
}

/// One record of a history, decoded.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Record {
    /// A compaction version (`InlineContent.legacy_versions`).
    LegacyVersion(FragReuseVersion),
    /// A tagged transition (`InlineContent.transitions`) whose fields this
    /// build knows.
    Transition(pb::Transition),
    /// A record this build cannot interpret: an unknown envelope field, or a
    /// transition carrying a field it does not know. It may hold lineage this
    /// build cannot see, so no maintenance decision is made past it; its bytes
    /// are carried forward unchanged.
    Uninterpretable {
        /// The envelope field number the record was stored under.
        field: u32,
    },
}

/// A record together with its exact wire bytes: key, length and payload.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct StoredRecord {
    raw: Bytes,
    record: Record,
}

impl StoredRecord {
    pub(crate) fn record(&self) -> &Record {
        &self.record
    }

    /// The fragments this record rewrites from (`old_frags`, `sources`).
    /// Empty for an uninterpretable record.
    fn sources(&self) -> Vec<u64> {
        match &self.record {
            Record::LegacyVersion(version) => version.old_frag_ids(),
            Record::Transition(transition) => transition.sources.iter().map(|d| d.id).collect(),
            Record::Uninterpretable { .. } => Vec::new(),
        }
    }

    /// The fragments this record rewrites into (`new_frags`, `destinations`).
    /// Empty for an uninterpretable record.
    fn destinations(&self) -> Vec<u64> {
        match &self.record {
            Record::LegacyVersion(version) => version.new_frag_ids(),
            Record::Transition(transition) => {
                transition.destinations.iter().map(|d| d.id).collect()
            }
            Record::Uninterpretable { .. } => Vec::new(),
        }
    }
}

/// The inputs, besides the history, that decide which records some index
/// still needs. All come from one manifest: the one whose indices pin records
/// and whose fragments are live.
pub struct RetentionContext<'a> {
    /// Every index entry of the manifest. System indices, the FRI entry among
    /// them, need nothing.
    pub(crate) indices: &'a [IndexMetadata],
    /// The manifest's fragments.
    pub(crate) live_fragments: &'a RoaringBitmap,
    /// Whether this build can serve a segment. A tagged history counts only
    /// usable segments as covering their fragments directly, since a segment
    /// no query can use answers for nothing. Legacy formats ignore it.
    pub(crate) is_usable: &'a (dyn Fn(&IndexMetadata) -> bool + Send + Sync),
}

impl<'a> RetentionContext<'a> {
    /// A context in which every segment is usable.
    pub fn new(indices: &'a [IndexMetadata], live_fragments: &'a RoaringBitmap) -> Self {
        Self {
            indices,
            live_fragments,
            is_usable: &|_| true,
        }
    }

    /// Count only the segments `is_usable` accepts as covering their
    /// fragments directly.
    pub fn with_usability(
        mut self,
        is_usable: &'a (dyn Fn(&IndexMetadata) -> bool + Send + Sync),
    ) -> Self {
        self.is_usable = is_usable;
        self
    }
}

/// The records of an FRI entry, and the rules of its format.
///
/// Cheap to clone. Every value holds records that decoded under its format;
/// lineage validation (one producer and one consumer per fragment, digest
/// conservation) is [`FragReuseLedger`](super::ledger::FragReuseLedger)'s.
#[derive(Clone)]
pub struct FragReuseHistory(Arc<dyn FriImpl>);

impl fmt::Debug for FragReuseHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FragReuseHistory")
            .field("format", &self.format())
            .field("records", &self.records().len())
            .finish()
    }
}

impl FragReuseHistory {
    /// The history the serialized `InlineContent` `content` holds, under
    /// `format`. Each record keeps its exact bytes. A tagged transition in a
    /// legacy history is refused as corrupt, since released writers never
    /// store one there.
    pub fn decode(format: HistoryFormat, content: Bytes) -> Result<Self> {
        Ok(Self::new(format, split_records(format, content)?))
    }

    /// The history holding `versions`, in the given order, under a legacy
    /// format.
    pub fn from_legacy_versions<'a>(
        format: HistoryFormat,
        versions: impl IntoIterator<Item = &'a FragReuseVersion>,
    ) -> Result<Self> {
        if format == HistoryFormat::Tagged {
            return Err(Error::invalid_input(
                "a tagged fragment reuse history is decoded from its serialized records, not \
                 built from compaction versions",
            ));
        }
        let records = versions
            .into_iter()
            .map(|version| {
                let mut raw = BytesMut::new();
                prost::encoding::message::encode(
                    LEGACY_VERSION_FIELD,
                    &pb::Version::from(version),
                    &mut raw,
                );
                StoredRecord {
                    raw: raw.freeze(),
                    record: Record::LegacyVersion(version.clone()),
                }
            })
            .collect();
        Ok(Self::new(format, records))
    }

    /// Which of `versions` some index of `context` still needs under a legacy
    /// `format`: what [`Self::retention`] decides for the history
    /// [`Self::from_legacy_versions`] builds. The legacy rules read only
    /// lineage, so this borrows the versions instead of copying their row
    /// mappings.
    pub fn legacy_retention(
        format: HistoryFormat,
        versions: &[&FragReuseVersion],
        context: &RetentionContext,
    ) -> Result<Vec<bool>> {
        match format {
            HistoryFormat::Legacy => Ok(impls::legacy::compute_v0_retention(
                versions,
                context.indices,
            )),
            HistoryFormat::LegacyStableRowIds => Ok(impls::legacy_srid::stable_row_id_retention(
                versions,
                context.indices,
            )),
            HistoryFormat::Tagged => Err(Error::invalid_input(
                "a tagged fragment reuse history holds no compaction versions to judge",
            )),
        }
    }

    fn new(format: HistoryFormat, records: Vec<StoredRecord>) -> Self {
        Self(match format {
            HistoryFormat::Legacy => Arc::new(impls::legacy::LegacyHistory::new(records)),
            HistoryFormat::LegacyStableRowIds => {
                Arc::new(impls::legacy_srid::LegacyStableRowIdHistory::new(records))
            }
            HistoryFormat::Tagged => Arc::new(impls::tagged::TaggedHistory::new(records)),
        })
    }

    pub fn format(&self) -> HistoryFormat {
        self.0.format()
    }

    /// The records in serialized order.
    pub(crate) fn records(&self) -> &[StoredRecord] {
        self.0.records()
    }

    pub fn is_empty(&self) -> bool {
        self.records().is_empty()
    }

    /// The serialized `InlineContent`: every record's bytes, in order.
    pub fn content(&self) -> Bytes {
        let records = self.records();
        let mut content = BytesMut::with_capacity(records.iter().map(|r| r.raw.len()).sum());
        for stored in records {
            content.extend_from_slice(&stored.raw);
        }
        content.freeze()
    }

    /// The compaction versions, in serialized order.
    pub fn legacy_versions(&self) -> impl Iterator<Item = &FragReuseVersion> {
        self.records()
            .iter()
            .filter_map(|stored| match &stored.record {
                Record::LegacyVersion(version) => Some(version),
                _ => None,
            })
    }

    /// Every fragment a record rewrites from or into.
    pub fn lineage_fragments(&self) -> RoaringBitmap {
        self.records()
            .iter()
            .flat_map(|stored| stored.sources().into_iter().chain(stored.destinations()))
            .filter_map(|id| u32::try_from(id).ok())
            .collect()
    }

    /// Which records some index of `context` still needs, one verdict per
    /// record in stored order. A record an index needs keeps every record
    /// downstream of it, so the addresses it maps still translate to live
    /// fragments.
    ///
    /// Refused with `NotSupported` when the history holds a record this build
    /// cannot interpret, since that record may carry lineage the decision
    /// would need.
    pub fn retention(&self, context: &RetentionContext) -> Result<Vec<bool>> {
        if let Some(field) = self
            .records()
            .iter()
            .find_map(|stored| match stored.record {
                Record::Uninterpretable { field } => Some(field),
                _ => None,
            })
        {
            return Err(Error::not_supported(format!(
                "the fragment reuse history carries a record this version of Lance cannot \
                 interpret (field {field}), so it cannot decide which records an index still \
                 needs; upgrade to a newer version of Lance to trim it"
            )));
        }
        let retained = self.0.retention(context);
        debug_assert_eq!(retained.len(), self.records().len());
        Ok(retained)
    }

    /// The history without the records no index of `context` needs (see
    /// [`Self::retention`]), or `None` when every record is still needed. The
    /// result may be empty.
    pub fn trim(&self, context: &RetentionContext) -> Result<Option<Self>> {
        let retained = self.retention(context)?;
        if retained.iter().all(|kept| *kept) {
            return Ok(None);
        }
        let records = self
            .records()
            .iter()
            .zip(retained)
            .filter(|(_, kept)| *kept)
            .map(|(stored, _)| stored.clone())
            .collect();
        Ok(Some(Self::new(self.format(), records)))
    }
}

fn corrupt(message: impl Into<String>) -> Error {
    Error::corrupt_file_named("FRI details", message)
}

/// The records of `content`, each with the bytes it was stored as.
fn split_records(format: HistoryFormat, content: Bytes) -> Result<Vec<StoredRecord>> {
    let total = content.len();
    let mut remaining = content.clone();
    let mut records = Vec::new();
    while remaining.has_remaining() {
        let start = total - remaining.remaining();
        let (field, wire_type) = decode_key(&mut remaining).map_err(|e| corrupt(e.to_string()))?;
        let payload = if wire_type == WireType::LengthDelimited {
            let length = decode_varint(&mut remaining).map_err(|e| corrupt(e.to_string()))?;
            if length > remaining.remaining() as u64 {
                return Err(corrupt(format!(
                    "field {field} length {length} exceeds remaining {} bytes",
                    remaining.remaining()
                )));
            }
            Some(remaining.split_to(length as usize))
        } else {
            skip_field(wire_type, field, &mut remaining, DecodeContext::default())
                .map_err(|e| corrupt(e.to_string()))?;
            None
        };
        let raw = content.slice(start..total - remaining.remaining());
        let record = match (field, payload) {
            (LEGACY_VERSION_FIELD, Some(payload)) => Record::LegacyVersion(
                pb::Version::decode(payload)
                    .map_err(|e| corrupt(e.to_string()))?
                    .try_into()?,
            ),
            (TRANSITION_FIELD, Some(_)) if format != HistoryFormat::Tagged => {
                return Err(corrupt("tagged transitions require FRI index_version 1"));
            }
            (TRANSITION_FIELD, Some(payload)) => decode_transition(field, payload)?,
            (LEGACY_VERSION_FIELD | TRANSITION_FIELD, None) => {
                return Err(corrupt(format!("field {field} must be length-delimited")));
            }
            (field, _) => Record::Uninterpretable { field },
        };
        records.push(StoredRecord { raw, record });
    }
    Ok(records)
}

/// A transition with only known fields decodes; one with a field this build
/// does not know might hold a mapping or lineage it cannot see, so it is
/// uninterpretable as a whole.
fn decode_transition(field: u32, payload: Bytes) -> Result<Record> {
    let mut fields = payload.clone();
    while fields.has_remaining() {
        let (tag, wire_type) = decode_key(&mut fields).map_err(|e| corrupt(e.to_string()))?;
        if !TRANSITION_DIGEST_FIELDS.contains(&tag) && !TRANSITION_MAPPING_FIELDS.contains(&tag) {
            return Ok(Record::Uninterpretable { field });
        }
        skip_field(wire_type, tag, &mut fields, DecodeContext::default())
            .map_err(|e| corrupt(e.to_string()))?;
    }
    Ok(Record::Transition(
        pb::Transition::decode(payload).map_err(|e| corrupt(e.to_string()))?,
    ))
}
