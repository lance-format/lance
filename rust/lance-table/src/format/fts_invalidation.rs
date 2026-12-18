// SPDX-License-Identifier: Apache-2.0
//! Versioned, exact physical-row invalidations for one FTS segment.
//!
//! This codec is experimental. Manifest segment details carry the payload;
//! commits carrying it require the paired FTS row-invalidation feature flag.

use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::Arc;

use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use bytes::Buf;
use lance_core::{Error, Result};
use prost::Message;
use roaring::RoaringBitmap;

use super::IndexMetadata;

const MAGIC: &[u8; 8] = b"LFTSINV1";

// Decode only the invalidation field without coupling lance-table to lance-index.
// Replacement preserves unrelated wire fields, including unknown fields.
#[derive(Clone, PartialEq, Message)]
struct SegmentInvalidationField {
    #[prost(bytes = "vec", optional, tag = "16")]
    row_invalidation: Option<Vec<u8>>,
}

impl IndexMetadata {
    /// Read exact FTS invalidations stored in this segment's manifest details.
    pub fn fts_invalidation(&self) -> Result<FtsInvalidation> {
        let Some(details) = &self.index_details else {
            return Ok(FtsInvalidation::default());
        };
        if !details.type_url.ends_with("InvertedIndexDetails") {
            return Ok(FtsInvalidation::default());
        }
        let field =
            SegmentInvalidationField::decode(details.value.as_slice()).map_err(|error| {
                Error::invalid_input(format!("Invalid FTS segment details: {error}"))
            })?;
        let invalidation = field
            .row_invalidation
            .map(|bytes| FtsInvalidation::decode(&bytes))
            .transpose()
            .map(|value| value.unwrap_or_default())?;
        Ok(invalidation)
    }

    /// Withdraw masks for fragments whose index coverage has been withdrawn.
    pub fn retain_fts_invalidation_coverage(&mut self) -> Result<()> {
        let mut invalidation = self.fts_invalidation()?;
        if invalidation.is_empty() {
            return Ok(());
        }
        let coverage = self.fragment_bitmap.as_ref().ok_or_else(|| {
            Error::invalid_input("FTS invalidation requires known fragment coverage")
        })?;
        invalidation
            .rows
            .retain(|fragment, _| coverage.contains(*fragment));
        self.set_fts_invalidation(&invalidation)
    }

    /// Retain current-address masks on a fragment-reuse table. Its segment
    /// bitmap can still record source provenance until coverage migration.
    pub fn retain_fts_invalidation_live_rows(&mut self, live: &RoaringBitmap) -> Result<()> {
        let mut invalidation = self.fts_invalidation()?;
        if invalidation.is_empty() {
            return Ok(());
        }
        invalidation
            .rows
            .retain(|fragment, _| live.contains(*fragment));
        self.replace_fts_invalidation(&invalidation, false)
    }

    /// Replace the experimental field, preserving all other details bytes.
    ///
    /// This does not enable the feature: the commit path must first enforce its
    /// reader/writer compatibility gate. Unsupported index kinds are rejected.
    pub fn set_fts_invalidation(&mut self, invalidation: &FtsInvalidation) -> Result<()> {
        self.replace_fts_invalidation(invalidation, true)
    }

    /// Replace masks while a Rewrite commit recalculates this segment's
    /// coverage in the same transaction.
    pub fn set_fts_invalidation_after_remap(
        &mut self,
        invalidation: &FtsInvalidation,
    ) -> Result<()> {
        self.replace_fts_invalidation(invalidation, false)
    }

    fn replace_fts_invalidation(
        &mut self,
        invalidation: &FtsInvalidation,
        validate_coverage: bool,
    ) -> Result<()> {
        let details = self.index_details.as_ref().ok_or_else(|| {
            Error::invalid_input("FTS invalidation requires inverted index details")
        })?;
        if !details.type_url.ends_with("InvertedIndexDetails") {
            return Err(Error::invalid_input(
                "FTS invalidation requires an inverted index",
            ));
        }
        if validate_coverage {
            let coverage = self.fragment_bitmap.as_ref().ok_or_else(|| {
                Error::invalid_input("FTS invalidation requires known fragment coverage")
            })?;
            if invalidation
                .rows()
                .keys()
                .any(|fragment| !coverage.contains(*fragment))
            {
                return Err(Error::invalid_input(
                    "FTS invalidation is outside segment fragment coverage",
                ));
            }
        }
        // Validate the existing field before replacing it, rather than repairing
        // malformed metadata by silently discarding it.
        self.fts_invalidation()?;
        let mut input = details.value.as_slice();
        let mut value = Vec::with_capacity(input.len());
        while input.has_remaining() {
            let original = input;
            let (tag, wire_type) = prost::encoding::decode_key(&mut input).map_err(|error| {
                Error::invalid_input(format!("Invalid FTS details key: {error}"))
            })?;
            prost::encoding::skip_field(wire_type, tag, &mut input, Default::default()).map_err(
                |error| Error::invalid_input(format!("Invalid FTS details field: {error}")),
            )?;
            if tag != 16 {
                value.extend_from_slice(&original[..original.len() - input.len()]);
            }
        }
        if !invalidation.is_empty() {
            SegmentInvalidationField {
                row_invalidation: Some(invalidation.encode()?),
            }
            .encode(&mut value)
            .map_err(|error| {
                Error::invalid_input(format!("Cannot encode FTS invalidation: {error}"))
            })?;
        }
        self.index_details = Some(Arc::new(prost_types::Any {
            type_url: details.type_url.clone(),
            value,
        }));
        Ok(())
    }
}

/// Unique physical offsets invalidated within each fragment of one segment.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FtsInvalidation {
    rows: BTreeMap<u32, RoaringBitmap>,
}

impl FtsInvalidation {
    /// Union exact offsets, counting a repeatedly updated row only once.
    pub fn invalidate(&mut self, fragment: u32, offsets: &RoaringBitmap) {
        if !offsets.is_empty() {
            *self.rows.entry(fragment).or_default() |= offsets;
        }
    }

    /// Add one remapped physical row address.
    pub fn invalidate_address(&mut self, address: u64) {
        let fragment = (address >> 32) as u32;
        let offset = address as u32;
        self.rows.entry(fragment).or_default().insert(offset);
    }

    /// Exact offsets by physical fragment id, never a whole-fragment sentinel.
    pub fn rows(&self) -> &BTreeMap<u32, RoaringBitmap> {
        &self.rows
    }

    /// Verify this mask only names in-coverage fragments and in-bounds offsets.
    pub fn validate_addresses(
        &self,
        fragments: &[crate::format::Fragment],
        coverage: Option<&RoaringBitmap>,
    ) -> Result<()> {
        let fragments_by_id = fragments
            .iter()
            .filter_map(|fragment| u32::try_from(fragment.id).ok().map(|id| (id, fragment)))
            .collect::<std::collections::HashMap<_, _>>();
        for (&fragment_id, offsets) in &self.rows {
            let Some(fragment) = fragments_by_id.get(&fragment_id) else {
                return Err(Error::invalid_input(format!(
                    "FTS invalidation refers to missing fragment {fragment_id}"
                )));
            };
            if coverage.is_some_and(|coverage| !coverage.contains(fragment_id)) {
                return Err(Error::invalid_input(format!(
                    "FTS invalidation fragment {fragment_id} is outside segment coverage"
                )));
            }
            if let Some(physical_rows) = fragment.physical_rows
                && offsets
                    .max()
                    .is_some_and(|offset| offset as usize >= physical_rows)
            {
                return Err(Error::invalid_input(format!(
                    "FTS invalidation offset exceeds live rows for fragment {fragment_id}"
                )));
            }
        }
        Ok(())
    }

    /// Number of unique addresses, not number of update operations.
    pub fn len(&self) -> u64 {
        self.rows.values().map(RoaringBitmap::len).sum()
    }

    /// Whether this segment has no invalidated addresses.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Translate exact invalidated addresses through a physical rewrite.
    /// Deleted rows are removed from the mask; addresses absent from the map
    /// remain unchanged.
    pub fn remap(&self, mapping: &lance_core::utils::row_addr_remap::RowAddrRemap) -> Self {
        let mut remapped = Self::default();
        for (&fragment, offsets) in &self.rows {
            for offset in offsets.iter() {
                let address = (u64::from(fragment) << 32) | u64::from(offset);
                match mapping.get(address) {
                    None => remapped.invalidate_address(address),
                    Some(None) => {}
                    Some(Some(address)) => remapped.invalidate_address(address),
                }
            }
        }
        remapped
    }

    /// Encode a versioned payload in deterministic fragment order.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut output = MAGIC.to_vec();
        let count = u32::try_from(self.rows.len())
            .map_err(|_| Error::invalid_input("Too many FTS invalidation fragments"))?;
        output.write_u32::<LittleEndian>(count)?;
        for (&fragment, offsets) in &self.rows {
            let size = u32::try_from(offsets.serialized_size())
                .map_err(|_| Error::invalid_input("FTS offset bitmap exceeds u32 size"))?;
            output.write_u32::<LittleEndian>(fragment)?;
            output.write_u32::<LittleEndian>(size)?;
            offsets.serialize_into(&mut output)?;
        }
        Ok(output)
    }

    /// Reject unknown versions, duplicate fragments, empty bitmaps and trailing bytes.
    ///
    /// Declared lengths are checked against input before allocating or decoding.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let invalid =
            |reason: &str| Error::invalid_input(format!("Invalid FTS invalidation: {reason}"));
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err(invalid("missing header or unsupported version"));
        }
        let mut cursor = Cursor::new(&bytes[8..]);
        let count = cursor.read_u32::<LittleEndian>()? as usize;
        if count > (bytes.len() - 12) / 8 {
            return Err(invalid("fragment count exceeds payload"));
        }
        let mut rows = BTreeMap::new();
        let mut previous_fragment = None;
        for _ in 0..count {
            let fragment = cursor.read_u32::<LittleEndian>()?;
            if previous_fragment.is_some_and(|previous| fragment <= previous) {
                return Err(invalid("fragment ids must be strictly increasing"));
            }
            previous_fragment = Some(fragment);
            let size = cursor.read_u32::<LittleEndian>()? as usize;
            let start = 8 + cursor.position() as usize;
            let end = start
                .checked_add(size)
                .ok_or_else(|| invalid("bitmap size overflow"))?;
            if end > bytes.len() {
                return Err(invalid("truncated bitmap"));
            }
            let mut bitmap_cursor = Cursor::new(&bytes[start..end]);
            let offsets = RoaringBitmap::deserialize_from(&mut bitmap_cursor)?;
            if bitmap_cursor.position() as usize != size || offsets.is_empty() {
                return Err(invalid("empty bitmap or trailing bitmap bytes"));
            }
            rows.insert(fragment, offsets);
            cursor.set_position((end - 8) as u64);
        }
        if 8 + cursor.position() as usize != bytes.len() {
            return Err(invalid("trailing payload bytes"));
        }
        Ok(Self { rows })
    }
}
