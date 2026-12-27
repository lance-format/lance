// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The invariants every [`HistoryFormat`] upholds, run against each format.
//!
//! Every case uses the same lineage: a chain `1 -> 2 -> 3` and an unrelated
//! rewrite `8 -> 9`, with fragments 3 and 9 live. Legacy formats record it as
//! compaction versions, the tagged format as transitions. Where a format's
//! rule decides more than the shared invariant, the case states it.

use bytes::Bytes;
use lance_core::Error;
use prost::Message;
use roaring::RoaringBitmap;
use rstest::rstest;
use uuid::Uuid;

use super::history::{FragReuseHistory, HistoryFormat, Record, RetentionContext};
use super::{FRAG_REUSE_INDEX_NAME, FragDigest, FragReuseGroup, FragReuseVersion};
use crate::format::IndexMetadata;
use crate::format::pb::fragment_reuse_index_details as pb;

/// (dataset version, source, destination) of each rewrite, oldest first.
const REWRITES: [(u64, u64, u64); 3] = [(10, 1, 2), (20, 2, 3), (30, 8, 9)];

fn live() -> RoaringBitmap {
    RoaringBitmap::from_iter([3, 9])
}

fn digest(id: u64) -> FragDigest {
    FragDigest {
        id,
        physical_rows: 4,
        num_deleted_rows: 0,
    }
}

fn version(dataset_version: u64, source: u64, destination: u64) -> FragReuseVersion {
    FragReuseVersion {
        dataset_version,
        groups: vec![FragReuseGroup {
            changed_row_addrs: Vec::new(),
            old_frags: vec![digest(source)],
            new_frags: vec![digest(destination)],
        }],
    }
}

fn transition(source: u64, destination: u64) -> pb::Transition {
    pb::Transition {
        sources: vec![(&digest(source)).into()],
        destinations: vec![(&digest(destination)).into()],
        mapping: Some(pb::transition::Mapping::StablePartition(
            pb::StablePartition {
                map_id: Uuid::new_v4().to_string(),
                map_size_bytes: 1,
                base_id: None,
            },
        )),
    }
}

/// The serialized `InlineContent` recording [`REWRITES`] in `format`.
fn content(format: HistoryFormat) -> Vec<u8> {
    match format {
        HistoryFormat::Tagged => pb::InlineContent {
            legacy_versions: Vec::new(),
            transitions: REWRITES
                .iter()
                .map(|&(_, source, destination)| transition(source, destination))
                .collect(),
        },
        HistoryFormat::Legacy | HistoryFormat::LegacyStableRowIds => pb::InlineContent {
            legacy_versions: REWRITES
                .iter()
                .map(|&(stamp, source, destination)| (&version(stamp, source, destination)).into())
                .collect(),
            transitions: Vec::new(),
        },
    }
    .encode_to_vec()
}

fn history(format: HistoryFormat) -> FragReuseHistory {
    FragReuseHistory::decode(format, Bytes::from(content(format))).unwrap()
}

fn segment(name: &str, dataset_version: u64, fragments: &[u32]) -> IndexMetadata {
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_string(),
        fields: vec![0],
        covering_fields: Vec::new(),
        dataset_version,
        fragment_bitmap: Some(fragments.iter().copied().collect()),
        index_details: None,
        index_version: 0,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: Default::default(),
        local_fragment_aliases: Default::default(),
        minor_version: 0,
        column_group_id: None,
        content_digest: None,
    }
}

fn retention(history: &FragReuseHistory, indices: &[IndexMetadata]) -> Vec<bool> {
    let live = live();
    history
        .retention(&RetentionContext::new(indices, &live))
        .unwrap()
}

/// Field 9, length-delimited, holding `"later"`. No released writer stores it.
fn with_unknown_record(mut content: Vec<u8>) -> Vec<u8> {
    prost::encoding::encode_key(9, prost::encoding::WireType::LengthDelimited, &mut content);
    prost::encoding::encode_varint(5, &mut content);
    content.extend_from_slice(b"later");
    content
}

#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
#[case::tagged(HistoryFormat::Tagged)]
fn decoding_keeps_every_record_byte_for_byte(#[case] format: HistoryFormat) {
    let content = with_unknown_record(content(format));
    let history = FragReuseHistory::decode(format, Bytes::from(content.clone())).unwrap();

    assert_eq!(history.format(), format);
    assert_eq!(history.records().len(), REWRITES.len() + 1);
    assert_eq!(history.content().as_ref(), content.as_slice());
    assert_eq!(
        history.records().last().unwrap().record(),
        &Record::Uninterpretable { field: 9 }
    );
}

#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
fn legacy_versions_encode_as_stored(#[case] format: HistoryFormat) {
    let versions: Vec<FragReuseVersion> = REWRITES
        .iter()
        .map(|&(stamp, source, destination)| version(stamp, source, destination))
        .collect();
    let built = FragReuseHistory::from_legacy_versions(format, &versions).unwrap();

    assert_eq!(built.content().as_ref(), content(format).as_slice());
    assert_eq!(built.records(), history(format).records());
}

#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
fn legacy_row_mappings_stay_in_the_stored_bytes(#[case] format: HistoryFormat) {
    let mut mapped = version(10, 1, 2);
    mapped.groups[0].changed_row_addrs = vec![1, 2, 3];
    let built = FragReuseHistory::from_legacy_versions(format, [&mapped]).unwrap();
    let decoded = FragReuseHistory::decode(format, built.content()).unwrap();

    let stored = pb::InlineContent::decode(decoded.content()).unwrap();
    assert_eq!(stored.legacy_versions, vec![pb::Version::from(&mapped)]);
    for history in [&built, &decoded] {
        assert_eq!(
            history.records()[0].record(),
            &Record::LegacyVersion(version(10, 1, 2))
        );
    }
}

#[test]
fn formats_follow_the_entry_and_the_table() {
    assert_eq!(HistoryFormat::of(0, false).unwrap(), HistoryFormat::Legacy);
    assert_eq!(
        HistoryFormat::of(0, true).unwrap(),
        HistoryFormat::LegacyStableRowIds
    );
    assert_eq!(HistoryFormat::of(1, false).unwrap(), HistoryFormat::Tagged);
    assert_eq!(HistoryFormat::of(1, true).unwrap(), HistoryFormat::Tagged);
    let error = HistoryFormat::of(2, false).unwrap_err();
    assert!(matches!(error, Error::NotSupported { .. }), "{error}");
    assert!(error.to_string().contains("index_version 2"), "{error}");
}

#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
fn legacy_formats_refuse_transitions(#[case] format: HistoryFormat) {
    let error =
        FragReuseHistory::decode(format, Bytes::from(content(HistoryFormat::Tagged))).unwrap_err();
    assert!(matches!(error, Error::CorruptFile { .. }), "{error}");
    assert!(error.to_string().contains("index_version 1"), "{error}");
}

#[test]
fn tagged_history_is_not_built_from_legacy_versions() {
    let error = FragReuseHistory::from_legacy_versions(HistoryFormat::Tagged, []).unwrap_err();
    assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
}

/// A segment built before the chain over its first source translates
/// through both of its records, so no format may trim either. What happens
/// to the unrelated rewrite is the format's own rule.
#[rstest]
#[case::legacy(HistoryFormat::Legacy, [true, true, false])]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds, [true, true, true])]
#[case::tagged(HistoryFormat::Tagged, [true, true, false])]
fn a_stale_segment_keeps_every_record_it_translates_through(
    #[case] format: HistoryFormat,
    #[case] expected: [bool; 3],
) {
    let stale = segment("idx", 5, &[1]);
    assert_eq!(retention(&history(format), &[stale]), expected);
}

/// A segment entering the chain at its second fragment needs the downstream
/// record. The stable-row-id rule keeps the whole suffix from it; the others
/// release the record upstream of where the segment enters.
#[rstest]
#[case::legacy(HistoryFormat::Legacy, [false, true, false])]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds, [false, true, true])]
#[case::tagged(HistoryFormat::Tagged, [false, true, false])]
fn a_segment_entering_mid_chain_keeps_only_the_records_downstream(
    #[case] format: HistoryFormat,
    #[case] expected: [bool; 3],
) {
    let mid_chain = segment("idx", 15, &[2]);
    assert_eq!(retention(&history(format), &[mid_chain]), expected);
}

/// Segments built after every rewrite over the live fragments, and system
/// indices whatever they cover, need nothing: the trim empties the history.
#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
#[case::tagged(HistoryFormat::Tagged)]
fn caught_up_segments_and_system_indices_release_every_record(#[case] format: HistoryFormat) {
    let indices = [
        segment("idx", 40, &[3, 9]),
        segment(FRAG_REUSE_INDEX_NAME, 5, &[1, 8]),
    ];
    assert_eq!(retention(&history(format), &indices), [false; 3]);

    let live = live();
    let context = RetentionContext::new(&indices, &live);
    let trimmed = history(format).trim(&context).unwrap().unwrap();
    assert!(trimmed.is_empty());
    assert_eq!(trimmed.format(), format);
    assert!(trimmed.content().is_empty());
}

/// A trim keeps the needed records exactly as stored and in order, and a
/// second trim against the same manifest finds nothing more to remove.
#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
#[case::tagged(HistoryFormat::Tagged)]
fn trim_keeps_needed_records_verbatim_and_is_idempotent(#[case] format: HistoryFormat) {
    let original = history(format);
    let indices = [segment("idx", 15, &[2])];
    let live = live();
    let context = RetentionContext::new(&indices, &live);
    let retained = original.retention(&context).unwrap();

    let trimmed = original.trim(&context).unwrap().unwrap();
    let kept: Vec<_> = original
        .records()
        .iter()
        .zip(&retained)
        .filter(|(_, kept)| **kept)
        .map(|(stored, _)| stored.clone())
        .collect();
    assert_eq!(trimmed.records(), kept.as_slice());
    assert_eq!(trimmed.format(), format);
    assert!(trimmed.trim(&context).unwrap().is_none());
}

#[rstest]
#[case::legacy(HistoryFormat::Legacy)]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds)]
#[case::tagged(HistoryFormat::Tagged)]
fn nothing_is_decided_past_an_uninterpretable_record(#[case] format: HistoryFormat) {
    let history =
        FragReuseHistory::decode(format, Bytes::from(with_unknown_record(content(format))))
            .unwrap();
    let live = live();
    let context = RetentionContext::new(&[], &live);
    for error in [
        history.retention(&context).unwrap_err(),
        history.trim(&context).unwrap_err(),
    ] {
        assert!(matches!(error, Error::NotSupported { .. }), "{error}");
        assert!(error.to_string().contains("field 9"), "{error}");
    }
}

/// Only the tagged format reads segment usability: a segment no query can
/// serve still pins the records it was built over, but does not cover its
/// fragments directly, so it stops no walk. Legacy rules judge every segment
/// by its stamp and bitmap alone.
#[rstest]
#[case::legacy(HistoryFormat::Legacy, [true, true, false], [true, true, false])]
#[case::legacy_stable_row_ids(HistoryFormat::LegacyStableRowIds, [true; 3], [true; 3])]
#[case::tagged(HistoryFormat::Tagged, [false; 3], [true, true, false])]
fn only_tagged_histories_read_usability(
    #[case] format: HistoryFormat,
    #[case] when_usable: [bool; 3],
    #[case] when_unusable: [bool; 3],
) {
    // Built after the chain over its live end, but still listing its source.
    let indices = [segment("idx", 40, &[1, 3])];
    let live = live();
    let unusable = |_: &IndexMetadata| false;
    let history = history(format);

    let context = RetentionContext::new(&indices, &live);
    assert_eq!(history.retention(&context).unwrap(), when_usable);
    let context = context.with_usability(&unusable);
    assert_eq!(history.retention(&context).unwrap(), when_unusable);
}

#[test]
fn lineage_fragments_name_every_source_and_destination() {
    for format in [HistoryFormat::Legacy, HistoryFormat::Tagged] {
        let history = history(format);
        assert_eq!(
            history.lineage_fragments(),
            RoaringBitmap::from_iter([1, 2, 3, 8, 9])
        );
        assert_eq!(
            history.destination_fragments(),
            RoaringBitmap::from_iter([2, 3, 9])
        );
    }
}
