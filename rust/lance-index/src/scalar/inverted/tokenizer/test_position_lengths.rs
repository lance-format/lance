// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use prost::Message;

use crate::pbold::InvertedIndexDetails;
use crate::scalar::inverted::tokenizer::InvertedIndexParams;

#[test]
fn test_phrase_position_lengths_proto_field_is_16() {
    // Field 16 with wire type 0 encodes the tag as the varint 128 (0x80 0x01).
    let encoded = [0x80, 0x01, 0x01];
    let decoded = InvertedIndexDetails::decode(encoded.as_slice()).unwrap();
    assert!(decoded.position_lengths);

    let details = InvertedIndexDetails {
        position_lengths: true,
        ..Default::default()
    };
    assert_eq!(details.encode_to_vec(), encoded);
}

#[test]
fn test_phrase_position_lengths_absent_preserves_start_only_semantics() {
    let legacy = InvertedIndexDetails {
        base_tokenizer: Some("code".to_owned()),
        with_position: true,
        ..Default::default()
    };
    let decoded = InvertedIndexDetails::decode(legacy.encode_to_vec().as_slice()).unwrap();
    assert!(!decoded.position_lengths);
}

#[test]
fn test_phrase_position_lengths_not_enabled_by_existing_params() {
    // The spec declares the capability; no writer may claim it yet.
    let details = InvertedIndexDetails::try_from(&InvertedIndexParams::code()).unwrap();
    assert!(!details.position_lengths);
}
