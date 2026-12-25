// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{
    metadata::{Kind, estimate},
    utils::AllocTracker,
};
use lance_table::format::{IndexMetadata, pb};
use prost::Message;
use rstest::rstest;

#[rstest]
#[case::large_name(1, 128 << 10, 0)]
#[case::many_entries(128, 1024, 0)]
#[case::retained_maps(16, 16, 128 << 10)]
fn catalog_decode_allocation_bound(
    #[case] count: usize,
    #[case] name_bytes: usize,
    #[case] metadata_bytes: usize,
) {
    // All fixtures and serialization are deliberately outside the tracker.
    let bytes = pb::IndexSection {
        indices: (0..count)
            .map(|_| pb::IndexMetadata {
                uuid: Some(pb::Uuid { uuid: vec![1; 16] }),
                name: "x".repeat(name_bytes),
                fields: vec![0],
                metadata: if metadata_bytes == 0 {
                    Default::default()
                } else {
                    std::collections::HashMap::from([(
                        "description".into(),
                        "x".repeat(metadata_bytes),
                    )])
                },
                ..Default::default()
            })
            .collect(),
    }
    .encode_to_vec();
    let tracker = AllocTracker::new();
    let bound;
    {
        let _guard = tracker.enter();
        bound = estimate(Kind::IndexSection, &bytes).unwrap();
    }
    assert_eq!(tracker.stats().total_allocations, 0);
    let tracker = AllocTracker::new();
    {
        let _guard = tracker.enter();
        let decoded = pb::IndexSection::decode(bytes.as_slice()).unwrap();
        let native = decoded
            .indices
            .into_iter()
            .map(IndexMetadata::try_from)
            .collect::<lance_core::Result<Vec<_>>>()
            .unwrap();
        let copies: Vec<_> = (0..8).map(|_| native.clone()).collect();
        assert_eq!(copies.len(), 8);
    }
    let stats = tracker.stats();
    assert!(
        stats.max_bytes_allocated as usize <= bound,
        "{stats:?}, bound={bound}"
    );
    assert_eq!(stats.net_bytes_allocated(), 0);
    assert!(bound < bytes.len() * 2048 + (1 << 20));
}
