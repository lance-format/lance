// SPDX-License-Identifier: Apache-2.0
//! Default release writers retain whole-fragment withdrawal without the feature.
#![cfg(all(not(feature = "fts-row-invalidation"), not(debug_assertions)))]

use arrow_schema::{DataType, Field, Schema};
use lance_table::{
    format::{IndexMetadata, pb},
    system_index::frag_reuse::lineage::TaggedLineage,
    transaction::Transaction,
};
use roaring::RoaringBitmap;
use std::{collections::HashMap, sync::Arc};
use uuid::Uuid;

#[rstest::rstest]
#[case::ordinary(false)]
#[case::lineage(true)]
fn disabled_capability_preserves_fragment_withdrawal(#[case] has_lineage: bool) {
    // This test must also run with debug assertions disabled to exercise the
    // release capability gate, rather than debug builds' experimental support.
    assert!(!lance_table::feature_flags::can_write_dataset(
        lance_table::feature_flags::FLAG_FTS_ROW_INVALIDATION,
    ));
    let schema = lance_core::datatypes::Schema::try_from(&Schema::new(vec![Field::new(
        "text",
        DataType::Utf8,
        true,
    )]))
    .unwrap();
    let mut index = IndexMetadata::try_from(pb::IndexMetadata {
        uuid: Some((&Uuid::new_v4()).into()),
        name: "text_idx".into(),
        fields: vec![0],
        ..Default::default()
    })
    .unwrap();
    index.fragment_bitmap = Some(RoaringBitmap::from_iter([0]));
    index.index_details = Some(Arc::new(prost_types::Any {
        type_url: "/lance.table.InvertedIndexDetails".into(),
        value: vec![],
    }));
    let lineage = TaggedLineage::new(&index, None);
    let mut indices = vec![index];
    Transaction::withdraw_in_place_rewrites(
        &mut indices,
        vec![(0, vec![0])],
        Some(&HashMap::from([(0, RoaringBitmap::from_iter([1]))])),
        &schema,
        &RoaringBitmap::from_iter([0]),
        has_lineage.then_some(&lineage),
    )
    .unwrap();
    assert!(indices[0].fragment_bitmap.as_ref().unwrap().is_empty());
    assert!(indices[0].fts_invalidation().unwrap().is_empty());
}
