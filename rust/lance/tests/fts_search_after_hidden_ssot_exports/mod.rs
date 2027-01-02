// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! External-crate verification for minimal `#[doc(hidden)] pub` FTS SSOT exports
//! used by downstream search-after, fuzzy matching, and phrase matching callers.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow_array::{RecordBatchIterator, record_batch};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use lance::dataset::WriteParams;
use lance::io::exec::fts::{FtsCursorHeap, fts_segments_are_address_domain};
use lance::{Dataset, Error};
use lance_core::FieldId;
use lance_index::pbold::InvertedIndexDetails;
use lance_index::scalar::inverted::document_tokenizer::DocType;
use lance_index::scalar::inverted::query::{FtsSearchAfter, FtsSearchParams, Tokens};
use lance_index::scalar::inverted::{
    FtsSearchMemory, FtsSearchResults, FuzzyAutomaton, INVERTED_INDEX_VERSION_V1,
    INVERTED_ROW_ADDR_DOMAIN_VERSION, phrase_matches_positions, query_position_groups,
};
use lance_table::format::IndexMetadata;
use uuid::Uuid;

fn assert_send_sync<T: Send + Sync>() {}

fn inverted_segment(name: &str, index_version: i32) -> IndexMetadata {
    let details = prost_types::Any::from_msg(&InvertedIndexDetails::default())
        .expect("encode InvertedIndexDetails");
    IndexMetadata {
        uuid: Uuid::new_v4(),
        name: name.to_owned(),
        fields: vec![FieldId::from(0)],
        covering_fields: vec![],
        dataset_version: 1,
        fragment_bitmap: None,
        index_details: Some(Arc::new(details)),
        index_version,
        created_at: None,
        base_id: None,
        files: None,
        clustering_id: None,
        metadata: HashMap::new(),
        local_fragment_aliases: BTreeMap::new(),
        minor_version: 0,
    }
}

#[test]
fn hidden_fts_cursor_heap_saturation_and_reservation_transfer() {
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
    let memory = FtsSearchMemory::for_pool(&pool).expect("finite pool produces FtsSearchMemory");

    // limit == 0 and no-cursor heaps never report cursor saturation.
    let cursor = FtsSearchAfter::new(3.0, 10);
    let mut zero_limit = FtsCursorHeap::new(0, Some(cursor), Some(&memory));
    zero_limit.push(11, 3.0).unwrap();
    assert_eq!(zero_limit.saturated_cursor_worst_row_addr(), None);
    drop(zero_limit);
    assert_eq!(pool.reserved(), 0);

    let mut unbounded_cursor = FtsCursorHeap::new(2, None, Some(&memory));
    unbounded_cursor.push(1, 3.0).unwrap();
    unbounded_cursor.push(2, 3.0).unwrap();
    assert_eq!(unbounded_cursor.saturated_cursor_worst_row_addr(), None);
    drop(unbounded_cursor);
    assert_eq!(pool.reserved(), 0);

    // Bounded heap with cursor: verify filtering, non-saturated lower score,
    // cursor-tier saturation, eviction tightening, merge input release, and output transfer.
    let mut heap = FtsCursorHeap::new(2, Some(cursor), Some(&memory));
    // Rejected by exclusive cursor: higher score or tied score with row_addr <= 10.
    heap.push(1, 4.0).unwrap();
    heap.push(10, 3.0).unwrap();
    assert_eq!(heap.saturated_cursor_worst_row_addr(), None);

    heap.push(20, 3.0).unwrap();
    assert_eq!(heap.saturated_cursor_worst_row_addr(), None);
    let reserved_after_push = pool.reserved();
    assert!(reserved_after_push > 0);

    // Filling to `limit` with a strictly lower score must NOT saturate.
    heap.push(5, 2.5).unwrap();
    assert_eq!(heap.saturated_cursor_worst_row_addr(), None);

    // Merging a segment batch releases the input reservation and saturates at cursor tier.
    let segment_hits =
        FtsSearchResults::collect([(30, 3.0), (15, 3.0), (99, 1.0)].into_iter(), Some(&memory))
            .unwrap();
    assert!(pool.reserved() > reserved_after_push);
    heap.merge(segment_hits).unwrap();
    assert_eq!(pool.reserved(), reserved_after_push);
    assert_eq!(heap.saturated_cursor_worst_row_addr(), Some(20));

    let output = heap.finish();
    assert_eq!(&output[..], &[(15, 3.0), (20, 3.0)]);
    assert_eq!(pool.reserved(), reserved_after_push);
    drop(output);
    assert_eq!(pool.reserved(), 0);
}

#[tokio::test]
async fn hidden_fts_segments_are_address_domain_contract() {
    let batch = record_batch!(("text", Utf8, ["alpha", "beta"])).unwrap();

    let non_stable = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: false,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let stable = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            enable_stable_row_ids: true,
            ..Default::default()
        }),
    )
    .await
    .unwrap();

    let addr_seg = inverted_segment("fts_addr", INVERTED_ROW_ADDR_DOMAIN_VERSION as i32);
    let legacy_seg = inverted_segment("fts_legacy", INVERTED_INDEX_VERSION_V1 as i32);

    // Non-stable datasets treat all segment combinations as address domain.
    assert!(
        fts_segments_are_address_domain(&non_stable, &[legacy_seg.clone(), addr_seg.clone()])
            .unwrap()
    );

    // Stable-row-id datasets enforce homogeneous segment domains.
    assert!(fts_segments_are_address_domain(&stable, &[]).unwrap());
    assert!(fts_segments_are_address_domain(&stable, std::slice::from_ref(&addr_seg)).unwrap());
    assert!(!fts_segments_are_address_domain(&stable, std::slice::from_ref(&legacy_seg)).unwrap());

    let err = fts_segments_are_address_domain(&stable, &[addr_seg, legacy_seg])
        .expect_err("mixed address-domain and legacy row-id segments must be rejected");
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
    let message = err.to_string();
    assert!(message.contains("fts_addr"), "{message}");
    assert!(message.contains("fts_legacy"), "{message}");
}

#[test]
fn hidden_fuzzy_automaton_opaque_matcher_contract() {
    assert_send_sync::<FuzzyAutomaton>();

    // ASCII fuzzy with exact prefix enforcement.
    let params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_prefix_length(1);
    let ascii = FuzzyAutomaton::new("cafe", &DocType::Text, &params, false).unwrap();
    assert!(ascii.matches_str("cafe"));
    assert!(ascii.matches_str("cave"));
    assert!(ascii.matches_str("café"));
    assert!(!ascii.matches_str("safe"));
    assert!(!ascii.matches_str("dafé"));

    // Unicode fuzzy with exact prefix enforcement.
    let unicode = FuzzyAutomaton::new("café", &DocType::Text, &params, false).unwrap();
    assert!(unicode.matches_str("café"));
    assert!(unicode.matches_str("cafe"));
    assert!(!unicode.matches_str("dafé"));

    // Prefix mode accepts every extension of the token bytes.
    let prefix = FuzzyAutomaton::new("alpha", &DocType::Text, &params, true).unwrap();
    assert!(prefix.matches_str("alpha"));
    assert!(prefix.matches_str("alphabet"));
    assert!(!prefix.matches_str("alph"));
    assert!(!prefix.matches_str("beta"));

    // JSON document type preserves the `<path>,<type>,` prefix exactly.
    let json_params = FtsSearchParams::new()
        .with_fuzziness(Some(1))
        .with_prefix_length(0);
    let json = FuzzyAutomaton::new("a,str,hello", &DocType::Json, &json_params, false).unwrap();
    assert!(json.matches_str("a,str,hello"));
    assert!(json.matches_str("a,str,hallo"));
    assert!(!json.matches_str("b,str,hello"));

    // Excessive fuzziness exceeds automaton budget and returns InvalidInput.
    let excessive = FtsSearchParams::new().with_fuzziness(Some(10));
    let Err(err) = FuzzyAutomaton::new("quick", &DocType::Text, &excessive, false) else {
        panic!("excessive fuzziness must fail automaton construction");
    };
    assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
}

#[test]
fn hidden_phrase_position_helpers_contract() {
    // Same-position alternatives and exact / slop phrase matching.
    let phrase_tokens = Tokens::with_positions(
        vec!["get".to_owned(), "getuser".to_owned(), "name".to_owned()],
        vec![0, 0, 1],
        DocType::Text,
    );
    let groups = query_position_groups(&phrase_tokens, true);
    assert_eq!(groups, vec![vec![0, 1], vec![2]]);

    // Exact phrase match via second alternative at position 0.
    assert!(phrase_matches_positions(
        &phrase_tokens,
        &groups,
        &[vec![], vec![5], vec![6]],
        0,
    ));
    // Gap of 1 fails slop=0 but passes slop=1.
    assert!(!phrase_matches_positions(
        &phrase_tokens,
        &groups,
        &[vec![5], vec![], vec![7]],
        0,
    ));
    assert!(phrase_matches_positions(
        &phrase_tokens,
        &groups,
        &[vec![5], vec![], vec![7]],
        1,
    ));
    assert!(!phrase_matches_positions(
        &phrase_tokens,
        &[],
        &[vec![5], vec![], vec![6]],
        0,
    ));

    // Out-of-order phrase positions sort canonically by (position, index).
    let unordered = Tokens::with_positions(
        vec![
            "c".to_owned(),
            "a0".to_owned(),
            "b".to_owned(),
            "a1".to_owned(),
        ],
        vec![2, 0, 1, 0],
        DocType::Text,
    );
    assert_eq!(
        query_position_groups(&unordered, true),
        vec![vec![1, 3], vec![2], vec![0]]
    );

    // Non-phrase `query_position_groups` groups consecutive equal runs only
    // (preserving upstream semantics; non-monotonic [0, 1, 0] produces 3 groups).
    let non_monotonic = Tokens::with_positions(
        vec!["t0".to_owned(), "t1".to_owned(), "t2".to_owned()],
        vec![0, 1, 0],
        DocType::Text,
    );
    assert_eq!(
        query_position_groups(&non_monotonic, false),
        vec![vec![0], vec![1], vec![2]]
    );
}
