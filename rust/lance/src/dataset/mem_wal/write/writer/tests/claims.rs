// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Write-path WAL trigger claims.

use super::super::*;

#[test]
fn test_wal_size_trigger_coalesces_crossings() {
    let threshold = 64;
    let mut claimed = 0;

    assert!(!claim_wal_size_trigger(&mut claimed, 63, threshold));
    assert!(claim_wal_size_trigger(
        &mut claimed,
        3 * threshold + 1,
        threshold
    ));
    assert_eq!(claimed, 3);

    assert!(!claim_wal_size_trigger(
        &mut claimed,
        3 * threshold + 63,
        threshold
    ));
    assert!(claim_wal_size_trigger(
        &mut claimed,
        4 * threshold,
        threshold
    ));
    assert_eq!(claimed, 4);
    assert!(!claim_wal_size_trigger(&mut claimed, usize::MAX, 0));
}

#[test]
fn test_wal_time_trigger_preserves_interval_without_fixed_boundary() {
    let interval = Some(Duration::from_millis(100));
    let mut last = 0;

    assert!(!claim_wal_time_trigger(&mut last, 1_000, interval));
    assert_eq!(last, 1_000);
    assert!(!claim_wal_time_trigger(&mut last, 1_099, interval));
    assert!(claim_wal_time_trigger(&mut last, 1_100, interval));
    assert_eq!(last, 1_100);
    assert!(!claim_wal_time_trigger(&mut last, 1_199, interval));
    assert!(claim_wal_time_trigger(&mut last, 1_200, interval));
    assert!(!claim_wal_time_trigger(&mut last, 1_300, None));
    assert!(!claim_wal_time_trigger(
        &mut last,
        1_300,
        Some(Duration::ZERO)
    ));
}

#[test]
fn test_wal_only_monotonic_size_trigger_does_not_alias_drains() {
    let state = WalOnlyState::default();
    let schema = Arc::new(ArrowSchema::new(vec![arrow_schema::Field::new(
        "id",
        arrow_schema::DataType::Int32,
        false,
    )]));
    let make_batch = |n: usize| {
        RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(arrow_array::Int32Array::from(vec![1; n]))],
        )
        .unwrap()
    };

    let b1 = make_batch(16);
    let batch_bytes = b1.get_array_memory_size();
    let threshold = batch_bytes;
    let mut claimed = 0usize;

    // Push 1 batch, fire trigger, then drain it completely: queue_bytes drops
    // to 0 while total_pushed_bytes stays monotonic.
    state.push(vec![b1]);
    assert!(claim_wal_size_trigger(
        &mut claimed,
        state.total_pushed_bytes(),
        threshold
    ));
    assert_eq!(claimed, 1);
    state.commit_flushed(1);
    assert_eq!(state.queue_bytes(), 0);

    // Next push still crosses threshold 2 without needing any baseline reset.
    state.push(vec![make_batch(16)]);
    assert!(claim_wal_size_trigger(
        &mut claimed,
        state.total_pushed_bytes(),
        threshold
    ));
    assert_eq!(claimed, 2);
}
