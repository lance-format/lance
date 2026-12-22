// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use lance_index::vector::storage::SEQUENTIAL_PLANE_LOADS_ENV;

use super::*;
use crate::utils::test::rerun_in_child_process;

#[test]
fn invalid_sequential_plane_loads_preserves_native_fast_dispatch() {
    const INVALID_VALUE: &str = "invalid";
    if rerun_in_child_process(&[(SEQUENTIAL_PLANE_LOADS_ENV, Some(INVALID_VALUE))]) {
        return;
    }

    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(Box::pin(async {
            let dir = TempStrDir::default();
            let (dataset, batch) = native_fixture(dir.as_str()).await;
            let mut query = lazy_test_query(batch["vector"].as_fixed_size_list().value(0), 5, 1);
            query.approx_mode = ApproxMode::Fast;
            let expected = format!(
                "{SEQUENTIAL_PLANE_LOADS_ENV}={INVALID_VALUE:?} is invalid, expected 0 or 1"
            );

            for dispatch in [Dispatch::Accept, Dispatch::Error, Dispatch::Decline] {
                let strategy = ProbeStrategy::new(dispatch, RabitCacheLayout::Planes);
                let (_configured, index) = strategy.open(dir.as_str(), &dataset).await;
                let probes = Probes::nearest(&index, &query);
                let native = lazy_index(&index);
                let partition = probes.0.value(0) as usize;
                assert!(native.uses_rabit_plane_cache());
                assert!(native.storage.supports_candidate_reads());
                assert!(!native.use_query_residual);
                assert!(native.raw_query_context(&query.key).unwrap().is_some());
                assert!(native.storage.partition_size(partition) > 0);
                assert!(
                    native
                        .storage
                        .fast_sign_eager_extra_bytes(partition)
                        .is_some()
                );

                let stopped = row_budget(0);
                let batches = probes
                    .search(&index, &query, Arc::new(NoFilter), Some(stopped.clone()))
                    .await
                    .unwrap();
                assert!(batches.is_empty());
                assert_eq!(stopped.batches.load(Ordering::Relaxed), 0);
                assert_eq!(strategy.controlled_calls.load(Ordering::Relaxed), 0);

                for controlled in [false, true] {
                    let budget = controlled.then(|| row_budget(usize::MAX));
                    let result = probes
                        .search(&index, &query, Arc::new(NoFilter), budget.clone())
                        .await;
                    match dispatch {
                        Dispatch::Accept => {
                            let batches = result.unwrap();
                            assert_eq!(batches.len(), 1);
                            assert_eq!(batches[0].num_rows(), 0);
                            if let Some(budget) = budget {
                                assert_eq!(budget.batches.load(Ordering::Relaxed), 1);
                            }
                        }
                        Dispatch::Error => {
                            let error = result.unwrap_err();
                            let message = if controlled {
                                "injected controlled Fast strategy failure"
                            } else {
                                "injected global Fast strategy failure"
                            };
                            assert!(matches!(error, Error::Internal { .. }), "{error}");
                            assert!(error.to_string().contains(message), "{error}");
                        }
                        Dispatch::Decline => {
                            let whole = Arc::new(SearchTrace {
                                force_whole: true,
                                ..Default::default()
                            });
                            let eager = whole
                                .scope(probes.search(
                                    &index,
                                    &query,
                                    Arc::new(NoFilter),
                                    controlled.then(|| row_budget(usize::MAX)),
                                ))
                                .await;
                            let invalid_source = |error: Error| {
                                let Error::InvalidInput { source, .. } = error else {
                                    panic!("expected InvalidInput, got {error}");
                                };
                                source.to_string()
                            };
                            let eager_source = invalid_source(eager.unwrap_err());
                            assert!(eager_source.contains(&expected), "{eager_source}");
                            assert_eq!(invalid_source(result.unwrap_err()), eager_source);
                            if let Some(budget) = budget {
                                assert_eq!(budget.batches.load(Ordering::Relaxed), 0);
                            }
                        }
                    }
                }
                let expected_calls = if matches!(dispatch, Dispatch::Decline) {
                    2
                } else {
                    1
                };
                assert_eq!(
                    strategy.global_calls.load(Ordering::Relaxed),
                    expected_calls
                );
                assert_eq!(
                    strategy.controlled_calls.load(Ordering::Relaxed),
                    expected_calls
                );
            }
        }));
}
