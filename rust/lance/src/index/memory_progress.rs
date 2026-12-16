// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory observation of index builds, layered over their progress reporting.
//!
//! See `lance_core::memory` for the switch, the events and the metrics.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use lance_core::memory::{ObservedOperation, OperationScope, Stage, StageReporter};
use lance_derive::async_trait;
use lance_index::progress::IndexBuildProgress;
use lance_index::scalar::{BuiltinIndexType, LANCE_SCALAR_INDEX, ScalarIndexParams};
use lance_index::{IndexParams, IndexType};

use super::vector::{LANCE_VECTOR_INDEX, VectorIndexParams};
use crate::Result;

/// An index build whose memory is observed while memory observation is on.
///
/// The build reports progress through [`Self::progress`], which reports the
/// start and the peak memory of every stage; [`Self::finish`] reports the peak
/// of the whole build.
pub struct ObservedBuild {
    progress: Arc<dyn IndexBuildProgress>,
    scope: OperationScope,
}

impl ObservedBuild {
    /// A build that is not observed: `progress` is handed through unchanged.
    pub fn unobserved(progress: Arc<dyn IndexBuildProgress>) -> Self {
        Self {
            progress,
            scope: OperationScope::unobserved(),
        }
    }

    /// Observes the build with the process-wide observer when memory
    /// observation is on; `index_type` is only evaluated then.
    pub fn start(
        progress: Arc<dyn IndexBuildProgress>,
        operation: ObservedOperation,
        index_type: impl FnOnce() -> String,
    ) -> Result<Self> {
        let scope = OperationScope::start(operation, || Some(index_type()))?;
        Ok(Self::observing(progress, scope))
    }

    fn observing(progress: Arc<dyn IndexBuildProgress>, scope: OperationScope) -> Self {
        Self {
            progress: observing_progress(&scope.stages(), progress),
            scope,
        }
    }

    /// The progress reporter to hand to the build.
    pub fn progress(&self) -> Arc<dyn IndexBuildProgress> {
        Arc::clone(&self.progress)
    }

    /// Reports the peak memory of the whole build, once the operation has
    /// succeeded: after its commit when the operation commits the index. A
    /// build dropped without this reports no completion and records no
    /// operation peak; stages that completed before the drop keep theirs.
    pub fn finish(self) {
        self.scope.finish();
    }
}

/// `inner`, reporting every stage it is told about as a stage of the operation
/// that `stages` reports into, or `inner` itself when that operation is not
/// observed. Builders that run inside a larger operation, such as the segment
/// rebuilds of `optimize_indices`, report their stages this way instead of
/// observing a build of their own.
pub fn observing_progress(
    stages: &StageReporter,
    inner: Arc<dyn IndexBuildProgress>,
) -> Arc<dyn IndexBuildProgress> {
    if !stages.is_observed() {
        return inner;
    }
    Arc::new(MemoryObservingProgress {
        wants_memory: inner.wants_memory_snapshots(),
        inner,
        stages: stages.clone(),
        open: Mutex::default(),
    })
}

/// The `index_type` label of a build, resolved the way the build resolves the
/// index it trains.
pub fn index_type_label(index_type: IndexType, params: &dyn IndexParams) -> String {
    if let Some(vector) = params.as_any().downcast_ref::<VectorIndexParams>() {
        return vector.index_type().to_string().to_lowercase();
    }
    // Only the generic scalar type trains the plugin its parameters name;
    // the specific ones replace the parameters with their own.
    if index_type == IndexType::Scalar
        && let Some(scalar) = params.as_any().downcast_ref::<ScalarIndexParams>()
    {
        let plugin = scalar.index_type.to_lowercase();
        return if plugin == "fts" {
            BuiltinIndexType::Inverted.as_str().to_string()
        } else {
            plugin
        };
    }
    if let Ok(builtin) = BuiltinIndexType::try_from(index_type) {
        return builtin.as_str().to_string();
    }
    let name = params.index_name();
    if name != LANCE_SCALAR_INDEX && name != LANCE_VECTOR_INDEX {
        // An index extension.
        return name.to_lowercase();
    }
    index_type.to_string().to_lowercase()
}

/// Forwards every progress call to `inner` and reports each stage, from its
/// start to its completion, as a stage of the observed operation.
#[derive(Debug)]
struct MemoryObservingProgress {
    inner: Arc<dyn IndexBuildProgress>,
    wants_memory: bool,
    stages: StageReporter,
    /// Open stages by name. A stage may run nested in, or again after, another
    /// stage of the same name, so each name keeps a stack.
    open: Mutex<HashMap<String, Vec<Stage>>>,
}

impl MemoryObservingProgress {
    fn open(&self) -> MutexGuard<'_, HashMap<String, Vec<Stage>>> {
        self.open.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl IndexBuildProgress for MemoryObservingProgress {
    fn copy_observer(&self) -> Option<&dyn lance_io::object_store::CopyObserver> {
        self.inner.copy_observer()
    }

    async fn stage_start(&self, stage: &str, total: Option<u64>, unit: &str) -> Result<()> {
        let (started, memory) = if self.wants_memory {
            self.stages.start_with_memory(stage)
        } else {
            (self.stages.start(stage), None)
        };
        self.open()
            .entry(stage.to_string())
            .or_default()
            .push(started);
        self.inner
            .stage_start_with_memory(stage, total, unit, memory)
            .await
    }

    async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
        let memory = self
            .wants_memory
            .then(|| self.stages.current_memory())
            .flatten();
        self.inner
            .stage_progress_with_memory(stage, completed, memory)
            .await
    }

    async fn stage_complete(&self, stage: &str) -> Result<()> {
        let started = self.open().get_mut(stage).and_then(Vec::pop);
        let memory = match started {
            Some(started) if self.wants_memory => started.complete_with_memory(),
            Some(started) => {
                started.complete();
                None
            }
            None if self.wants_memory => self.stages.refresh_memory(),
            None => None,
        };
        self.inner.stage_complete_with_memory(stage, memory).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use lance_core::memory::{MemoryObserver, MemorySnapshot};
    use lance_linalg::distance::MetricType;
    use rstest::rstest;
    use std::any::Any;
    use std::time::Duration;

    lance_testing::define_stage_event_progress!(RecordingProgress, IndexBuildProgress, Result<()>);

    #[derive(Debug, Default)]
    struct SnapshotProgress {
        progress: RecordingProgress,
        snapshots: Mutex<Vec<(&'static str, Option<MemorySnapshot>)>>,
    }

    #[async_trait]
    impl IndexBuildProgress for SnapshotProgress {
        fn wants_memory_snapshots(&self) -> bool {
            true
        }

        async fn stage_start(&self, stage: &str, total: Option<u64>, unit: &str) -> Result<()> {
            self.stage_start_with_memory(stage, total, unit, None).await
        }
        async fn stage_progress(&self, stage: &str, completed: u64) -> Result<()> {
            self.stage_progress_with_memory(stage, completed, None)
                .await
        }
        async fn stage_complete(&self, stage: &str) -> Result<()> {
            self.stage_complete_with_memory(stage, None).await
        }
        async fn stage_start_with_memory(
            &self,
            stage: &str,
            total: Option<u64>,
            unit: &str,
            memory: Option<MemorySnapshot>,
        ) -> Result<()> {
            self.snapshots.lock().unwrap().push(("start", memory));
            self.progress.stage_start(stage, total, unit).await
        }
        async fn stage_progress_with_memory(
            &self,
            stage: &str,
            completed: u64,
            memory: Option<MemorySnapshot>,
        ) -> Result<()> {
            self.snapshots.lock().unwrap().push(("progress", memory));
            self.progress.stage_progress(stage, completed).await
        }
        async fn stage_complete_with_memory(
            &self,
            stage: &str,
            memory: Option<MemorySnapshot>,
        ) -> Result<()> {
            self.snapshots.lock().unwrap().push(("complete", memory));
            self.progress.stage_complete(stage).await
        }
    }

    #[derive(Debug)]
    struct FailingProgress;

    #[async_trait]
    impl IndexBuildProgress for FailingProgress {
        async fn stage_start(&self, stage: &str, _: Option<u64>, _: &str) -> Result<()> {
            Err(Error::invalid_input(format!("start {stage}")))
        }
        async fn stage_progress(&self, stage: &str, _: u64) -> Result<()> {
            Err(Error::invalid_input(format!("progress {stage}")))
        }
        async fn stage_complete(&self, stage: &str) -> Result<()> {
            Err(Error::invalid_input(format!("complete {stage}")))
        }
    }

    struct ExtensionParams;

    impl IndexParams for ExtensionParams {
        fn as_any(&self) -> &dyn Any {
            self
        }

        fn index_name(&self) -> &str {
            "My_Extension"
        }
    }

    // Every test that emits memory events, as each test using this does, runs
    // in `serial(memory_events)`. Tracing caches a callsite's interest when it
    // is first hit, and while only one scoped subscriber exists it asks just
    // the thread that hits it: a test emitting without a subscriber could then
    // turn the callsite off for the mock of a test running in parallel.
    fn observed(inner: Arc<dyn IndexBuildProgress>) -> ObservedBuild {
        let scope = OperationScope::with_observer(
            Arc::new(MemoryObserver::new(Duration::from_millis(1))),
            ObservedOperation::CreateIndex,
            Some("ivf_pq".to_string()),
        );
        ObservedBuild::observing(inner, scope)
    }

    #[tokio::test]
    #[serial_test::serial(memory_events)]
    async fn test_every_call_reaches_the_inner_progress_in_order() {
        let inner = Arc::new(RecordingProgress::default());
        assert!(!inner.wants_memory_snapshots());
        let build = observed(inner.clone());
        let progress = build.progress();
        progress
            .stage_start("train_ivf", Some(3), "iterations")
            .await
            .unwrap();
        progress.stage_progress("train_ivf", 1).await.unwrap();
        progress.stage_start("nested", None, "").await.unwrap();
        progress.stage_complete("nested").await.unwrap();
        progress.stage_progress("train_ivf", 3).await.unwrap();
        progress.stage_complete("train_ivf").await.unwrap();
        progress.stage_complete("never_started").await.unwrap();
        progress.stage_progress("never_started", 7).await.unwrap();
        build.finish();

        let expected = [
            ("start", "train_ivf", 3),
            ("progress", "train_ivf", 1),
            ("start", "nested", 0),
            ("complete", "nested", 0),
            ("progress", "train_ivf", 3),
            ("complete", "train_ivf", 0),
            ("complete", "never_started", 0),
            ("progress", "never_started", 7),
        ]
        .map(|(event, stage, value)| (event.to_string(), stage.to_string(), value));
        assert_eq!(inner.recorded_events(), expected);
    }

    #[tokio::test]
    #[serial_test::serial(memory_events)]
    async fn test_inner_errors_come_back_unchanged() {
        let progress = observed(Arc::new(FailingProgress)).progress();
        let start = progress.stage_start("load_data", None, "rows").await;
        let update = progress.stage_progress("load_data", 1).await;
        let complete = progress.stage_complete("load_data").await;
        for (result, message) in [
            (start, "start load_data"),
            (update, "progress load_data"),
            (complete, "complete load_data"),
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[tokio::test]
    #[serial_test::serial(memory_events)]
    async fn test_snapshots_follow_nested_and_repeated_stages() {
        let inner = Arc::new(SnapshotProgress::default());
        let build = observed(inner.clone());
        let progress = build.progress();
        for _ in 0..2 {
            progress.stage_start("same", Some(3), "rows").await.unwrap();
            progress.stage_progress("same", 1).await.unwrap();
            progress.stage_start("same", None, "").await.unwrap();
            progress.stage_complete("same").await.unwrap();
            progress.stage_progress("same", 3).await.unwrap();
            progress.stage_complete("same").await.unwrap();
        }
        build.finish();
        let events = inner.progress.recorded_events();
        let snapshots = inner.snapshots.lock().unwrap();
        assert_eq!(events.len(), 12);
        assert_eq!(snapshots.len(), events.len());
        for ((event, stage, _), (memory_event, memory)) in events.iter().zip(snapshots.iter()) {
            assert_eq!(event, memory_event);
            assert_eq!(stage, "same");
            let memory = memory.expect("an explicitly observed stage attaches a snapshot");
            assert_eq!(
                memory.peak_bytes.is_some(),
                cfg!(target_os = "linux") && event == "complete"
            );
            if let (Some(rss), Some(peak)) = (memory.rss_bytes, memory.peak_bytes) {
                assert!(peak >= rss);
            }
        }
    }

    #[tokio::test]
    async fn test_unobserved_callbacks_receive_no_snapshots() {
        let inner = Arc::new(SnapshotProgress::default());
        let build = ObservedBuild::unobserved(inner.clone());
        let progress = build.progress();
        progress
            .stage_start("load_data", None, "rows")
            .await
            .unwrap();
        progress.stage_progress("load_data", 1).await.unwrap();
        progress.stage_complete("load_data").await.unwrap();
        assert_eq!(
            *inner.snapshots.lock().unwrap(),
            [("start", None), ("progress", None), ("complete", None),]
        );
    }

    #[test]
    fn test_unobserved_work_hands_the_progress_through() {
        let inner: Arc<dyn IndexBuildProgress> = Arc::new(RecordingProgress::default());
        let build = ObservedBuild::unobserved(inner.clone());
        assert!(Arc::ptr_eq(&build.progress(), &inner));
        let nested = observing_progress(&OperationScope::unobserved().stages(), inner.clone());
        assert!(Arc::ptr_eq(&nested, &inner));
    }

    #[rstest]
    #[case::scalar_plugin(IndexType::Scalar, Box::new(ScalarIndexParams::new("BTree".to_string())), "btree")]
    #[case::scalar_fts(IndexType::Scalar, Box::new(ScalarIndexParams::new("fts".to_string())), "inverted")]
    #[case::builtin_ignores_default_params(
        IndexType::Bitmap,
        Box::new(ScalarIndexParams::default()),
        "bitmap"
    )]
    #[case::vector(
        IndexType::Vector,
        Box::new(VectorIndexParams::ivf_pq(4, 8, 2, MetricType::L2, 10)),
        "ivf_pq"
    )]
    #[case::vector_type_from_params(
        IndexType::IvfPq,
        Box::new(VectorIndexParams::ivf_flat(4, MetricType::L2)),
        "ivf_flat"
    )]
    #[case::extension(IndexType::Vector, Box::new(ExtensionParams), "my_extension")]
    fn test_index_type_label(
        #[case] index_type: IndexType,
        #[case] params: Box<dyn IndexParams>,
        #[case] expected: &str,
    ) {
        assert_eq!(index_type_label(index_type, params.as_ref()), expected);
    }

    mod events {
        use super::*;
        use lance_core::utils::tracing::TRACE_MEMORY;
        use tracing_mock::event::ExpectedEvent;
        use tracing_mock::{expect, subscriber};

        /// A memory event of the build that [`observed`] starts.
        fn memory_event(event: &str, stage: Option<&str>) -> ExpectedEvent {
            operation_event("create_index", Some("ivf_pq"), event, stage)
        }

        /// A memory event of an operation. A completion carries a peak
        /// wherever the platform reports memory.
        fn operation_event(
            operation: &str,
            index_type: Option<&str>,
            event: &str,
            stage: Option<&str>,
        ) -> ExpectedEvent {
            let mut fields = expect::field("event")
                .with_value(&event)
                .and(expect::field("operation_id"))
                .and(expect::field("operation").with_value(&operation));
            if let Some(index_type) = index_type {
                fields = fields.and(expect::field("index_type").with_value(&index_type));
            }
            if let Some(stage) = stage {
                fields = fields.and(expect::field("stage").with_value(&stage));
            }
            if cfg!(target_os = "linux") && event.ends_with("_complete") {
                fields = fields.and(expect::field("peak_bytes"));
            }
            expect::event()
                .with_target(TRACE_MEMORY)
                .with_fields(fields)
        }

        #[tokio::test]
        #[serial_test::serial(memory_events)]
        async fn test_stages_and_the_build_log_their_start_and_completion() {
            let mut mock = subscriber::mock();
            for (event, stage) in [
                ("operation_start", None),
                ("stage_start", Some("train_ivf")),
                ("stage_start", Some("nested")),
                ("stage_complete", Some("nested")),
                ("stage_complete", Some("train_ivf")),
                ("operation_complete", None),
            ] {
                mock = mock.event(memory_event(event, stage));
            }
            let (subscriber, handle) = mock.only().run_with_handle();
            let guard = tracing::subscriber::set_default(subscriber);
            let inner = Arc::new(SnapshotProgress::default());
            let build = observed(inner.clone());
            let progress = build.progress();
            progress
                .stage_start("train_ivf", Some(3), "iterations")
                .await
                .unwrap();
            progress.stage_start("nested", None, "").await.unwrap();
            progress.stage_progress("nested", 1).await.unwrap();
            progress.stage_complete("nested").await.unwrap();
            progress.stage_complete("train_ivf").await.unwrap();
            // A stage that never started reports nothing when it completes.
            progress.stage_complete("never_started").await.unwrap();
            let unmatched = inner.snapshots.lock().unwrap().last().copied().unwrap();
            assert_eq!(unmatched.0, "complete");
            assert!(unmatched.1.is_some());
            assert_eq!(unmatched.1.unwrap().peak_bytes, None);
            build.finish();
            drop(guard);
            handle.assert_finished();
        }

        #[tokio::test]
        #[serial_test::serial(memory_events)]
        async fn test_a_failed_build_logs_only_its_starts() {
            let (subscriber, handle) = subscriber::mock()
                .event(memory_event("operation_start", None))
                .event(memory_event("operation_start", None))
                .event(memory_event("stage_start", Some("shuffle")))
                .only()
                .run_with_handle();
            let guard = tracing::subscriber::set_default(subscriber);
            // A build that fails before its first stage still logs its start.
            drop(observed(Arc::new(RecordingProgress::default())));
            let build = observed(Arc::new(RecordingProgress::default()));
            build
                .progress()
                .stage_start("shuffle", None, "rows")
                .await
                .unwrap();
            // The build fails here: the stage never completes and the build is
            // dropped without `finish`.
            drop(build);
            drop(guard);
            handle.assert_finished();
        }

        #[tokio::test]
        #[serial_test::serial(memory_events)]
        async fn test_a_nested_builder_reports_its_stages_into_the_operation() {
            let mut mock = subscriber::mock();
            for (event, stage) in [
                ("operation_start", None),
                ("stage_start", Some("train_ivf")),
                ("stage_complete", Some("train_ivf")),
                ("operation_complete", None),
            ] {
                mock = mock.event(operation_event("optimize_indices", None, event, stage));
            }
            let (subscriber, handle) = mock.only().run_with_handle();
            let guard = tracing::subscriber::set_default(subscriber);
            let scope = OperationScope::with_observer(
                Arc::new(MemoryObserver::new(Duration::from_millis(1))),
                ObservedOperation::OptimizeIndices,
                None,
            );
            let inner = Arc::new(RecordingProgress::default());
            let progress = observing_progress(&scope.stages(), inner.clone());
            progress
                .stage_start("train_ivf", Some(3), "iterations")
                .await
                .unwrap();
            progress.stage_complete("train_ivf").await.unwrap();
            scope.finish();
            drop(guard);
            handle.assert_finished();
            assert_eq!(inner.recorded_events().len(), 2);
        }

        #[tokio::test]
        #[serial_test::serial(memory_events)]
        async fn test_a_build_logs_nothing_while_observation_is_off() {
            assert!(
                MemoryObserver::global().unwrap().is_none(),
                "this test needs LANCE_MEMORY_OBSERVE unset"
            );
            let (subscriber, handle) = subscriber::mock().only().run_with_handle();
            let guard = tracing::subscriber::set_default(subscriber);
            let build = ObservedBuild::start(
                Arc::new(RecordingProgress::default()),
                ObservedOperation::CreateIndex,
                || unreachable!("the index type is only resolved while observed"),
            )
            .unwrap();
            let progress = build.progress();
            progress
                .stage_start("load_data", None, "rows")
                .await
                .unwrap();
            progress.stage_complete("load_data").await.unwrap();
            build.finish();
            drop(guard);
            handle.assert_finished();
        }
    }

    #[cfg(all(feature = "metrics", target_os = "linux"))]
    mod peaks {
        use super::*;
        use lance_core::memory::{METRIC_OPERATION_PEAK, METRIC_STAGE_PEAK};
        use metrics_util::debugging::{DebugValue, DebuggingRecorder};

        /// A recorded peak as `(metric name, labels, value)`.
        type RecordedPeak = (String, Vec<(String, String)>, f64);

        /// Peaks recorded by `run`.
        fn record_peaks(run: impl AsyncFnOnce()) -> Vec<RecordedPeak> {
            let recorder = DebuggingRecorder::new();
            let snapshotter = recorder.snapshotter();
            ::metrics::with_local_recorder(&recorder, || {
                tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap()
                    .block_on(run());
            });
            snapshotter
                .snapshot()
                .into_vec()
                .into_iter()
                .flat_map(|(key, _unit, _description, value)| {
                    let key = key.key().clone();
                    let labels: Vec<(String, String)> = key
                        .labels()
                        .map(|label| (label.key().to_string(), label.value().to_string()))
                        .collect();
                    let values = match value {
                        DebugValue::Histogram(values) => values,
                        _ => Vec::new(),
                    };
                    values
                        .into_iter()
                        .map(move |value| (key.name().to_string(), labels.clone(), value.0))
                })
                .collect()
        }

        fn stage_peaks(recorded: &[RecordedPeak], stage: &str) -> usize {
            recorded
                .iter()
                .filter(|(name, labels, value)| {
                    name == METRIC_STAGE_PEAK
                        && labels.iter().any(|(k, v)| k == "stage" && v == stage)
                        && *value > 0.0
                })
                .count()
        }

        #[test]
        #[serial_test::serial(memory_events)]
        fn test_every_completed_stage_and_the_build_record_a_peak() {
            let recorded = record_peaks(async || {
                let build = observed(Arc::new(SnapshotProgress::default()));
                let progress = build.progress();
                for stage in ["write_root_index", "rebuild_hnsw_graph"] {
                    progress.stage_start(stage, None, "").await.unwrap();
                    progress.stage_progress(stage, 1).await.unwrap();
                }
                for stage in ["rebuild_hnsw_graph", "write_root_index"] {
                    progress.stage_complete(stage).await.unwrap();
                }
                for _ in 0..2 {
                    progress
                        .stage_start("load_data", None, "rows")
                        .await
                        .unwrap();
                    progress.stage_complete("load_data").await.unwrap();
                }
                build.finish();
            });
            assert_eq!(stage_peaks(&recorded, "write_root_index"), 1);
            assert_eq!(stage_peaks(&recorded, "rebuild_hnsw_graph"), 1);
            assert_eq!(stage_peaks(&recorded, "load_data"), 2);
            assert_eq!(
                recorded
                    .iter()
                    .filter(|(name, _, _)| name == METRIC_OPERATION_PEAK)
                    .count(),
                1
            );
            let labels = |name: &str| {
                recorded
                    .iter()
                    .filter(|(metric, _, _)| metric == name)
                    .map(|(_, labels, _)| labels.clone())
                    .next()
            };
            assert_eq!(
                labels(METRIC_OPERATION_PEAK),
                Some(vec![
                    ("operation".to_string(), "create_index".to_string()),
                    ("index_type".to_string(), "ivf_pq".to_string()),
                ])
            );
        }

        #[test]
        #[serial_test::serial(memory_events)]
        fn test_unfinished_work_records_nothing() {
            let recorded = record_peaks(async || {
                let build = observed(Arc::new(RecordingProgress::default()));
                build
                    .progress()
                    .stage_start("shuffle", None, "rows")
                    .await
                    .unwrap();
                // The build fails here: the stage never completes and the
                // build is dropped without `finish`.
                drop(build);
            });
            assert!(recorded.is_empty(), "{recorded:?}");
        }
    }
}
