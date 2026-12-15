// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::hash::{Hash, Hasher};
use std::thread::ThreadId;
use std::time::Duration;

use datafusion::physical_plan::ColumnarValue;

use super::*;

#[derive(Debug)]
struct ConcurrentFilterProbe {
    threads: Arc<Mutex<HashSet<ThreadId>>>,
    thread_names: Arc<Mutex<HashSet<String>>>,
}

impl std::fmt::Display for ConcurrentFilterProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "concurrent_filter_probe")
    }
}

impl PartialEq for ConcurrentFilterProbe {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.threads, &other.threads)
    }
}

impl Eq for ConcurrentFilterProbe {}

impl Hash for ConcurrentFilterProbe {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.threads).hash(state);
    }
}

impl PhysicalExpr for ConcurrentFilterProbe {
    fn data_type(&self, _: &ArrowSchema) -> DataFusionResult<DataType> {
        Ok(DataType::Boolean)
    }

    fn nullable(&self, _: &ArrowSchema) -> DataFusionResult<bool> {
        Ok(false)
    }

    fn evaluate(&self, batch: &RecordBatch) -> DataFusionResult<ColumnarValue> {
        let current = std::thread::current();
        self.threads.lock().unwrap().insert(current.id());
        self.thread_names
            .lock()
            .unwrap()
            .insert(current.name().unwrap_or_default().to_string());
        std::thread::sleep(Duration::from_millis(20));
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
            true;
            batch.num_rows()
        ]))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _: Vec<Arc<dyn PhysicalExpr>>,
    ) -> DataFusionResult<Arc<dyn PhysicalExpr>> {
        Ok(self)
    }

    fn fmt_sql(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "concurrent_filter_probe")
    }
}

#[tokio::test]
async fn test_filter_evaluates_on_compute_pool() {
    let threads = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
    let thread_names = Arc::new(Mutex::new(HashSet::<String>::new()));
    let filter: Arc<dyn PhysicalExpr> = Arc::new(ConcurrentFilterProbe {
        threads: threads.clone(),
        thread_names: thread_names.clone(),
    });
    let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
        "x",
        DataType::Int32,
        false,
    )]));

    let make_batch = |rows: usize| {
        MaterializedBlobBatch::unreserved(
            RecordBatch::try_new(
                schema.clone(),
                vec![Arc::new(Int32Array::from(vec![1_i32; rows]))],
            )
            .unwrap(),
        )
    };

    let small = FilteredReadStream::wrap_with_filter(
        futures::future::ready(Ok(make_batch(INLINE_FILTER_MAX_ROWS))).boxed(),
        Some(filter.clone()),
        schema.clone(),
    )
    .unwrap()
    .await
    .unwrap();
    assert_eq!(small.batch().num_rows(), INLINE_FILTER_MAX_ROWS);
    assert_eq!(small.batch().schema(), schema);
    assert!(
        thread_names
            .lock()
            .unwrap()
            .iter()
            .all(|name| !name.contains("lance-cpu")),
        "batches at the inline threshold should stay on the caller thread"
    );

    let rows = INLINE_FILTER_MAX_ROWS + 1;
    let batch_futs = (0..8)
        .map(|_| {
            FilteredReadStream::wrap_with_filter(
                futures::future::ready(Ok(make_batch(rows))).boxed(),
                Some(filter.clone()),
                schema.clone(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();

    let batches = futures::stream::iter(batch_futs)
        .buffered(8)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();

    assert_eq!(batches.len(), 8);
    for batch in &batches {
        assert_eq!(batch.batch().num_rows(), rows);
        assert_eq!(batch.batch().schema(), schema);
    }
    assert!(
        threads.lock().unwrap().len() > 1,
        "filter evaluation did not spread across compute pool threads"
    );
    assert!(
        thread_names
            .lock()
            .unwrap()
            .iter()
            .any(|name| name.contains("lance-cpu")),
        "batches above the inline threshold should run on the CPU runtime"
    );
}
