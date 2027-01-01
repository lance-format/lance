// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! A search whose future is dropped stops instead of scoring every document.

use std::ops::ControlFlow;
use std::sync::{Mutex, mpsc};

use lance_core::Error;
use lance_core::utils::tokio::spawn_cpu;
use tokio::sync::oneshot;

use super::*;

/// Several times the largest window any path scores between two checks.
const NUM_DOCS: u32 = 32 * 1024;

/// Every document is visible. The first one visited reports that the search is
/// running and holds it until the test has dropped the search's future.
struct GatedDocuments {
    docs: CostOnlyDocuments,
    is_flat: bool,
    visited: AtomicUsize,
    gate: Mutex<Option<(oneshot::Sender<()>, mpsc::Receiver<()>)>>,
}

impl GatedDocuments {
    fn visit(&self) {
        self.visited.fetch_add(1, Ordering::Relaxed);
        if let Some((started, dropped)) = self.gate.lock().unwrap().take() {
            started.send(()).unwrap();
            dropped.recv().unwrap();
        }
    }
}

impl WandDocuments for GatedDocuments {
    type Candidate = u64;

    fn len(&self) -> usize {
        // A flat search is only chosen for a small share of the documents.
        self.docs.len() * if self.is_flat { 100 } else { 1 }
    }

    fn scoring_norms(&self) -> Option<&[u8]> {
        None
    }

    fn scoring_num_tokens(&self, doc_id: u32) -> u32 {
        self.docs.scoring_num_tokens(doc_id)
    }

    fn doc_length(&self, doc: &DocInfo) -> u32 {
        self.docs.doc_length(doc)
    }

    fn document_key(&self, doc: &DocInfo) -> Option<u64> {
        self.visit();
        self.docs.document_key(doc)
    }

    fn document_key_for_doc_id(&self, doc_id: u32) -> Option<u64> {
        self.visit();
        self.docs.document_key_for_doc_id(doc_id)
    }

    fn candidate_from_key(&self, key: u64) -> u64 {
        key
    }

    fn flat_documents(&self) -> Option<FlatDocuments<'_>> {
        let documents = (0..u64::from(NUM_DOCS)).map(|doc| (doc, doc));
        self.is_flat
            .then(|| (NUM_DOCS as usize, Box::new(documents) as _))
    }

    fn flat_doc_length(&self, doc_id: u64, document_key: u64, compressed: bool) -> u32 {
        self.visit();
        self.docs.flat_doc_length(doc_id, document_key, compressed)
    }
}

/// Run `search` on the CPU pool, drop its future while it scores the first
/// document, and return its result and the number of documents it visited.
async fn drop_while_searching(
    is_flat: bool,
    search: impl FnOnce(&GatedDocuments) -> Result<()> + Send + 'static,
) -> (Result<()>, usize) {
    let (started_tx, started) = oneshot::channel();
    let (dropped, dropped_rx) = mpsc::channel();
    let (finished_tx, finished) = oneshot::channel();
    let documents = GatedDocuments {
        docs: CostOnlyDocuments {
            total_docs: NUM_DOCS as usize,
            visible_cost_upper_bound: NUM_DOCS as usize,
        },
        is_flat,
        visited: AtomicUsize::new(0),
        gate: Mutex::new(Some((started_tx, dropped_rx))),
    };
    let task = spawn_cpu(move || {
        let result = search(&documents);
        let visited = documents.visited.load(Ordering::Relaxed);
        finished_tx.send((result, visited)).unwrap();
        Ok::<_, Error>(())
    });
    started.await.unwrap();
    drop(task);
    dropped.send(()).unwrap();
    finished.await.unwrap()
}

#[cfg_attr(coverage, coverage(off))]
fn assert_stopped_early((result, visited): (Result<()>, usize)) {
    let error = result.expect_err("a search nobody waits for must stop");
    assert!(matches!(error, Error::Execution { .. }), "{error}");
    assert!(error.to_string().contains("cancelled"), "{error}");
    assert!(visited < NUM_DOCS as usize / 2, "visited {visited}");
}

/// A term every document holds once, at the position of its clause.
fn posting(term: u32) -> PostingIterator {
    let list = generate_posting_list_with_positions(
        (0..NUM_DOCS).collect(),
        vec![vec![term]; NUM_DOCS as usize],
        1.0,
        true,
    );
    PostingIterator::new(format!("t{term}"), term, term, list, NUM_DOCS as usize)
}

fn scorer() -> Arc<MemBM25Scorer> {
    Arc::new(MemBM25Scorer::new(
        u64::from(NUM_DOCS),
        NUM_DOCS as usize,
        Default::default(),
    ))
}

#[rstest]
#[case::or_maxscore(Operator::Or, true, None, false)]
#[case::or_per_document(Operator::Or, false, None, false)]
#[case::or_flat(Operator::Or, true, None, true)]
#[case::and_bulk(Operator::And, true, None, false)]
#[case::and_per_document(Operator::And, false, None, false)]
#[case::phrase_bulk(Operator::And, true, Some(0), false)]
#[case::phrase_per_document(Operator::And, false, Some(0), false)]
#[tokio::test]
async fn dropped_wand_search_stops(
    #[case] operator: Operator,
    #[case] is_bulk: bool,
    #[case] phrase_slop: Option<u32>,
    #[case] is_flat: bool,
) {
    let outcome = drop_while_searching(is_flat, move |documents| {
        let mode = if is_bulk {
            BulkAndMode::On
        } else {
            BulkAndMode::Off
        };
        let params = FtsSearchParams::new().with_phrase_slop(phrase_slop);
        Wand::new(operator, (0..2).map(posting), documents, UnitScorer)
            .with_use_maxscore(is_bulk)
            .with_bulk_and_mode(mode)
            .search(&params, &NoOpMetricsCollector)
            .map(drop)
    });
    assert_stopped_early(outcome.await);
}

/// Fuzzy terms combined with AND: each clause is a group of alternatives.
#[tokio::test]
async fn dropped_group_window_search_stops() {
    let outcome = drop_while_searching(false, |documents| {
        let clauses = (0..2).map(|clause| {
            let members = vec![posting(clause), posting(clause + 2)];
            PostingIterator::same_position_union("group".to_string(), clause, clause, members)
                .unwrap()
        });
        Wand::new(Operator::And, clauses, documents, UnitScorer)
            .with_bulk_and_mode(BulkAndMode::On)
            .search(&FtsSearchParams::new(), &NoOpMetricsCollector)
            .map(drop)
    });
    assert_stopped_early(outcome.await);
}

/// The leaves of boolean, boost and multi-match queries.
#[rstest]
#[tokio::test]
async fn dropped_compound_leaf_stops(#[values(1, 2)] num_terms: u32) {
    let outcome = drop_while_searching(false, move |documents| {
        let params = FtsSearchParams::new();
        let metrics = NoOpMetricsCollector;
        if num_terms == 1 {
            let mut cursor =
                SingleTermCursor::new(posting(0), documents, scorer(), &params, &metrics);
            while cursor.next()?.is_some() {}
        } else {
            let postings = (0..num_terms).map(posting).collect();
            let mut cursor = WandCursor::new(
                Operator::Or,
                postings,
                documents,
                scorer(),
                &params,
                &metrics,
            );
            while cursor.next()?.is_some() {}
        }
        Ok(())
    });
    assert_stopped_early(outcome.await);
}

/// One MUST term with a SHOULD term.
#[tokio::test]
async fn dropped_required_optional_search_stops() {
    let outcome = drop_while_searching(false, |documents| {
        let scorer = scorer();
        let mut layout = reqopt::Layout::new(1);
        layout.push_new();
        let (mut required, mut optional) = (posting(0), posting(1));
        reqopt::score::<false, _>(
            layout,
            documents,
            (&mut required, &scorer),
            std::iter::once((&mut optional, scorer.as_ref())),
            &NoOpMetricsCollector,
            || f32::NEG_INFINITY,
            |_, _| Ok(ControlFlow::Continue(())),
        )
        .map(drop)
    });
    assert_stopped_early(outcome.await);
}

/// The candidate loop can run through whole posting lists without a match, so
/// it must check for itself.
#[tokio::test]
async fn cancelled_conjunction_without_matches_stops() {
    let (dropped, dropped_rx) = mpsc::channel();
    let (started_tx, started) = oneshot::channel();
    let (finished_tx, finished) = oneshot::channel();
    let task = spawn_cpu(move || {
        started_tx.send(()).unwrap();
        dropped_rx.recv().unwrap();
        let docs = CostOnlyDocuments {
            total_docs: NUM_DOCS as usize,
            visible_cost_upper_bound: NUM_DOCS as usize,
        };
        let disjoint = (0..2).map(|term| {
            let doc_ids = (term..NUM_DOCS).step_by(2).collect();
            let list = generate_posting_list(doc_ids, 1.0, None, true);
            PostingIterator::new(format!("t{term}"), term, term, list, docs.len())
        });
        let mut wand = Wand::new(Operator::And, disjoint, &docs, UnitScorer);
        let result = wand.next().map(drop);
        finished_tx
            .send((result, wand.lead[0].current_doc_id()))
            .unwrap();
        Ok::<_, Error>(())
    });
    started.await.unwrap();
    drop(task);
    dropped.send(()).unwrap();
    let (result, position) = finished.await.unwrap();
    assert_stopped_early((result, 0));
    assert_eq!(
        position,
        Some(0),
        "the search moved on after its cancellation"
    );
}
