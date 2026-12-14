// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What *content* a rebase must produce, as opposed to whether it was allowed.
//!
//! The invariants in [`super::invariants`] check that a committed dataset is
//! structurally coherent, and the grid in [`super::cases`] checks the verdict.
//! Neither says anything about the rows. A rebase that produced the right number
//! of structurally valid rows with the wrong values in them passes both, because
//! the only row-count assertion compares a scan against the manifest's own
//! accounting — which is self-referential.
//!
//! This module supplies the missing oracle, and it is stated per isolation
//! level, because "the right content" is exactly what an isolation level defines.
//!
//! # The contract
//!
//! Under [`Isolation::Serializable`] — which Lance intends to offer, and which
//! does not exist yet — the rule is clean: if `ours` rebases over `theirs` and
//! lands, the result must equal *some* serial execution of the two. Here we
//! check the one serial order a rebase is modelling, `theirs` then `ours`:
//!
//! ```text
//! rebased: fixture -> stage ours -> commit theirs -> commit ours (rebasing)
//! serial:  fixture -> commit theirs -> stage ours -> commit ours (no rebase)
//! ```
//!
//! Under snapshot isolation the rule is weaker, and the difference is the whole
//! point: a transaction may keep values it computed at its read version. A merge
//! insert that decided "this key is absent, so insert" at v2 is entitled to
//! still insert at v4, even though re-running it at v4 would have found the key
//! and updated instead. Serial execution and a correct rebase then legitimately
//! disagree.
//!
//! So the oracle is a serializability check, and the pairs where legacy is
//! weaker than serializable are named in [`EXEMPT`], each with the reason it
//! diverges. That list is not debt to be paid down: it is the measured gap
//! between what legacy does and what `Serializable` would require, which is the
//! input the configurable-isolation work needs. When levels land, each exemption
//! becomes a rule that holds at snapshot and is asserted at serializable.

use std::sync::Arc;

use arrow_cast::display::{ArrayFormatter, FormatOptions};
use lance_table::system_index::is_system_index;

use super::Isolation;
use super::scenarios::{Placement, Scenario, fixture_for};
use crate::Dataset;
use crate::index::DatasetIndexExt;

/// Ordered pairs where a correct rebase legitimately differs from serial
/// execution, with the reason it does.
///
/// A pair belongs here only when the divergence is *correct* under snapshot
/// isolation. A pair that diverges because the code is wrong belongs in
/// `cases::KNOWN_BUGS` instead.
const EXEMPT: &[(Scenario, Scenario, &str)] = &[
    (
        Scenario::DataReplacement,
        Scenario::DataOverlay,
        NEWER_OVERLAY_WINS,
    ),
    (
        Scenario::ActionAddColumn,
        Scenario::Append,
        NEW_COLUMN_MISSES_NEW_ROWS,
    ),
    (
        Scenario::ActionAddColumn,
        Scenario::ActionAppend,
        NEW_COLUMN_MISSES_NEW_ROWS,
    ),
    (
        Scenario::ActionAddColumn,
        Scenario::ActionAppendAndConfig,
        NEW_COLUMN_MISSES_NEW_ROWS,
    ),
    (
        Scenario::ActionAddColumn,
        Scenario::ActionAppendAndIndex,
        NEW_COLUMN_MISSES_NEW_ROWS,
    ),
];

const NEW_COLUMN_MISSES_NEW_ROWS: &str = "a nullable column computes its values for the rows \
     it read, so rows appended concurrently read null in it. Serial execution adds the column \
     last and computes it for the appended rows too. Snapshot isolation permits this, as a \
     nullable add commuting with an append; serializable would not.";

const NEWER_OVERLAY_WINS: &str = "a data replacement tombstones the overlays its new base \
     values supersede, but deliberately keeps an overlay committed after its own snapshot, \
     because that overlay is the newer value (the `committed_version <= read_version` bound in \
     lance-table's `manifest_build` and `TombstoneFieldData`). Serial execution puts the \
     replacement last, so the replacement wins the cell; the rebase lets the overlay win. \
     Snapshot isolation permits this; serializable would not.";

/// Assert that `rebased` holds the content a rebase of `ours` over `theirs`
/// should produce.
///
/// Runs the same two operations serially from a fresh fixture and compares. A
/// no-op for pairs listed in [`EXEMPT`].
pub(super) async fn check(
    isolation: Isolation,
    ours: Scenario,
    theirs: Scenario,
    placement: Placement,
    rebased: &Dataset,
    context: &str,
) {
    match isolation {
        // Legacy is measured, not specified. We assert the serializable rule
        // against it and record the gap, rather than pretending legacy defines
        // a level of its own.
        Isolation::Legacy => {}
    }
    if EXEMPT.iter().any(|(o, t, _)| *o == ours && *t == theirs) {
        return;
    }

    // Boxed: this runs two commit sequences and would otherwise trip `clippy::large_futures`.
    let Some(serial) = Box::pin(serial_execution(ours, theirs, placement)).await else {
        // The pair cannot be run serially — `theirs` alone fails, or `ours`
        // cannot be staged against the result. That is not evidence about the
        // rebase, so there is nothing to compare.
        return;
    };

    let expected = content(&serial).await;
    let actual = content(rebased).await;
    pretty_assertions::assert_eq!(
        actual,
        expected,
        "{context}: the rebased dataset does not hold the content serial execution \
         produces. If this divergence is correct under snapshot isolation, add the \
         pair to oracle::EXEMPT with the reason; if it is not, it is a bug.",
    );
}

/// Commit `theirs`, then stage and commit `ours` on top of the result, so
/// nothing ever rebases.
///
/// `theirs` is staged at the same placement the rebased run used; staging it
/// anywhere else would compare two different pairs of operations.
async fn serial_execution(
    ours: Scenario,
    theirs: Scenario,
    placement: Placement,
) -> Option<Dataset> {
    let base = fixture_for([ours, theirs]).await;
    let after_theirs = Arc::new(
        theirs
            .stage_with(&base, placement)
            .await
            .ok()?
            .commit(&base)
            .await
            .ok()?,
    );
    ours.stage(&after_theirs)
        .await
        .ok()?
        .commit(&after_theirs)
        .await
        .ok()
}

/// A dataset's rows as an order-independent, column-complete fingerprint.
///
/// Sorted rather than compared in scan order because fragment layout is not part
/// of the contract — a rewrite may reorder rows without changing the data. Every
/// column is included: sorting on one key column would not be a total order
/// after a scenario that overwrites that column's values, and comparing only
/// some columns is how a content oracle silently stops checking anything.
///
/// The schema is part of the fingerprint too, so a pair that disagrees about
/// which columns survive fails here rather than comparing the wrong things.
async fn content(dataset: &Dataset) -> Vec<String> {
    let batch = dataset
        .scan()
        .try_into_batch()
        .await
        .expect("a committed dataset scans");

    let header = batch
        .schema()
        .fields()
        .iter()
        .map(|field| field.name().clone())
        .collect::<Vec<_>>()
        .join(",");

    let options = FormatOptions::default().with_null("∅");
    let formatters = batch
        .columns()
        .iter()
        .map(|column| {
            ArrayFormatter::try_new(column.as_ref(), &options)
                .expect("scan results are formattable")
        })
        .collect::<Vec<_>>();

    let mut rows = Vec::with_capacity(batch.num_rows() + 2);
    rows.push(format!("schema: {header}"));
    rows.push(format!(
        "metadata: {}",
        metadata_lines(dataset).await.join(" | ")
    ));
    for row in 0..batch.num_rows() {
        let cells = formatters
            .iter()
            .map(|formatter| formatter.value(row).to_string())
            .collect::<Vec<_>>();
        rows.push(cells.join(","));
    }
    // The schema and metadata header lines stay first; only the data rows sort.
    rows[2..].sort();
    rows
}

/// What a reader sees of the table besides its rows: each field's name, type,
/// nullability and metadata, the schema metadata, the dataset config, the
/// table metadata, and which indices exist over which fields. Index coverage
/// is left out on purpose: a rebased build legitimately covers less than a
/// serial one, and coverage loss only costs a scan. System indices are left
/// out too: whether a rebase leaves fragment-reuse or MemWAL state behind is
/// bookkeeping a serial run need not reproduce.
async fn metadata_lines(dataset: &Dataset) -> Vec<String> {
    let sorted = |map: &std::collections::HashMap<String, String>| {
        let mut entries: Vec<String> = map.iter().map(|(k, v)| format!("{k}={v}")).collect();
        entries.sort();
        entries.join(",")
    };
    let manifest = dataset.manifest();
    let mut lines: Vec<String> = manifest
        .schema
        .fields_pre_order()
        .map(|field| {
            format!(
                "field {} {} nullable={} {{{}}}",
                field.name,
                field.data_type(),
                field.nullable,
                sorted(&field.metadata)
            )
        })
        .collect();
    lines.push(format!(
        "schema_metadata {{{}}}",
        sorted(&manifest.schema.metadata)
    ));
    lines.push(format!("config {{{}}}", sorted(&manifest.config)));
    lines.push(format!(
        "table_metadata {{{}}}",
        sorted(&manifest.table_metadata)
    ));

    let indices = dataset.load_indices().await.expect("indices load");
    // An index with several segments appears once per segment; the set of
    // indices is what a reader sees.
    let mut index_lines: Vec<String> = indices
        .iter()
        .filter(|index| !is_system_index(index))
        .map(|index| {
            let fields = index
                .fields
                .iter()
                .map(|id| {
                    manifest
                        .schema
                        .field_by_id(*id)
                        .map_or_else(|| format!("<missing field {id}>"), |f| f.name.clone())
                })
                .collect::<Vec<_>>()
                .join(",");
            format!("index {} fields=[{fields}]", index.name)
        })
        .collect();
    index_lines.sort();
    index_lines.dedup();
    lines.extend(index_lines);
    lines
}

#[cfg(test)]
mod tests {
    use arrow_array::record_batch;
    use lance_index::IndexType;
    use lance_index::scalar::ScalarIndexParams;

    use super::content;
    use crate::dataset::InsertBuilder;
    use crate::index::DatasetIndexExt;

    #[tokio::test]
    async fn content_distinguishes_a_missing_index() {
        let data = record_batch!(("a", Int32, [1, 2, 3])).unwrap();
        let mut dataset = InsertBuilder::new("memory://")
            .execute(vec![data])
            .await
            .unwrap();
        let without_index = content(&dataset).await;

        dataset
            .create_index(
                &["a"],
                IndexType::Scalar,
                Some("a_idx".to_string()),
                &ScalarIndexParams::new("btree".to_string()),
                false,
            )
            .await
            .unwrap();
        let with_index = content(&dataset).await;

        assert_ne!(with_index, without_index);
    }
}
