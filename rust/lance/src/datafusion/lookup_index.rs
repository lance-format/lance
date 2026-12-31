// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The scalar index an index join looks keys up in.
//!
//! DataFusion optimizer rules are synchronous, but whether an index can serve
//! a join depends on metadata loaded asynchronously, so [`load_lookup_index`]
//! loads it before optimization and [`IndexJoinRule`](super::index_join::IndexJoinRule)
//! holds the result.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::new_empty_array;
use lance_core::datatypes::format_field_path;
use lance_index::IndexCriteria;
use lance_index::metrics::NoOpMetricsCollector;
use lance_index::scalar::ScalarIndex;
use lance_table::format::Fragment;
use roaring::RoaringBitmap;

use crate::Result;
use crate::dataset::Dataset;
use crate::dataset::overlay::{collect_overlay_stale_rows_for_segment, overlaid_fragments};
use crate::index::DatasetIndexExt;
use crate::index::scalar::IndexDetails;
use crate::index::scalar_logical::{load_named_scalar_segments, open_named_scalar_index};
use crate::io::exec::column_width;

/// An opened index that can answer exact-equality [`ScalarIndex::lookup`]s on
/// one column.
#[derive(Debug)]
pub struct LookupIndex {
    // Coverage and stale rows are valid only for the snapshot used during discovery.
    dataset: Arc<Dataset>,
    /// Literal top-level name used in Arrow batches and DataFusion joins.
    pub column: String,
    /// Escaped field path used for schema and index resolution.
    pub column_path: String,
    pub index_name: String,
    pub index: Arc<dyn ScalarIndex>,
    /// Number of index segments the lookups search.
    pub segments: usize,
    /// Fragments covered by at least one segment of the index.
    pub coverage: RoaringBitmap,
    /// Rows of covered fragments whose index entries a data overlay committed
    /// after the index was built may have made stale, as fragment id to row
    /// offsets.
    pub stale_rows: HashMap<u32, RoaringBitmap>,
    /// Every live fragment of the snapshot.
    pub fragments: Arc<Vec<Fragment>>,
    /// The key's Arrow bytes per row, when an earlier scan of this version
    /// measured it.
    pub measured_key_bytes: Option<f64>,
}

impl LookupIndex {
    /// The snapshot whose index segments and overlay metadata were loaded together.
    pub fn dataset(&self) -> &Dataset {
        &self.dataset
    }
}

pub async fn load_lookup_index(
    dataset: &Arc<Dataset>,
    column: &str,
) -> Result<Option<LookupIndex>> {
    let column_path = format_field_path(&[column]);
    let Some(field) = dataset.schema().field(&column_path) else {
        return Ok(None);
    };
    let Some(metadata) = dataset
        .load_scalar_index(
            IndexCriteria::default()
                .for_column(&column_path)
                .supports_exact_equality(),
        )
        .await?
    else {
        return Ok(None);
    };
    // The exact-equality criteria let vector indices through, and opening one
    // as a scalar index fails.
    if metadata
        .index_details
        .as_ref()
        .is_some_and(|details| IndexDetails(details.clone()).is_vector())
    {
        return Ok(None);
    }
    let segments = load_named_scalar_segments(dataset, &column_path, &metadata.name).await?;
    if segments.is_empty() {
        return Ok(None);
    }
    let index =
        open_named_scalar_index(dataset, &column_path, &metadata.name, &NoOpMetricsCollector)
            .await?;
    // Exact-equality indices do not all implement lookup, and the trait has no
    // capability flag. A failed probe only rules out this optimization.
    if let Err(err) = index.lookup(new_empty_array(&field.data_type()), &NoOpMetricsCollector) {
        log::debug!("Skipping index join on '{column}': empty lookup failed: {err}");
        return Ok(None);
    }

    let mut coverage = RoaringBitmap::new();
    for segment in &segments {
        match &segment.fragment_bitmap {
            Some(bitmap) => coverage |= bitmap,
            // Without coverage the indexed rows are unknown, so nothing can be
            // routed around the index.
            None => return Ok(None),
        }
    }

    let fragments = dataset.load_all_fragments().await?;
    let overlaid = overlaid_fragments(&fragments);
    let mut stale_rows = HashMap::new();
    for segment in &segments {
        collect_overlay_stale_rows_for_segment(
            segment,
            &overlaid,
            &mut stale_rows,
            dataset.schema(),
        )?;
    }
    if dataset.manifest().uses_stable_row_ids()
        && segments
            .iter()
            .any(crate::index::provenance::legacy_row_id_coverage_requires_verification)
    {
        let staleness = dataset
            .legacy_row_id_scalar_staleness(&metadata.name)
            .await?;
        for segment in &segments {
            if let Some(seg_staleness) = staleness.get(&segment.uuid) {
                for (&frag_id, offsets) in &seg_staleness.stale_rows {
                    if coverage.contains(frag_id) {
                        *stale_rows.entry(frag_id).or_default() |= offsets;
                    }
                }
            }
        }
    }

    let key_field = arrow_schema::Field::from(field);
    let measured_key_bytes = column_width::resolve(
        &dataset.table_state.metadata_cache,
        dataset.manifest().version,
        dataset.table_state.manifest_location.e_tag.as_deref(),
        std::iter::once(&key_field),
    )
    .await
    .get(&key_field);

    Ok(Some(LookupIndex {
        dataset: dataset.clone(),
        column: column.to_string(),
        column_path,
        index_name: metadata.name,
        index,
        segments: segments.len(),
        coverage,
        stale_rows,
        fragments,
        measured_key_bytes,
    }))
}

#[cfg(test)]
mod tests {
    use arrow_array::types::Float32Type;
    use lance_datagen::{Dimension, array};
    use lance_index::IndexType;
    use lance_linalg::distance::MetricType;

    use super::*;
    use crate::index::vector::VectorIndexParams;
    use crate::utils::test::{DatagenExt, FragmentCount, FragmentRowCount};

    /// The exact-equality criteria select a vector index, but discovery must
    /// not open it as a scalar one.
    #[tokio::test]
    async fn test_lookup_index_skips_vector_index() {
        let mut dataset = lance_datagen::gen_batch()
            .col("vec", array::rand_vec::<Float32Type>(Dimension::from(8)))
            .into_ram_dataset(FragmentCount::from(1), FragmentRowCount::from(512))
            .await
            .unwrap();
        dataset
            .create_index(
                &["vec"],
                IndexType::Vector,
                None,
                &VectorIndexParams::ivf_flat(2, MetricType::L2),
                false,
            )
            .await
            .unwrap();
        let dataset = Arc::new(dataset);
        let criteria = IndexCriteria::default()
            .for_column("vec")
            .supports_exact_equality();
        assert!(dataset.load_scalar_index(criteria).await.unwrap().is_some());
        assert!(load_lookup_index(&dataset, "vec").await.unwrap().is_none());
    }
}
