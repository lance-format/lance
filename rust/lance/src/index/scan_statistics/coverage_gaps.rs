// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::HashMap;

use arrow_array::{cast::AsArray, types::UInt64Type};
use arrow_schema::DataType;
use futures::TryStreamExt;
use lance_core::{ROW_ADDR, utils::address::RowAddress};
use lance_index::vector::utils::is_finite;
use lance_index::{INDEX_AUXILIARY_FILE_NAME, metrics::NoOpMetricsCollector};
use lance_linalg::{distance::DistanceType, kernels::normalize_fsl};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;

use super::IndexScanSegmentStatistics;
use crate::dataset::rowids::row_id_index_for_translation;
use crate::index::{loading::DatasetIndexInternalExt, segment::segment_has_vector_details};
use crate::{Dataset, Error, Result};

pub(super) async fn count_missing_live_rows<'a>(
    dataset: &Dataset,
    first: &IndexMetadata,
    contributors: impl Iterator<
        Item = (
            &'a IndexMetadata,
            &'a IndexScanSegmentStatistics,
            &'a RoaringBitmap,
        ),
    >,
    covered: &RoaringBitmap,
    stale: &HashMap<u32, RoaringBitmap>,
) -> Result<Option<u64>> {
    if !segment_has_vector_details(first) {
        return Ok(None);
    }
    let Some(field) = first
        .keyed_field()
        .and_then(|field_id| dataset.schema().field_by_id(field_id))
    else {
        return Ok(None);
    };
    if !matches!(
        field.data_type(),
        DataType::FixedSizeList(values, _)
            if matches!(values.data_type(), DataType::Float16 | DataType::Float32 | DataType::Float64 | DataType::UInt8)
    ) {
        return Ok(None);
    }
    if covered.is_empty() {
        return Ok(Some(0));
    }
    let contributors = contributors.collect::<Vec<_>>();
    let Some((_, first_contributor, _)) = contributors.first() else {
        return Ok(None);
    };
    let Some(metric) = first_contributor.metric_type else {
        return Ok(None);
    };
    if contributors.iter().any(|(metadata, result, _)| {
        !segment_has_vector_details(metadata) || result.metric_type != Some(metric)
    }) {
        return Ok(None);
    }
    let column = dataset.schema().field_path(field.id)?;
    let mut missing = eligible_live_rows(dataset, &column, metric, covered, stale)
        .await
        .map_err(|error| Error::index(format!("scanning covered column '{column}': {error}")))?;
    let stable_ids = row_id_index_for_translation(dataset).await?;

    // Remove memberships only from fragments that this segment actually
    // covers. Repeated IDs and overlapping segments remove a row at most once.
    for (metadata, _, fragments) in contributors {
        let context = |error| {
            Error::index(format!(
                "segment {}, {INDEX_AUXILIARY_FILE_NAME}: {error}",
                metadata.uuid
            ))
        };
        let handle = dataset
            .open_vector_index_from_metadata(&column, metadata, &NoOpMetricsCollector)
            .await
            .map_err(|error| Error::index(format!("opening segment {}: {error}", metadata.uuid)))?;
        if handle.metric_type() != metric {
            return Ok(None);
        }
        let Some(mut batches) = handle.ivf_row_ids().await.map_err(context)? else {
            return Ok(None);
        };
        // What the segment stores is named by the version it was written at:
        // a row address from `VECTOR_ROW_ADDR_DOMAIN_VERSION` onward, which
        // already names the slot, and a row id before it, which has to be
        // resolved through the row id index first.
        let stores_addresses = metadata.results_are_row_addrs();
        while let Some(ids) = batches.try_next().await.map_err(context)? {
            for id in ids
                .iter()
                .flatten()
                .filter(|id| *id != RowAddress::TOMBSTONE_ROW)
            {
                let address = match &stable_ids {
                    Some(index) if !stores_addresses => {
                        let Some(address) = index.get(id).map_err(context)? else {
                            continue;
                        };
                        address
                    }
                    _ => RowAddress::from(id),
                };
                let fragment = address.fragment_id();
                if fragments.contains(fragment)
                    && let Some(rows) = missing.get_mut(&fragment)
                {
                    rows.remove(address.row_offset());
                }
            }
        }
    }
    Ok(Some(missing.values().map(RoaringBitmap::len).sum()))
}

async fn eligible_live_rows(
    dataset: &Dataset,
    column: &str,
    metric: DistanceType,
    covered: &RoaringBitmap,
    stale: &HashMap<u32, RoaringBitmap>,
) -> Result<HashMap<u32, RoaringBitmap>> {
    let ids: Vec<u64> = covered.iter().map(u64::from).collect();
    let fragments = dataset.load_fragments(&ids).await?;
    let mut scanner = dataset.scan();
    scanner
        .with_fragments(
            fragments
                .into_iter()
                .flatten()
                .map(Cow::into_owned)
                .collect(),
        )
        .with_row_address()
        .project(&[column])?;
    let mut batches = scanner.try_into_stream().await?;
    let mut eligible: HashMap<u32, RoaringBitmap> = HashMap::new();
    while let Some(batch) = batches.try_next().await? {
        let addresses = batch
            .column_by_name(ROW_ADDR)
            .and_then(|addresses| addresses.as_primitive_opt::<UInt64Type>())
            .ok_or_else(|| Error::index("coverage scan did not return uint64 row addresses"))?;
        let vectors = batch
            .column_by_name(column)
            .and_then(|vectors| vectors.as_fixed_size_list_opt())
            .ok_or_else(|| {
                Error::index(format!(
                    "coverage scan did not return vector column '{column}'"
                ))
            })?;
        // Match IVF builds: normalization determines how cosine vectors with
        // null elements and zero norms reach the finiteness check.
        let eligible_vectors = if metric == DistanceType::Cosine {
            is_finite(&normalize_fsl(vectors)?)
        } else {
            is_finite(vectors)
        };
        for (address, is_eligible) in addresses
            .values()
            .iter()
            .zip(eligible_vectors.values().iter())
        {
            let address = RowAddress::from(*address);
            let fragment = address.fragment_id();
            let offset = address.row_offset();
            if is_eligible
                && !stale
                    .get(&fragment)
                    .is_some_and(|rows| rows.contains(offset))
            {
                eligible.entry(fragment).or_default().insert(offset);
            }
        }
    }
    Ok(eligible)
}
