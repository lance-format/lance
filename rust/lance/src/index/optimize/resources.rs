// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Bounded scalar maintenance without opening a cached, fully materialized index.

use std::{collections::HashSet, sync::Arc};

use lance_core::{Error, Result};
use lance_file::reader::FileReader;
use lance_index::{
    optimize::OptimizeOptions,
    resources::{
        IndexBuildResources,
        admission::{process_index_build_coordinator, resolve_index_build_options},
    },
    scalar::{
        BuiltinIndexType, ScalarIndexParams,
        bitmap::{BITMAP_ROW_ADDR_DOMAIN_VERSION, BITMAP_ROW_ID_DOMAIN_VERSION},
        btree::{BTREE_LOOKUP_NAME, BTreeParameters},
    },
};
use lance_io::{
    scheduler::{ScanScheduler, SchedulerConfig},
    utils::CachedFileSize,
};
use lance_table::format::IndexMetadata;
use roaring::RoaringBitmap;
use uuid::Uuid;

use crate::{
    Dataset,
    dataset::transaction::{Operation, TransactionBuilder},
    index::scalar::build_scalar_index_with_resources,
};

/// Return false when the invocation uses the existing unrestricted path.
pub(in crate::index) async fn optimize_indices(
    dataset: &mut Dataset,
    options: &OptimizeOptions,
) -> Result<bool> {
    let coordinator = process_index_build_coordinator();
    let resolved =
        resolve_index_build_options(options.index_build_options.clone(), coordinator.as_deref())?;
    if !resolved.is_bounded() {
        return Ok(false);
    }
    if options.max_rows_per_task.is_some()
        || options.max_rows_per_segment.is_some()
        || options.segment_size_ratio.is_some()
        || options.retrain
        || options.enable_partition_rebalancing
        || options.max_rows_to_consolidate.is_some()
        || options.segments_to_consolidate.is_some()
        || options.max_rows_to_upgrade.is_some()
    {
        return Err(Error::not_supported(
            "bounded scalar optimize supports unsplit append and merge maintenance",
        ));
    }
    let resources =
        IndexBuildResources::acquire(resolved, dataset.session.shared_spill_store()).await?;
    let threads = options
        .num_threads
        .map(|threads| {
            std::num::NonZeroUsize::new(threads).ok_or_else(|| {
                Error::invalid_input("OptimizeOptions::num_threads must be greater than zero")
            })
        })
        .transpose()?;
    let future = optimize_admitted(dataset, options, resources.clone());
    let driver_bytes = size_of_val(&future)
        .checked_add(4096)
        .ok_or_else(|| Error::invalid_input("optimize driver workspace overflow"))?;
    let _driver = resources
        .scratch_memory_pool()
        .reserve("optimize driver", driver_bytes)?;
    let invocation = resources.run(Box::pin(future));
    let result = match threads {
        Some(threads) => {
            lance_core::utils::tokio::with_compute_concurrency(threads, invocation).await
        }
        None => invocation.await,
    };
    tracing::debug!(resources = ?resources.statistics().snapshot(), success = result.is_ok(), "index optimize resources");
    result?;
    Ok(true)
}

fn kind(index: &IndexMetadata) -> Result<BuiltinIndexType> {
    let details = index.index_details.as_ref().ok_or_else(|| {
        Error::not_supported(format!(
            "bounded optimize requires explicit current index details: index='{}'",
            index.name
        ))
    })?;
    if details.type_url.ends_with("/lance.table.BTreeIndexDetails")
        && matches!(index.index_version, 0 | 1)
    {
        Ok(BuiltinIndexType::BTree)
    } else if details
        .type_url
        .ends_with("/lance.table.BitmapIndexDetails")
        && [
            BITMAP_ROW_ID_DOMAIN_VERSION as i32,
            BITMAP_ROW_ADDR_DOMAIN_VERSION as i32,
        ]
        .contains(&index.index_version)
    {
        Ok(BuiltinIndexType::Bitmap)
    } else {
        Err(Error::not_supported(format!(
            "bounded optimize has no current scalar pipeline for index='{}', details='{}', index_version={}",
            index.name, details.type_url, index.index_version
        )))
    }
}

async fn parameters(
    dataset: &Dataset,
    index: &IndexMetadata,
    kind: &BuiltinIndexType,
    scan: &Arc<ScanScheduler>,
    resources: &IndexBuildResources,
) -> Result<ScalarIndexParams> {
    let mut params = ScalarIndexParams::for_builtin(kind.clone());
    if *kind == BuiltinIndexType::BTree {
        let path = dataset
            .indices_dir()
            .join(index.uuid.to_string())
            .join(BTREE_LOOKUP_NAME);
        let file = scan
            .open_file_with_payload_read_budget(
                &path,
                0,
                &CachedFileSize::unknown(),
                resources.payload_read_budget(),
            )
            .await?;
        let (metadata, _metadata_owner) = FileReader::read_admitted_schema(&file).await?;
        let batch_size = metadata
            .metadata
            .get("batch_size")
            .ok_or_else(|| {
                Error::corrupt_file_named("btree_lookup", "missing batch_size metadata")
            })?
            .parse::<u64>()
            .map_err(|source| {
                Error::corrupt_file_named(
                    "btree_lookup",
                    format!("invalid batch_size metadata: {source}"),
                )
            })?;
        if batch_size == 0 {
            return Err(Error::corrupt_file_named(
                "btree_lookup",
                "batch_size=0 must be positive",
            ));
        }
        #[allow(deprecated)]
        let btree = BTreeParameters {
            zone_size: Some(batch_size),
            range_id: None,
        };
        params = params.with_params(&btree);
    }
    Ok(params)
}

async fn optimize_admitted(
    dataset: &mut Dataset,
    options: &OptimizeOptions,
    resources: Arc<IndexBuildResources>,
) -> Result<()> {
    super::super::resources::check_build_target(dataset)?;
    super::super::resources::check_publication_target(dataset)?;
    let indices = super::super::resources::read_indices(dataset, &resources).await?;
    if indices
        .value()
        .iter()
        .any(|index| index.name == lance_index::frag_reuse::FRAG_REUSE_INDEX_NAME)
    {
        return Err(Error::not_supported(
            "bounded scalar optimize requires direct fragment coverage",
        ));
    }
    let publication =
        super::super::resources::reserve_publication(dataset, indices.value(), &resources)?;
    let storage = dataset.table_state.storage.clone();
    let scan = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let selected = |index: &&IndexMetadata| {
        !lance_table::system_index::is_system_index(index)
            && options
                .index_names
                .as_ref()
                .is_none_or(|names| names.contains(&index.name))
    };
    // Validate every selected family and coverage declaration before creating
    // output for any name. Each trainer preflights its selected data files.
    for index in indices.value().iter().filter(selected) {
        kind(index)?;
        if index.base_id.is_some()
            || index.fields.len() != 1
            || !index.covering_fields.is_empty()
            || index.fragment_bitmap.is_none()
            || !index.local_fragment_aliases.is_empty()
            || index.clustering_id.is_some()
        {
            return Err(Error::not_supported(format!(
                "bounded scalar optimize requires a local single-column segment with known fragment coverage: index='{}'",
                index.name
            )));
        }
    }
    let mut names = indices
        .value()
        .iter()
        .filter(selected)
        .map(|index| index.name.as_str())
        .collect::<Vec<_>>();
    names.sort_unstable();
    names.dedup();
    let mut new_indices = Vec::with_capacity(names.len());
    let mut removed_indices = Vec::new();
    for name in names {
        let mut segments = indices
            .value()
            .iter()
            .filter(|index| index.name == name)
            .collect::<Vec<_>>();
        segments.sort_by_key(|index| (index.dataset_version, index.created_at, index.uuid));
        let reference = *segments
            .last()
            .ok_or_else(|| Error::internal("missing optimize reference segment"))?;
        let kind = kind(reference)?;
        if segments.iter().any(|segment| {
            self::kind(segment).is_ok_and(|other| other != kind)
                || segment.fields != reference.fields
        }) {
            return Err(Error::invalid_input(format!(
                "bounded optimize has inconsistent segments for index='{name}'"
            )));
        }
        let mut covered = RoaringBitmap::new();
        for segment in &segments {
            if let Some(bitmap) = &segment.fragment_bitmap {
                covered |= bitmap;
            }
        }
        let mut fragments = dataset.table_state.fragment_bitmap.as_ref() - &covered;
        let count = options
            .num_indices_to_merge
            .unwrap_or(1)
            .min(segments.len());
        if fragments.is_empty() && count <= 1 {
            continue;
        }
        // The trainer writes row addresses. Fold in any legacy row-ID
        // segments that would otherwise leave the logical index with mixed domains.
        let stable_row_ids = dataset.manifest.uses_stable_row_ids();
        let merge_start = segments.len() - count;
        let mut absorbed_uuids = HashSet::new();
        let absorbed = segments
            .into_iter()
            .enumerate()
            .filter_map(|(position, segment)| {
                let rebuild =
                    position >= merge_start || (stable_row_ids && !segment.results_are_row_addrs());
                (rebuild && absorbed_uuids.insert(segment.uuid)).then_some(segment)
            })
            .collect::<Vec<_>>();
        for segment in &absorbed {
            if let Some(bitmap) = &segment.fragment_bitmap {
                fragments |= bitmap & dataset.table_state.fragment_bitmap.as_ref();
            }
        }
        let field = dataset
            .schema()
            .field_by_id(reference.fields[0])
            .ok_or_else(|| {
                Error::invalid_input(format!("missing optimize field_id={}", reference.fields[0]))
            })?;
        let field_path = dataset.schema().field_path(field.id)?;
        let uuid = Uuid::new_v4();
        let params = parameters(dataset, reference, &kind, &scan, &resources).await?;
        let fragment_ids = fragments.iter().collect::<Vec<_>>();
        let created = build_scalar_index_with_resources(
            dataset,
            &field_path,
            uuid,
            &params,
            true,
            Some(&fragment_ids),
            options.progress.clone(),
            resources.clone(),
        )
        .await?;
        removed_indices.extend(absorbed.iter().map(|index| (*index).clone()));
        let details = Arc::new(created.index_details);
        let minor_version = super::super::segment::written_minor_version_for_segment(
            created.index_version as i32,
            &details,
        );
        new_indices.push(IndexMetadata {
            uuid,
            name: reference.name.clone(),
            fields: reference.fields.clone(),
            covering_fields: Vec::new(),
            dataset_version: dataset.manifest.version,
            fragment_bitmap: Some(fragments),
            index_details: Some(details),
            index_version: i32::try_from(created.index_version)
                .map_err(|_| Error::invalid_input("scalar index version exceeds i32"))?,
            created_at: Some(chrono::Utc::now()),
            base_id: None,
            minor_version,
            clustering_id: None,
            local_fragment_aliases: Default::default(),
            metadata: reference.metadata.clone(),
            files: Some(created.files),
        });
    }
    if new_indices.is_empty() {
        return Ok(());
    }
    let transaction = TransactionBuilder::new(
        dataset.manifest.version,
        Operation::CreateIndex {
            new_indices,
            removed_indices,
        },
    )
    .transaction_properties(options.transaction_properties.clone())
    .build();
    super::super::resources::commit(
        dataset,
        transaction,
        indices.value(),
        &resources,
        publication,
    )
    .await
}
