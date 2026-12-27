// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use lance_core::{Error, Result, datatypes::Schema};
use lance_io::storage::Path;
use lance_io::storage::{Storage, StorageParams};
use lance_table::format::BasePath;

use super::{WriteMode, WriteParams, WriteParamsWithSession};
use crate::base::{log_unregistered_base_scoped_options, matching_base_params};
use crate::blob::{ExternalBaseCandidate, ExternalBaseResolver};
use crate::{Table, TableSession};

/// Reserved base id that refers to the dataset's primary storage in
/// [`WriteParams::target_bases`]. Added bases are assigned ids starting from 1,
/// but shallow clones and branches can register their source as base 0, so that
/// base cannot be a write target. Files written through a primary slot carry no
/// base id, exactly like a write without target bases.
pub const PRIMARY_BASE_ID: u32 = 0;

/// Validate initial base uniqueness and assign IDs to bases whose ID is zero.
///
/// Zero is both the automatic-assignment marker for `initial_bases` and the
/// ID that selects primary storage in `target_bases`, so a registered base
/// must never take it. Explicit IDs are reserved before any automatic ID is
/// chosen, which keeps the result independent of the order the caller lists
/// the bases in. Existing manifest bindings are reserved for the same reason.
///
/// A new base may not reuse the name (when set) or the path of another new
/// base or of an existing one, the same rule `AddBase` applies.
///
/// Automatic IDs start after the highest existing ID, or at 1 when there are
/// no existing bases, so previously valid requests keep the IDs they received.
/// That range skips explicit IDs; once it is exhausted, allocation falls back
/// to the lowest free ID.
fn assign_initial_base_ids(
    initial_bases: &mut [BasePath],
    existing_base_paths: Option<&HashMap<u32, BasePath>>,
) -> Result<()> {
    let mut used_ids: BTreeSet<u32> = existing_base_paths
        .map(|bases| bases.keys().copied().collect())
        .unwrap_or_default();
    used_ids.insert(PRIMARY_BASE_ID);

    let mut explicit_ids = BTreeSet::new();
    let mut seen_names: HashMap<&str, &str> = HashMap::with_capacity(initial_bases.len());
    let mut seen_paths: HashMap<&str, Option<&str>> = HashMap::with_capacity(initial_bases.len());
    for base_path in initial_bases.iter() {
        if base_path.id != PRIMARY_BASE_ID {
            if let Some(existing) = existing_base_paths.and_then(|bases| bases.get(&base_path.id)) {
                return Err(Error::invalid_input(format!(
                    "Cannot register base ID {} for '{}': it is already bound to '{}'",
                    base_path.id, base_path.path, existing.path
                )));
            }
            if !explicit_ids.insert(base_path.id) {
                return Err(Error::invalid_input(format!(
                    "Duplicate explicit base ID {} in initial_bases. Base IDs must be unique.",
                    base_path.id
                )));
            }
        }

        if let Some(name) = base_path.name.as_deref() {
            if let Some(existing) = existing_base_paths.and_then(|bases| {
                bases
                    .values()
                    .filter(|existing| existing.name.as_deref() == Some(name))
                    .min_by_key(|existing| existing.id)
            }) {
                return Err(Error::invalid_input(format!(
                    "Cannot register base name '{}' for '{}': it is already used by base ID {} ('{}')",
                    name, base_path.path, existing.id, existing.path
                )));
            }
            if let Some(previous_path) = seen_names.insert(name, base_path.path.as_str()) {
                return Err(Error::invalid_input(format!(
                    "Duplicate base name '{}' in initial_bases (used by '{}' and '{}'). Base names must be unique.",
                    name, previous_path, base_path.path
                )));
            }
        }

        if let Some(existing) = existing_base_paths.and_then(|bases| {
            bases
                .values()
                .filter(|existing| existing.path == base_path.path)
                .min_by_key(|existing| existing.id)
        }) {
            return Err(Error::invalid_input(format!(
                "Cannot register base path '{}' ({}): it is already registered as base ID {} ({})",
                base_path.path,
                describe_base_name(base_path.name.as_deref()),
                existing.id,
                describe_base_name(existing.name.as_deref())
            )));
        }
        if let Some(previous_name) =
            seen_paths.insert(base_path.path.as_str(), base_path.name.as_deref())
        {
            return Err(Error::invalid_input(format!(
                "Duplicate base path '{}' in initial_bases ({} and {}). Base paths must be unique.",
                base_path.path,
                describe_base_name(previous_name),
                describe_base_name(base_path.name.as_deref())
            )));
        }
    }

    used_ids.extend(explicit_ids);
    let mut next_above_max = existing_base_paths
        .and_then(|bases| bases.keys().max().copied())
        .map_or(Some(1), |max_id| max_id.checked_add(1));
    for base_path in initial_bases.iter_mut() {
        if base_path.id != PRIMARY_BASE_ID {
            continue;
        }
        let id = match next_above_max.and_then(|start| first_unused_at_or_above(start, &used_ids)) {
            Some(id) => {
                next_above_max = id.checked_add(1);
                id
            }
            None => {
                // No ID above the highest existing one remains, so the free
                // IDs can only be below that range.
                next_above_max = None;
                BasePath::unused_id(used_ids.iter().copied())?
            }
        };
        base_path.id = id;
        used_ids.insert(id);
    }
    Ok(())
}

/// Render an optional base name for error messages.
fn describe_base_name(name: Option<&str>) -> String {
    name.map_or_else(|| "unnamed".to_string(), |name| format!("name '{name}'"))
}

/// Find the first ID at or above `start` that is not in `used_ids`.
///
/// Returns `None` when every ID from `start` through `u32::MAX` is used.
fn first_unused_at_or_above(start: u32, used_ids: &BTreeSet<u32>) -> Option<u32> {
    let mut candidate = start;
    for &used_id in used_ids.range(start..) {
        if used_id != candidate {
            return Some(candidate);
        }
        candidate = candidate.checked_add(1)?;
    }
    Some(candidate)
}

pub async fn validate_and_resolve_target_bases<S: AsRef<TableSession> + Clone>(
    params: &mut WriteParamsWithSession<S>,
    existing_base_paths: Option<&HashMap<u32, BasePath>>,
) -> Result<Option<Vec<TargetBaseInfo>>> {
    // Step 1: Validations
    if !matches!(params.mode, WriteMode::Create) && params.initial_bases.is_some() {
        return Err(Error::invalid_input(format!(
            "Cannot register new bases in {:?} mode. Only CREATE mode can register new bases.",
            params.mode
        )));
    }

    if params.target_base_names_or_paths.is_some() && params.target_bases.is_some() {
        return Err(Error::invalid_input(
            "Cannot specify both target_base_names_or_paths and target_bases. Use one or the other.",
        ));
    }

    if params.target_all_bases.is_some() {
        return Err(Error::invalid_input(
            "target_all_bases requires dataset context to resolve; use the write or merge insert APIs to apply it.",
        ));
    }

    // Step 2: Assign IDs to initial_bases and add them to all_bases
    let mut all_bases: HashMap<u32, BasePath> = existing_base_paths.cloned().unwrap_or_default();
    if let Some(initial_bases) = &mut params.initial_bases {
        assign_initial_base_ids(initial_bases, existing_base_paths)?;
        for base_path in initial_bases.iter() {
            all_bases.insert(base_path.id, base_path.clone());
        }
    }
    log_unregistered_base_scoped_options(
        params.store_params.as_ref(),
        &all_bases,
        log::Level::Warn,
    );

    // Step 3: Resolve target_base_names_or_paths to IDs
    let target_base_ids = if let Some(ref names_or_paths) = params.target_base_names_or_paths {
        let mut resolved_ids = Vec::with_capacity(names_or_paths.len());
        for reference in names_or_paths {
            let ref_str = reference.as_str();
            let mut matching: Vec<(&u32, &BasePath)> = all_bases
                .iter()
                .filter(|(_, base)| base.name.as_deref() == Some(ref_str) || base.path == ref_str)
                .collect();
            match matching.as_slice() {
                [] => {
                    return Err(Error::invalid_input(format!(
                        "Base reference '{}' not found in available bases",
                        ref_str
                    )));
                }
                [(id, _)] => resolved_ids.push(**id),
                _ => {
                    matching.sort_unstable_by_key(|(id, _)| **id);
                    let candidates = matching
                        .iter()
                        .map(|(id, base)| {
                            format!(
                                "{id} -> '{}' ({})",
                                base.path,
                                describe_base_name(base.name.as_deref())
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(Error::invalid_input(format!(
                        "Ambiguous base reference '{}' matches multiple bases: {}",
                        ref_str, candidates
                    )));
                }
            }
        }
        Some(resolved_ids)
    } else {
        params.target_bases.clone()
    };

    // Step 4: Prepare TargetBaseInfo structs
    let store_registry = params.store_registry();

    if let Some(target_bases) = &target_base_ids {
        // An empty list would panic in round-robin selection; reject it
        // instead of silently writing to primary storage.
        if target_bases.is_empty() {
            return Err(Error::invalid_input(
                "target_bases cannot be empty. Omit the option to write to primary storage.",
            ));
        }
        let mut bases_info = Vec::new();

        for &target_base_id in target_bases {
            let base_path = all_bases.get(&target_base_id).ok_or_else(|| {
                Error::invalid_input(format!(
                    "Target base ID {} not found in available bases",
                    target_base_id
                ))
            })?;
            // The writer would record these files as primary storage, where no
            // reader finds them.
            if target_base_id == PRIMARY_BASE_ID {
                return Err(Error::invalid_input(format!(
                    "Target base '{}' has ID 0, the source this dataset was cloned or branched from, \
                     and cannot be written to. Write to primary storage or another base.",
                    base_path.path
                )));
            }

            let store_params = write_store_params_for_base(params, base_path)?;
            let (target_storage, extracted_path) = Storage::from_uri_and_params(
                store_registry.clone(),
                &base_path.path,
                &store_params,
            )
            .await?;

            bases_info.push(TargetBaseInfo {
                base_id: target_base_id,
                storage: target_storage,
                base_dir: extracted_path,
                is_dataset_root: base_path.is_dataset_root,
            });
        }

        Ok(Some(bases_info))
    } else {
        Ok(None)
    }
}

/// Like [`validate_and_resolve_target_bases`], but also resolves references to
/// the dataset's primary storage: base id [`PRIMARY_BASE_ID`] in
/// `target_bases`, or an entry equal to `primary_uri` in
/// `target_base_names_or_paths`. Primary slots participate in the round-robin
/// like any other target base; files written through them carry no base id.
pub async fn validate_and_resolve_target_bases_with_primary<S: AsRef<TableSession> + Clone>(
    params: &mut WriteParamsWithSession<S>,
    existing_base_paths: Option<&HashMap<u32, BasePath>>,
    primary_storage: &Arc<Storage>,
    primary_base_dir: &Path,
    primary_uri: &str,
) -> Result<Option<Vec<TargetBaseInfo>>> {
    // Expand an all-bases request into an explicit id list (primary first,
    // then registered bases in ascending id order) and continue below.
    if let Some(include_primary) = params.target_all_bases {
        if params.target_bases.is_some() || params.target_base_names_or_paths.is_some() {
            return Err(Error::invalid_input(
                "Cannot specify target_all_bases together with target_bases or target_base_names_or_paths.",
            ));
        }
        let mut ids: Vec<u32> = existing_base_paths
            .map(|bases| bases.keys().copied().collect())
            .unwrap_or_default();
        // CREATE mode registers initial_bases in the same write; assign their
        // ids here (reserving explicit ids before automatic ones) so they join
        // the rotation.
        if let Some(initial_bases) = &mut params.initial_bases {
            assign_initial_base_ids(initial_bases, existing_base_paths)?;
            ids.extend(initial_bases.iter().map(|base_path| base_path.id));
        }
        ids.sort_unstable();
        ids.dedup();
        if include_primary {
            ids.insert(0, PRIMARY_BASE_ID);
        }
        if ids.is_empty() {
            return Err(Error::invalid_input(
                "target_all_bases found no registered bases and include_primary is false. \
                 Register bases or include primary storage.",
            ));
        }
        params.target_bases = Some(ids);
        params.target_all_bases = None;
    }

    let has_primary_ids = params
        .target_bases
        .as_ref()
        .is_some_and(|ids| ids.contains(&PRIMARY_BASE_ID));
    let has_primary_refs = params
        .target_base_names_or_paths
        .as_ref()
        .is_some_and(|refs| refs.iter().any(|r| r == primary_uri));
    if !has_primary_ids && !has_primary_refs {
        return validate_and_resolve_target_bases(params, existing_base_paths).await;
    }

    // The delegate below may be skipped when only primary slots remain, so
    // validate mutual exclusion here as well.
    if params.target_base_names_or_paths.is_some() && params.target_bases.is_some() {
        return Err(Error::invalid_input(
            "Cannot specify both target_base_names_or_paths and target_bases. Use one or the other.",
        ));
    }

    // Strip the primary slots, resolve the remaining references through the
    // normal path, then splice the primary slots back into their original
    // positions so the round-robin order matches what the caller asked for.
    let is_primary_slot: Vec<bool> = if let Some(ids) = &params.target_bases {
        ids.iter().map(|id| *id == PRIMARY_BASE_ID).collect()
    } else {
        params
            .target_base_names_or_paths
            .as_ref()
            .unwrap()
            .iter()
            .map(|r| r == primary_uri)
            .collect()
    };

    let mut shim = params.clone();
    if let Some(ids) = &params.target_bases {
        let rest: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|id| *id != PRIMARY_BASE_ID)
            .collect();
        shim.target_bases = if rest.is_empty() { None } else { Some(rest) };
    } else {
        let rest: Vec<String> = params
            .target_base_names_or_paths
            .as_ref()
            .unwrap()
            .iter()
            .filter(|r| *r != primary_uri)
            .cloned()
            .collect();
        shim.target_base_names_or_paths = if rest.is_empty() { None } else { Some(rest) };
    }

    let resolved_rest = validate_and_resolve_target_bases(&mut shim, existing_base_paths).await?;
    // The delegate assigns ids to initial_bases in place; propagate that side
    // effect back so CREATE-mode transactions register properly assigned ids.
    params.initial_bases = shim.initial_bases;

    let mut rest_iter = resolved_rest.unwrap_or_default().into_iter();
    let mut bases_info = Vec::with_capacity(is_primary_slot.len());
    for is_primary in is_primary_slot {
        if is_primary {
            bases_info.push(TargetBaseInfo {
                base_id: PRIMARY_BASE_ID,
                storage: primary_storage.clone(),
                base_dir: primary_base_dir.clone(),
                is_dataset_root: true,
            });
        } else {
            bases_info.push(rest_iter.next().ok_or_else(|| {
                Error::internal("target base resolution returned fewer bases than requested")
            })?);
        }
    }
    Ok(Some(bases_info))
}

/// Open the object stores of a create's `initial_bases`, keyed by their
/// caller-assigned ids.
///
/// A grouped create writes each group's files straight to the group's base;
/// `AddBase` mints the ids at apply, so the writer only needs the resolved
/// stores here. Auto-assigned ids must already be assigned (the write resolves
/// target bases before calling this).
pub async fn resolve_initial_base_targets<S: AsRef<TableSession> + Clone>(
    params: &WriteParamsWithSession<S>,
) -> Result<Vec<TargetBaseInfo>> {
    let initial_bases = params.initial_bases.as_deref().unwrap_or(&[]);
    let store_registry = params.store_registry();
    let mut targets = Vec::with_capacity(initial_bases.len());
    for base_path in initial_bases {
        if base_path.id == PRIMARY_BASE_ID {
            return Err(Error::invalid_input(format!(
                "initial base '{}' has no assigned id; resolve initial bases before opening them",
                base_path.path
            )));
        }
        let store_params = write_store_params_for_base(params, base_path)?;
        let (storage, base_dir) =
            Storage::from_uri_and_params(store_registry.clone(), &base_path.path, &store_params)
                .await?;
        targets.push(TargetBaseInfo {
            base_id: base_path.id,
            storage,
            base_dir,
            is_dataset_root: base_path.is_dataset_root,
        });
    }
    Ok(targets)
}

/// Resolve the object stores and data directories of registered false bases a
/// grouped overwrite writes to, keyed by base id.
///
/// A grouped overwrite places each group's files on the base its explicit spec
/// names; those bases are already registered on the dataset, so they are
/// resolved through the dataset's own storage bindings (the same bindings the
/// writer uses). The returned targets carry the data directory as `base_dir`,
/// matching `is_dataset_root = false`, so failed writes and commits reclaim
/// their files through the right store.
pub async fn resolve_registered_base_targets(
    dataset: &Table,
    base_ids: &[u32],
) -> Result<Vec<TargetBaseInfo>> {
    let mut targets = Vec::new();
    let mut seen = HashSet::new();
    for &base_id in base_ids {
        if !seen.insert(base_id) {
            continue;
        }
        let base = dataset.manifest.base_paths.get(&base_id).ok_or_else(|| {
            Error::invalid_input(format!(
                "column-group write targets base id {base_id}, which is not registered in \
                     the dataset's base_paths"
            ))
        })?;
        if base.is_dataset_root {
            return Err(Error::invalid_input(format!(
                "base id {base_id} at '{}' is a dataset-root-layout (is_dataset_root=true) \
                 base; column-group data may only live at the dataset root or on a data-only \
                 (is_dataset_root=false) base",
                base.path
            )));
        }
        let storage = dataset.storage(Some(base_id)).await?;
        let data_dir = dataset.view().data_file_dir_for_base(Some(base_id))?;
        targets.push(TargetBaseInfo {
            base_id,
            storage,
            base_dir: data_dir,
            is_dataset_root: false,
        });
    }
    Ok(targets)
}

fn write_store_params_for_base<S>(
    params: &WriteParamsWithSession<S>,
    base_path: &BasePath,
) -> Result<StorageParams> {
    // Per-URI bindings are used as-is and matched the way reads match them, so
    // a file is written to the store it is later read from. Otherwise the
    // write-level default params are resolved for the base scope:
    // `base_<id>.<key>` storage options overlay the shared defaults for that base.
    if let Some(store_params) =
        matching_base_params(&base_path.path, params.base_store_params.as_ref())?
    {
        return Ok(store_params);
    }
    Ok(default_params_for_base(
        params.store_params.as_ref(),
        base_path,
    ))
}

/// The write-level default params scoped to `base_path`.
fn default_params_for_base(
    store_params: Option<&StorageParams>,
    base_path: &BasePath,
) -> StorageParams {
    let default_params = store_params.cloned().unwrap_or_default();
    match default_params.scoped_to_base(Some(base_path.id)) {
        Cow::Owned(scoped_params) => scoped_params,
        Cow::Borrowed(_) => default_params,
    }
}

/// Fill in the storage bindings a write onto an open `table` leaves out, so its
/// target bases open with the params the table reads them with.
///
/// Every base is matched against the bindings the commit gives the returned
/// table: the table's own, overlaid by the caller's. Explicit `store_params`
/// keep applying to every base that neither binds.
pub(super) fn inherit_table_bindings(params: &mut WriteParams, table: &Table) -> Result<()> {
    if params.session.is_none() {
        params.session = Some(table.session());
    }
    let mut effective = table
        .state
        .base_store_params
        .as_deref()
        .cloned()
        .unwrap_or_default();
    if let Some(caller) = &params.base_store_params {
        effective.extend(caller.iter().map(|(k, v)| (k.clone(), v.clone())));
    }
    // Resolve every base before adding any entry, so one base's entry never
    // becomes a prefix match for a base nested under it.
    let mut resolved = HashMap::new();
    for base in table.manifest.base_paths.values() {
        let store_params = match matching_base_params(&base.path, Some(&effective))? {
            Some(store_params) => store_params,
            None if params.store_params.is_some() => {
                default_params_for_base(params.store_params.as_ref(), base)
            }
            None => table.store_params_for_base(Some(base)),
        };
        resolved.insert(base.path.clone(), store_params);
    }
    params
        .base_store_params
        .get_or_insert_default()
        .extend(resolved);
    Ok(())
}

#[doc(hidden)]
pub async fn blob_v2_external_base_resolver(
    dataset: Option<&Table>,
    params: &WriteParams,
    schema: &Schema,
) -> Result<Option<Arc<ExternalBaseResolver>>> {
    let owner = dataset.map(|table| (table.state.storage.as_ref(), &table.state.base));
    blob_base_resolver(dataset, params, schema, owner).await
}

pub async fn blob_base_resolver(
    dataset: Option<&Table>,
    params: &WriteParams,
    schema: &Schema,
    owner: Option<(&Storage, &Path)>,
) -> Result<Option<Arc<ExternalBaseResolver>>> {
    if !schema.fields_pre_order().any(|field| field.is_blob_v2()) {
        return Ok(None);
    }
    let store_registry = dataset
        .map(|table| table.session().store_registry())
        .unwrap_or_else(|| params.store_registry());
    let existing = dataset.into_iter().flat_map(|table| {
        table
            .manifest
            .base_paths
            .values()
            .map(move |base| Ok((base, table.store_params_for_base(Some(base)))))
    });
    let initial = params
        .initial_bases
        .iter()
        .flatten()
        .map(|base| Ok((base, write_store_params_for_base(params, base)?)));
    let mut candidates = Vec::new();
    let mut seen = HashSet::new();
    let mut nested = HashMap::new();
    let bindings = existing.chain(initial).collect::<Result<Vec<_>>>()?;
    for (base, store_params) in bindings {
        let (store, path) =
            Storage::from_uri_and_params(store_registry.clone(), &base.path, &store_params).await?;
        if let Some((primary, root)) = owner
            && let Some(reason) = crate::blob::managed::nested_base_error(
                primary,
                root,
                base,
                &store.store_prefix,
                &path,
            )
            .await?
        {
            nested.insert(base.id, reason);
        }
        if !base.is_dataset_root && seen.insert(base.id) {
            candidates.push(ExternalBaseCandidate {
                base_id: base.id,
                store_prefix: store.store_prefix.clone(),
                base_path: path,
                store_params,
            });
        }
    }
    let mut resolver = ExternalBaseResolver::new(candidates, store_registry);
    resolver.nested_managed_bases = nested;
    resolver.unregistered_external_blob_policy = dataset
        .map(|dataset| dataset.state.session.as_ref())
        .or(params.session.as_deref())
        .map(|session| session.unregistered_external_blob_policy())
        .unwrap_or_default();
    resolver.registered_base_ids = dataset
        .into_iter()
        .flat_map(|dataset| dataset.manifest.base_paths.keys().copied())
        .chain(params.initial_bases.iter().flatten().map(|base| base.id))
        .collect();
    Ok(Some(Arc::new(resolver)))
}

#[derive(Clone)]
pub struct TargetBaseInfo {
    /// The registered base id, or [`PRIMARY_BASE_ID`] for the dataset's
    /// primary storage.
    pub base_id: u32,
    pub storage: Arc<Storage>,
    /// The base directory path (without /data subdirectory)
    pub base_dir: Path,
    /// Whether this base path is a dataset root.
    /// If true, /data will be added when creating file paths.
    /// If false, files will be written directly to base_dir.
    pub is_dataset_root: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case::duplicate_name_in_existing_manifest(
        HashMap::from([
            (
                3,
                BasePath::new(
                    3,
                    "memory://analytics-a".to_string(),
                    Some("analytics".to_string()),
                    true,
                ),
            ),
            (
                7,
                BasePath::new(
                    7,
                    "memory://analytics-b".to_string(),
                    Some("analytics".to_string()),
                    true,
                ),
            ),
            (
                9,
                BasePath::new(
                    9,
                    "memory://unique".to_string(),
                    Some("unique".to_string()),
                    true,
                ),
            ),
        ]),
        "analytics",
        &[
            "3 -> 'memory://analytics-a' (name 'analytics')",
            "7 -> 'memory://analytics-b' (name 'analytics')",
        ],
    )]
    #[case::duplicate_path_in_existing_manifest(
        HashMap::from([
            (
                3,
                BasePath::new(
                    3,
                    "memory://shared".to_string(),
                    Some("first".to_string()),
                    true,
                ),
            ),
            (
                7,
                BasePath::new(
                    7,
                    "memory://shared".to_string(),
                    Some("second".to_string()),
                    true,
                ),
            ),
        ]),
        "memory://shared",
        &[
            "3 -> 'memory://shared' (name 'first')",
            "7 -> 'memory://shared' (name 'second')",
        ],
    )]
    #[case::name_matches_other_base_path(
        HashMap::from([
            (
                3,
                BasePath::new(
                    3,
                    "memory://a".to_string(),
                    Some("memory://b".to_string()),
                    true,
                ),
            ),
            (
                7,
                BasePath::new(
                    7,
                    "memory://b".to_string(),
                    Some("other".to_string()),
                    true,
                ),
            ),
        ]),
        "memory://b",
        &[
            "3 -> 'memory://a' (name 'memory://b')",
            "7 -> 'memory://b' (name 'other')",
        ],
    )]
    #[tokio::test]
    async fn test_target_base_resolution_rejects_ambiguous_reference(
        #[case] existing: HashMap<u32, BasePath>,
        #[case] reference: &str,
        #[case] expected_candidates: &[&str],
    ) {
        let mut params = WriteParams {
            mode: WriteMode::Append,
            target_base_names_or_paths: Some(vec![reference.to_string()]),
            ..Default::default()
        };

        let result = validate_and_resolve_target_bases(&mut params, Some(&existing)).await;
        let Err(err) = result else {
            panic!("expected ambiguous base reference '{reference}' to be rejected");
        };
        assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("Ambiguous base reference"), "{msg}");
        assert!(msg.contains(reference), "{msg}");
        // Candidates are listed in ID order, whatever order the map yields.
        assert!(msg.contains(&expected_candidates.join(", ")), "{msg}");
    }

    #[tokio::test]
    async fn test_unambiguous_bases_and_unnamed_bases_succeed() {
        // Multiple unnamed bases with distinct paths must not collide.
        let mut create_params = WriteParams {
            mode: WriteMode::Create,
            initial_bases: Some(vec![
                BasePath::new(0, "memory://unnamed-a".to_string(), None, true),
                BasePath::new(0, "memory://unnamed-b".to_string(), None, true),
                // Single base whose name matches its own path is unambiguous.
                BasePath::new(
                    0,
                    "memory://self-named".to_string(),
                    Some("memory://self-named".to_string()),
                    true,
                ),
            ]),
            target_base_names_or_paths: Some(vec![
                "memory://unnamed-b".to_string(),
                "memory://self-named".to_string(),
            ]),
            ..Default::default()
        };
        let resolved = validate_and_resolve_target_bases(&mut create_params, None)
            .await
            .unwrap()
            .unwrap();
        let ids: Vec<u32> = resolved.iter().map(|b| b.base_id).collect();
        assert_eq!(ids, vec![2, 3]);

        // Pre-existing manifests with duplicate names can still target unambiguous
        // names or explicit IDs in Append mode.
        let existing = HashMap::from([
            (
                3,
                BasePath::new(
                    3,
                    "memory://analytics-a".to_string(),
                    Some("analytics".to_string()),
                    true,
                ),
            ),
            (
                7,
                BasePath::new(
                    7,
                    "memory://analytics-b".to_string(),
                    Some("analytics".to_string()),
                    true,
                ),
            ),
            (
                9,
                BasePath::new(
                    9,
                    "memory://unique".to_string(),
                    Some("unique".to_string()),
                    true,
                ),
            ),
        ]);

        let mut by_name = WriteParams {
            mode: WriteMode::Append,
            target_base_names_or_paths: Some(vec!["unique".to_string()]),
            ..Default::default()
        };
        let resolved = validate_and_resolve_target_bases(&mut by_name, Some(&existing))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].base_id, 9);

        let mut by_id = WriteParams {
            mode: WriteMode::Append,
            target_bases: Some(vec![7]),
            ..Default::default()
        };
        let resolved = validate_and_resolve_target_bases(&mut by_id, Some(&existing))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].base_id, 7);
    }
}
