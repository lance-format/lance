// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

mod column_group_add_v2;
mod column_group_create_v2;
mod column_group_guards;
mod column_group_m6b_guards;
mod column_group_m8_guard;
mod column_group_optimize_guard;
mod column_group_overwrite_v2;
mod column_group_publish_restore;
mod column_group_regroup_v2;
mod column_group_spill;
mod column_group_wp5b;
mod column_group_wp6_c4;
mod column_group_wp6_digest;
mod column_group_wp9_followups;
mod column_group_wp9_gaps;
mod concurrent_read_write;
mod data_file_part;
#[cfg(feature = "substrait")]
mod dataset_aggregate;
mod dataset_blob;
mod dataset_blob_older_nulls;
mod dataset_clustering_metadata;
mod dataset_column_groups;
mod dataset_common;
mod dataset_concurrency_store;
mod dataset_extension_types;
mod dataset_fsl_fullzip;
mod dataset_fts_combined_fields;
mod dataset_fts_last_as_prefix;
mod dataset_fts_plan_state;
#[cfg(feature = "geo")]
mod dataset_geo;
mod dataset_index;
mod dataset_io;
mod dataset_json;
mod dataset_map_lookup;
mod dataset_memory_switch;
mod dataset_merge_update;
mod dataset_migrations;
mod dataset_overlay_index_masking;
mod dataset_read_budget;
mod dataset_read_budget_shapes;
mod dataset_read_snapshot;
mod dataset_scanner;
mod dataset_scanner_empty_prefilter;
mod dataset_scanner_knn;
mod dataset_scanner_knn_adaptive;
mod dataset_scanner_plans;
mod dataset_scanner_read;
mod dataset_scanner_rows;
mod dataset_scanner_scalar_index;
mod dataset_scanner_segments;
mod dataset_schema_evolution;
mod dataset_schema_evolution_indexed_cast;
#[cfg(feature = "substrait")]
mod dataset_substrait_map;
mod dataset_take_deletions;
mod dataset_transactions;
mod dataset_versioning;
mod dataset_wide_table;
mod dataset_zone_map_seed_reuse;
mod dataset_zone_map_seeds;
mod dataset_zone_map_versions;
mod duplicate_fragment_ids;
mod fragment_update_columns_from_stream;
mod fragment_validate_tombstones;
mod fragment_write_columns;
mod merge_coverage;
mod seed_commit_io;
mod seed_versions;
mod stable_row_ids_compat;

pub(super) use dataset_overlay_index_masking::create_vector_overlay_dataset;
#[cfg(target_os = "linux")]
pub(super) use dataset_versioning::pause_initial_deep_clone;
