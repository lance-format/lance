// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dataset tests, compiled as one integration test binary against the public
//! API plus the `test-util` support surface. See `rust/lance/tests/README.md`.

mod concurrent_read_write;
mod data_file_part;
#[cfg(feature = "substrait")]
mod dataset_aggregate;
mod dataset_blob;
mod dataset_clustering_metadata;
mod dataset_common;
mod dataset_concurrency_store;
mod dataset_extension_types;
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
mod dataset_take_deletions;
mod dataset_transactions;
mod dataset_versioning;
mod dataset_wide_table;
mod dataset_zone_map_seed_reuse;
mod dataset_zone_map_seeds;
mod dataset_zone_map_versions;
mod fragment_update_columns_from_stream;
mod fragment_validate_tombstones;
mod fragment_write_columns;
mod merge_coverage;
mod seed_commit_io;
mod seed_versions;
mod stable_row_ids_compat;
