// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Dataset tests, compiled as one integration test binary against the public
//! API plus the `test-util` support surface. See `rust/lance/tests/README.md`.

mod concurrent_read_write;
mod dataset_concurrency_store;
mod dataset_extension_types;
mod dataset_json;
mod dataset_map_lookup;
mod dataset_memory_switch;
mod dataset_wide_table;
mod fragment_validate_tombstones;
mod seed_commit_io;
mod stable_row_ids_compat;
