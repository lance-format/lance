// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Index tests, compiled as one integration test binary against the public
//! API plus the `test-util` support surface. See `rust/lance/tests/README.md`.

mod append_tests;
mod create_tests;
mod index_tests;
mod local_fragment_aliases_tests;
mod mem_wal_tests;
mod minhash_lsh_tests;
mod optimize_tests;
mod remap_tests;
mod scalar_logical_tests;
