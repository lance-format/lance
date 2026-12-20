// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Compaction, commit and fragment tests.
//!
//! Their production code lives in `lance-table-runtime`, but these tests drive
//! `Dataset`, the scanner and the index code, so they run against the `lance`
//! crate. They live in an integration target rather than in the `lance` unit
//! tests to keep the unit-test compilation unit small.

mod commit;
mod fragment;
mod optimize;
