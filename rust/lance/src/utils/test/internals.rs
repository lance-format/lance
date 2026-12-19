// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Crate-internal methods reachable from this package's integration tests.
//!
//! Each trait method forwards to a `pub(crate)` method of the same name. Rust
//! skips inaccessible inherent methods during method resolution, so a test
//! outside the crate that imports the trait keeps the original call syntax.
//! Nothing here is part of the public API.

use lance_datafusion::exec::LanceExecutionOptions;

use crate::dataset::scanner::Scanner;

pub trait ScannerInternals {
    fn execution_options(&self) -> LanceExecutionOptions;
}

impl ScannerInternals for Scanner {
    fn execution_options(&self) -> LanceExecutionOptions {
        Scanner::execution_options(self)
    }
}
