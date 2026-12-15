// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use datafusion_execution::SendableRecordBatchStream;
use lance_core::Result;
use lance_derive::async_trait;

pub mod hilbert_sort;

#[async_trait]
pub trait Sorter {
    async fn sort(&self, data: SendableRecordBatchStream) -> Result<SendableRecordBatchStream>;
}
