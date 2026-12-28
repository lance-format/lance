// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::sync::Arc;

use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::Expr;
use lance_core::{Error, Result};
use lance_index::scalar::FullTextSearchQuery;

use super::super::generation_read::GenerationRead;
use crate::dataset::mem_wal::memtable::scanner::MemTableScanner;
use crate::dataset::scanner::Scanner;

pub(super) enum SourceScanner {
    Dataset(Box<Scanner>),
    MemTable(Box<MemTableScanner>),
}

/// The dataset version or memtable prefix, projection and filters stay fixed
/// across candidate budgets. A transient memtable index is also reused.
pub(super) struct SourceSearch {
    pub(super) scanner: SourceScanner,
    pub(super) query: FullTextSearchQuery,
    pub(super) reconciliation: Option<(GenerationRead, Option<Expr>)>,
}

impl SourceSearch {
    pub(super) async fn plan(&self, budget: Option<usize>) -> Result<Arc<dyn ExecutionPlan>> {
        let limit = budget.map(i64::try_from).transpose().map_err(|_| {
            Error::invalid_input(format!("FTS candidate limit {budget:?} exceeds i64::MAX"))
        })?;
        let query = self.query.clone().limit(limit);
        let plan = match &self.scanner {
            SourceScanner::Dataset(scanner) => {
                let mut scanner = scanner.as_ref().clone();
                scanner.full_text_search(query)?;
                Box::pin(scanner.create_plan()).await?
            }
            SourceScanner::MemTable(scanner) => {
                let mut scanner = scanner.as_ref().clone();
                scanner.full_text_search(query)?;
                Box::pin(scanner.create_plan()).await?
            }
        };
        match &self.reconciliation {
            Some((generation, above)) => generation.reconcile_above(plan, above),
            None => Ok(plan),
        }
    }
}
