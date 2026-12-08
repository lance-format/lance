// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use lance_table::format::{COLUMN_GROUPS_PLACEMENT_KEY, ColumnGroupPlacement, ColumnGroupSpec};

use super::optimize::{
    CompactionOptions, RepackFileSpec, RepackFragmentRequest, RepackPlanWithOutputBases,
    plan_repack_columns_with_output_bases,
};
use super::transaction::{Operation, Transaction, UpdateMap, UpdateMapEntry};
use super::{CommitBuilder, Dataset};
use crate::{Error, Result};

impl Dataset {
    /// Persist a column-group storage placement policy in `Manifest.table_metadata`.
    ///
    /// Subsequent appends, single-group column replacements, and fragment
    /// rewrites use the assigned destination. Configured groups without a base
    /// ID use primary storage. Unassigned fields inherit the operation's
    /// default target base. Pass an empty list to remove the policy. Existing
    /// fragments remain readable immediately and can be migrated on demand via
    /// [`Self::plan_column_group_migration`]. Placement follows the snapshot
    /// used by each writer or rewrite plan. Older writers can ignore the
    /// policy, so use placement-aware writers when the physical split matters.
    ///
    /// ```
    /// # use lance::{Dataset, Result};
    /// # use lance_table::format::ColumnGroupSpec;
    /// # async fn configure(dataset: &mut Dataset, hot_ids: Vec<i32>, cold_ids: Vec<i32>) -> Result<()> {
    /// dataset
    ///     .set_column_group_placement(vec![
    ///         ColumnGroupSpec { name: "hot".into(), field_ids: hot_ids, base_id: Some(1) },
    ///         ColumnGroupSpec { name: "cold".into(), field_ids: cold_ids, base_id: Some(2) },
    ///     ])
    ///     .await?;
    /// # Ok(()) }
    /// ```
    pub async fn set_column_group_placement(&mut self, groups: Vec<ColumnGroupSpec>) -> Result<()> {
        let manifest = self.manifest();
        let encoded = if groups.is_empty() {
            None
        } else {
            Some(ColumnGroupPlacement::prepare_metadata(manifest, groups)?)
        };
        let operation = Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(UpdateMap {
                update_entries: vec![UpdateMapEntry::from((
                    COLUMN_GROUPS_PLACEMENT_KEY.to_string(),
                    encoded,
                ))],
                replace: false,
            }),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        };
        let transaction = Transaction::new(manifest.version, operation, None);
        *self = CommitBuilder::new(Arc::new(self.clone()))
            .execute(transaction)
            .await?;
        Ok(())
    }

    /// Return the active persistent column-group storage placement policy, if any.
    pub fn column_group_placement(&self) -> Result<Option<ColumnGroupPlacement>> {
        ColumnGroupPlacement::from_manifest(self.manifest())
    }

    /// Plan explicit column-repack tasks for fragments whose current data-file
    /// layout does not yet match the table's active column-group placement policy.
    /// An inherited group can already reside in any base. Migration writes it
    /// to primary storage when its fragment needs repacking.
    pub fn plan_column_group_migration(
        &self,
        options: CompactionOptions,
    ) -> Result<RepackPlanWithOutputBases> {
        let placement = self.column_group_placement()?.ok_or_else(|| {
            Error::invalid_input(
                "Cannot plan column group migration because no column group placement is configured",
            )
        })?;
        let resolved = placement.resolve_groups_for_schema(self.schema());
        let file_specs: Vec<RepackFileSpec> = resolved
            .into_iter()
            .map(|(columns, destination)| RepackFileSpec {
                columns,
                output_base_id: destination.base_id(None),
            })
            .collect();
        let requests: Vec<RepackFragmentRequest> = self
            .fragments()
            .iter()
            .filter(|fragment| !placement.fragment_matches_layout(self.schema(), fragment))
            .map(|fragment| RepackFragmentRequest {
                fragment_id: fragment.id,
                files: file_specs.clone(),
            })
            .collect();
        plan_repack_columns_with_output_bases(self, requests, options)
    }
}
