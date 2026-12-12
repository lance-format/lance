// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::BTreeMap;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{Array, StructArray};
use lance_core::datatypes::BlobKind;
use lance_core::{Error, FieldId, Result};
use lance_file::blob_ref_summary::{ManagedBlobExtent, ManagedBlobObject, ManagedBlobRefSummary};

/// One collector per data file. Only observed leaves can prove absence.
/// None permanently disables a field after overflow, even across batches.
pub(super) struct RefSummaryBuilder {
    fields: BTreeMap<FieldId, Option<BTreeMap<ManagedBlobObject, ManagedBlobExtent>>>,
    // A pack may span several fields, including a field that exceeds the cap.
    created_sizes: BTreeMap<ManagedBlobObject, u64>,
    limit: usize,
}

impl RefSummaryBuilder {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            fields: BTreeMap::new(),
            created_sizes: BTreeMap::new(),
            limit,
        }
    }

    /// Called after slicing and parent nulls have been pushed down, on the
    /// prepared descriptors that will actually reach the file encoder.
    pub(super) fn observe(
        &mut self,
        id: FieldId,
        input: Option<&StructArray>,
        output: &StructArray,
    ) -> Result<()> {
        let field = self
            .fields
            .entry(id)
            .or_insert_with(|| Some(BTreeMap::new()));
        if field.is_none() && self.created_sizes.is_empty() {
            return Ok(());
        }
        let column = |name: &str| {
            output
                .column_by_name(name)
                .ok_or_else(|| Error::internal(format!("Prepared Blob field {id} missing {name}")))
        };
        let kinds = column("kind")?.as_primitive::<UInt8Type>();
        let ids = column("blob_id")?.as_primitive::<UInt32Type>();
        let positions = column("position")?.as_primitive::<UInt64Type>();
        let sizes = column("blob_size")?.as_primitive::<UInt64Type>();
        let uris = column("uri")?.as_string::<i32>();
        let input_kinds = input
            .and_then(|values| values.column_by_name("kind"))
            .map(|array| array.as_primitive::<UInt8Type>());
        for row in 0..output.len() {
            if output.is_null(row) {
                continue;
            }
            let base_id = match BlobKind::try_from(kinds.value(row))? {
                BlobKind::Managed => None,
                BlobKind::ManagedWithBase => Some(ids.value(row)),
                _ => continue,
            };
            let Some(end) = positions.value(row).checked_add(sizes.value(row)) else {
                *field = None;
                continue;
            };
            let object = ManagedBlobObject {
                base_id,
                blob_uri: uris.value(row).to_owned(),
            };
            if let Some(objects) = field {
                let extent = objects.entry(object.clone()).or_default();
                extent.max_end = extent.max_end.max(end);
                if objects.len() > self.limit {
                    *field = None;
                }
            }
            // Existing Managed rows pass through unchanged. All other Managed
            // outputs are whole verified uploads, dedicated writes, or contiguous
            // appends to a new pack. The last append ends at the full pack size.
            let reused = input_kinds.is_some_and(|kinds| {
                matches!(
                    BlobKind::try_from(kinds.value(row)),
                    Ok(BlobKind::Managed | BlobKind::ManagedWithBase)
                )
            });
            if !reused {
                if let Some(size) = self.created_sizes.get_mut(&object) {
                    *size = (*size).max(end);
                } else if field.is_some() {
                    self.created_sizes.insert(object, end);
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(self) -> ManagedBlobRefSummary {
        self.fields
            .into_iter()
            .filter_map(|(id, objects)| {
                let mut objects = objects?;
                for (object, extent) in &mut objects {
                    extent.object_size = self.created_sizes.get(object).copied();
                }
                Some((id, objects))
            })
            .collect()
    }
}
