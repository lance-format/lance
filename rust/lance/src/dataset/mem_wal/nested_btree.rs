// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow::buffer::NullBuffer;
use arrow_array::{Array, ArrayRef, RecordBatch, StructArray, make_array};
use arrow_schema::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, ScalarValue};
use datafusion::logical_expr::expr::{BinaryExpr, Case};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{Expr, Operator};
use datafusion_functions::core::expr_fn::get_field;
use lance_core::datatypes::{FieldId, Schema, format_field_path};
use lance_core::{Error, Result};
use lance_file::version::ConcreteFileVersion;
use lance_table::format::IndexMetadata;

use super::DatasetMemWalExt;
use super::reconcile::field_id_of;
use crate::Dataset;
use crate::index::DatasetIndexExt;

/// The field bound by an explicitly maintained built-in nested BTree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NestedBTree {
    pub name: String,
    ancestry: Vec<(String, FieldId)>,
    leaf_type: DataType,
    path: String,
}

impl NestedBTree {
    pub async fn for_scan(dataset: &Dataset, filter: &Expr) -> Result<Option<Self>> {
        // Ordinary scans and filters on flat columns need no WAL metadata.
        if !filter.exists(|expr| {
            Ok(matches!(expr, Expr::ScalarFunction(func) if func.name() == "get_field"))
        })? {
            return Ok(None);
        }
        let Some(details) = dataset.mem_wal_index_details().await? else {
            return Ok(None);
        };
        if details.maintain_all_indexes
            || details.maintained_indexes.is_empty()
            || !Self::supports_file_version(
                dataset.manifest().data_storage_format.lance_file_format(),
            )
        {
            return Ok(None);
        }
        let indices = dataset.load_indices().await?;
        let mut nested = indices
            .iter()
            .filter(|index| details.maintained_indexes.contains(&index.name))
            .filter_map(|index| {
                Self::resolve(&index.name, dataset.schema(), Self::index_field(index)?)
            });
        let selected = nested.next().filter(|field| field.references(filter));
        Ok(selected.filter(|selected| nested.all(|field| field == *selected)))
    }

    /// A plain scalar BTree only. Its keyed field and any covering fields
    /// are separate in the index metadata.
    pub fn index_field(index: &IndexMetadata) -> Option<FieldId> {
        let [id] = index.keyed_fields() else {
            return None;
        };
        let type_url = &index.index_details.as_ref()?.type_url;
        (index.covering_fields.is_empty()
            && type_url.rsplit(['/', '.']).next() == Some("BTreeIndexDetails"))
        .then_some(*id)
    }

    pub fn resolve(name: &str, schema: &Schema, id: FieldId) -> Option<Self> {
        let ancestry = schema.field_ancestry_by_id(id)?;
        let (leaf, parents) = ancestry.split_last()?;
        if parents.is_empty() || !parents.iter().all(|field| field.logical_type.is_struct()) {
            return None;
        }
        let leaf_type = leaf.data_type();
        if !leaf_type.is_primitive()
            && !matches!(
                leaf_type,
                DataType::Boolean
                    | DataType::Utf8
                    | DataType::LargeUtf8
                    | DataType::Utf8View
                    | DataType::Binary
                    | DataType::LargeBinary
                    | DataType::BinaryView
                    | DataType::FixedSizeBinary(_)
            )
        {
            return None;
        }
        Some(Self {
            name: name.to_string(),
            path: format_field_path(
                &ancestry
                    .iter()
                    .map(|field| field.name.as_str())
                    .collect::<Vec<_>>(),
            ),
            ancestry: ancestry
                .iter()
                .map(|field| (field.name.clone(), field.id))
                .collect(),
            leaf_type,
        })
    }

    pub fn field_id(&self) -> FieldId {
        self.ancestry[self.ancestry.len() - 1].1
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn in_schema(&self, schema: &Schema) -> Option<Self> {
        Self::resolve(&self.name, schema, self.field_id())
    }

    pub fn supports_file_version(version: ConcreteFileVersion) -> bool {
        matches!(
            version,
            ConcreteFileVersion::V2_1 | ConcreteFileVersion::V2_2 | ConcreteFileVersion::V2_3
        )
    }

    /// Native flush writes in memtable order. Only a single fragment 0 can
    /// use that position space directly as persisted row addresses.
    pub fn generation_rows(dataset: &Dataset) -> Option<usize> {
        let [fragment] = dataset.fragments().as_slice() else {
            return None;
        };
        if fragment.id != 0
            || fragment.files.is_empty()
            || !fragment
                .files
                .iter()
                .all(|file| file.file_version().is_ok_and(Self::supports_file_version))
        {
            return None;
        }
        fragment.physical_rows
    }

    pub fn check_generation(dataset: &Dataset, generation: u64, rows: usize) -> Result<()> {
        if Self::generation_rows(dataset) != Some(rows) {
            return Err(Error::internal(format!(
                "nested BTree flush of generation {generation} requires a Struct-valid fragment 0 with {rows} physical rows",
            )));
        }
        Ok(())
    }

    /// The dataset version from which a native nested index was built.
    pub(super) fn generation_build_version(
        &self,
        dataset: &Dataset,
        opened_after_publication: bool,
    ) -> Option<u64> {
        let manifest = dataset.manifest();
        if manifest.version != 1 && !opened_after_publication {
            return None;
        }
        Self::generation_rows(dataset)?;
        if dataset.schema().field(self.path()).map(|field| field.id) != Some(self.field_id())
            || dataset
                .schema()
                .fields
                .iter()
                .any(|field| field.name == self.path())
        {
            return None;
        }

        if manifest.version == 1 {
            return Some(1);
        }

        // The reserved Blob writer finalizes with a new, transaction-free
        // manifest. It records indexes trained on the preceding version over
        // the same immutable data file.
        let [fragment] = manifest.fragments.as_slice() else {
            return None;
        };
        let [file] = fragment.files.as_slice() else {
            return None;
        };
        if manifest.transaction_file.is_some()
            || manifest.transaction_section.is_some()
            || manifest.uses_stable_row_ids()
            || fragment.row_id_meta.is_some()
            || !fragment.overlays.is_empty()
            || file.base_id.is_some()
            || !dataset.commit_handler().is_manifest_write_once()
            || !dataset
                .schema()
                .fields_pre_order()
                .any(|field| field.is_blob_v2())
        {
            return None;
        }
        manifest
            .version
            .checked_sub(1)
            .filter(|version| *version > 0)
    }

    pub(super) fn has_generation_index(
        &self,
        indices: &[IndexMetadata],
        build_version: u64,
        finalized_blob: bool,
    ) -> bool {
        let mut named = indices.iter().filter(|index| index.name == self.name);
        named.next().is_some_and(|index| {
            index.dataset_version == build_version
                && Self::index_field(index) == Some(self.field_id())
                && (!finalized_blob
                    || (index.base_id.is_none()
                        && index
                            .fragment_bitmap
                            .as_ref()
                            .is_some_and(|bitmap| bitmap.len() == 1 && bitmap.contains(0))))
        }) && named.next().is_none()
    }

    /// Index one value per row. An Arrow child can hold a non-null value
    /// under a NULL struct, so carry every ancestor's validity to the leaf.
    pub fn values(&self, batch: &RecordBatch) -> Result<ArrayRef> {
        let [(root_name, root_id), children @ ..] = self.ancestry.as_slice() else {
            unreachable!("a nested BTree has a root field");
        };
        let missing = |field: &str, id: FieldId| {
            Error::internal(format!(
                "BTree '{}' could not read '{field}' (field id {id}) from the memtable batch",
                self.name
            ))
        };
        let schema = batch.schema();
        let (index, _) = schema
            .column_with_name(root_name)
            .filter(|(_, field)| field_id_of(field) == Some(root_id.get()))
            .ok_or_else(|| missing(root_name, *root_id))?;
        let mut array = batch.column(index);
        let mut nulls = None;
        for (name, id) in children {
            nulls = NullBuffer::union(nulls.as_ref(), array.nulls());
            let parent = array
                .as_any()
                .downcast_ref::<StructArray>()
                .ok_or_else(|| missing(name, *id))?;
            let (index, _) = parent
                .fields()
                .find(name)
                .filter(|(_, field)| field_id_of(field) == Some(id.get()))
                .ok_or_else(|| missing(name, *id))?;
            array = parent.column(index);
        }
        match nulls {
            None => Ok(array.clone()),
            Some(parents) => {
                let nulls = NullBuffer::union(Some(&parents), array.nulls());
                Ok(make_array(
                    array.to_data().into_builder().nulls(nulls).build()?,
                ))
            }
        }
    }

    pub fn references(&self, filter: &Expr) -> bool {
        filter
            .exists(|expr| Ok(self.is_access(expr)))
            .unwrap_or(false)
    }

    fn is_access(&self, expr: &Expr) -> bool {
        let Expr::ScalarFunction(func) = expr else {
            return false;
        };
        if func.name() != "get_field" {
            return false;
        }
        let mut remaining = self.ancestry.as_slice();
        let mut expr = expr;
        while let Expr::ScalarFunction(func) = expr {
            let Some((base, fields)) = func.args.split_first() else {
                return false;
            };
            if func.name() != "get_field" || fields.is_empty() || fields.len() >= remaining.len() {
                return false;
            }
            let (rest, suffix) = remaining.split_at(remaining.len() - fields.len());
            if !suffix.iter().zip(fields).all(|((name, _), field)| {
                matches!(field, Expr::Literal(value, _) if value.try_as_str().flatten() == Some(name.as_str()))
            }) {
                return false;
            }
            remaining = rest;
            expr = base;
        }
        matches!((remaining, expr), ([(root, _)], Expr::Column(column)) if column.name == *root)
    }

    /// Preserve DataFusion's ordinary field access for index matching.
    /// Evaluate the selected leaf with logical Struct NULLs in the scan.
    pub fn refine(&self, filter: Expr) -> Result<Expr> {
        let null = Expr::Literal(ScalarValue::try_from(&self.leaf_type)?, None);
        Ok(filter
            .transform_up(|expr| {
                if !self.is_access(&expr) {
                    return Ok(Transformed::no(expr));
                }
                let mut parent = Expr::Column(Column::from_name(&self.ancestry[0].0));
                let mut any_null = parent.clone().is_null();
                for (name, _) in &self.ancestry[1..self.ancestry.len() - 1] {
                    parent = get_field(parent, name.as_str());
                    any_null = any_null.or(parent.clone().is_null());
                }
                Ok(Transformed::yes(Expr::Case(Case::new(
                    None,
                    vec![(Box::new(any_null), Box::new(null.clone()))],
                    Some(Box::new(expr)),
                ))))
            })?
            .data)
    }

    /// The unguarded comparison is a necessary condition for this positive
    /// conjunct. It only supplies candidates on a trusted SSTable.
    pub fn equality_candidate<'a>(&self, filter: &'a Expr) -> Option<&'a Expr> {
        split_conjunction(filter).into_iter().find(|expr| {
            let Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::Eq,
                right,
            }) = expr
            else {
                return false;
            };
            let literal = |expr: &Expr| matches!(expr, Expr::Literal(v, _) if !v.is_null());
            (self.is_access(left) && literal(right)) || (self.is_access(right) && literal(left))
        })
    }
}
