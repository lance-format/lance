// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::collections::BTreeMap;

use arrow_array::cast::AsArray;
use arrow_array::types::{UInt8Type, UInt32Type, UInt64Type};
use arrow_array::{Array, StructArray};
use lance_core::datatypes::BlobKind;
use lance_core::{Error, FieldId, Result};
use lance_file::blob_ref_summary::{FieldIdBlobRefSummary, ManagedBlobExtent, ManagedBlobObject};

// Enable zero-allocation BTreeMap lookups on foreign `ManagedBlobObject`
// via the local `dyn AsObjectKey` trait object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ObjectKeyRef<'a> {
    base_id: Option<u32>,
    blob_uri: &'a str,
}

trait AsObjectKey {
    fn as_key(&self) -> ObjectKeyRef<'_>;
}

impl AsObjectKey for ManagedBlobObject {
    #[inline]
    fn as_key(&self) -> ObjectKeyRef<'_> {
        ObjectKeyRef {
            base_id: self.base_id,
            blob_uri: &self.blob_uri,
        }
    }
}

impl AsObjectKey for ObjectKeyRef<'_> {
    #[inline]
    fn as_key(&self) -> ObjectKeyRef<'_> {
        *self
    }
}

impl PartialEq for dyn AsObjectKey + '_ {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_key() == other.as_key()
    }
}

impl Eq for dyn AsObjectKey + '_ {}

impl PartialOrd for dyn AsObjectKey + '_ {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for dyn AsObjectKey + '_ {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_key().cmp(&other.as_key())
    }
}

impl<'a> Borrow<dyn AsObjectKey + 'a> for ManagedBlobObject {
    #[inline]
    fn borrow(&self) -> &(dyn AsObjectKey + 'a) {
        self
    }
}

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
        // When only this field has ever been observed and it is still enabled,
        // a miss in `field` guarantees the key cannot exist in `created_sizes`.
        let single_field =
            self.fields.is_empty() || (self.fields.len() == 1 && self.fields.contains_key(&id));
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
            let uri = uris.value(row);
            let key = ObjectKeyRef {
                base_id,
                blob_uri: uri,
            };
            let key_ref: &dyn AsObjectKey = &key;
            let mut field_miss = false;
            if let Some(objects) = field {
                if let Some(extent) = objects.get_mut(key_ref) {
                    extent.max_end = extent.max_end.max(end);
                } else if objects.len() >= self.limit {
                    *field = None;
                } else {
                    field_miss = true;
                    objects.insert(
                        ManagedBlobObject {
                            base_id,
                            blob_uri: uri.to_owned(),
                        },
                        ManagedBlobExtent {
                            object_size: None,
                            max_end: end,
                        },
                    );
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
                if single_field && field_miss {
                    self.created_sizes.insert(
                        ManagedBlobObject {
                            base_id,
                            blob_uri: uri.to_owned(),
                        },
                        end,
                    );
                } else if let Some(size) = self.created_sizes.get_mut(key_ref) {
                    *size = (*size).max(end);
                } else if field.is_some() {
                    self.created_sizes.insert(
                        ManagedBlobObject {
                            base_id,
                            blob_uri: uri.to_owned(),
                        },
                        end,
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(self) -> FieldIdBlobRefSummary {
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{StringArray, UInt8Array, UInt32Array, UInt64Array};
    use arrow_schema::{DataType, Field, Fields};
    use std::sync::Arc;

    /// Reference implementation mirroring the original per-row-allocating logic.
    struct ReferenceBuilder {
        fields: BTreeMap<FieldId, Option<BTreeMap<ManagedBlobObject, ManagedBlobExtent>>>,
        created_sizes: BTreeMap<ManagedBlobObject, u64>,
        limit: usize,
    }

    impl ReferenceBuilder {
        fn new(limit: usize) -> Self {
            Self {
                fields: BTreeMap::new(),
                created_sizes: BTreeMap::new(),
                limit,
            }
        }

        fn observe(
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
                output.column_by_name(name).ok_or_else(|| {
                    Error::internal(format!("Prepared Blob field {id} missing {name}"))
                })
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

        fn finish(self) -> FieldIdBlobRefSummary {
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

    struct Row<'a> {
        is_null: bool,
        kind: u8,
        blob_id: u32,
        position: u64,
        blob_size: u64,
        uri: &'a str,
        input_kind: Option<u8>,
    }

    impl<'a> Row<'a> {
        fn managed(position: u64, blob_size: u64, uri: &'a str, input_kind: u8) -> Self {
            Self {
                is_null: false,
                kind: BlobKind::Managed as u8,
                blob_id: 99,
                position,
                blob_size,
                uri,
                input_kind: Some(input_kind),
            }
        }

        fn managed_with_base(
            base_id: u32,
            position: u64,
            blob_size: u64,
            uri: &'a str,
            input_kind: u8,
        ) -> Self {
            Self {
                is_null: false,
                kind: BlobKind::ManagedWithBase as u8,
                blob_id: base_id,
                position,
                blob_size,
                uri,
                input_kind: Some(input_kind),
            }
        }

        fn null_row(kind: u8) -> Self {
            Self {
                is_null: true,
                kind,
                blob_id: 0,
                position: 0,
                blob_size: 0,
                uri: "ignored",
                input_kind: Some(BlobKind::Inline as u8),
            }
        }
    }

    fn build_arrays(rows: &[Row<'_>]) -> (Option<StructArray>, StructArray) {
        let mut nulls = Vec::with_capacity(rows.len());
        let mut kinds = Vec::with_capacity(rows.len());
        let mut ids = Vec::with_capacity(rows.len());
        let mut positions = Vec::with_capacity(rows.len());
        let mut sizes = Vec::with_capacity(rows.len());
        let mut uris = Vec::with_capacity(rows.len());
        let mut input_kinds = Vec::with_capacity(rows.len());
        let has_input = rows.iter().any(|r| r.input_kind.is_some());
        for r in rows {
            nulls.push(!r.is_null);
            kinds.push(r.kind);
            ids.push(r.blob_id);
            positions.push(r.position);
            sizes.push(r.blob_size);
            uris.push(r.uri);
            input_kinds.push(r.input_kind.unwrap_or(BlobKind::Inline as u8));
        }
        let fields = Fields::from(vec![
            Field::new("kind", DataType::UInt8, false),
            Field::new("blob_id", DataType::UInt32, false),
            Field::new("position", DataType::UInt64, false),
            Field::new("blob_size", DataType::UInt64, false),
            Field::new("uri", DataType::Utf8, false),
        ]);
        let output = StructArray::new(
            fields,
            vec![
                Arc::new(UInt8Array::from(kinds)),
                Arc::new(UInt32Array::from(ids)),
                Arc::new(UInt64Array::from(positions)),
                Arc::new(UInt64Array::from(sizes)),
                Arc::new(StringArray::from(uris)),
            ],
            Some(nulls.into()),
        );
        let input = has_input.then(|| {
            let input_fields = Fields::from(vec![Field::new("kind", DataType::UInt8, false)]);
            StructArray::new(
                input_fields,
                vec![Arc::new(UInt8Array::from(input_kinds))],
                None,
            )
        });
        (input, output)
    }

    fn assert_pair_observe_eq(
        actual: &mut RefSummaryBuilder,
        expected: &mut ReferenceBuilder,
        id: i32,
        input: Option<&StructArray>,
        output: &StructArray,
    ) {
        let id = FieldId::from(id);
        let a = actual.observe(id, input, output);
        let e = expected.observe(id, input, output);
        assert_eq!(a.is_ok(), e.is_ok(), "ok/err mismatch: {a:?} vs {e:?}");
    }

    #[test]
    fn test_equivalence_all_kinds_nulls_bases_and_batches() {
        let mut actual = RefSummaryBuilder::new(10);
        let mut expected = ReferenceBuilder::new(10);

        let batch1 = [
            Row::null_row(255), // invalid kind inside null row must be ignored
            Row {
                is_null: false,
                kind: BlobKind::Inline as u8,
                blob_id: 0,
                position: 0,
                blob_size: 100,
                uri: "inline.bin",
                input_kind: Some(BlobKind::Inline as u8),
            },
            Row {
                is_null: false,
                kind: BlobKind::Dedicated as u8,
                blob_id: 0,
                position: 0,
                blob_size: 100,
                uri: "dedicated.bin",
                input_kind: Some(BlobKind::Inline as u8),
            },
            Row {
                is_null: false,
                kind: BlobKind::Packed as u8,
                blob_id: 0,
                position: 0,
                blob_size: 100,
                uri: "packed.bin",
                input_kind: Some(BlobKind::Inline as u8),
            },
            // Same URI string across None, Some(1), Some(2)
            Row::managed(0, 100, "shared.blob", BlobKind::Managed as u8),
            Row::managed_with_base(1, 0, 200, "shared.blob", BlobKind::Inline as u8),
            Row::managed_with_base(2, 50, 300, "shared.blob", BlobKind::ManagedWithBase as u8),
            // Upgrade reused entry in batch1 to created
            Row::managed(100, 50, "shared.blob", BlobKind::Inline as u8),
        ];
        let (in1, out1) = build_arrays(&batch1);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in1.as_ref(), &out1);

        // Second batch with input = None (treated as !reused)
        let batch2 = [Row {
            is_null: false,
            kind: BlobKind::Managed as u8,
            blob_id: 0,
            position: 100,
            blob_size: 150,
            uri: "shared.blob",
            input_kind: None,
        }];
        let (in2, out2) = build_arrays(&batch2);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in2.as_ref(), &out2);

        // Second field sharing URI with ManagedWithBase
        let batch3 = [Row::managed_with_base(
            1,
            200,
            500,
            "shared.blob",
            BlobKind::ManagedWithBase as u8,
        )];
        let (in3, out3) = build_arrays(&batch3);
        assert_pair_observe_eq(&mut actual, &mut expected, 2, in3.as_ref(), &out3);

        let a = actual.finish();
        let e = expected.finish();
        assert_eq!(a, e);
        assert_eq!(
            a.get(FieldId::from(1))
                .unwrap()
                .get(&ManagedBlobObject {
                    base_id: None,
                    blob_uri: "shared.blob".to_owned(),
                })
                .copied(),
            Some(ManagedBlobExtent {
                object_size: Some(250),
                max_end: 250,
            })
        );
        assert_eq!(
            a.get(FieldId::from(2))
                .unwrap()
                .get(&ManagedBlobObject {
                    base_id: Some(1),
                    blob_uri: "shared.blob".to_owned(),
                })
                .copied(),
            Some(ManagedBlobExtent {
                object_size: Some(200),
                max_end: 700,
            })
        );
    }

    #[test]
    fn test_limit_zero_and_exact_vs_overflow_across_bases() {
        // limit == 0 disables immediately without recording created_sizes
        let mut actual_zero = RefSummaryBuilder::new(0);
        let mut expected_zero = ReferenceBuilder::new(0);
        let rows = [Row::managed(0, 10, "a.blob", BlobKind::Inline as u8)];
        let (input, output) = build_arrays(&rows);
        assert_pair_observe_eq(
            &mut actual_zero,
            &mut expected_zero,
            1,
            input.as_ref(),
            &output,
        );
        assert!(actual_zero.created_sizes.is_empty());
        assert_eq!(actual_zero.finish(), expected_zero.finish());

        // Exact limit == 3 across different base_ids succeeds
        let mut actual_exact = RefSummaryBuilder::new(3);
        let mut expected_exact = ReferenceBuilder::new(3);
        let exact_rows = [
            Row::managed(0, 10, "p.blob", BlobKind::Inline as u8),
            Row::managed_with_base(1, 0, 20, "p.blob", BlobKind::Inline as u8),
            Row::managed_with_base(2, 0, 30, "p.blob", BlobKind::Inline as u8),
            // Hit on existing entries must not overflow
            Row::managed(10, 15, "p.blob", BlobKind::Inline as u8),
        ];
        let (in_e, out_e) = build_arrays(&exact_rows);
        assert_pair_observe_eq(
            &mut actual_exact,
            &mut expected_exact,
            1,
            in_e.as_ref(),
            &out_e,
        );
        let res_exact = actual_exact.finish();
        assert_eq!(res_exact, expected_exact.finish());
        assert_eq!(res_exact.get(FieldId::from(1)).unwrap().len(), 3);

        // 4th distinct (base_id, uri) overflows and disables field 1
        let overflow_row = [Row::managed_with_base(
            3,
            0,
            40,
            "p.blob",
            BlobKind::Inline as u8,
        )];
        let (in_o, out_o) = build_arrays(&overflow_row);
        let mut actual_over = RefSummaryBuilder::new(3);
        let mut expected_over = ReferenceBuilder::new(3);
        assert_pair_observe_eq(
            &mut actual_over,
            &mut expected_over,
            1,
            in_e.as_ref(),
            &out_e,
        );
        assert_pair_observe_eq(
            &mut actual_over,
            &mut expected_over,
            1,
            in_o.as_ref(),
            &out_o,
        );
        let res_over = actual_over.finish();
        assert_eq!(res_over, expected_over.finish());
        assert!(!res_over.contains_key(FieldId::from(1)));

        // Verify borrowed key ordering matches ManagedBlobObject::Ord (base_id before blob_uri)
        let mut ord_builder = RefSummaryBuilder::new(2);
        let ord_rows = [
            Row::managed(0, 10, "z.blob", BlobKind::Inline as u8),
            Row::managed_with_base(1, 0, 20, "a.blob", BlobKind::Inline as u8),
            Row::managed(10, 15, "z.blob", BlobKind::Inline as u8),
        ];
        let (in_ord, out_ord) = build_arrays(&ord_rows);
        ord_builder
            .observe(FieldId::from(1), in_ord.as_ref(), &out_ord)
            .unwrap();
        let ord_res = ord_builder.finish();
        assert_eq!(
            ord_res
                .get(FieldId::from(1))
                .unwrap()
                .get(&ManagedBlobObject {
                    base_id: None,
                    blob_uri: "z.blob".to_owned(),
                })
                .copied(),
            Some(ManagedBlobExtent {
                object_size: Some(25),
                max_end: 25,
            })
        );
    }

    #[test]
    fn test_cross_field_shared_pack_on_limit_overflow() {
        let mut actual = RefSummaryBuilder::new(1);
        let mut expected = ReferenceBuilder::new(1);

        // Field 1 creates X.blob with end = 100
        let f1 = [Row::managed(0, 100, "X.blob", BlobKind::Inline as u8)];
        let (in1, out1) = build_arrays(&f1);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in1.as_ref(), &out1);

        // Field 2 fills cap with A.blob, overflows on new Y.blob (!reused -> must NOT insert Y),
        // and then updates existing X.blob (!reused -> must update Field 1's object_size to 500).
        let f2 = [
            Row::managed(0, 50, "A.blob", BlobKind::Inline as u8),
            Row::managed(0, 200, "Y.blob", BlobKind::Inline as u8),
            Row::managed(100, 400, "X.blob", BlobKind::Inline as u8),
        ];
        let (in2, out2) = build_arrays(&f2);
        assert_pair_observe_eq(&mut actual, &mut expected, 2, in2.as_ref(), &out2);

        // Verify Y.blob was never inserted into created_sizes
        assert!(!actual.created_sizes.contains_key(&ObjectKeyRef {
            base_id: None,
            blob_uri: "Y.blob",
        } as &dyn AsObjectKey));

        let a = actual.finish();
        let e = expected.finish();
        assert_eq!(a, e);
        assert!(!a.contains_key(FieldId::from(2)));
        assert_eq!(
            a.get(FieldId::from(1))
                .unwrap()
                .get(&ManagedBlobObject {
                    base_id: None,
                    blob_uri: "X.blob".to_owned(),
                })
                .copied(),
            Some(ManagedBlobExtent {
                object_size: Some(500),
                max_end: 100,
            })
        );
    }

    #[test]
    fn test_checked_add_overflow_disables_field_without_updating_created_sizes() {
        let mut actual = RefSummaryBuilder::new(10);
        let mut expected = ReferenceBuilder::new(10);

        let rows = [
            Row::managed(0, 100, "pack.blob", BlobKind::Inline as u8),
            // checked_add overflows: must disable field and NOT update created_sizes
            Row::managed(u64::MAX, 10, "pack.blob", BlobKind::Inline as u8),
            // Subsequent !reused row MUST still update existing created_sizes entry
            Row::managed(100, 250, "pack.blob", BlobKind::Inline as u8),
        ];
        let (in1, out1) = build_arrays(&rows);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in1.as_ref(), &out1);

        // Field 2 reuses pack.blob and observes the updated object_size = 350
        let f2 = [Row::managed(0, 100, "pack.blob", BlobKind::Managed as u8)];
        let (in2, out2) = build_arrays(&f2);
        assert_pair_observe_eq(&mut actual, &mut expected, 2, in2.as_ref(), &out2);

        let a = actual.finish();
        let e = expected.finish();
        assert_eq!(a, e);
        assert!(!a.contains_key(FieldId::from(1)));
        assert_eq!(
            a.get(FieldId::from(2))
                .unwrap()
                .get(&ManagedBlobObject {
                    base_id: None,
                    blob_uri: "pack.blob".to_owned(),
                })
                .copied(),
            Some(ManagedBlobExtent {
                object_size: Some(350),
                max_end: 100,
            })
        );
    }

    #[test]
    fn test_early_return_vs_invalid_blob_kind_when_field_disabled() {
        let empty_struct = StructArray::new_empty_fields(1, None);

        // field.is_none() && created_sizes.is_empty() -> early Ok(()) before column lookup
        let mut actual = RefSummaryBuilder::new(0);
        let mut expected = ReferenceBuilder::new(0);
        let seed = [Row::managed(0, 10, "x.blob", BlobKind::Inline as u8)];
        let (in_s, out_s) = build_arrays(&seed);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in_s.as_ref(), &out_s);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, None, &empty_struct);
        let bad_kind = [Row {
            is_null: false,
            kind: 255,
            blob_id: 0,
            position: 0,
            blob_size: 1,
            uri: "bad",
            input_kind: Some(BlobKind::Inline as u8),
        }];
        let (in_bad, out_bad) = build_arrays(&bad_kind);
        assert_pair_observe_eq(&mut actual, &mut expected, 1, in_bad.as_ref(), &out_bad);
        assert_eq!(actual.finish(), expected.finish());

        // field.is_none() && !created_sizes.is_empty() -> must validate BlobKind and propagate Err
        let mut actual2 = RefSummaryBuilder::new(1);
        let mut expected2 = ReferenceBuilder::new(1);
        let f1 = [Row::managed(0, 10, "created.blob", BlobKind::Inline as u8)];
        let (in1, out1) = build_arrays(&f1);
        assert_pair_observe_eq(&mut actual2, &mut expected2, 1, in1.as_ref(), &out1);
        let f2_overflow = [
            Row::managed(0, 10, "a.blob", BlobKind::Inline as u8),
            Row::managed(0, 10, "b.blob", BlobKind::Inline as u8),
        ];
        let (in2, out2) = build_arrays(&f2_overflow);
        assert_pair_observe_eq(&mut actual2, &mut expected2, 2, in2.as_ref(), &out2);
        // Field 2 is now None, created_sizes is non-empty -> invalid kind must error
        let err_a = actual2.observe(FieldId::from(2), in_bad.as_ref(), &out_bad);
        let err_e = expected2.observe(FieldId::from(2), in_bad.as_ref(), &out_bad);
        assert!(err_a.is_err());
        assert!(err_e.is_err());
        // Missing columns must also error when created_sizes is non-empty
        assert!(
            actual2
                .observe(FieldId::from(2), None, &empty_struct)
                .is_err()
        );
        assert!(
            expected2
                .observe(FieldId::from(2), None, &empty_struct)
                .is_err()
        );
        assert_eq!(actual2.finish(), expected2.finish());
    }
}
