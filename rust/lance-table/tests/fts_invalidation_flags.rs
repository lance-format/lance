// SPDX-License-Identifier: Apache-2.0
use arrow_schema::{DataType, Field, Schema};
use lance_table::feature_flags::{
    FLAG_FTS_ROW_INVALIDATION, FLAG_UNKNOWN, apply_feature_flags, can_read_dataset,
    can_write_dataset, ensure_can_read_manifest, ensure_can_write_manifest,
};
use lance_table::format::{DataStorageFormat, Manifest};
use std::sync::Arc;

#[test]
fn experimental_fts_masks_require_capable_readers_and_writers() {
    assert_eq!(FLAG_FTS_ROW_INVALIDATION, 1 << 30);
    assert_eq!(
        can_read_dataset(FLAG_FTS_ROW_INVALIDATION),
        cfg!(any(debug_assertions, feature = "fts-row-invalidation"))
    );
    assert_eq!(
        can_write_dataset(FLAG_FTS_ROW_INVALIDATION),
        cfg!(any(debug_assertions, feature = "fts-row-invalidation"))
    );
    assert!(!can_read_dataset(FLAG_UNKNOWN));
    assert!(!can_write_dataset(FLAG_UNKNOWN));
    assert!(!can_read_dataset(FLAG_FTS_ROW_INVALIDATION | FLAG_UNKNOWN));
    assert!(!can_write_dataset(FLAG_FTS_ROW_INVALIDATION | FLAG_UNKNOWN));
}

#[test]
fn paired_manifest_gate_rejects_partial_flags_and_survives_flag_recalculation() {
    let schema = Schema::new(vec![Field::new("id", DataType::Int32, false)]);
    let mut manifest = Manifest::new(
        lance_core::datatypes::Schema::try_from(&schema).unwrap(),
        Arc::new(vec![]),
        DataStorageFormat::default(),
        Default::default(),
    );
    for reader_only in [true, false] {
        manifest.reader_feature_flags = if reader_only {
            FLAG_FTS_ROW_INVALIDATION
        } else {
            0
        };
        manifest.writer_feature_flags = if reader_only {
            0
        } else {
            FLAG_FTS_ROW_INVALIDATION
        };
        let read = ensure_can_read_manifest(&manifest).unwrap_err();
        let write = ensure_can_write_manifest(&manifest).unwrap_err();
        assert!(read.to_string().contains("FTS row invalidation"), "{read}");
        assert!(
            write.to_string().contains("FTS row invalidation"),
            "{write}"
        );
    }
    manifest.reader_feature_flags = FLAG_FTS_ROW_INVALIDATION;
    manifest.writer_feature_flags = FLAG_FTS_ROW_INVALIDATION;
    apply_feature_flags(&mut manifest, false, false).unwrap();
    assert_ne!(manifest.reader_feature_flags & FLAG_FTS_ROW_INVALIDATION, 0);
    assert_ne!(manifest.writer_feature_flags & FLAG_FTS_ROW_INVALIDATION, 0);
    assert_eq!(
        ensure_can_read_manifest(&manifest).is_ok(),
        cfg!(any(debug_assertions, feature = "fts-row-invalidation"))
    );
    assert_eq!(
        ensure_can_write_manifest(&manifest).is_ok(),
        cfg!(any(debug_assertions, feature = "fts-row-invalidation"))
    );
}
