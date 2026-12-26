// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::DataType::{FixedSizeList, Int32, LargeList, List, Map, Struct, Utf8};
use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
use lance_core::Error;
use lance_core::datatypes::{Field, Schema};
use lance_file::version::ConcreteFileVersion;
use rstest::rstest;

use super::{ColumnAlteration, plan_drop_columns, plan_metadata_alter_columns};
use crate::format::{DataStorageFormat, Manifest};

fn map_test_schema() -> Schema {
    let f = |n, dt, nu| ArrowField::new(n, dt, nu);
    let st = |fs: Vec<ArrowField>| Struct(fs.into());
    let kv = |k, v, vn| {
        let e = f(
            "entries",
            st(vec![f("key", k, false), f("value", v, vn)]),
            false,
        );
        Map(Arc::new(e), false)
    };
    let sm = || kv(Utf8, Int32, true);
    let v1 = st(vec![f("k", Int32, true)]);
    let v2 = st(vec![f("k", Int32, true), f("v", Utf8, true)]);
    let k1 = st(vec![f("a", Int32, true)]);
    let k2 = st(vec![f("a", Int32, true), f("b", Int32, true)]);
    let item = || Arc::new(f("item", sm(), true));
    let fsl_item = Arc::new(f("item", st(vec![f("m", sm(), true)]), true));
    let arrow = ArrowSchema::new(vec![
        f("id", Int32, false),
        f("other", Int32, false),
        f("m", kv(Utf8, Int32, false), false),
        f("ms1", kv(Utf8, v1, true), true),
        f("ms2", kv(Utf8, v2, true), true),
        f("mk1", kv(k1, Int32, true), true),
        f("mk2", kv(k2, Int32, true), true),
        f("s", st(vec![f("a", Int32, true), f("m", sm(), true)]), true),
        f("lm", List(item()), true),
        f("llm", LargeList(item()), true),
        f("fsl", FixedSizeList(fsl_item, 1), true),
        f("mm", kv(Utf8, sm(), true), true),
    ]);
    Schema::try_from(&arrow).unwrap()
}

fn map_manifest(schema: Schema) -> Manifest {
    let format = DataStorageFormat::new(ConcreteFileVersion::V2_2);
    Manifest::new(schema, Arc::new(vec![]), format, HashMap::new())
}

#[rstest]
#[case::drop_value(&["m.entries.value"], "m")]
#[case::drop_key(&["m.entries.key"], "m")]
#[case::drop_sole_value_struct_child(&["ms1.entries.value.k"], "ms1")]
#[case::drop_sole_key_struct_child(&["mk1.entries.key.a"], "mk1")]
#[case::drop_value_in_struct(&["s.m.entries.value"], "s.m")]
#[case::drop_value_in_list(&["lm.item.entries.value"], "lm.item")]
#[case::drop_key_in_large_list(&["llm.item.entries.key"], "llm.item")]
#[case::drop_value_in_fsl_struct(&["fsl.item.m.entries.value"], "fsl.item.m")]
#[case::drop_inner_map_entries(&["mm.entries.value.entries"], "mm")]
#[case::drop_inner_map_value(&["mm.entries.value.entries.value"], "mm.entries.value")]
fn test_plan_drop_columns_rejects_broken_map(#[case] dropped: &[&str], #[case] map_path: &str) {
    let err = plan_drop_columns(&map_manifest(map_test_schema()), dropped).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    let msg = err.to_string();
    assert!(msg.contains(&format!("map field \"{map_path}\"")), "{msg}");
    assert!(msg.contains("both key and value fields"), "{msg}");
}

#[rstest]
#[case::entries_nullable("m.entries", None, "m")]
#[case::key_nullable("m.entries.key", None, "m")]
#[case::key_rename_and_nullable("m.entries.key", Some("k"), "m")]
#[case::struct_map_key_nullable("s.m.entries.key", None, "s.m")]
#[case::list_map_key_nullable("lm.item.entries.key", None, "lm.item")]
#[case::fsl_map_entries_nullable("fsl.item.m.entries", None, "fsl.item.m")]
#[case::nested_map_key_nullable("mm.entries.value.entries.key", None, "mm.entries.value")]
fn test_plan_metadata_alter_columns_rejects_nullable_map_entries_or_key(
    #[case] path: &str,
    #[case] rename: Option<&str>,
    #[case] map_path: &str,
) {
    let mut alt = ColumnAlteration::new(path.into()).set_nullable(true);
    if let Some(name) = rename {
        alt = alt.rename(name.into());
    }
    let err = plan_metadata_alter_columns(&map_test_schema(), &[alt]).unwrap_err();
    assert!(matches!(err, Error::InvalidInput { .. }), "{err}");
    let msg = err.to_string();
    assert!(msg.contains(&format!("map field \"{map_path}\"")), "{msg}");
    assert!(msg.contains("must be non-nullable"), "{msg}");
}

#[test]
fn test_map_valid_changes_and_already_broken_table_compatibility() {
    let alt = |p: &str| ColumnAlteration::new(p.into());
    let drop_ok = |m: &Manifest, cs: &[&str]| plan_drop_columns(m, cs).unwrap();
    let schema = map_test_schema();
    let manifest = map_manifest(schema.clone());

    for cols in [
        &["m", "s.m", "lm"][..],
        &[
            "m.entries",
            "s.m.entries",
            "lm.item.entries",
            "fsl.item.m.entries",
        ],
        &["m.entries.key", "m.entries.value"],
    ] {
        assert!(drop_ok(&manifest, cols).field("m").is_none());
    }
    let partial = drop_ok(&manifest, &["ms2.entries.value.k", "mk2.entries.key.a"]);
    assert!(partial.field("ms2.entries.value.v").is_some());
    assert!(partial.field("mk2.entries.key.b").is_some());

    let ok_alts = [
        alt("m").set_nullable(true),
        alt("m.entries").rename("pairs".into()).set_nullable(false),
        alt("m.entries.key").rename("k".into()).set_nullable(false),
        alt("m.entries.value").rename("v".into()).set_nullable(true),
        alt("ms2.entries.value.k").rename("k2".into()),
    ];
    let altered = plan_metadata_alter_columns(&schema, &ok_alts).unwrap();
    assert!(altered.field("m.pairs.v").unwrap().nullable);
    assert!(!altered.field("m.pairs.k").unwrap().nullable);
    let err = plan_metadata_alter_columns(&altered, &[alt("m.pairs.k").set_nullable(true)]);
    assert!(matches!(err, Err(Error::InvalidInput { .. })), "{err:?}");

    // Pre-existing broken maps keep drop/alter on unrelated columns and map repair.
    let break_maps: [fn(&mut Field); 3] = [
        |m| {
            m.children[0].children.pop();
        },
        |m| m.children[0].children[0].nullable = true,
        |m| m.children[0].nullable = true,
    ];
    let alter_other = [alt("other").rename("other2".into()).set_nullable(true)];
    for break_map in break_maps {
        let mut broken = manifest.clone();
        let map_id = broken.schema.field("m").unwrap().id;
        break_map(broken.schema.field_by_id_mut(map_id).unwrap());

        let dropped = drop_ok(&broken, &["other"]);
        assert!(dropped.field("other").is_none() && dropped.field("m").is_some());
        let renamed = plan_metadata_alter_columns(&broken.schema, &alter_other).unwrap();
        assert!(renamed.field("other2").unwrap().nullable);
        assert!(drop_ok(&broken, &["m"]).field("m").is_none());
        assert!(drop_ok(&broken, &["m.entries"]).field("m").is_none());
    }

    // Changes inside a map that has already lost its key or its non-null flags.
    let mut broken = manifest;
    let entries_id = |s: &Schema, map: &str| s.field(map).unwrap().children[0].id;
    let id = entries_id(&broken.schema, "ms2");
    let entries = broken.schema.mut_field_by_id(id).unwrap();
    entries.children.remove(0);
    entries.children[0].nullable = false;
    let id = entries_id(&broken.schema, "m");
    let entries = broken.schema.mut_field_by_id(id).unwrap();
    entries.nullable = true;
    entries.children[0].nullable = true;
    let dropped = drop_ok(&broken, &["ms2.entries.value.k"]);
    assert!(dropped.field("ms2.entries.value.v").is_some());
    let same = ["m.entries.key", "m.entries", "ms2.entries.value"];
    let same = same.map(|p| alt(p).set_nullable(true));
    let altered = plan_metadata_alter_columns(&broken.schema, &same).unwrap();
    assert!(altered.field("ms2.entries.value").unwrap().nullable);
}
