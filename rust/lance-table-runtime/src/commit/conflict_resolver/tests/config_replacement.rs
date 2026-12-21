// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::*;
use lance_table::transaction::UpdateMapEntry;

fn config(replace: bool, entries: Vec<UpdateMapEntry>) -> Operation {
    Operation::UpdateConfig {
        config_updates: Some(UpdateMap {
            update_entries: entries,
            replace,
        }),
        table_metadata_updates: None,
        schema_metadata_updates: None,
        field_metadata_updates: HashMap::new(),
    }
}

async fn publish(base: &Table, operation: Operation) -> Result<Table> {
    CommitBuilder::new(Arc::new(base.clone()))
        .with_max_retries(1)
        .execute(Transaction::new_from_version(
            base.manifest.version,
            operation,
        ))
        .await
}

#[derive(Clone, Copy, Debug)]
enum OtherWriter {
    Set,
    Delete,
    Replace,
    NoConfigEdit,
    Overwrite(Option<&'static [(&'static str, &'static str)]>),
    TableMetadata,
}

#[rstest::rstest]
#[case::clear_and_set(true, OtherWriter::Set, true)]
#[case::replace_and_set(false, OtherWriter::Set, true)]
#[case::replace_and_delete(false, OtherWriter::Delete, true)]
#[case::two_clears(true, OtherWriter::Replace, true)]
#[case::replace_and_clear(false, OtherWriter::Replace, true)]
#[case::overwrite_with_key(false, OtherWriter::Overwrite(Some(&[("other", "written")])), true)]
#[case::overwrite_without_config(false, OtherWriter::Overwrite(None), false)]
#[case::overwrite_with_empty_config(false, OtherWriter::Overwrite(Some(&[])), false)]
#[case::empty_incremental_patch(false, OtherWriter::NoConfigEdit, false)]
#[case::table_metadata(false, OtherWriter::TableMetadata, false)]
#[tokio::test]
async fn full_config_replacement_and_concurrent_writer(
    #[case] clear: bool,
    #[case] writer: OtherWriter,
    #[case] conflicts: bool,
    #[values(false, true)] replacement_first: bool,
) {
    let initial = test_dataset(4, 2).await;
    let read = publish(&initial, config(false, vec![("seed", "old").into()]))
        .await
        .unwrap();
    let replacement = config(
        true,
        if clear {
            vec![]
        } else {
            vec![("local", "new").into()]
        },
    );
    let other = match writer {
        OtherWriter::Set => config(false, vec![("seed", "winner").into()]),
        OtherWriter::Delete => config(false, vec![("seed", None).into()]),
        OtherWriter::Replace => config(true, vec![]),
        OtherWriter::NoConfigEdit => config(false, vec![]),
        OtherWriter::Overwrite(keys) => Operation::Overwrite {
            fragments: vec![],
            schema: read.manifest.schema.clone(),
            config_upsert_values: keys.map(|entries| {
                entries
                    .iter()
                    .map(|&(key, value)| (key.to_owned(), value.to_owned()))
                    .collect()
            }),
            initial_bases: None,
        },
        OtherWriter::TableMetadata => Operation::UpdateConfig {
            config_updates: None,
            table_metadata_updates: Some(UpdateMap {
                update_entries: vec![("tag", "written").into()],
                replace: false,
            }),
            schema_metadata_updates: None,
            field_metadata_updates: HashMap::new(),
        },
    };
    let (first, second) = if replacement_first {
        (replacement, other)
    } else {
        (other, replacement)
    };
    let winner = publish(&read, first).await.unwrap();
    let result = publish(&read, second).await;
    let mut latest = read.clone();
    latest.checkout_latest().await.unwrap();
    if conflicts {
        let error = result.unwrap_err();
        assert!(
            matches!(error, Error::IncompatibleTransaction { .. }),
            "{error}"
        );
        assert_eq!(latest.manifest.version, winner.manifest.version);
        assert_eq!(latest.manifest.config, winner.manifest.config);
        assert_eq!(latest.manifest.fragments, winner.manifest.fragments);
        assert_eq!(
            latest.read_transaction().await.unwrap().unwrap().uuid,
            winner.read_transaction().await.unwrap().unwrap().uuid
        );
    } else {
        let committed = result.unwrap();
        assert_eq!(latest.manifest.version, read.manifest.version + 2);
        assert_eq!(latest.manifest.version, committed.manifest.version);
        assert_eq!(
            latest.manifest.config,
            HashMap::from([("local".into(), "new".into())])
        );
        if matches!(writer, OtherWriter::Overwrite(_)) {
            assert!(latest.manifest.fragments.is_empty());
        } else {
            assert_eq!(latest.manifest.fragments, read.manifest.fragments);
        }
        if matches!(writer, OtherWriter::TableMetadata) {
            assert_eq!(
                latest
                    .manifest
                    .table_metadata
                    .get("tag")
                    .map(String::as_str),
                Some("written")
            );
        }
    }
}
