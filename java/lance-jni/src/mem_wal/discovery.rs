// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{attach_lsm_scanner, with_lsm_scanner};
use crate::block_on;
use crate::blocking_dataset::clone_dataset;
use crate::blocking_scanner::build_full_text_search_query;
use crate::error::{Error, Result};
use jni::JNIEnv;
use jni::objects::{JClass, JObject, JValueGen};
use lance::dataset::mem_wal::{DatasetMemWalExt, LsmScanner, ShardSnapshot};
use lance_index::scalar::FullTextSearchQuery;
use std::sync::Arc;

pub(super) fn java_snapshot<'local>(
    env: &mut JNIEnv<'local>,
    shard_id: &JObject<'_>,
    snapshot: &ShardSnapshot,
) -> Result<JObject<'local>> {
    let obj = env.new_object(
        "org/lance/memwal/ShardSnapshot",
        "(Ljava/lang/String;)V",
        &[JValueGen::Object(shard_id)],
    )?;
    env.call_method(
        &obj,
        "withSpecId",
        "(I)Lorg/lance/memwal/ShardSnapshot;",
        &[JValueGen::Int(snapshot.spec_id as i32)],
    )?;
    env.call_method(
        &obj,
        "withCurrentGeneration",
        "(J)Lorg/lance/memwal/ShardSnapshot;",
        &[JValueGen::Long(snapshot.current_generation as i64)],
    )?;
    for sstable in &snapshot.sstables {
        env.with_local_frame(16, |env| {
            let path: JObject = env.new_string(&sstable.path)?.into();
            env.call_method(
                &obj,
                "withSsTable",
                "(JLjava/lang/String;)Lorg/lance/memwal/ShardSnapshot;",
                &[
                    JValueGen::Long(sstable.generation as i64),
                    JValueGen::Object(&path),
                ],
            )?;
            Ok::<_, Error>(())
        })?;
    }
    Ok(obj)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_memwal_ShardSnapshot_nativeDiscover<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    dataset: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(env, inner_discover_shard_snapshots(&mut env, dataset))
}

fn inner_discover_shard_snapshots<'local>(
    env: &mut JNIEnv<'local>,
    dataset: JObject<'local>,
) -> Result<JObject<'local>> {
    let ds = clone_dataset(env, &dataset)?.inner;
    let snapshots = block_on(ds.mem_wal_shard_snapshots())?;
    let list = env.new_object("java/util/ArrayList", "()V", &[])?;
    for snapshot in &snapshots {
        env.with_local_frame(16, |env| {
            let shard_id: JObject = env.new_string(snapshot.shard_id.to_string())?.into();
            let obj = java_snapshot(env, &shard_id, snapshot)?;
            env.call_method(
                &list,
                "add",
                "(Ljava/lang/Object;)Z",
                &[JValueGen::Object(&obj)],
            )?;
            Ok::<_, Error>(())
        })?;
    }
    Ok(list)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_memwal_LsmScanner_nativeLatest<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    dataset: JObject<'local>,
) -> JObject<'local> {
    ok_or_throw!(env, inner_lsm_scanner_latest(&mut env, dataset))
}

fn inner_lsm_scanner_latest<'local>(
    env: &mut JNIEnv<'local>,
    dataset: JObject<'local>,
) -> Result<JObject<'local>> {
    let ds = clone_dataset(env, &dataset)?.inner;
    let scanner = block_on(LsmScanner::latest(Arc::new(ds)))?;
    attach_lsm_scanner(env, scanner)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_memwal_LsmScanner_nativeFullTextSearch(
    mut env: JNIEnv,
    this: JObject,
    query: JObject,
) {
    ok_or_throw_without_return!(env, inner_scanner_full_text_search(&mut env, this, query));
}

fn inner_scanner_full_text_search(env: &mut JNIEnv, this: JObject, query: JObject) -> Result<()> {
    let query = build_full_text_search_query(env, query)?;
    with_lsm_scanner(env, &this, |scanner| {
        Ok(scanner.full_text_search(FullTextSearchQuery::new_query(query))?)
    })
}
