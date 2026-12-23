// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::{BlockingDataset, NATIVE_DATASET};
use crate::block_on;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use jni::JNIEnv;
use jni::objects::{JObject, JValue};
use lance::dataset::optimize::{PackEvacuationMetrics, PackEvacuationOptions};

impl BlockingDataset {
    pub fn evacuate_blob_packs(
        &mut self,
        options: PackEvacuationOptions,
    ) -> Result<PackEvacuationMetrics> {
        let mut updated = self.inner.clone();
        let metrics = block_on(updated.evacuate_blob_packs(options))?;
        self.inner = updated;
        Ok(metrics)
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeEvacuateBlobPacks<'local>(
    mut env: JNIEnv<'local>,
    jdataset: JObject,
    joptions: JObject,
) -> JObject<'local> {
    ok_or_throw!(env, inner_evacuate_blob_packs(&mut env, jdataset, joptions))
}

fn inner_evacuate_blob_packs<'local>(
    env: &mut JNIEnv<'local>,
    jdataset: JObject,
    joptions: JObject,
) -> Result<JObject<'local>> {
    let options = extract_pack_evacuation_options(env, &joptions)?;
    let metrics = {
        let mut dataset_guard =
            unsafe { env.get_rust_field::<_, _, BlockingDataset>(jdataset, NATIVE_DATASET) }?;
        dataset_guard.evacuate_blob_packs(options)?
    };
    pack_evacuation_metrics_to_java(env, metrics)
}

fn extract_pack_evacuation_options(
    env: &mut JNIEnv<'_>,
    joptions: &JObject,
) -> Result<PackEvacuationOptions> {
    let mut options = PackEvacuationOptions::default();
    let columns_obj = env
        .call_method(joptions, "getColumns", "()Ljava/util/List;", &[])?
        .l()?;
    options.columns = env.get_strings(&columns_obj)?;
    if let Some(value) =
        env.get_optional_from_method(joptions, "getMinDeadBytesRatio", |env, obj| {
            Ok(env.call_method(obj, "doubleValue", "()D", &[])?.d()?)
        })?
    {
        options.min_dead_bytes_ratio = value;
    }
    if let Some(value) =
        env.get_optional_from_method(joptions, "getMinReclaimToRewriteRatio", |env, obj| {
            Ok(env.call_method(obj, "doubleValue", "()D", &[])?.d()?)
        })?
    {
        options.min_reclaim_to_rewrite_ratio = value;
    }
    options.max_bytes_to_rewrite =
        env.get_optional_u64_from_method(joptions, "getMaxBytesToRewrite")?;
    if let Some(value) = env.get_optional_from_method(joptions, "getForce", |env, obj| {
        Ok(env.call_method(obj, "booleanValue", "()Z", &[])?.z()?)
    })? {
        options.force = value;
    }
    Ok(options)
}

fn checked_metric_i64<T>(value: T, field_name: &str) -> Result<i64>
where
    T: Copy + std::fmt::Display,
    i64: TryFrom<T>,
{
    i64::try_from(value).map_err(|_| {
        Error::runtime_error(format!(
            "PackEvacuationMetrics.{field_name} exceeds i64::MAX: {value}"
        ))
    })
}

fn pack_evacuation_metrics_to_java<'local>(
    env: &mut JNIEnv<'local>,
    metrics: PackEvacuationMetrics,
) -> Result<JObject<'local>> {
    let fragments_rewritten =
        checked_metric_i64(metrics.fragments_rewritten, "fragments_rewritten")?;
    let objects_evacuated = checked_metric_i64(metrics.objects_evacuated, "objects_evacuated")?;
    let live_bytes_rewritten =
        checked_metric_i64(metrics.live_bytes_rewritten, "live_bytes_rewritten")?;
    let estimated_bytes_reclaimed = checked_metric_i64(
        metrics.estimated_bytes_reclaimed,
        "estimated_bytes_reclaimed",
    )?;
    let packs_written = checked_metric_i64(metrics.packs_written, "packs_written")?;
    Ok(env.new_object(
        "org/lance/compaction/PackEvacuationMetrics",
        "(JJJJJ)V",
        &[
            JValue::Long(fragments_rewritten),
            JValue::Long(objects_evacuated),
            JValue::Long(live_bytes_rewritten),
            JValue::Long(estimated_bytes_reclaimed),
            JValue::Long(packs_written),
        ],
    )?)
}
