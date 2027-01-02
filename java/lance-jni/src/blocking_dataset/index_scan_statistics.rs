// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use super::clone_dataset;
use crate::block_on;
use crate::error::{Error, Result};
use crate::ffi::JNIEnvExt;
use crate::index::u64_to_jlong;
use crate::traits::{FromJString, IntoJava, JLance};
use jni::JNIEnv;
use jni::objects::{JObject, JString, JValue};
use lance::index::{
    IndexScanCoverage, IndexScanFtsStatistics, IndexScanSegmentStatistics, IndexScanStatistics,
    IndexScanStatisticsOptions,
};
use lance_index::scalar::inverted::DocumentGranularity;

#[unsafe(no_mangle)]
pub extern "system" fn Java_org_lance_Dataset_nativeGetIndexScanStatisticsMany<'local>(
    mut env: JNIEnv<'local>,
    java_dataset: JObject,
    index_names: JObject,
    options: JObject,
) -> JObject<'local> {
    ok_or_throw!(
        env,
        index_scan_statistics(&mut env, java_dataset, index_names, options)
    )
}

fn index_scan_statistics<'a>(
    env: &mut JNIEnv<'a>,
    java_dataset: JObject,
    index_names: JObject,
    options: JObject,
) -> Result<JObject<'a>> {
    let dataset = clone_dataset(env, &java_dataset)?;
    let list = env.get_list(&index_names)?;
    let mut names = Vec::with_capacity(list.size(env)? as usize);
    let mut iter = list.iter(env)?;
    while let Some(name) = env.with_local_frame(8, |env| {
        iter.next(env)?
            .map(|name| JString::from(name).extract(env))
            .transpose()
    })? {
        names.push(name);
    }
    let options = IndexScanStatisticsOptions::default()
        .with_segment_stats(env.get_boolean_from_method(&options, "isIncludeSegmentStats")?)
        .with_fts_stats(env.get_boolean_from_method(&options, "isIncludeFtsStats")?);
    let stats = block_on(dataset.inner.index_scan_statistics_many(&names, options))?;
    statistics_list(env, &stats)
}

// Bound JNI local references independently of the number of indices and segments.
fn statistics_list<'a, 'b, T>(env: &mut JNIEnv<'a>, values: &'b [T]) -> Result<JObject<'a>>
where
    &'b T: IntoJava,
{
    let result = env.new_object("java/util/ArrayList", "()V", &[])?;
    let list = env.get_list(&result)?;
    for value in values {
        env.with_local_frame(16, |env| {
            let item = value.into_java(env)?;
            list.add(env, &item)?;
            Ok::<_, Error>(())
        })?;
    }
    Ok(result)
}

fn optional_long<'a>(env: &mut JNIEnv<'a>, name: &str, value: Option<u64>) -> Result<JObject<'a>> {
    match value {
        Some(value) => JLance(u64_to_jlong(name, value)?).into_java(env),
        None => Ok(JObject::null()),
    }
}

impl IntoJava for &IndexScanStatistics {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let index_name = env.new_string(&self.index_name)?;
        let details =
            JLance(self.details.as_ref().map(ToString::to_string).as_deref()).into_java(env)?;
        let coverage = self
            .coverage
            .as_ref()
            .map(|c| c.into_java(env))
            .transpose()?
            .unwrap_or_default();
        let segments = statistics_list(env, &self.segments)?;
        Ok(env.new_object(
            "org/lance/index/IndexScanStatistics",
            concat!(
                "(JLjava/lang/String;Ljava/lang/String;",
                "Lorg/lance/index/IndexScanCoverage;Ljava/util/List;)V"
            ),
            &[
                // Detached versions use the high bit, just like Dataset.version().
                JValue::Long(self.dataset_version as i64),
                JValue::Object(&index_name),
                JValue::Object(&details),
                JValue::Object(&coverage),
                JValue::Object(&segments),
            ],
        )?)
    }
}

impl IntoJava for &IndexScanCoverage {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let rows = optional_long(
            env,
            "uncoveredFragmentLiveRows",
            self.uncovered_fragment_live_rows,
        )?;
        Ok(env.new_object(
            "org/lance/index/IndexScanCoverage",
            "(JLjava/lang/Long;J)V",
            &[
                JValue::Long(u64_to_jlong(
                    "coveredFragmentCount",
                    self.covered_fragment_count,
                )?),
                JValue::Object(&rows),
                JValue::Long(u64_to_jlong(
                    "overlayStaleRowSlots",
                    self.overlay_stale_row_slots,
                )?),
            ],
        )?)
    }
}

impl IntoJava for &IndexScanSegmentStatistics {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let fts = self
            .fts
            .as_ref()
            .map(|fts| fts.into_java(env))
            .transpose()?
            .unwrap_or_default();
        Ok(env.new_object(
            "org/lance/index/IndexScanSegmentStatistics",
            "(Lorg/lance/index/IndexScanFtsStatistics;)V",
            &[JValue::Object(&fts)],
        )?)
    }
}

impl IntoJava for &IndexScanFtsStatistics {
    fn into_java<'a>(self, env: &mut JNIEnv<'a>) -> Result<JObject<'a>> {
        let document_granularity = if let Some(granularity) = self.document_granularity {
            let name = match granularity {
                DocumentGranularity::Row => "ROW",
                DocumentGranularity::ListElement => "LIST_ELEMENT",
            };
            env.get_static_field(
                "org/lance/DocumentGranularity",
                name,
                "Lorg/lance/DocumentGranularity;",
            )?
            .l()?
        } else {
            JObject::null()
        };
        let num_documents = optional_long(env, "numDocuments", self.num_documents)?;
        let vocab_size = optional_long(env, "vocabSize", self.vocab_size)?;
        let total_postings = optional_long(env, "totalPostings", self.total_postings)?;
        let avg_document_length = match self.avg_document_length {
            Some(value) => env.new_object("java/lang/Double", "(D)V", &[JValue::Double(value)])?,
            None => JObject::null(),
        };
        Ok(env.new_object(
            "org/lance/index/IndexScanFtsStatistics",
            concat!(
                "(Lorg/lance/DocumentGranularity;Ljava/lang/Long;Ljava/lang/Long;",
                "Ljava/lang/Long;Ljava/lang/Double;)V"
            ),
            &[
                JValue::Object(&document_granularity),
                JValue::Object(&num_documents),
                JValue::Object(&vocab_size),
                JValue::Object(&total_postings),
                JValue::Object(&avg_document_length),
            ],
        )?)
    }
}
