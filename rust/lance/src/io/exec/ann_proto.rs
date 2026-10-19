// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Protobuf serialization for [`ANNIvfPartitionExec`] and [`ANNIvfSubIndexExec`].
//!
//! Proto message definitions live in `crate::pb` (compiled from `ann.proto`).
//! Conversion functions live here because they need access to `ANNIvfSubIndexExec`
//! and `Dataset`, which are defined in this crate.
//!
//! A DataFusion `PhysicalExtensionCodec` can call these functions in `try_encode`
//! and `try_decode` to support distributed execution (planner → executor).

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Field, Schema as ArrowSchema};
use lance_core::{Error, Result};
use lance_datafusion::pb::TableIdentifier;
use lance_index::pb as index_pb;
use lance_index::vector::segment_ef::{SegmentEfParams, SegmentEfPolicy};
use lance_index::vector::vamana::AdaptiveStop;
use lance_index::vector::{ApproxMode, DEFAULT_QUERY_PARALLELISM, Query, RqGraphScoring};
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexMetadata;
use lance_table::format::pb as table_pb;
use uuid::Uuid;

use crate::Dataset;
use crate::pb;

use super::knn::{ANNIvfPartitionExec, ANNIvfSubIndexExec};
use super::table_identifier::{resolve_dataset, table_identifier_from_dataset};
use super::utils::PreFilterSource;

// =============================================================================
// VectorQueryProto helpers
// =============================================================================

/// Serialize a query vector array to IPC file-format bytes.
///
/// Wraps the array in a single-column RecordBatch so that the IPC format
/// preserves the full data type (Float16, Float32, Float64, UInt8, etc.).
fn query_vector_to_ipc_bytes(array: &dyn arrow_array::Array) -> Result<Vec<u8>> {
    let field = Field::new("query_vector", array.data_type().clone(), true);
    let schema = Arc::new(ArrowSchema::new(vec![field]));
    let batch = RecordBatch::try_new(schema, vec![arrow_array::make_array(array.to_data())])
        .map_err(|e| {
            Error::internal(format!(
                "Failed to create RecordBatch for query vector: {e}"
            ))
        })?;

    let mut buf = Vec::new();
    {
        let mut writer = arrow_ipc::writer::FileWriter::try_new(&mut buf, &batch.schema())
            .map_err(|e| Error::internal(format!("Failed to create IPC writer: {e}")))?;
        writer
            .write(&batch)
            .map_err(|e| Error::internal(format!("Failed to write IPC batch: {e}")))?;
        writer
            .finish()
            .map_err(|e| Error::internal(format!("Failed to finish IPC writer: {e}")))?;
    }
    Ok(buf)
}

/// Deserialize a query vector array from IPC file-format bytes.
fn query_vector_from_ipc_bytes(bytes: &[u8]) -> Result<arrow_array::ArrayRef> {
    let cursor = std::io::Cursor::new(bytes);
    let reader = arrow_ipc::reader::FileReader::try_new(cursor, None)
        .map_err(|e| Error::internal(format!("Failed to create IPC reader: {e}")))?;

    let batches: Vec<RecordBatch> = reader
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| Error::internal(format!("Failed to read IPC batches: {e}")))?;

    if batches.is_empty() || batches[0].num_columns() == 0 {
        return Err(Error::internal(
            "IPC bytes contain no data for query vector".to_string(),
        ));
    }

    Ok(batches[0].column(0).clone())
}

fn approx_mode_to_proto(mode: ApproxMode) -> pb::VectorApproxMode {
    match mode {
        ApproxMode::Fast => pb::VectorApproxMode::Fast,
        ApproxMode::Normal => pb::VectorApproxMode::Normal,
        ApproxMode::Accurate => pb::VectorApproxMode::Accurate,
    }
}

fn approx_mode_from_proto(value: i32) -> ApproxMode {
    match pb::VectorApproxMode::try_from(value).unwrap_or(pb::VectorApproxMode::Normal) {
        pb::VectorApproxMode::Fast => ApproxMode::Fast,
        pb::VectorApproxMode::Normal => ApproxMode::Normal,
        pb::VectorApproxMode::Accurate => ApproxMode::Accurate,
    }
}

fn rq_graph_scoring_to_proto(scoring: RqGraphScoring) -> pb::VectorRqGraphScoring {
    match scoring {
        RqGraphScoring::MultiBit => pb::VectorRqGraphScoring::MultiBit,
        RqGraphScoring::OneBitRerank => pb::VectorRqGraphScoring::OneBitRerank,
    }
}

fn rq_graph_scoring_from_proto(value: i32) -> Result<RqGraphScoring> {
    match pb::VectorRqGraphScoring::try_from(value) {
        Ok(pb::VectorRqGraphScoring::MultiBit) => Ok(RqGraphScoring::MultiBit),
        Ok(pb::VectorRqGraphScoring::OneBitRerank) => Ok(RqGraphScoring::OneBitRerank),
        Err(_) => Err(Error::internal(format!(
            "Invalid VectorRqGraphScoring value: {value}"
        ))),
    }
}

pub fn query_to_proto(query: &Query) -> Result<pb::VectorQueryProto> {
    query.validate_search_effort()?;
    // Only the margin crosses the wire; its rank is the query's k.
    if let Some(stop) = &query.adaptive_stop {
        stop.validate(query.k)?;
    }
    let query_vector_arrow_ipc = query_vector_to_ipc_bytes(query.key.as_ref())?;

    let metric_type = query
        .metric_type
        .map(|dt| index_pb::VectorMetricType::from(dt) as i32);

    Ok(pb::VectorQueryProto {
        query_vector_arrow_ipc,
        column: query.column.clone(),
        k: query.k as u32,
        lower_bound: query.lower_bound,
        upper_bound: query.upper_bound,
        minimum_nprobes: Some(query.minimum_nprobes as u32),
        maximum_nprobes: query.maximum_nprobes.map(|n| n as u32),
        search_effort: (query.search_effort != 0.5).then_some(query.search_effort),
        ef: query.ef.map(|n| n as u32),
        refine_factor: query.refine_factor,
        metric_type,
        use_index: query.use_index,
        dist_q_c: Some(query.dist_q_c),
        query_parallelism: Some(query.query_parallelism),
        approx_mode: approx_mode_to_proto(query.approx_mode) as i32,
        rq_graph_scoring: rq_graph_scoring_to_proto(query.rq_graph_scoring) as i32,
        // No planner narrows the covering projection yet, so this is always absent:
        // "materialize every covering column declared". See `CoveringProjection`.
        covering_projection: None,
        segment_ef: Some(segment_ef_to_proto(&query.segment_ef)),
        stop_margin: query.adaptive_stop.map(|stop| stop.margin),
    })
}

fn segment_ef_to_proto(params: &SegmentEfParams) -> pb::SegmentEfProto {
    let (policy, divisor, multiplier) = match params.policy {
        SegmentEfPolicy::Uniform => (pb::SegmentEfPolicyKind::Uniform, 0, 0.0),
        SegmentEfPolicy::Capped { divisor } => {
            (pb::SegmentEfPolicyKind::Capped, divisor as u32, 0.0)
        }
        SegmentEfPolicy::Proportional { multiplier } => {
            (pb::SegmentEfPolicyKind::Proportional, 0, multiplier)
        }
    };
    pb::SegmentEfProto {
        policy: policy as i32,
        divisor,
        multiplier,
        floor: params.floor as u32,
        scale_floor_by_dead: params.scale_floor_by_dead,
    }
}

fn segment_ef_from_proto(proto: Option<pb::SegmentEfProto>) -> Result<SegmentEfParams> {
    let Some(proto) = proto else {
        return Ok(SegmentEfParams::default());
    };
    let policy = match pb::SegmentEfPolicyKind::try_from(proto.policy) {
        Ok(pb::SegmentEfPolicyKind::Uniform) => SegmentEfPolicy::Uniform,
        Ok(pb::SegmentEfPolicyKind::Capped) => SegmentEfPolicy::Capped {
            divisor: proto.divisor as usize,
        },
        Ok(pb::SegmentEfPolicyKind::Proportional) => SegmentEfPolicy::Proportional {
            multiplier: proto.multiplier,
        },
        Err(_) => {
            return Err(Error::invalid_input(format!(
                "invalid SegmentEfPolicyKind value: {}",
                proto.policy
            )));
        }
    };
    let params = SegmentEfParams {
        policy,
        floor: proto.floor as usize,
        scale_floor_by_dead: proto.scale_floor_by_dead,
    };
    params.validate()?;
    Ok(params)
}

pub fn query_from_proto(proto: pb::VectorQueryProto) -> Result<Query> {
    let key = query_vector_from_ipc_bytes(&proto.query_vector_arrow_ipc)?;

    let metric_type = proto
        .metric_type
        .map(|v| {
            index_pb::VectorMetricType::try_from(v)
                .map(DistanceType::from)
                .map_err(|_| Error::internal(format!("Invalid VectorMetricType value: {v}")))
        })
        .transpose()?;

    let query = Query {
        column: proto.column,
        key,
        k: proto.k as usize,
        lower_bound: proto.lower_bound,
        upper_bound: proto.upper_bound,
        minimum_nprobes: proto.minimum_nprobes.unwrap_or(1) as usize,
        maximum_nprobes: proto.maximum_nprobes.map(|n| n as usize),
        search_effort: proto.search_effort.unwrap_or(0.5),
        ef: proto.ef.map(|n| n as usize),
        refine_factor: proto.refine_factor,
        metric_type,
        use_index: proto.use_index,
        query_parallelism: proto.query_parallelism.unwrap_or(DEFAULT_QUERY_PARALLELISM),
        dist_q_c: proto.dist_q_c.unwrap_or(0.0),
        approx_mode: approx_mode_from_proto(proto.approx_mode),
        segment_ef: segment_ef_from_proto(proto.segment_ef)?,
        rq_graph_scoring: rq_graph_scoring_from_proto(proto.rq_graph_scoring)?,
        adaptive_stop: proto.stop_margin.map(|margin| AdaptiveStop {
            margin,
            rank: proto.k as usize,
        }),
    };
    query.validate_search_effort()?;
    if let Some(stop) = &query.adaptive_stop {
        stop.validate(query.k)?;
    }
    Ok(query)
}

async fn resolve_ann_dataset(
    dataset: Option<Arc<Dataset>>,
    table: Option<&TableIdentifier>,
) -> Result<Arc<Dataset>> {
    if let (Some(dataset), Some(table)) = (&dataset, table)
        && (dataset.uri() != table.uri || dataset.version_id() != table.version)
    {
        return Err(Error::invalid_input(format!(
            "ANN plan requires dataset '{}' version {}, supplied '{}' version {}",
            table.uri,
            table.version,
            dataset.uri(),
            dataset.version_id()
        )));
    }
    resolve_dataset(dataset, table).await
}

// =============================================================================
// ANNIvfPartitionExec <-> Proto
// =============================================================================

/// Convert an [`ANNIvfPartitionExec`] to proto for serialization.
pub async fn ann_ivf_partition_exec_to_proto(
    exec: &ANNIvfPartitionExec,
) -> Result<pb::AnnIvfPartitionExecProto> {
    let table = table_identifier_from_dataset(&exec.dataset).await?;
    let query = query_to_proto(&exec.query)?;

    Ok(pb::AnnIvfPartitionExecProto {
        query: Some(query),
        table: Some(table),
        index_uuids: exec.index_uuids.iter().map(Uuid::to_string).collect(),
    })
}

/// Reconstruct an [`ANNIvfPartitionExec`] from proto.
///
/// A supplied dataset must match the encoded URI and version.
pub async fn ann_ivf_partition_exec_from_proto(
    proto: pb::AnnIvfPartitionExecProto,
    dataset: Option<Arc<Dataset>>,
) -> Result<ANNIvfPartitionExec> {
    let dataset = resolve_ann_dataset(dataset, proto.table.as_ref()).await?;

    let query_proto = proto.query.ok_or_else(|| {
        Error::invalid_input_source("Missing VectorQueryProto in ANNIvfPartitionExecProto".into())
    })?;
    let query = query_from_proto(query_proto)?;

    if proto.index_uuids.is_empty() {
        return Err(Error::invalid_input_source(
            "ANNIvfPartitionExecProto contains no index UUIDs".into(),
        ));
    }

    let index_uuids: Vec<Uuid> = proto
        .index_uuids
        .iter()
        .map(|s| Uuid::parse_str(s))
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| {
            Error::invalid_input_source(
                format!("Invalid UUID in AnnIvfPartitionExecProto: {e}").into(),
            )
        })?;
    ANNIvfPartitionExec::try_new(dataset, index_uuids, query)
}

// =============================================================================
// ANNIvfSubIndexExec <-> Proto
// =============================================================================

/// Convert an [`ANNIvfSubIndexExec`] to proto for serialization.
///
/// Rejects plans carrying a standalone `overlay_block` or `external_mask`,
/// since `ANNIvfSubIndexExecProto` does not carry those masks separately from
/// `prefilter_type`; callers must fold masks into the prefilter or keep such
/// plans local.
pub async fn ann_ivf_sub_index_exec_to_proto(
    exec: &ANNIvfSubIndexExec,
) -> Result<pb::AnnIvfSubIndexExecProto> {
    if exec.overlay_block().is_some() || exec.external_mask().is_some() {
        return Err(Error::not_supported(
            "ANNIvfSubIndexExec with overlay_block or external_mask cannot be serialized to proto without losing mask restrictions",
        ));
    }

    let table = table_identifier_from_dataset(exec.dataset()).await?;
    let query = query_to_proto(exec.query())?;

    let indices: Vec<table_pb::IndexMetadata> =
        exec.indices().iter().map(|idx| idx.into()).collect();

    let prefilter_type = match exec.prefilter_source() {
        PreFilterSource::None => pb::ann_ivf_sub_index_exec_proto::PreFilterType::None as i32,
        PreFilterSource::FilteredRowIds(_) => {
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::FilteredRowIds as i32
        }
        PreFilterSource::ScalarIndexQuery(_) => {
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::ScalarIndexQuery as i32
        }
    };

    Ok(pb::AnnIvfSubIndexExecProto {
        query: Some(query),
        table: Some(table),
        indices,
        prefilter_type,
        quantized_refine_factor: exec.quantized_refine_factor(),
    })
}

/// Reconstruct an [`ANNIvfSubIndexExec`] from proto.
///
/// The caller (codec) is responsible for providing deserialized child inputs.
/// The `prefilter_type` field from the proto determines which `PreFilterSource`
/// variant wraps the optional second child input. A supplied dataset must match
/// the encoded URI and version.
pub async fn ann_ivf_sub_index_exec_from_proto(
    proto: pb::AnnIvfSubIndexExecProto,
    dataset: Option<Arc<Dataset>>,
    input: Arc<dyn datafusion::physical_plan::ExecutionPlan>,
    prefilter_input: Option<Arc<dyn datafusion::physical_plan::ExecutionPlan>>,
) -> Result<ANNIvfSubIndexExec> {
    let dataset = resolve_ann_dataset(dataset, proto.table.as_ref()).await?;

    let query_proto = proto.query.ok_or_else(|| {
        Error::invalid_input_source("Missing VectorQueryProto in ANNIvfSubIndexExecProto".into())
    })?;
    let query = query_from_proto(query_proto)?;

    let indices: Vec<IndexMetadata> = proto
        .indices
        .into_iter()
        .map(IndexMetadata::try_from)
        .collect::<Result<Vec<_>>>()?;

    if indices.is_empty() {
        return Err(Error::invalid_input_source(
            "ANNIvfSubIndexExecProto contains no indices".into(),
        ));
    }

    use pb::ann_ivf_sub_index_exec_proto::PreFilterType;
    let prefilter_type = PreFilterType::try_from(proto.prefilter_type).map_err(|_| {
        Error::invalid_input_source(
            format!("Invalid PreFilterType value: {}", proto.prefilter_type).into(),
        )
    })?;

    let prefilter_source = match (prefilter_type, prefilter_input) {
        (PreFilterType::None, None) => PreFilterSource::None,
        (PreFilterType::FilteredRowIds, Some(plan)) => PreFilterSource::FilteredRowIds(plan),
        (PreFilterType::ScalarIndexQuery, Some(plan)) => PreFilterSource::ScalarIndexQuery(plan),
        (PreFilterType::None, Some(_)) => {
            return Err(Error::invalid_input_source(
                "ANNIvfSubIndexExecProto: prefilter_type is None but a prefilter child was provided".into(),
            ));
        }
        (_, None) => {
            return Err(Error::invalid_input_source(
                format!(
                    "ANNIvfSubIndexExecProto: prefilter_type is {:?} but no prefilter child was provided",
                    prefilter_type
                ).into(),
            ));
        }
    };

    let mut exec = ANNIvfSubIndexExec::try_new(input, dataset, indices, query, prefilter_source)?;
    if let Some(factor) = proto.quantized_refine_factor {
        exec = exec.with_quantized_refine_factor(factor)?;
    }
    Ok(exec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::types::{Float32Type, UInt32Type};
    use arrow_array::{ArrayRef, Float32Array, Float64Array};
    use half::f16;
    use lance_datagen::{array, gen_batch};

    use crate::index::DatasetIndexExt;
    use crate::index::vector::VectorIndexParams;
    use datafusion_physical_plan::test::TestMemoryExec;
    use lance_index::IndexType;
    use lance_index::vector::ivf::IvfBuildParams;
    use lance_index::vector::pq::PQBuildParams;

    #[test]
    fn test_query_vector_ipc_roundtrip_f32() {
        let arr: ArrayRef = Arc::new(Float32Array::from(vec![1.0, 2.0, 3.0]));
        let bytes = query_vector_to_ipc_bytes(arr.as_ref()).unwrap();
        let back = query_vector_from_ipc_bytes(&bytes).unwrap();
        assert_eq!(arr.data_type(), back.data_type());
        assert_eq!(arr.len(), back.len());
    }

    #[test]
    fn test_query_vector_ipc_roundtrip_f64() {
        let arr: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]));
        let bytes = query_vector_to_ipc_bytes(arr.as_ref()).unwrap();
        let back = query_vector_from_ipc_bytes(&bytes).unwrap();
        assert_eq!(arr.data_type(), back.data_type());
        assert_eq!(&*arr, &*back);
    }

    #[test]
    fn test_query_vector_ipc_roundtrip_f16() {
        let arr: ArrayRef = Arc::new(arrow_array::Float16Array::from(vec![
            f16::from_f32(1.0),
            f16::from_f32(2.0),
        ]));
        let bytes = query_vector_to_ipc_bytes(arr.as_ref()).unwrap();
        let back = query_vector_from_ipc_bytes(&bytes).unwrap();
        assert_eq!(arr.data_type(), back.data_type());
        assert_eq!(arr.len(), back.len());
    }

    #[rstest::rstest]
    fn test_query_roundtrip(#[values(0.0, 0.25, 0.5, 0.75, 1.0)] effort: f64) {
        let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1, 0.2, 0.3]));
        let query = Query {
            column: "vector".to_string(),
            key,
            k: 10,
            lower_bound: Some(0.5),
            upper_bound: Some(1.5),
            minimum_nprobes: 4,
            maximum_nprobes: Some(16),
            search_effort: effort,
            ef: Some(64),
            refine_factor: Some(2),
            metric_type: Some(DistanceType::Cosine),
            use_index: true,
            query_parallelism: -1,
            dist_q_c: 0.42,
            approx_mode: ApproxMode::Accurate,
            segment_ef: Default::default(),
            rq_graph_scoring: RqGraphScoring::OneBitRerank,
            adaptive_stop: Some(AdaptiveStop {
                margin: 0.05,
                rank: 10,
            }),
        };

        let proto = query_to_proto(&query).unwrap();
        assert_eq!(proto.search_effort, (effort != 0.5).then_some(effort));
        let back = query_from_proto(proto).unwrap();

        assert_eq!(query.column, back.column);
        assert_eq!(query.k, back.k);
        assert_eq!(query.lower_bound, back.lower_bound);
        assert_eq!(query.upper_bound, back.upper_bound);
        assert_eq!(query.minimum_nprobes, back.minimum_nprobes);
        assert_eq!(query.maximum_nprobes, back.maximum_nprobes);
        assert_eq!(query.search_effort, back.search_effort);
        assert_eq!(query.ef, back.ef);
        assert_eq!(query.refine_factor, back.refine_factor);
        assert_eq!(query.metric_type, back.metric_type);
        assert_eq!(query.use_index, back.use_index);
        assert_eq!(query.query_parallelism, back.query_parallelism);
        assert_eq!(query.dist_q_c, back.dist_q_c);
        assert_eq!(query.approx_mode, back.approx_mode);
        assert_eq!(query.rq_graph_scoring, back.rq_graph_scoring);
        assert_eq!(query.adaptive_stop, back.adaptive_stop);
        assert_eq!(query.key.len(), back.key.len());
        assert_eq!(query.key.data_type(), back.key.data_type());
    }

    #[rstest::rstest]
    #[case::uniform(SegmentEfPolicy::Uniform)]
    #[case::capped(SegmentEfPolicy::Capped { divisor: 4 })]
    #[case::proportional(SegmentEfPolicy::Proportional { multiplier: 4.0 })]
    fn test_segment_ef_roundtrip(#[case] policy: SegmentEfPolicy) {
        let params = SegmentEfParams {
            policy,
            floor: 48,
            scale_floor_by_dead: true,
        };
        let back = segment_ef_from_proto(Some(segment_ef_to_proto(&params))).unwrap();
        assert_eq!(back, params);
    }

    #[test]
    fn test_segment_ef_from_proto_defaults_and_rejects() {
        // A producer that predates the field keeps searching every segment
        // with its explicit ef.
        assert_eq!(
            segment_ef_from_proto(None).unwrap().policy,
            SegmentEfPolicy::Uniform
        );

        let invalid = pb::SegmentEfProto {
            policy: pb::SegmentEfPolicyKind::Capped as i32,
            divisor: 0,
            ..Default::default()
        };
        let error = segment_ef_from_proto(Some(invalid)).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("divisor"), "{error}");

        let unknown = pb::SegmentEfProto {
            policy: 7,
            ..Default::default()
        };
        let error = segment_ef_from_proto(Some(unknown)).unwrap_err();
        assert!(
            error.to_string().contains("SegmentEfPolicyKind value: 7"),
            "{error}"
        );
    }

    #[test]
    fn test_query_roundtrip_none_metric() {
        let key: ArrayRef = Arc::new(Float32Array::from(vec![1.0]));
        let query = Query {
            column: "v".to_string(),
            key,
            k: 5,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: None,
            use_index: false,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: None,
        };

        let proto = query_to_proto(&query).unwrap();
        let back = query_from_proto(proto).unwrap();
        assert!(back.metric_type.is_none());
        assert!(!back.use_index);
        assert_eq!(back.approx_mode, ApproxMode::Normal);
        assert_eq!(back.rq_graph_scoring, RqGraphScoring::MultiBit);
        assert_eq!(back.search_effort, 0.5);
        assert_eq!(back.adaptive_stop, None);

        let mut proto = query_to_proto(&query).unwrap();
        proto.rq_graph_scoring = i32::MAX;
        let error = query_from_proto(proto).unwrap_err();
        assert!(error.to_string().contains("VectorRqGraphScoring"));

        for effort in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let mut proto = query_to_proto(&query).unwrap();
            proto.search_effort = Some(effort);
            let error = query_from_proto(proto).unwrap_err();
            assert!(matches!(error, Error::InvalidInput { .. }));
            assert!(error.to_string().contains("search_effort"));
        }
        let mut proto = query_to_proto(&query).unwrap();
        proto.maximum_nprobes = proto.minimum_nprobes;
        proto.search_effort = Some(0.75);
        let back = query_from_proto(proto).unwrap();
        assert_eq!(back.search_effort, 0.75);
        assert_eq!(back.maximum_nprobes, Some(back.minimum_nprobes));

        let mut proto = query_to_proto(&query).unwrap();
        proto.approx_mode = i32::MAX;
        let back = query_from_proto(proto).unwrap();
        assert_eq!(back.approx_mode, ApproxMode::Normal);
    }

    async fn make_vector_dataset() -> (Arc<Dataset>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let batch = gen_batch()
            .col("id", array::step::<UInt32Type>())
            .col(
                "vector",
                array::rand_vec::<Float32Type>(lance_datagen::Dimension::from(128)),
            )
            .into_batch_rows(lance_datagen::RowCount::from(256))
            .unwrap();
        let path = dir.path().join("test_ann.lance");
        let ds = Dataset::write(
            arrow_array::RecordBatchIterator::new(vec![Ok(batch.clone())], batch.schema()),
            path.to_str().unwrap(),
            None,
        )
        .await
        .unwrap();
        (Arc::new(ds), dir)
    }

    async fn make_indexed_dataset() -> (Arc<Dataset>, tempfile::TempDir) {
        let (_dataset, dir) = make_vector_dataset().await;
        let mut ds = Dataset::open(dir.path().join("test_ann.lance").to_str().unwrap())
            .await
            .unwrap();

        let ivf_params = IvfBuildParams::new(2);
        let pq_params = PQBuildParams::default();
        let index_params =
            VectorIndexParams::with_ivf_pq_params(DistanceType::L2, ivf_params, pq_params);

        ds.create_index(&["vector"], IndexType::Vector, None, &index_params, false)
            .await
            .unwrap();
        let ds = Dataset::open(dir.path().join("test_ann.lance").to_str().unwrap())
            .await
            .unwrap();
        (Arc::new(ds), dir)
    }

    #[tokio::test]
    async fn test_ann_ivf_partition_proto_roundtrip() {
        let (dataset, _dir) = make_indexed_dataset().await;

        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert!(!indices.is_empty());

        let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1f32; 128]));
        let query = Query {
            column: "vector".to_string(),
            key,
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 2,
            maximum_nprobes: Some(4),
            search_effort: 0.5,
            ef: None,
            refine_factor: Some(2),
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: None,
        };

        let exec = ANNIvfPartitionExec::try_new(
            dataset.clone(),
            indices.iter().map(|idx| idx.uuid).collect(),
            query,
        )
        .unwrap();

        let proto = ann_ivf_partition_exec_to_proto(&exec).await.unwrap();
        assert_eq!(proto.index_uuids.len(), indices.len());

        let mut other_table = proto.clone();
        other_table.table.as_mut().unwrap().uri.push_str("-other");
        let Err(error) =
            ann_ivf_partition_exec_from_proto(other_table, Some(dataset.clone())).await
        else {
            panic!("decoding must reject a dataset from another URI");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("ANN plan requires dataset"));

        let back = ann_ivf_partition_exec_from_proto(proto, Some(dataset.clone()))
            .await
            .unwrap();

        assert_eq!(back.query.column, "vector");
        assert_eq!(back.query.k, 10);
        assert_eq!(back.query.minimum_nprobes, 2);
        assert_eq!(back.query.refine_factor, Some(2));
        assert_eq!(back.index_uuids.len(), indices.len());
        assert_eq!(back.dataset.uri(), dataset.uri());
    }

    #[tokio::test]
    async fn test_ann_ivf_sub_index_proto_roundtrip() {
        let (dataset, _dir) = make_indexed_dataset().await;

        // Get real index metadata from the dataset
        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        assert!(!indices.is_empty());

        let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1f32; 128]));
        let query = Query {
            column: "vector".to_string(),
            key,
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 2,
            maximum_nprobes: Some(4),
            search_effort: 0.5,
            ef: None,
            refine_factor: Some(2),
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: None,
        };

        // Use a TestMemoryExec as a mock input child (provides the KNN_PARTITION_SCHEMA)
        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();

        let exec = ANNIvfSubIndexExec::try_new(
            input.clone(),
            dataset.clone(),
            indices.clone(),
            query,
            PreFilterSource::None,
        )
        .unwrap();

        // Encode
        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(proto.indices.len(), indices.len());

        let mut newer = dataset.as_ref().clone();
        newer.delete("id = 0").await.unwrap();
        let Err(error) = ann_ivf_sub_index_exec_from_proto(
            proto.clone(),
            Some(Arc::new(newer)),
            input.clone(),
            None,
        )
        .await
        else {
            panic!("decoding must reject a newer snapshot of the same dataset");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(error.to_string().contains("ANN plan requires dataset"));

        let back = ann_ivf_sub_index_exec_from_proto(proto, Some(dataset.clone()), input, None)
            .await
            .unwrap();

        assert_eq!(back.query().column, "vector");
        assert_eq!(back.query().k, 10);
        assert_eq!(back.query().minimum_nprobes, 2);
        assert_eq!(back.query().refine_factor, Some(2));
        assert_eq!(back.indices().len(), indices.len());
        for (original, decoded) in indices.iter().zip(back.indices().iter()) {
            assert_eq!(original.uuid, decoded.uuid);
            assert_eq!(original.name, decoded.name);
            assert_eq!(original.dataset_version, decoded.dataset_version);
            assert_eq!(original.fields, decoded.fields);
        }
    }

    /// Helper: build an ANNIvfSubIndexExec with a given prefilter source.
    async fn build_sub_index_exec(
        dataset: &Arc<Dataset>,
        prefilter: PreFilterSource,
    ) -> ANNIvfSubIndexExec {
        let indices = dataset.load_indices_by_name("vector_idx").await.unwrap();
        let key: ArrayRef = Arc::new(Float32Array::from(vec![0.1f32; 128]));
        let query = Query {
            column: "vector".to_string(),
            key,
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 2,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: None,
            refine_factor: None,
            metric_type: Some(DistanceType::L2),
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: None,
        };
        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();
        ANNIvfSubIndexExec::try_new(input, dataset.clone(), indices, query, prefilter).unwrap()
    }

    /// Helper: a dummy execution plan to use as a prefilter child.
    fn make_dummy_prefilter_plan(
        schema: arrow_schema::SchemaRef,
    ) -> Arc<dyn datafusion::physical_plan::ExecutionPlan> {
        TestMemoryExec::try_new_exec(&[], schema, None).unwrap()
    }

    #[tokio::test]
    async fn test_sub_index_proto_roundtrip_filtered_row_ids() {
        let (dataset, _dir) = make_indexed_dataset().await;
        let row_id_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "row_id",
            arrow_schema::DataType::UInt64,
            false,
        )]));
        let prefilter_plan = make_dummy_prefilter_plan(row_id_schema.clone());
        let exec = build_sub_index_exec(
            &dataset,
            PreFilterSource::FilteredRowIds(prefilter_plan.clone()),
        )
        .await;

        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(
            proto.prefilter_type,
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::FilteredRowIds as i32
        );

        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();
        let back = ann_ivf_sub_index_exec_from_proto(
            proto,
            Some(dataset.clone()),
            input,
            Some(make_dummy_prefilter_plan(row_id_schema)),
        )
        .await
        .unwrap();
        assert!(matches!(
            back.prefilter_source(),
            PreFilterSource::FilteredRowIds(_)
        ));
    }

    #[tokio::test]
    async fn test_sub_index_proto_roundtrip_scalar_index_query() {
        let (dataset, _dir) = make_indexed_dataset().await;
        let format = lance_select::result::IndexExprResultWireFormat::ThreeVariant;
        let prefilter_plan: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            Arc::new(super::super::prefilter_union::PrefilterUnionExec::new(
                dataset.clone(),
                make_dummy_prefilter_plan(format.schema().clone()),
                None,
                dataset
                    .fragments()
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
                dataset
                    .fragments()
                    .iter()
                    .map(|fragment| fragment.id as u32)
                    .collect(),
                format,
            ));
        let exec = build_sub_index_exec(
            &dataset,
            PreFilterSource::ScalarIndexQuery(prefilter_plan.clone()),
        )
        .await;

        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(
            proto.prefilter_type,
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::ScalarIndexQuery as i32
        );

        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();
        let back = ann_ivf_sub_index_exec_from_proto(
            proto,
            Some(dataset.clone()),
            input,
            Some(prefilter_plan.clone()),
        )
        .await
        .unwrap();
        assert!(matches!(
            back.prefilter_source(),
            PreFilterSource::ScalarIndexQuery(_)
        ));
        if let PreFilterSource::ScalarIndexQuery(child) = back.prefilter_source() {
            assert!(Arc::ptr_eq(child, &prefilter_plan));
        }
    }

    #[tokio::test]
    async fn test_sub_index_proto_error_type_none_but_child_provided() {
        let (dataset, _dir) = make_indexed_dataset().await;
        let exec = build_sub_index_exec(&dataset, PreFilterSource::None).await;

        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(
            proto.prefilter_type,
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::None as i32
        );

        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();
        let dummy = make_dummy_prefilter_plan(Arc::new(arrow_schema::Schema::empty()));
        let result =
            ann_ivf_sub_index_exec_from_proto(proto, Some(dataset.clone()), input, Some(dummy))
                .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_sub_index_proto_error_type_set_but_no_child() {
        let (dataset, _dir) = make_indexed_dataset().await;
        let scalar_schema = Arc::new(arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            "result",
            arrow_schema::DataType::Binary,
            true,
        )]));
        let exec = build_sub_index_exec(
            &dataset,
            PreFilterSource::ScalarIndexQuery(make_dummy_prefilter_plan(scalar_schema)),
        )
        .await;

        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(
            proto.prefilter_type,
            pb::ann_ivf_sub_index_exec_proto::PreFilterType::ScalarIndexQuery as i32
        );

        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();
        let result =
            ann_ivf_sub_index_exec_from_proto(proto, Some(dataset.clone()), input, None).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_sub_index_proto_quantized_refine_factor_roundtrip_and_validation() {
        let (dataset, _dir) = make_indexed_dataset().await;
        let input: Arc<dyn datafusion::physical_plan::ExecutionPlan> =
            TestMemoryExec::try_new_exec(
                &[],
                super::super::knn::KNN_PARTITION_SCHEMA.clone(),
                None,
            )
            .unwrap();

        // 1. Positive quantized_refine_factor survives encode -> decode round-trip.
        let exec = build_sub_index_exec(&dataset, PreFilterSource::None)
            .await
            .with_quantized_refine_factor(4)
            .unwrap();
        let proto = ann_ivf_sub_index_exec_to_proto(&exec).await.unwrap();
        assert_eq!(proto.quantized_refine_factor, Some(4));
        let back = ann_ivf_sub_index_exec_from_proto(
            proto.clone(),
            Some(dataset.clone()),
            input.clone(),
            None,
        )
        .await
        .unwrap();
        assert_eq!(back.quantized_refine_factor(), Some(4));

        // 2. Absent field decodes cleanly as None (backward compatibility with older producers).
        let mut absent = proto.clone();
        absent.quantized_refine_factor = None;
        let back_none =
            ann_ivf_sub_index_exec_from_proto(absent, Some(dataset.clone()), input.clone(), None)
                .await
                .unwrap();
        assert_eq!(back_none.quantized_refine_factor(), None);

        // 3. Explicit zero factor is rejected on decode.
        let mut zero = proto;
        zero.quantized_refine_factor = Some(0);
        let err = ann_ivf_sub_index_exec_from_proto(zero, Some(dataset.clone()), input, None)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("greater than zero"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_sub_index_proto_rejects_overlay_block_and_external_mask() {
        use lance_select::RowAddrMask;

        let (dataset, _dir) = make_indexed_dataset().await;

        let with_overlay = build_sub_index_exec(&dataset, PreFilterSource::None)
            .await
            .with_quantized_refine_factor(4)
            .unwrap()
            .with_overlay_block(RowAddrMask::all_rows());
        let err = ann_ivf_sub_index_exec_to_proto(&with_overlay)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("overlay_block"),
            "unexpected error: {err}"
        );

        let with_external = build_sub_index_exec(&dataset, PreFilterSource::None)
            .await
            .with_quantized_refine_factor(4)
            .unwrap()
            .with_external_mask(Some(Arc::new(RowAddrMask::all_rows())));
        let err = ann_ivf_sub_index_exec_to_proto(&with_external)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("external_mask"),
            "unexpected error: {err}"
        );
    }

    /// A stop margin crosses the wire alone, its rank being the query's k on
    /// both sides, and only as one a walk can stop by, either way.
    #[test]
    fn a_stop_margin_crosses_the_wire_as_a_margin_off_the_querys_k() {
        let refused = |error: Error, reason: &str| {
            assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
            assert!(error.to_string().contains(reason), "{error}");
        };
        let mut query = Query {
            column: "v".to_string(),
            key: Arc::new(Float32Array::from(vec![1.0])),
            k: 10,
            lower_bound: None,
            upper_bound: None,
            minimum_nprobes: 1,
            maximum_nprobes: None,
            search_effort: 0.5,
            ef: Some(2048),
            refine_factor: None,
            metric_type: None,
            use_index: true,
            query_parallelism: DEFAULT_QUERY_PARALLELISM,
            dist_q_c: 0.0,
            approx_mode: ApproxMode::Normal,
            segment_ef: Default::default(),
            rq_graph_scoring: Default::default(),
            adaptive_stop: Some(AdaptiveStop {
                margin: 0.05,
                rank: 10,
            }),
        };
        let proto = query_to_proto(&query).unwrap();
        assert_eq!(proto.stop_margin, Some(0.05));
        let mut wider = proto.clone();
        wider.k = 20;
        assert_eq!(
            query_from_proto(wider).unwrap().adaptive_stop,
            Some(AdaptiveStop {
                margin: 0.05,
                rank: 20
            })
        );
        for (margin, k, reason) in [
            (-0.1, 10, "finite fraction"),
            (f32::NAN, 10, "finite fraction"),
            (1e20, 10, "finite fraction"),
            (0.05, 0, "k is zero"),
        ] {
            let mut proto = proto.clone();
            (proto.stop_margin, proto.k) = (Some(margin), k);
            refused(query_from_proto(proto).unwrap_err(), reason);
        }
        for (margin, rank, reason) in [
            (f32::INFINITY, 10, "finite fraction"),
            (0.05, 7, "carries rank 7 for a query of k 10"),
        ] {
            query.adaptive_stop = Some(AdaptiveStop { margin, rank });
            refused(query_to_proto(&query).unwrap_err(), reason);
        }
    }
}
