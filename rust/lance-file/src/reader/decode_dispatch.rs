// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{ops::Range, sync::Arc};

use futures::stream::BoxStream;
use lance_core::{Result, cache::LanceCache};
use lance_encoding::{
    EncodingsIo,
    decoder::{
        ColumnInfo, DecodeResources, DecoderConfig, DecoderPlugins, FilterExpression,
        ReadBatchTask, RequestedRows, SchedulerDecoderConfig, schedule_and_decode_with_resources,
        schedule_and_decode_with_v20_pool_budget,
    },
};
use log::debug;

use super::{FileReader, ProjectedFileReader, ReaderProjection};

impl ProjectedFileReader {
    /// Sets an explicit V2.0 codec memory pool cap independent of `batch_size_bytes`.
    #[doc(hidden)]
    pub fn with_v20_codec_pool_budget(mut self, budget: Option<u64>) -> Self {
        self.core.v20_codec_pool_budget = budget;
        self
    }
}

impl FileReader {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn do_read_range(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        num_rows: u64,
        decoder_plugins: Arc<DecoderPlugins>,
        range: Range<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        debug!(
            target: "lance_file::reader",
            "Reading range {:?} with batch_size {} from file with {} rows and {} columns into schema with {} columns",
            range,
            batch_size,
            num_rows,
            column_infos.len(),
            projection.schema.fields.len(),
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(vec![range]);

        schedule_and_decode_with_v20_pool_budget(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
            v20_codec_pool_budget,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn do_take_rows(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        decoder_plugins: Arc<DecoderPlugins>,
        indices: Vec<u64>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
        v20_codec_pool_budget: Option<u64>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        debug!(
            target: "lance_file::reader",
            "Taking {} rows with span {:?}, batch_size {} and columns {:?}",
            indices.len(),
            indices
                .first()
                .zip(indices.last())
                .map(|(&start, &end)| start..=end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Indices(indices);

        schedule_and_decode_with_v20_pool_budget(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
            v20_codec_pool_budget,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn do_read_ranges(
        column_infos: Vec<Arc<ColumnInfo>>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        decoder_plugins: Arc<DecoderPlugins>,
        ranges: Vec<Range<u64>>,
        batch_size: u32,
        projection: ReaderProjection,
        filter: FilterExpression,
        decoder_config: DecoderConfig,
        batch_size_bytes: Option<u64>,
        v20_codec_pool_budget: Option<u64>,
        resources: Option<DecodeResources>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        let num_rows = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        debug!(
            target: "lance_file::reader",
            "Taking {} ranges ({} rows) with span {:?}, batch_size {} and columns {:?}",
            ranges.len(),
            num_rows,
            ranges
                .first()
                .zip(ranges.last())
                .map(|(first, last)| first.start..last.end),
            batch_size,
            column_infos.iter().map(|ci| ci.index).collect::<Vec<_>>()
        );

        let config = SchedulerDecoderConfig {
            batch_size,
            cache,
            decoder_plugins,
            io,
            decoder_config,
            batch_size_bytes,
        };

        let requested_rows = RequestedRows::Ranges(ranges);

        if let Some(resources) = resources {
            return schedule_and_decode_with_resources(
                column_infos,
                requested_rows,
                filter,
                projection.column_indices,
                projection.schema,
                config,
                resources,
            )
            .await;
        }
        schedule_and_decode_with_v20_pool_budget(
            column_infos,
            requested_rows,
            filter,
            projection.column_indices,
            projection.schema,
            config,
            v20_codec_pool_budget,
        )
        .await
    }
}
