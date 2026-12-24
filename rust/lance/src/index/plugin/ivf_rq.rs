// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! What the IVF_RQ plugin still needs from this crate.
//!
//! The IVF reader and builder live here rather than in `lance-index`. Neither
//! function takes a dataset, so both could move out with them.

use std::sync::Arc;

use futures::Stream;
use lance_core::cache::LanceCache;
use lance_core::{Error, Result};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_file::version::LanceFileVersion;
use lance_index::vector::VectorIndex;
use lance_index::vector::bq::builder::RabitQuantizer;
use lance_index::vector::flat::index::FlatIndex;
use lance_index::vector::ivf::storage::IvfModel;
use lance_index::{INDEX_AUXILIARY_FILE_NAME, INDEX_FILE_NAME};
use lance_io::scheduler::{ScanScheduler, SchedulerConfig};
use lance_io::storage::{Storage, path::Path};
use lance_io::stream::RecordBatchStreamAdapter;
use lance_io::utils::CachedFileSize;
use lance_linalg::distance::DistanceType;
use lance_table::format::IndexFile;
use uuid::Uuid;

use crate::index::vector::builder::IvfIndexBuilder;
use crate::index::vector::ivf::v2::IVFIndex;

/// Open the IVF_RQ segment whose files are at the root of `storage`.
pub async fn open(storage: Arc<Storage>, cache: &LanceCache) -> Result<Arc<dyn VectorIndex>> {
    let scheduler = ScanScheduler::new(storage.clone(), SchedulerConfig::max_bandwidth(&storage));
    let reader = async |file: &str| {
        let size = CachedFileSize::unknown();
        FileReader::try_open(
            scheduler.open_file(&Path::from(file), &size).await?,
            None,
            Arc::<DecoderPlugins>::default(),
            cache,
            FileReaderOptions::default(),
        )
        .await
    };
    let index_reader = reader(INDEX_FILE_NAME).await?;
    let storage_reader = reader(INDEX_AUXILIARY_FILE_NAME).await?;
    let index = IVFIndex::<FlatIndex, RabitQuantizer>::try_new_with_readers(
        storage,
        Path::default(),
        // Process-wide state is keyed by this, and a plugin does not know the
        // segment's own ID.
        Uuid::new_v4(),
        None,
        cache,
        cache.clone(),
        scheduler.clone(),
        index_reader,
        storage_reader,
        Default::default(),
    )
    .await?;
    Ok(Arc::new(index))
}

/// Encode `rows` into an IVF_RQ segment at the root of `storage`.
///
/// Each batch has the row numbers in `_rowid` and the vectors in `column`.
pub async fn write(
    storage: &Storage,
    column: &str,
    distance_type: DistanceType,
    ivf: IvfModel,
    quantizer: RabitQuantizer,
    schema: arrow_schema::SchemaRef,
    rows: impl Stream<Item = Result<arrow_array::RecordBatch>> + Send + Unpin + 'static,
) -> Result<Vec<IndexFile>> {
    if schema.column_with_name(column).is_none() {
        return Err(Error::invalid_input(format!(
            "the rows of an IVF_RQ build have no column '{column}': {schema}"
        )));
    }
    let rows = RecordBatchStreamAdapter::new(schema, rows);
    let summary = IvfIndexBuilder::<FlatIndex, RabitQuantizer>::from_models(
        storage.clone(),
        column.to_string(),
        Path::default(),
        distance_type,
        ivf,
        quantizer,
        (),
        LanceFileVersion::default().resolve(),
    )?
    .shuffle_data_input(Some(rows))
    .build()
    .await?;
    Ok(summary.files)
}
