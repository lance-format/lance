// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Uncached deletion state with IPC allocation preflight before decoding.

use std::{io::Cursor, sync::Arc};

use arrow_array::{Array, cast::AsArray, types::UInt32Type};
use arrow_ipc::{CompressionType, reader::FileReader};
use bytes::Bytes;
use lance_core::{Error, Result, utils::tokio::MemoryOwned};
use lance_io::utils::CachedFileSize;
use lance_table::{
    format::{DeletionFileType, Fragment},
    io::deletion::deletion_file_path,
};
use roaring::RoaringBitmap;

use super::Config;

fn corrupt(message: impl Into<String>) -> Error {
    Error::corrupt_file_named("index_training_deletions", message)
}

fn checked_range(start: i64, length: i64, limit: usize) -> Result<std::ops::Range<usize>> {
    let start = usize::try_from(start).map_err(|_| corrupt("negative IPC offset"))?;
    let length = usize::try_from(length).map_err(|_| corrupt("negative IPC length"))?;
    let end = start
        .checked_add(length)
        .filter(|end| *end <= limit)
        .ok_or_else(|| corrupt("IPC range exceeds deletion file"))?;
    Ok(start..end)
}

// Arrow IPC uses zstd::bulk::Decompressor, whose native DCtx has fixed-size
// tables (ZSTD_estimateDCtxSize = sizeof(ZSTD_DCtx)), with no streaming window.
// Validate every decoded length before Arrow can allocate its output Vec. One
// MiB below covers that context and its tables, independently of frame headers.
fn validate_ipc(bytes: &[u8], physical_rows: usize, expected: Option<usize>) -> Result<usize> {
    if bytes.len() < 10 || &bytes[bytes.len() - 6..] != b"ARROW1" {
        return Err(corrupt("invalid deletion IPC trailer"));
    }
    let trailer = bytes.len() - 10;
    let footer_bytes = i32::from_le_bytes(
        bytes[trailer..trailer + 4]
            .try_into()
            .map_err(|_| corrupt("invalid IPC footer length"))?,
    );
    let footer_start = trailer
        .checked_sub(
            usize::try_from(footer_bytes).map_err(|_| corrupt("negative IPC footer length"))?,
        )
        .ok_or_else(|| corrupt("IPC footer exceeds deletion file"))?;
    let footer = arrow_ipc::root_as_footer(&bytes[footer_start..trailer])
        .map_err(|error| corrupt(error.to_string()))?;
    if footer
        .dictionaries()
        .is_some_and(|blocks| !blocks.is_empty())
    {
        return Err(corrupt("deletion IPC contains dictionaries"));
    }
    let blocks = footer
        .recordBatches()
        .ok_or_else(|| corrupt("deletion IPC has no record batches"))?;
    if blocks.len() != 1 {
        return Err(corrupt(format!(
            "deletion IPC requires one batch, got {}",
            blocks.len()
        )));
    }
    let fields = footer
        .schema()
        .and_then(|schema| schema.fields())
        .ok_or_else(|| corrupt("deletion IPC has no schema"))?;
    if fields.len() != 1
        || fields
            .get(0)
            .type_as_int()
            .is_none_or(|integer| integer.bitWidth() != 32 || integer.is_signed())
        || fields
            .get(0)
            .children()
            .is_some_and(|children| !children.is_empty())
        || fields.get(0).dictionary().is_some()
    {
        return Err(corrupt("deletion IPC requires one UInt32 field"));
    }
    let block = blocks.get(0);
    let metadata = checked_range(
        block.offset(),
        i64::from(block.metaDataLength()),
        footer_start,
    )?;
    let prefix = bytes
        .get(metadata.start..metadata.start + 4)
        .ok_or_else(|| corrupt("truncated IPC message prefix"))?;
    let prefix_bytes = if prefix == [255; 4] { 8 } else { 4 };
    let message_start = metadata
        .start
        .checked_add(prefix_bytes)
        .filter(|start| *start <= metadata.end)
        .ok_or_else(|| corrupt("truncated IPC message"))?;
    let message = arrow_ipc::root_as_message(&bytes[message_start..metadata.end])
        .map_err(|error| corrupt(error.to_string()))?;
    let batch = message
        .header_as_record_batch()
        .ok_or_else(|| corrupt("deletion IPC message is not a record batch"))?;
    let rows = usize::try_from(batch.length()).map_err(|_| corrupt("negative deletion count"))?;
    if expected.is_some_and(|expected| rows != expected) {
        return Err(corrupt(format!(
            "deletion IPC row count={rows} differs from expected_count={expected:?}"
        )));
    }
    if rows > physical_rows {
        return Err(corrupt(format!(
            "deletion count={rows} exceeds physical_rows={physical_rows}"
        )));
    }
    let nodes = batch
        .nodes()
        .ok_or_else(|| corrupt("deletion IPC has no field nodes"))?;
    if nodes.len() != 1 || nodes.get(0).length() != batch.length() || nodes.get(0).null_count() != 0
    {
        return Err(corrupt(
            "deletion IPC requires one non-null node matching its row count",
        ));
    }
    let body = checked_range(metadata.end as i64, block.bodyLength(), footer_start)?;
    let buffers = batch
        .buffers()
        .ok_or_else(|| corrupt("deletion IPC has no buffers"))?;
    if buffers.len() != 2 {
        return Err(corrupt("deletion IPC requires validity and UInt32 buffers"));
    }
    let compressed = if let Some(compression) = batch.compression() {
        if compression.codec() != CompressionType::ZSTD {
            return Err(Error::not_supported(format!(
                "bounded deletion IPC codec={:?} has no audited workspace",
                compression.codec()
            )));
        }
        true
    } else {
        false
    };
    for (index, buffer) in buffers.iter().enumerate() {
        let range = checked_range(buffer.offset(), buffer.length(), body.len())?;
        let payload = &bytes[body.start + range.start..body.start + range.end];
        let maximum = if index == 0 {
            rows.div_ceil(8)
        } else {
            rows.checked_mul(4)
                .ok_or_else(|| corrupt("deletion value size overflow"))?
        };
        let decoded = if compressed && !payload.is_empty() {
            let prefix = payload
                .get(..8)
                .ok_or_else(|| corrupt("truncated compressed deletion buffer"))?;
            let length = i64::from_le_bytes(
                prefix
                    .try_into()
                    .map_err(|_| corrupt("invalid compressed deletion length"))?,
            );
            if length == -1 {
                payload.len() - 8
            } else {
                usize::try_from(length)
                    .map_err(|_| corrupt("negative compressed deletion length"))?
            }
        } else {
            payload.len()
        };
        if decoded > maximum || (index == 1 && decoded != maximum) {
            return Err(corrupt(format!(
                "deletion buffer={index} decoded_bytes={decoded}, expected_maximum={maximum}"
            )));
        }
    }
    Ok(rows)
}

fn validate_bitmap(bytes: &[u8], physical_rows: usize) -> Result<()> {
    let word = |start: usize| -> Result<u32> {
        let bytes = bytes
            .get(start..start + 4)
            .ok_or_else(|| corrupt("truncated deletion bitmap header"))?;
        Ok(u32::from_le_bytes(
            bytes
                .try_into()
                .map_err(|_| corrupt("invalid bitmap header word"))?,
        ))
    };
    let cookie = word(0)?;
    let (count, start) = if cookie == 12346 {
        (word(4)? as usize, 8)
    } else if cookie as u16 == 12347 {
        let count = ((cookie >> 16) + 1) as usize;
        (count, 4 + count.div_ceil(8))
    } else {
        return Err(corrupt("invalid deletion bitmap cookie"));
    };
    if count > 65536 {
        return Err(corrupt("deletion bitmap has too many containers"));
    }
    let mut cardinality = 0usize;
    for container in 0..count {
        let descriptor = word(start + container * 4)?;
        cardinality = cardinality
            .checked_add(((descriptor >> 16) + 1) as usize)
            .ok_or_else(|| corrupt("deletion bitmap cardinality overflow"))?;
        if cardinality > physical_rows {
            return Err(corrupt("deletion bitmap cardinality exceeds physical_rows"));
        }
    }
    Ok(())
}

fn decode(
    bytes: Bytes,
    kind: DeletionFileType,
    physical_rows: usize,
    expected: Option<usize>,
) -> Result<RoaringBitmap> {
    let bitmap = match kind {
        DeletionFileType::Bitmap => {
            validate_bitmap(&bytes, expected.unwrap_or(physical_rows))?;
            RoaringBitmap::deserialize_from(Cursor::new(bytes))
                .map_err(|error| corrupt(error.to_string()))?
        }
        DeletionFileType::Array => {
            let rows = validate_ipc(&bytes, physical_rows, expected)?;
            let mut reader = FileReader::try_new(Cursor::new(bytes), None)?;
            let batch = reader
                .next()
                .ok_or_else(|| corrupt("missing deletion IPC batch"))??;
            let values = batch.column(0).as_primitive::<UInt32Type>();
            if values.len() != rows || values.null_count() != 0 {
                return Err(corrupt("invalid deletion IPC values"));
            }
            values.values().iter().copied().collect()
        }
    };
    if bitmap
        .max()
        .is_some_and(|value| value as usize >= physical_rows)
        || expected.is_some_and(|count| bitmap.len() != count as u64)
    {
        return Err(corrupt(format!(
            "deletion bitmap cardinality={}, maximum={:?}, expected_count={expected:?}, physical_rows={physical_rows}",
            bitmap.len(),
            bitmap.max()
        )));
    }
    Ok(bitmap)
}

pub(super) async fn load(
    config: &Arc<MemoryOwned<Config>>,
    fragment: &Fragment,
) -> Result<Option<Arc<MemoryOwned<Arc<RoaringBitmap>>>>> {
    let Some(deletion) = &fragment.deletion_file else {
        return Ok(None);
    };
    if deletion.base_id.is_some() {
        return Err(Error::not_supported(
            "bounded deletion reader requires a local deletion file",
        ));
    }
    let shared = config.value();
    let physical_rows = fragment
        .physical_rows
        .ok_or_else(|| Error::invalid_input("bounded deletion reader requires physical_rows"))?;
    let path = deletion_file_path(&shared.base_dir, fragment.id, deletion);
    let file = shared.open_file(&path, &CachedFileSize::unknown()).await?;
    let size = file.reader().size_u64().await?;
    // Include FlatBuffer/schema descriptors, Arrow's aligned output copy,
    // decoder tables, and the worst-case sparse bitmap container representation.
    let bytes = usize::try_from(size)
        .map_err(|_| Error::invalid_input("deletion file length exceeds usize"))?
        .checked_mul(128)
        .and_then(|bytes| {
            deletion
                .num_deleted_rows
                .unwrap_or(physical_rows)
                .checked_mul(64)
                .and_then(|rows| bytes.checked_add(rows))
        })
        .and_then(|bytes| bytes.checked_add(1 << 20))
        .ok_or_else(|| Error::invalid_input("deletion decode workspace overflow"))?;
    let pool = shared.resources.scratch_memory_pool();
    let output = MemoryOwned::try_new(
        pool.as_ref(),
        "index deletion bitmap and IPC decode workspace",
        bytes,
        || Ok(Arc::new(RoaringBitmap::new())),
    )?;
    let raw = file.submit_single(0..size, 0).await?;
    let native = Arc::new((config.clone(), raw.clone()));
    let kind = deletion.file_type.clone();
    let expected = deletion.num_deleted_rows;
    let mut output = output
        .into_cpu_task(pool, "index deletion decode", 4096, native, move |_| {
            decode(raw, kind, physical_rows, expected).map(Arc::new)
        })?
        .await?;
    let retained = (output.value().serialized_size())
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(65536))
        .ok_or_else(|| Error::invalid_input("deletion bitmap retained size overflow"))?;
    output.try_shrink_workspace(retained.min(bytes))?;
    Ok(Some(Arc::new(output)))
}
