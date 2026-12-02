// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use bytes::Bytes;
use lance_core::{Error, Result};
use lance_file::reader::BufferDescriptor;
use lance_io::scheduler::FileScheduler;
use prost::{
    Message,
    encoding::{DecodeContext, WireType, decode_key, decode_varint},
};

// A current writer puts the two packed partition arrays first, followed by
// the Tensor and an optional fixed64 loss. Other protobuf field orders and
// representations are valid and go through the normal IVF decoder.
enum Probe {
    Tensor(TensorHeader),
    NeedPrefix(usize),
}

fn probe_shape(prefix: &Bytes, loss_tail: &[u8], len: usize) -> Option<Probe> {
    let mut input = prefix.as_ref();
    for tag in [2, 3] {
        let mut field = input;
        if decode_key(&mut field).ok()? != (tag, WireType::LengthDelimited) {
            continue;
        }
        let size = usize::try_from(decode_varint(&mut field).ok()?).ok()?;
        let end = (prefix.len() - field.len()).checked_add(size)?;
        // A canonical Tensor header (two uint32 dimensions and length prefixes)
        // fits in 64 bytes. Grow to the declared end of this array in one read.
        let needed = end.checked_add(64)?.min(len);
        if needed > prefix.len() {
            return Some(Probe::NeedPrefix(needed));
        }
        input = prefix.get(end..)?;
    }
    let partition_arrays = prefix.slice(..prefix.len() - input.len());
    if decode_key(&mut input).ok()? != (4, WireType::LengthDelimited) {
        return None;
    }
    let tensor_len = usize::try_from(decode_varint(&mut input).ok()?).ok()?;
    let tensor_end = (prefix.len() - input.len()).checked_add(tensor_len)?;
    match len.checked_sub(tensor_end)? {
        0 => {}
        // Verify that no second tensor can override or merge the first one.
        9 if loss_tail.first() == Some(&0x29) => {}
        _ => return None,
    }

    // Only these two fields precede the centroid data in the current Tensor.
    #[derive(prost::Message)]
    struct Tensor {
        #[prost(int32, tag = "1")]
        data_type: i32,
        #[prost(uint32, repeated, tag = "2")]
        shape: Vec<u32>,
    }
    let mut tensor = Tensor::default();
    for tag in [1, 2] {
        let (actual_tag, wire) = decode_key(&mut input).ok()?;
        if actual_tag != tag {
            return None;
        }
        tensor
            .merge_field(tag, wire, &mut input, DecodeContext::default())
            .ok()?;
    }
    if decode_key(&mut input).ok()? != (3, WireType::LengthDelimited) {
        return None;
    }
    let data_len = usize::try_from(decode_varint(&mut input).ok()?).ok()?;
    let &[partitions, dimension] = tensor.shape.as_slice() else {
        return None;
    };
    let dimension = i32::try_from(dimension).ok()? as usize;
    let partitions = partitions as usize;
    if dimension == 0 || (prefix.len() - input.len()).checked_add(data_len)? != tensor_end {
        return None;
    }
    Some(Probe::Tensor(TensorHeader {
        partitions,
        dimension,
        data_type: tensor.data_type,
        data_len,
        partition_arrays,
    }))
}

/// The current IVF encoding places the centroid tensor shape and extent before its values.
pub struct TensorHeader {
    pub partitions: usize,
    pub dimension: usize,
    pub data_type: i32,
    pub data_len: usize,
    pub partition_arrays: Bytes,
}

pub enum IvfShapeProbe {
    Tensor(TensorHeader),
    /// Bytes already read for a general IVF decoder.
    Other(Bytes),
}

/// Read the current writer's shape without fetching its centroid values. An unrecognized
/// protobuf representation is left to callers that have a full model decoder.
pub async fn probe_ivf_shape(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
) -> Result<IvfShapeProbe> {
    // GBO bounds (including overflow) have been checked against the file.
    let len = usize::try_from(buffer.size)
        .map_err(|_| Error::index("IVF buffer exceeds address space"))?;
    if len == 0 {
        // An empty IVF message encodes an empty partition table.
        return Ok(IvfShapeProbe::Other(Bytes::new()));
    }
    let start = buffer.position;
    let end = start + buffer.size;
    let initial = len.min(4096);
    let (mut prefix, tail) = if len <= initial + 9 {
        let bytes = file.submit_single(start..end, 0).await?;
        let tail = bytes.slice(len.saturating_sub(9)..);
        (bytes, tail)
    } else {
        // Keep the tail and header reads concurrent without coalescing the
        // intervening centroid values on stores with a large block size.
        futures::try_join!(
            file.submit_single(start..start + initial as u64, 0),
            file.submit_single(end - 9..end, 0)
        )?
    };
    loop {
        match probe_shape(&prefix, &tail, len) {
            Some(Probe::Tensor(tensor)) => return Ok(IvfShapeProbe::Tensor(tensor)),
            Some(Probe::NeedPrefix(size)) if size < len => {
                let rest = file
                    .submit_single(start + prefix.len() as u64..start + size as u64, 0)
                    .await?;
                let mut extended = Vec::with_capacity(size);
                extended.extend_from_slice(&prefix);
                extended.extend_from_slice(&rest);
                prefix = Bytes::from(extended);
            }
            _ => break,
        }
    }
    Ok(IvfShapeProbe::Other(prefix))
}

/// An IVF message can put its fields in any order. Reuse the initial probe's
/// bytes when it covered the whole message.
pub async fn decode_ivf<M: Message + Default>(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
    prefix: Bytes,
) -> Result<M> {
    let bytes = if prefix.len() as u64 == buffer.size {
        prefix
    } else {
        file.submit_single(buffer.position..buffer.position + buffer.size, 0)
            .await?
    };
    Ok(M::decode(bytes)?)
}

/// The standalone runtime only needs the centroid width to identify padding.
/// Let Prost merge repeated fields and skip the tensor's centroid data just as
/// it would for a full IVF message, independently of field order.
pub(super) async fn rq_input_dimension(
    file: &FileScheduler,
    buffer: &BufferDescriptor,
) -> Result<Option<usize>> {
    #[derive(Message)]
    struct Ivf {
        #[prost(float, repeated, tag = "1")]
        centroids: Vec<f32>,
        #[prost(uint32, repeated, tag = "3")]
        lengths: Vec<u32>,
        #[prost(message, optional, tag = "4")]
        centroids_tensor: Option<TensorShape>,
    }
    #[derive(Message)]
    struct TensorShape {
        #[prost(uint32, repeated, tag = "2")]
        shape: Vec<u32>,
    }
    let prefix = match probe_ivf_shape(file, buffer).await? {
        IvfShapeProbe::Tensor(header) => return Ok(Some(header.dimension)),
        IvfShapeProbe::Other(prefix) => prefix,
    };
    let ivf: Ivf = decode_ivf(file, buffer, prefix).await?;
    if let Some(tensor) = ivf.centroids_tensor {
        return Ok(match tensor.shape.as_slice() {
            [_, width] => Some(*width as usize),
            _ => None,
        });
    }
    // The pre-tensor encoding stores one float array shared by all partitions.
    Ok(ivf
        .centroids
        .len()
        .checked_div(ivf.lengths.len())
        .filter(|&width| width * ivf.lengths.len() == ivf.centroids.len()))
}
