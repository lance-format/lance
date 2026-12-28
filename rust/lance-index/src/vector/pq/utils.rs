// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use arrow_array::{
    Array, FixedSizeListArray, PrimitiveArray, cast::AsArray, types::ArrowPrimitiveType,
};
use lance_core::{Error, Result, assume};

/// Divide the first `num_rows` of a 2D vector in [`T::Array`] to `m`
/// sub-vectors.
///
/// For example, for a `[1024x1M]` matrix, when `n = 8`, this function divides
/// the matrix into  `[128x1M; 8]` vector of matrix.
pub(super) fn divide_to_subvectors<T: ArrowPrimitiveType>(
    fsl: &FixedSizeListArray,
    m: usize,
    num_rows: usize,
) -> Result<Vec<PrimitiveArray<T>>>
where
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    if num_rows > fsl.len() {
        return Err(Error::invalid_input(format!(
            "cannot divide {num_rows} rows from an array with {} rows",
            fsl.len()
        )));
    }
    let dim = fsl.value_length() as usize;
    if !dim.is_multiple_of(m) {
        return Err(Error::invalid_input(format!(
            "num_sub_vectors must divide vector dimension {}, but got {}",
            dim, m
        )));
    };

    let sub_vector_length = dim / m;
    let capacity = num_rows * sub_vector_length;
    // Cloning an empty Vec would lose the reservation on all but one output.
    let mut subarrays: Vec<_> = (0..m).map(|_| Vec::with_capacity(capacity)).collect();

    // Write several rows to one output at a time without repeatedly scanning
    // the entire matrix. A tile of 32 rows takes 96 KiB for 768-dimensional f32 vectors.
    const TILE_ROWS: usize = 32;
    let values = fsl.values().as_primitive::<T>().values();
    for tile in values[..num_rows * dim].chunks(dim.saturating_mul(TILE_ROWS)) {
        for (i, output) in subarrays.iter_mut().enumerate() {
            let start = i * sub_vector_length;
            for row in tile.chunks_exact(dim) {
                output.extend_from_slice(&row[start..start + sub_vector_length]);
            }
        }
    }
    Ok(subarrays.into_iter().map(Into::into).collect())
}

/// Extract a single sub-vector slice `sub_vec_idx` from the first `num_rows`
/// rows of `fsl`, avoiding materializing all `m` sub-vectors simultaneously.
pub(super) fn extract_subvector<T: ArrowPrimitiveType>(
    fsl: &FixedSizeListArray,
    m: usize,
    sub_vec_idx: usize,
    num_rows: usize,
) -> Result<PrimitiveArray<T>>
where
    PrimitiveArray<T>: From<Vec<T::Native>>,
{
    if num_rows > fsl.len() {
        return Err(Error::invalid_input(format!(
            "cannot divide {num_rows} rows from an array with {} rows",
            fsl.len()
        )));
    }
    let dim = fsl.value_length() as usize;
    if !dim.is_multiple_of(m) {
        return Err(Error::invalid_input(format!(
            "num_sub_vectors must divide vector dimension {}, but got {}",
            dim, m
        )));
    }
    if sub_vec_idx >= m {
        return Err(Error::invalid_input(format!(
            "sub_vec_idx {sub_vec_idx} out of range for num_sub_vectors {m}"
        )));
    }

    let sub_vector_length = dim / m;
    let start = sub_vec_idx * sub_vector_length;
    let end = start + sub_vector_length;
    let mut subarray = Vec::with_capacity(num_rows * sub_vector_length);
    fsl.values()
        .as_primitive::<T>()
        .values()
        .chunks(dim)
        .take(num_rows)
        .for_each(|vec| {
            subarray.extend_from_slice(&vec[start..end]);
        });
    Ok(subarray.into())
}

/// Number of PQ centroids, for the corresponding number of PQ bits.
///
// TODO: pub(crate)
pub fn num_centroids(num_bits: impl Into<u32>) -> usize {
    2_usize.pow(num_bits.into())
}

#[inline]
pub fn get_sub_vector_centroids<const NUM_BITS: u32, T>(
    codebook: &[T],
    dimension: usize,
    num_sub_vectors: usize,
    sub_vector_idx: usize,
) -> &[T] {
    assume!(
        sub_vector_idx < num_sub_vectors,
        "sub_vector idx: {}, num_sub_vectors: {}",
        sub_vector_idx,
        num_sub_vectors
    );

    let num_centroids: usize = 2_usize.pow(NUM_BITS);
    let sub_vector_width = dimension / num_sub_vectors;
    &codebook[sub_vector_idx * num_centroids * sub_vector_width
        ..(sub_vector_idx + 1) * num_centroids * sub_vector_width]
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{FixedSizeListArray, Float32Array, types::Float32Type};
    use lance_arrow::FixedSizeListArrayExt;
    use rstest::rstest;

    #[rstest]
    #[case::all_rows(10)]
    #[case::sampled_rows(3)]
    fn test_divide_to_subvectors(#[case] num_rows: usize) {
        let values = Float32Array::from_iter((0..320).map(|v| v as f32));
        // A [10, 32] array.
        let mat = FixedSizeListArray::try_new_from_values(values, 32).unwrap();
        let sub_vectors = divide_to_subvectors::<Float32Type>(&mat, 4, num_rows).unwrap();
        assert_eq!(sub_vectors.len(), 4);
        assert_eq!(sub_vectors[0].len(), num_rows * 8);

        assert_eq!(
            sub_vectors[0].values().to_vec(),
            (0..num_rows)
                .flat_map(|i| (0..8).map(move |c| 32.0 * i as f32 + c as f32))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_divide_to_subvectors_rejects_too_many_rows() {
        let values = Float32Array::from_iter((0..320).map(|v| v as f32));
        let mat = FixedSizeListArray::try_new_from_values(values, 32).unwrap();

        let error = divide_to_subvectors::<Float32Type>(&mat, 4, 11).unwrap_err();

        assert!(matches!(&error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("cannot divide 11 rows from an array with 10 rows"),
            "unexpected error: {error}"
        );
    }

    #[rstest]
    #[case::all_rows(70)]
    #[case::sampled_rows(65)]
    #[case::full_tiles(64)]
    #[case::empty(0)]
    fn test_extract_subvector_matches_divide_to_subvectors(#[case] num_rows: usize) {
        let values = Float32Array::from_iter((0..72 * 32).map(|v| v as f32));
        let mat = FixedSizeListArray::try_new_from_values(values, 32)
            .unwrap()
            .slice(1, 70);
        let all = divide_to_subvectors::<Float32Type>(&mat, 4, num_rows).unwrap();
        for (sub_idx, expected) in all.iter().enumerate() {
            let single = extract_subvector::<Float32Type>(&mat, 4, sub_idx, num_rows).unwrap();
            assert_eq!(single.values(), expected.values());
        }
        let err = extract_subvector::<Float32Type>(&mat, 4, 4, num_rows).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
    }
}
