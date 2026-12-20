// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{collections::HashMap, ops::RangeInclusive};

use arrow::compute::interleave;
use arrow_array::{ArrayRef, new_empty_array};
use arrow_schema::{ArrowError, DataType};
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::{ArrayGenerator, ByteCount, RowCount};

/// Repeat each value from `source` a uniformly sampled number of times.
///
/// The inclusive range must be nonempty and positive. Use equal bounds for
/// fixed-length runs. If a batch ends partway through a run, the next batch
/// starts with the remaining copies of that value.
///
/// ```
/// use arrow_array::{Int32Array, types::Int32Type};
/// use lance_datagen::{RowCount, array};
///
/// let mut runs = array::repeat(array::step::<Int32Type>(), 3..=3)?;
/// let values = runs.generate_default(RowCount::from(7))?;
/// assert_eq!(values.as_ref(), &Int32Array::from(vec![0, 0, 0, 1, 1, 1, 2]));
/// # Ok::<(), arrow_schema::ArrowError>(())
/// ```
pub fn repeat(
    source: Box<dyn ArrayGenerator>,
    lengths: RangeInclusive<u32>,
) -> Result<Box<dyn ArrayGenerator>, ArrowError> {
    if lengths.is_empty() || *lengths.start() == 0 {
        return Err(ArrowError::InvalidArgumentError(
            "Run lengths must form a nonempty range of positive integers".into(),
        ));
    }
    if lengths == (1..=1) {
        return Ok(source);
    }
    Ok(Box::new(RepeatGenerator {
        source,
        lengths,
        pending: None,
    }))
}

#[derive(Debug)]
struct RepeatGenerator {
    source: Box<dyn ArrayGenerator>,
    lengths: RangeInclusive<u32>,
    pending: Option<(ArrayRef, usize)>,
}

impl ArrayGenerator for RepeatGenerator {
    fn generate(
        &mut self,
        length: RowCount,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<ArrayRef, ArrowError> {
        let len = usize::try_from(length.0)
            .map_err(|_| ArrowError::InvalidArgumentError("Row count exceeds usize".into()))?;
        if len == 0 {
            return Ok(new_empty_array(self.data_type()));
        }

        // Plan the runs first so the source only generates the values we need.
        let mut indices = Vec::with_capacity(len);
        let mut inputs = Vec::with_capacity(2);
        let mut remaining = 0;
        if let Some((value, count)) = &self.pending {
            inputs.push(value.as_ref());
            indices.resize(len.min(*count), (0, 0));
            remaining = count.saturating_sub(len);
        }

        let mut runs = 0;
        while indices.len() < len {
            let run = if self.lengths.start() == self.lengths.end() {
                *self.lengths.start()
            } else {
                rng.random_range(self.lengths.clone())
            } as usize;
            let count = run.min(len - indices.len());
            indices.extend(std::iter::repeat_n((inputs.len(), runs), count));
            remaining = run - count;
            runs += 1;
        }

        let values;
        if runs > 0 {
            values = self.source.generate(RowCount::from(runs as u64), rng)?;
            inputs.push(values.as_ref());
        }
        let output = interleave(&inputs, &indices)?;
        // Copy just the last value instead of retaining the entire batch.
        self.pending = if remaining > 0 {
            Some((interleave(&[output.as_ref()], &[(0, len - 1)])?, remaining))
        } else {
            None
        };
        Ok(output)
    }

    fn data_type(&self) -> &DataType {
        self.source.data_type()
    }

    fn metadata(&self) -> Option<HashMap<String, String>> {
        self.source.metadata()
    }

    fn element_size_bytes(&self) -> Option<ByteCount> {
        self.source.element_size_bytes()
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Int32Array, StringArray, cast::AsArray, types::Int32Type};
    use rand::SeedableRng;

    use super::*;
    use crate::{ArrayGeneratorExt, BatchCount, array, gen_batch};

    #[test]
    fn fixed_runs_span_empty_and_short_batches() {
        let mut runs = array::repeat(array::step::<Int32Type>(), 3..=3).unwrap();
        assert_eq!(runs.element_size_bytes().unwrap().0, 4);
        for expected in [vec![0, 0, 0, 1, 1, 1, 2], vec![], vec![2], vec![2, 3, 3, 3]] {
            let batch = runs
                .generate_default(RowCount::from(expected.len() as u64))
                .unwrap();
            assert_eq!(batch.as_ref(), &Int32Array::from(expected));
        }
    }

    #[test]
    fn random_runs_follow_the_seed_and_bounds() {
        let generate = |sizes: &[u64]| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
            let mut runs = array::repeat(array::step::<Int32Type>(), 2..=5).unwrap();
            let mut values = Vec::new();
            for &size in sizes {
                let batch = runs.generate(RowCount::from(size), &mut rng).unwrap();
                values.extend_from_slice(batch.as_primitive::<Int32Type>().values());
            }
            values
        };
        let values = generate(&[256]);
        assert_eq!(values, generate(&[7, 0, 1, 64, 184]));
        let mut lengths: Vec<_> = values
            .chunk_by(|a, b| a == b)
            .map(|run| run.len())
            .collect();
        // The last run can be cut short by the requested length.
        assert!((1..=5).contains(&lengths.pop().unwrap()));
        assert!(lengths.iter().all(|n| (2..=5).contains(n)));
        assert!(lengths.contains(&2) && lengths.contains(&5));
    }

    #[test]
    fn repeat_nullable_strings_in_record_batches() {
        let metadata = HashMap::from([("key".to_owned(), "value".to_owned())]);
        let source = array::cycle_utf8_literals(&["abc", "def"])
            .with_nulls(&[false, true])
            .with_metadata(metadata.clone());
        let mut reader = gen_batch()
            .col("s", array::repeat(source, 2..=2).unwrap())
            .into_reader_rows(RowCount::from(3), BatchCount::from(2));
        let s = Some("abc");
        for expected in [vec![s, s, None], vec![None, s, s]] {
            let batch = reader.next().unwrap().unwrap();
            assert_eq!(batch.schema().field(0).metadata(), &metadata);
            assert_eq!(batch["s"].as_ref(), &StringArray::from(expected));
        }
    }

    #[test]
    fn repeat_rejects_zero_and_empty_ranges() {
        for lengths in [0..=5, RangeInclusive::new(5, 2)] {
            assert!(array::repeat(array::step::<Int32Type>(), lengths).is_err());
        }
    }
}
