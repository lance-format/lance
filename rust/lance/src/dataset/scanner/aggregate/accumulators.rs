// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Accumulators shared by single-stage and distributed scanner aggregates.

use std::cmp::Ordering;
use std::sync::Arc;

use arrow::compute::{cast, kernels::cmp::distinct, nullif};
use arrow_array::cast::AsArray;
use arrow_array::types::{
    Decimal256Type, Float16Type, Float32Type, Float64Type, Int64Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, ArrowNativeTypeOp, ArrowPrimitiveType, BooleanArray, Decimal256Array,
    Int64Array, PrimitiveArray, UInt64Array,
};
use arrow_buffer::i256;
use arrow_ord::ord::make_comparator;
use arrow_schema::{DataType, Field, FieldRef, SortOptions, TimeUnit};
use datafusion::common::{Result, ScalarValue, exec_datafusion_err, exec_err, internal_err};
use datafusion::functions_aggregate::{
    average::Avg,
    min_max::{Max, Min},
};
use datafusion::logical_expr::function::{AccumulatorArgs, StateFieldsArgs};
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, EmitTo, GroupsAccumulator, Signature, Volatility,
};
use datafusion::physical_expr::NullState;

/// Select a mergeable implementation only for the affected built-in signatures.
/// Keep the original function name and result type.
pub(super) fn specialize(
    function: &mut Arc<AggregateUDF>,
    input: &DataType,
    grouped: bool,
    distinct: bool,
) {
    let original = function.inner();
    // DISTINCT leaves extrema unchanged, but a sum and count cannot deduplicate durations.
    let extrema = (original.is::<Min>() || original.is::<Max>())
        && ((grouped && input.is_floating()) || matches!(input, DataType::Struct(_)));
    let duration_avg = !distinct && matches!(input, DataType::Duration(_)) && original.is::<Avg>();
    if extrema || duration_avg {
        *function = Arc::new(AggregateUDF::from(ScannerAggregate {
            original: function.clone(),
            signature: Signature::exact(vec![input.clone()], Volatility::Immutable),
        }));
    }
}

#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct ScannerAggregate {
    original: Arc<AggregateUDF>,
    signature: Signature,
}

impl AggregateUDFImpl for ScannerAggregate {
    fn name(&self) -> &str {
        self.original.name()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, args: &[DataType]) -> Result<DataType> {
        self.original.return_type(args)
    }

    fn accumulator(&self, args: AccumulatorArgs) -> Result<Box<dyn Accumulator>> {
        if let DataType::Duration(unit) = args.return_type() {
            return Ok(Box::new(DurationAverage {
                unit: *unit,
                sum: DurationSum::default(),
            }));
        }
        if matches!(args.return_type(), DataType::Struct(_)) {
            return Ok(Box::new(StructExtrema {
                value: ScalarValue::try_from(args.return_type())?,
                order: self.extrema_order(),
            }));
        }
        self.original.accumulator(args)
    }

    fn state_fields(&self, args: StateFieldsArgs) -> Result<Vec<FieldRef>> {
        if matches!(args.return_type(), DataType::Duration(_)) {
            return Ok(vec![
                Arc::new(Field::new(
                    format!("{}[count]", args.name),
                    DataType::UInt64,
                    false,
                )),
                Arc::new(Field::new(
                    format!("{}[sum]", args.name),
                    DataType::Decimal256(SUM_PRECISION, 0),
                    false,
                )),
            ]);
        }
        self.original.state_fields(args)
    }

    fn groups_accumulator_supported(&self, args: AccumulatorArgs) -> bool {
        !matches!(args.return_type(), DataType::Struct(_))
    }

    fn create_groups_accumulator(
        &self,
        args: AccumulatorArgs,
    ) -> Result<Box<dyn GroupsAccumulator>> {
        let order = self.extrema_order();
        match args.return_type() {
            DataType::Float16 => Ok(Box::new(FloatExtrema::<Float16Type>::new(order))),
            DataType::Float32 => Ok(Box::new(FloatExtrema::<Float32Type>::new(order))),
            DataType::Float64 => Ok(Box::new(FloatExtrema::<Float64Type>::new(order))),
            DataType::Duration(unit) => Ok(Box::new(DurationGroups {
                unit: *unit,
                sums: Vec::new(),
            })),
            other => internal_err!("unexpected scanner accumulator type {other}"),
        }
    }
}

impl ScannerAggregate {
    fn extrema_order(&self) -> Ordering {
        if self.original.inner().is::<Min>() {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }
}

// DataFusion's struct comparison treats a null child as equal to any value.
// Use Arrow's lexicographic order so merging in reverse cannot change the winner.
// The scalar accumulator also serves grouped queries via DataFusion's adapter.
#[derive(Debug)]
struct StructExtrema {
    value: ScalarValue,
    order: Ordering,
}

impl Accumulator for StructExtrema {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let values = values[0].as_ref();
        let compare = make_comparator(values, values, SortOptions::default())?;
        let Some(best) = (0..values.len())
            .filter(|&i| values.is_valid(i))
            .reduce(|a, b| if compare(b, a) == self.order { b } else { a })
        else {
            return Ok(());
        };
        if !self.value.is_null() {
            let current = self.value.to_array()?;
            let compare = make_comparator(values, current.as_ref(), SortOptions::default())?;
            if compare(best, 0) != self.order {
                return Ok(());
            }
        }
        self.value = ScalarValue::try_from_array(values, best)?.compacted();
        Ok(())
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![self.evaluate()?])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(self.value.clone())
    }

    fn size(&self) -> usize {
        size_of::<Self>() - size_of::<ScalarValue>() + self.value.size()
    }
}

// DataFusion's primitive grouped extrema use partial_cmp and finite initial
// bounds. Use the same total order as Arrow's scalar MIN/MAX so NaNs, signed
// zeros and infinities have a consistent result under any merge order.
struct FloatExtrema<T: ArrowPrimitiveType> {
    order: Ordering,
    values: Vec<T::Native>,
    nulls: NullState,
}

impl<T: ArrowPrimitiveType> FloatExtrema<T> {
    fn new(order: Ordering) -> Self {
        Self {
            order,
            values: Vec::new(),
            nulls: NullState::new(),
        }
    }
}

impl<T: ArrowPrimitiveType + Send> GroupsAccumulator for FloatExtrema<T>
where
    T::Native: ArrowNativeTypeOp,
{
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        num_groups: usize,
    ) -> Result<()> {
        let initial = if self.order == Ordering::Less {
            T::Native::MAX_TOTAL_ORDER
        } else {
            T::Native::MIN_TOTAL_ORDER
        };
        self.values.resize(num_groups, initial);
        self.nulls.accumulate(
            groups,
            values[0].as_primitive::<T>(),
            filter,
            num_groups,
            |group, value| {
                let current = &mut self.values[group];
                if value.compare(*current) == self.order {
                    *current = value;
                }
            },
        );
        Ok(())
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        Ok(Arc::new(PrimitiveArray::<T>::new(
            emit.take_needed(&mut self.values).into(),
            self.nulls.build(emit),
        )))
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        Ok(vec![self.evaluate(emit)?])
    }

    fn merge_batch(
        &mut self,
        states: &[ArrayRef],
        groups: &[usize],
        num_groups: usize,
    ) -> Result<()> {
        self.update_batch(states, groups, None, num_groups)
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        Ok(vec![filtered_values(&values[0], filter)?])
    }

    fn size(&self) -> usize {
        self.values.capacity() * size_of::<T::Native>() + self.nulls.size()
    }
}

// Any u64 count of signed 64-bit durations fits in an i128 sum. An Arrow
// Decimal128 can represent only 38 decimal digits, so exchange all 39 digits
// of the sum as a scale-zero Decimal256. Only the final mean is narrowed.
const SUM_PRECISION: u8 = 39;

#[derive(Debug, Default, Clone, Copy)]
struct DurationSum {
    count: u64,
    ticks: i128,
}

impl DurationSum {
    fn add(&mut self, count: u64, ticks: i128) -> Result<()> {
        self.count = self
            .count
            .checked_add(count)
            .ok_or_else(|| exec_datafusion_err!("duration AVG count overflow"))?;
        self.ticks = self
            .ticks
            .checked_add(ticks)
            .ok_or_else(|| exec_datafusion_err!("duration AVG sum overflow"))?;
        Ok(())
    }

    fn merge(&mut self, count: Option<u64>, sum: Option<i256>) -> Result<()> {
        let (Some(count), Some(ticks)) = (count, sum.and_then(i256::to_i128)) else {
            return exec_err!("invalid duration AVG state: count={count:?}, sum={sum:?}");
        };
        let n = i128::from(count);
        if ticks < n * i128::from(i64::MIN) || ticks > n * i128::from(i64::MAX) {
            return exec_err!("invalid duration AVG state: count={count}, sum={ticks}");
        }
        self.add(count, ticks)
    }

    fn mean(&self) -> Option<i64> {
        // Each partial sum is bounded by count * [i64::MIN, i64::MAX].
        self.ticks
            .checked_div(i128::from(self.count))
            .map(|v| v as i64)
    }
}

#[derive(Debug)]
struct DurationAverage {
    unit: TimeUnit,
    sum: DurationSum,
}

impl Accumulator for DurationAverage {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let ticks = cast(&values[0], &DataType::Int64)?;
        let ticks = ticks.as_primitive::<Int64Type>();
        self.sum.add(
            (ticks.len() - ticks.null_count()) as u64,
            ticks.iter().flatten().map(i128::from).sum(),
        )
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        let counts = states[0].as_primitive::<UInt64Type>();
        let sums = states[1].as_primitive::<Decimal256Type>();
        for (count, ticks) in counts.iter().zip(sums) {
            self.sum.merge(count, ticks)?;
        }
        Ok(())
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![
            ScalarValue::UInt64(Some(self.sum.count)),
            ScalarValue::Decimal256(Some(i256::from_i128(self.sum.ticks)), SUM_PRECISION, 0),
        ])
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        let mean = self.sum.mean();
        Ok(match self.unit {
            TimeUnit::Second => ScalarValue::DurationSecond(mean),
            TimeUnit::Millisecond => ScalarValue::DurationMillisecond(mean),
            TimeUnit::Microsecond => ScalarValue::DurationMicrosecond(mean),
            TimeUnit::Nanosecond => ScalarValue::DurationNanosecond(mean),
        })
    }

    fn size(&self) -> usize {
        size_of::<Self>()
    }
}

struct DurationGroups {
    unit: TimeUnit,
    sums: Vec<DurationSum>,
}

impl DurationGroups {
    fn state_arrays(sums: impl Iterator<Item = DurationSum>) -> Result<Vec<ArrayRef>> {
        let (counts, ticks): (Vec<_>, Vec<_>) = sums
            .map(|sum| (sum.count, i256::from_i128(sum.ticks)))
            .unzip();
        Ok(vec![
            Arc::new(UInt64Array::from(counts)),
            Arc::new(Decimal256Array::from(ticks).with_precision_and_scale(SUM_PRECISION, 0)?),
        ])
    }
}

impl GroupsAccumulator for DurationGroups {
    fn update_batch(
        &mut self,
        values: &[ArrayRef],
        groups: &[usize],
        filter: Option<&BooleanArray>,
        num_groups: usize,
    ) -> Result<()> {
        let ticks = cast(&filtered_values(&values[0], filter)?, &DataType::Int64)?;
        self.sums.resize(num_groups, DurationSum::default());
        for (&group, tick) in groups.iter().zip(ticks.as_primitive::<Int64Type>()) {
            if let Some(tick) = tick {
                self.sums[group].add(1, i128::from(tick))?;
            }
        }
        Ok(())
    }

    fn evaluate(&mut self, emit: EmitTo) -> Result<ArrayRef> {
        let sums = emit.take_needed(&mut self.sums);
        let ticks = Int64Array::from_iter(sums.iter().map(DurationSum::mean));
        Ok(cast(&ticks, &DataType::Duration(self.unit))?)
    }

    fn state(&mut self, emit: EmitTo) -> Result<Vec<ArrayRef>> {
        Self::state_arrays(emit.take_needed(&mut self.sums).into_iter())
    }

    fn merge_batch(
        &mut self,
        states: &[ArrayRef],
        groups: &[usize],
        num_groups: usize,
    ) -> Result<()> {
        self.sums.resize(num_groups, DurationSum::default());
        let counts = states[0].as_primitive::<UInt64Type>();
        let ticks = states[1].as_primitive::<Decimal256Type>();
        for ((&group, count), sum) in groups.iter().zip(counts).zip(ticks) {
            self.sums[group].merge(count, sum)?;
        }
        Ok(())
    }

    fn convert_to_state(
        &self,
        values: &[ArrayRef],
        filter: Option<&BooleanArray>,
    ) -> Result<Vec<ArrayRef>> {
        let ticks = cast(&filtered_values(&values[0], filter)?, &DataType::Int64)?;
        Self::state_arrays(
            ticks
                .as_primitive::<Int64Type>()
                .iter()
                .map(|tick| DurationSum {
                    count: u64::from(tick.is_some()),
                    ticks: i128::from(tick.unwrap_or_default()),
                }),
        )
    }

    fn size(&self) -> usize {
        self.sums.capacity() * size_of::<DurationSum>()
    }
}

// A NULL filter excludes the row just like FALSE. Keep the row in the batch
// so a group with no matching values still emits a NULL aggregate.
fn filtered_values(values: &ArrayRef, filter: Option<&BooleanArray>) -> Result<ArrayRef> {
    let Some(filter) = filter else {
        return Ok(values.clone());
    };
    let excluded = distinct(filter, &BooleanArray::new_scalar(true))?;
    Ok(nullif(values.as_ref(), &excluded)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{DurationMillisecondArray, Float32Array};
    use datafusion::common::DataFusionError;

    #[test]
    fn filtered_states_preserve_groups_when_partial_aggregation_is_skipped() {
        // DataFusion can switch to one state per row for high-cardinality keys.
        let groups = [0, 1, 2, 0, 1, 2];
        let filter = BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
            Some(true),
            Some(true),
            Some(true),
        ]);
        let durations = DurationMillisecondArray::from(vec![
            Some(8),
            Some(7),
            Some(1),
            Some(-4),
            Some(5),
            None,
        ]);
        let mut averages = DurationGroups {
            unit: TimeUnit::Millisecond,
            sums: Vec::new(),
        };
        let states = averages
            .convert_to_state(&[Arc::new(durations)], Some(&filter))
            .unwrap();
        averages.merge_batch(&states, &groups, 3).unwrap();
        assert_eq!(
            averages.evaluate(EmitTo::First(1)).unwrap().as_ref(),
            &DurationMillisecondArray::from(vec![2])
        );
        assert_eq!(
            averages.evaluate(EmitTo::All).unwrap().as_ref(),
            &DurationMillisecondArray::from(vec![Some(5), None])
        );

        let floats = Float32Array::from(vec![
            Some(8.),
            Some(f32::NAN),
            Some(1.),
            Some(-4.),
            Some(5.),
            None,
        ]);
        let mut maxima = FloatExtrema::<Float32Type>::new(Ordering::Greater);
        let states = maxima
            .convert_to_state(&[Arc::new(floats)], Some(&filter))
            .unwrap();
        maxima.merge_batch(&states, &groups, 3).unwrap();
        assert_eq!(
            maxima.evaluate(EmitTo::All).unwrap().as_ref(),
            &Float32Array::from(vec![Some(8.), Some(5.), None])
        );
    }

    #[test]
    fn duration_states_reject_impossible_sums() {
        let mut state = DurationSum::default();
        for (count, ticks) in [(Some(5), None), (Some(0), Some(i256::from(1_i64)))] {
            let err = state.merge(count, ticks).unwrap_err();
            assert!(
                matches!(err, DataFusionError::Execution(_))
                    && err.to_string().contains("invalid duration AVG state"),
                "{err}"
            );
        }
    }
}
