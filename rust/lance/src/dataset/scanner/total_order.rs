// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Float sort keys that DataFusion's top-k orders and filters the same way.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, RecordBatch,
    cast::AsArray,
    types::{Float16Type, Float32Type, Float64Type, Int16Type, Int32Type, Int64Type},
};
use arrow_schema::{DataType, FieldRef, Schema};
use datafusion::common::internal_err;
use datafusion::error::Result;
use datafusion::logical_expr::ColumnarValue;
use datafusion::physical_expr::PhysicalExpr;

/// Sort key for `expr` that keeps the order of `total_cmp`, where `-0.0` sorts
/// before `0.0`. Only floats need one, so any other type is returned unchanged.
///
/// DataFusion's top-k keeps its rows in that order too, but it first drops rows
/// with a comparison that treats the two zeros as equal. A cursor that resumes in
/// total order would then skip the `-0.0` rows its page is missing.
pub(super) fn total_order_key(
    expr: Arc<dyn PhysicalExpr>,
    data_type: &DataType,
) -> Arc<dyn PhysicalExpr> {
    match TotalOrderFloat::key_type(data_type) {
        Some(_) => Arc::new(TotalOrderFloat(expr)),
        None => expr,
    }
}

/// Integer that sorts the way `total_cmp` sorts the float expression it wraps.
#[derive(Debug, Eq)]
struct TotalOrderFloat(Arc<dyn PhysicalExpr>);

// Manually derive PartialEq and Hash to work around https://github.com/rust-lang/rust/issues/78808
impl PartialEq for TotalOrderFloat {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq(&other.0)
    }
}

impl Hash for TotalOrderFloat {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl TotalOrderFloat {
    /// The integer type as wide as `float_type`, or `None` if that is not a float.
    fn key_type(float_type: &DataType) -> Option<DataType> {
        match float_type {
            DataType::Float16 => Some(DataType::Int16),
            DataType::Float32 => Some(DataType::Int32),
            DataType::Float64 => Some(DataType::Int64),
            _ => None,
        }
    }
}

impl fmt::Display for TotalOrderFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "total_order({})", self.0)
    }
}

impl PhysicalExpr for TotalOrderFloat {
    fn return_field(&self, input_schema: &Schema) -> Result<FieldRef> {
        let field = self.0.return_field(input_schema)?;
        let Some(key_type) = Self::key_type(field.data_type()) else {
            return internal_err!("{self} requires a float, got {}", field.data_type());
        };
        Ok(Arc::new(field.as_ref().clone().with_data_type(key_type)))
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        let floats = self.0.evaluate(batch)?.into_array(batch.num_rows())?;
        // Flipping the magnitude bits of negative values is how `total_cmp` compares.
        let keys: ArrayRef = match floats.data_type() {
            DataType::Float16 => Arc::new(
                floats
                    .as_primitive::<Float16Type>()
                    .unary::<_, Int16Type>(|value| {
                        let bits = value.to_bits() as i16;
                        bits ^ (((bits >> 15) as u16) >> 1) as i16
                    }),
            ),
            DataType::Float32 => Arc::new(
                floats
                    .as_primitive::<Float32Type>()
                    .unary::<_, Int32Type>(|value| {
                        let bits = value.to_bits() as i32;
                        bits ^ (((bits >> 31) as u32) >> 1) as i32
                    }),
            ),
            DataType::Float64 => Arc::new(
                floats
                    .as_primitive::<Float64Type>()
                    .unary::<_, Int64Type>(|value| {
                        let bits = value.to_bits() as i64;
                        bits ^ (((bits >> 63) as u64) >> 1) as i64
                    }),
            ),
            other => return internal_err!("{self} requires a float, got {other}"),
        };
        Ok(ColumnarValue::Array(keys))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![&self.0]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        let [float] = children.as_slice() else {
            return internal_err!("{self} requires one child, got {}", children.len());
        };
        Ok(Arc::new(Self(float.clone())))
    }

    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Float64Array;
    use arrow_ord::ord::make_comparator;
    use arrow_schema::{Field, SortOptions};
    use datafusion::physical_plan::expressions::col;

    use super::*;

    #[test]
    fn float_keys_sort_like_total_cmp() {
        let floats: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(-f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(1.5),
            Some(-1.5),
            Some(2.0),
            Some(-2.0),
            None,
        ]));
        for float_type in [DataType::Float16, DataType::Float32, DataType::Float64] {
            let floats = arrow_cast::cast(&floats, &float_type).unwrap();
            let schema = Arc::new(Schema::new(vec![Field::new("f", float_type.clone(), true)]));
            let batch = RecordBatch::try_new(schema.clone(), vec![floats.clone()]).unwrap();
            let key = total_order_key(col("f", &schema).unwrap(), &float_type);
            let keys = key.evaluate(&batch).unwrap().into_array(1).unwrap();
            assert_eq!(keys.data_type(), &key.data_type(&schema).unwrap());

            let options = SortOptions::default();
            let expected = make_comparator(&floats, &floats, options).unwrap();
            let actual = make_comparator(&keys, &keys, options).unwrap();
            for left in 0..floats.len() {
                for right in 0..floats.len() {
                    assert_eq!(
                        actual(left, right),
                        expected(left, right),
                        "rows {left} and {right} of {floats:?}"
                    );
                }
            }
        }
    }
}
