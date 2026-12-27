// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Memory budgets for fragment writers and concurrent column-mapping batches.

use arrow_schema::{DataType, Field as ArrowField, IntervalUnit, Schema as ArrowSchema};
use datafusion::common::DFSchema;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::functions::math::abs::AbsFunc;
use datafusion::logical_expr::{Expr, ExprSchemable, Operator};
use lance_arrow::ARROW_EXT_NAME_KEY;
use lance_core::datatypes::Schema;
use lance_file::version::ConcreteFileVersion;
use lance_file::writer::FileWriterOptions;
use lance_table_runtime::fragment::{
    writer_default_data_cache_bytes, writer_options_for_memory_budget,
};

use crate::dataset::fragment::FileFragment;

pub(super) const ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
const ADD_COLUMNS_MIN_UPDATER_OVERHEAD_BYTES: u64 = 256 * 1024;
const ADD_COLUMNS_MIN_WRITER_CACHE_BYTES: u64 = 1024 * 1024;
/// Maximum in-flight SQL expression batches per updater; UDFs retain ordered calls.
pub(super) const ADD_COLUMNS_MAX_MAPPER_PARALLELISM: usize = 4;

pub(super) fn sql_mapper_parallelism(expressions: &[(String, Expr)], schema: &DFSchema) -> usize {
    // A small projection, arithmetic expression or abs costs less than dispatching
    // every default-sized batch to a worker. Count the whole projection so long
    // chains and many output columns still qualify for parallel execution.
    let mut nodes = 0;
    let mut is_cheap = true;
    for (_, expression) in expressions {
        let result = expression.apply(|expr| {
            nodes += 1;
            is_cheap &= nodes <= 8
                && match expr {
                    Expr::Column(_) | Expr::Literal(_, _) | Expr::Alias(_) => true,
                    Expr::ScalarFunction(function) => {
                        function.func.inner().downcast_ref::<AbsFunc>().is_some()
                    }
                    // Numeric coercions inserted by the planner are linear
                    // fixed-width work. String parsing and other casts retain
                    // the parallel path, as do expensive child expressions.
                    Expr::Cast(cast) => {
                        cast.field.data_type().is_numeric()
                            && cast.field.data_type().is_primitive()
                            && cast.expr.get_type(schema).is_ok_and(|data_type| {
                                data_type.is_numeric() && data_type.is_primitive()
                            })
                    }
                    Expr::TryCast(cast) => {
                        cast.field.data_type().is_numeric()
                            && cast.field.data_type().is_primitive()
                            && cast.expr.get_type(schema).is_ok_and(|data_type| {
                                data_type.is_numeric() && data_type.is_primitive()
                            })
                    }
                    Expr::BinaryExpr(binary) => matches!(
                        binary.op,
                        Operator::Plus
                            | Operator::Minus
                            | Operator::Multiply
                            | Operator::Eq
                            | Operator::NotEq
                            | Operator::Lt
                            | Operator::LtEq
                            | Operator::Gt
                            | Operator::GtEq
                            | Operator::And
                            | Operator::Or
                    ),
                    _ => false,
                };
            Ok(if is_cheap {
                TreeNodeRecursion::Continue
            } else {
                TreeNodeRecursion::Stop
            })
        });
        if result.is_err() || !is_cheap {
            return ADD_COLUMNS_MAX_MAPPER_PARALLELISM;
        }
    }
    1
}

#[derive(Debug, Clone)]
pub(super) struct AddColumnsConcurrencyPlan {
    pub(super) parallelism: usize,
    pub(super) mapper_parallelism: usize,
    pub(super) file_writer_options: Option<FileWriterOptions>,
}

impl AddColumnsConcurrencyPlan {
    pub(super) fn serial() -> Self {
        Self {
            parallelism: 1,
            mapper_parallelism: 1,
            file_writer_options: None,
        }
    }
}

pub(super) fn add_columns_memory_budget_bytes(cgroup_limit: Option<u64>) -> u64 {
    match lance_core::memory::constrained_cgroup_limit_bytes(cgroup_limit) {
        Some(limit) => (limit / 8).min(ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES),
        None => ADD_COLUMNS_DEFAULT_MEMORY_BUDGET_BYTES,
    }
}

fn fixed_width_field_row_bytes(field: &ArrowField, enclosing_nullable: bool) -> Option<u64> {
    if let Some(ext_name) = field.metadata().get(ARROW_EXT_NAME_KEY)
        && ext_name != lance_arrow::bfloat16::BFLOAT16_EXT_NAME
    {
        return None;
    }
    if lance_core::datatypes::Field::try_from(field)
        .ok()
        .is_some_and(|f| f.is_blob())
    {
        return None;
    }
    let nullable = enclosing_nullable || field.is_nullable();
    let base: u64 = match field.data_type() {
        DataType::Null => 0,
        DataType::Boolean => return Some(if nullable { 2 } else { 1 }),
        DataType::Int8 | DataType::UInt8 => return Some(if nullable { 3 } else { 1 }),
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_)
        | DataType::Interval(IntervalUnit::YearMonth)
        | DataType::Decimal32(_, _) => 4,
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_)
        | DataType::Interval(IntervalUnit::DayTime)
        | DataType::Decimal64(_, _) => 8,
        DataType::Decimal128(_, _) | DataType::Interval(IntervalUnit::MonthDayNano) => 16,
        DataType::Decimal256(_, _) => 32,
        DataType::FixedSizeBinary(width) => u64::try_from(*width).ok()?,
        DataType::FixedSizeList(item, len) => {
            let len = u64::try_from(*len).ok()?;
            let elem_bytes = fixed_width_field_row_bytes(item.as_ref(), nullable)?;
            elem_bytes.checked_mul(len)?
        }
        DataType::Struct(children) => {
            let mut sum = 0u64;
            for child in children {
                sum = sum.checked_add(fixed_width_field_row_bytes(child.as_ref(), nullable)?)?;
            }
            sum
        }
        _ => return None,
    };
    base.checked_add(u64::from(nullable))
}

fn fixed_width_schema_row_bytes(schema: &ArrowSchema) -> Option<u64> {
    let mut total = 0u64;
    for field in schema.fields() {
        total = total.checked_add(fixed_width_field_row_bytes(field.as_ref(), false)?)?;
    }
    Some(total)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_add_columns_concurrency(
    io_limit: usize,
    mapper_limit: usize,
    memory_budget: u64,
    write_version: ConcreteFileVersion,
    fragments: &[FileFragment],
    read_schema: &ArrowSchema,
    output_schema: Option<&ArrowSchema>,
    write_schema: Option<&Schema>,
    batch_size: Option<u32>,
) -> AddColumnsConcurrencyPlan {
    if io_limit <= 1 || fragments.is_empty() || write_version == ConcreteFileVersion::V1 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let Some(output_schema) = output_schema.filter(|s| !s.fields().is_empty()) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(write_schema) = write_schema else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let (Some(input_row_bytes), Some(output_row_bytes)) = (
        fixed_width_schema_row_bytes(read_schema),
        fixed_width_schema_row_bytes(output_schema),
    ) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let mut max_frag_rows = 0u64;
    let mut any_deletion_files = false;
    for fragment in fragments {
        let meta = fragment.metadata();
        let Some(rows) = meta.physical_rows else {
            return AddColumnsConcurrencyPlan::serial();
        };
        if meta
            .referenced_lance_files()
            .any(|file| !matches!(file.file_version(), Ok(v) if v != ConcreteFileVersion::V1))
        {
            return AddColumnsConcurrencyPlan::serial();
        }
        any_deletion_files |= meta.deletion_file.is_some();
        max_frag_rows = max_frag_rows.max(rows as u64);
    }

    let effective_batch_rows = u64::from(batch_size.unwrap_or_else(|| {
        u32::try_from(crate::dataset::scanner::get_default_batch_size().unwrap_or(1024))
            .unwrap_or(u32::MAX)
    }))
    .max(1)
    .min(max_frag_rows.max(1));
    // Account for retained decoded and encoded input pages across the fragment,
    // not just the row batch delivered to the mapper.
    let Some(retained_input_bytes) = max_frag_rows
        .checked_mul(input_row_bytes)
        .and_then(|bytes| bytes.checked_mul(2))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let deletion_state_bytes = if any_deletion_files {
        let Some(bytes) = max_frag_rows.checked_mul(4) else {
            return AddColumnsConcurrencyPlan::serial();
        };
        bytes
    } else {
        0
    };
    let Some(output_batch_bytes) = effective_batch_rows
        .checked_mul(output_row_bytes)
        .and_then(|bytes| bytes.checked_mul(2))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(max_frag_output_bytes) = max_frag_rows.checked_mul(output_row_bytes) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let Some(est_file_bytes) = max_frag_output_bytes.checked_add(64 * 1024) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let initial_upload = lance_io::object_writer::initial_upload_size() as u64;
    let upload_bytes = if est_file_bytes <= initial_upload {
        est_file_bytes
    } else {
        lance_io::object_writer::upload_memory_bound_bytes(est_file_bytes, false)
            .min(est_file_bytes)
    };
    let Some(base_per_updater) = ADD_COLUMNS_MIN_UPDATER_OVERHEAD_BYTES
        .checked_add(retained_input_bytes)
        .and_then(|bytes| bytes.checked_add(deletion_state_bytes))
        .and_then(|bytes| bytes.checked_add(output_batch_bytes))
        .and_then(|bytes| bytes.checked_add(upload_bytes))
    else {
        return AddColumnsConcurrencyPlan::serial();
    };
    let default_writer_cache = writer_default_data_cache_bytes(write_version, write_schema);
    let min_encoder_cache = default_writer_cache
        .min(output_batch_bytes.max(max_frag_output_bytes.min(ADD_COLUMNS_MIN_WRITER_CACHE_BYTES)));
    let Some(per_updater_floor) = base_per_updater.checked_add(min_encoder_cache) else {
        return AddColumnsConcurrencyPlan::serial();
    };
    if per_updater_floor == 0 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let max_by_memory = usize::try_from(memory_budget / per_updater_floor).unwrap_or(usize::MAX);
    let parallelism = io_limit.min(max_by_memory).min(fragments.len()).max(1);
    if max_by_memory == 0 {
        return AddColumnsConcurrencyPlan::serial();
    }
    // Charge every additional completed mapper result before assigning the rest
    // to the encoder. Retained input pages were already counted above.
    let mapper_parallelism = (lance_core::utils::tokio::get_num_compute_intensive_cpus()
        / parallelism)
        .min(mapper_limit)
        .min(
            usize::try_from(
                (memory_budget / parallelism as u64).saturating_sub(per_updater_floor)
                    / output_batch_bytes.max(1),
            )
            .unwrap_or(usize::MAX)
            .saturating_add(1),
        )
        .max(1);
    if parallelism == 1 && mapper_parallelism == 1 {
        return AddColumnsConcurrencyPlan::serial();
    }
    let per_updater_writer_budget = (memory_budget / (parallelism as u64))
        .saturating_sub(base_per_updater)
        .saturating_sub(output_batch_bytes.saturating_mul((mapper_parallelism - 1) as u64))
        .max(1);
    let file_writer_options = Some(writer_options_for_memory_budget(
        write_version,
        write_schema,
        per_updater_writer_budget,
    ));
    AddColumnsConcurrencyPlan {
        parallelism,
        mapper_parallelism,
        file_writer_options,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::logical_expr::{col, lit};
    use rstest::rstest;

    #[rstest]
    #[case::copy(vec![col("id")], 1)]
    #[case::literal(vec![lit(1)], 1)]
    #[case::arithmetic(vec![col("id") + lit(1)], 1)]
    #[case::alias(vec![col("id").alias("value")], 1)]
    #[case::abs(vec![datafusion::functions::math::expr_fn::abs(col("id"))], 1)]
    #[case::mixed_cheap(vec![col("id"), datafusion::functions::math::expr_fn::abs(col("id"))], 1)]
    #[case::function(vec![datafusion::functions::math::expr_fn::sin(col("id"))], 4)]
    #[case::mixed_expensive(vec![datafusion::functions::math::expr_fn::abs(col("id")), datafusion::functions::math::expr_fn::sin(col("id"))], 4)]
    #[case::abs_expensive_argument(vec![datafusion::functions::math::expr_fn::abs(datafusion::functions::math::expr_fn::sin(col("id")))], 4)]
    #[case::abs_long_argument(vec![datafusion::functions::math::expr_fn::abs(col("id") + col("id") + col("id") + col("id") + col("id"))], 4)]
    #[case::long_chain(vec![col("id") + col("id") + col("id") + col("id") + col("id")], 4)]
    #[case::many_columns(vec![col("id"); 9], 4)]
    fn test_sql_mapper_parallelism(#[case] expressions: Vec<Expr>, #[case] expected: usize) {
        let expressions = expressions
            .into_iter()
            .enumerate()
            .map(|(i, expr)| (format!("value_{i}"), expr))
            .collect::<Vec<_>>();
        let schema = ArrowSchema::new(vec![ArrowField::new("id", DataType::Int32, true)])
            .try_into()
            .unwrap();
        assert_eq!(sql_mapper_parallelism(&expressions, &schema), expected);
    }

    #[rstest]
    #[case::copy("id", 1)]
    #[case::literal("100", 1)]
    #[case::arithmetic("id + 100", 1)]
    #[case::abs("abs(id)", 1)]
    #[case::abs_arithmetic("abs(id - 100)", 1)]
    #[case::numeric_cast("CAST(id AS BIGINT)", 1)]
    #[case::numeric_try_cast("TRY_CAST(id AS BIGINT)", 1)]
    #[case::string_to_numeric("CAST(text AS BIGINT)", 4)]
    #[case::string_to_numeric_try_cast("TRY_CAST(text AS BIGINT)", 4)]
    #[case::numeric_to_string("CAST(id AS STRING)", 4)]
    #[case::function("sin(id)", 4)]
    #[case::abs_expensive_argument("abs(sin(id))", 4)]
    fn test_optimized_sql_mapper_parallelism(#[case] sql: &str, #[case] expected: usize) {
        let schema = ArrowSchema::new(vec![
            ArrowField::new("id", DataType::Int32, true),
            ArrowField::new("text", DataType::Utf8, true),
        ]);
        let planner = crate::io::exec::Planner::new(std::sync::Arc::new(schema.clone()));
        let schema: DFSchema = schema.try_into().unwrap();
        let expr = planner
            .optimize_expr(planner.parse_expr(sql).unwrap())
            .unwrap();
        if sql == "abs(id - 100)" {
            assert_eq!(expr.get_type(&schema).unwrap(), DataType::Int64);
        }
        assert_eq!(
            sql_mapper_parallelism(&[("value".into(), expr)], &schema),
            expected
        );
    }
}
