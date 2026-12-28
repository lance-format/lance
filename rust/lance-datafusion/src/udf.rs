// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Datafusion user defined functions

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

#[cfg(not(feature = "geo"))]
use arrow_array::ArrayRef;
#[cfg(not(feature = "geo"))]
use arrow_schema::DataType;
use datafusion::logical_expr::{HigherOrderUDF, ScalarUDF};
#[cfg(not(feature = "geo"))]
use datafusion::logical_expr::{Volatility, create_udf};
use datafusion::prelude::SessionContext;
#[cfg(not(feature = "geo"))]
use datafusion_functions::utils::make_scalar_function;
use lance_core::{Error, Result};

pub use lance_datafusion_exec::udf::{CONTAINS_TOKENS_UDF, json};

mod element;
#[cfg(feature = "geo")]
mod geo;
mod nvl;

pub use element::{
    ANY_ELEMENT, any_element_predicate, balance_filter_chains, plan_element_predicate,
};
pub(crate) use element::{read_columns_in_expr, rewrite_element_lambdas};

#[derive(Default)]
struct RegisteredFunctions {
    functions: Vec<Arc<ScalarUDF>>,
    names: HashSet<String>,
}

const RESERVED_FILTER_NAMES: [&str; 2] = [
    crate::planner::IS_VALID_FUNCTION,
    crate::planner::CAST_LIST_F16_FUNCTION,
];

static FILTER_FUNCTIONS: OnceLock<Mutex<RegisteredFunctions>> = OnceLock::new();
static FILTER_FUNCTION_GENERATION: AtomicU64 = AtomicU64::new(0);

fn filter_functions() -> &'static Mutex<RegisteredFunctions> {
    FILTER_FUNCTIONS.get_or_init(|| Mutex::new(RegisteredFunctions::default()))
}

fn builtin_function_names() -> &'static HashSet<String> {
    static NAMES: OnceLock<HashSet<String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let ctx = SessionContext::new();
        register_builtin_functions(&ctx);
        let mut names: HashSet<String> = ctx
            .state_ref()
            .read()
            .scalar_functions()
            .keys()
            .map(|name| name.to_ascii_lowercase())
            .collect();
        names.extend(
            RESERVED_FILTER_NAMES
                .iter()
                .map(|name| name.to_ascii_lowercase()),
        );
        names
    })
}

/// Register a function that Lance filter strings can reference.
///
/// Registration is process-wide: every session Lance builds afterwards includes
/// `func`, and sessions cached before registration stop being reused. Register
/// once before running queries that need the function. The function's name and
/// aliases must not collide with built-in functions or with names reserved by
/// earlier registrations.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_schema::DataType;
/// # use datafusion::logical_expr::{ColumnarValue, Volatility, create_udf};
/// # use lance_datafusion::udf::register_filter_function;
/// let udf = create_udf(
///     "my_score",
///     vec![DataType::Utf8],
///     DataType::Utf8,
///     Volatility::Immutable,
///     Arc::new(|args: &[ColumnarValue]| Ok(args[0].clone())),
/// );
/// register_filter_function(Arc::new(udf)).unwrap();
/// ```
pub fn register_filter_function(func: Arc<ScalarUDF>) -> Result<()> {
    let names = std::iter::once(func.name())
        .chain(func.aliases().iter().map(String::as_str))
        .collect::<Vec<_>>();
    let builtin_names = builtin_function_names();
    for name in &names {
        if builtin_names.contains(&name.to_ascii_lowercase()) {
            return Err(Error::invalid_input(format!(
                "filter function '{name}' conflicts with a built-in function"
            )));
        }
    }
    let mut registered = filter_functions()
        .lock()
        .map_err(|_| Error::internal("filter function registration lock poisoned"))?;
    for name in &names {
        if registered.names.contains(&name.to_ascii_lowercase()) {
            return Err(Error::invalid_input(format!(
                "filter function '{name}' is already registered"
            )));
        }
    }
    registered
        .names
        .extend(names.iter().map(|name| name.to_ascii_lowercase()));
    registered.functions.push(func);
    FILTER_FUNCTION_GENERATION.fetch_add(1, Ordering::Release);
    Ok(())
}

pub(crate) fn filter_function_generation() -> u64 {
    FILTER_FUNCTION_GENERATION.load(Ordering::Acquire)
}

/// Register UDF functions to datafusion context.
pub fn register_functions(ctx: &SessionContext) {
    register_builtin_functions(ctx);
    let registered = filter_functions().lock().unwrap_or_else(|e| e.into_inner());
    for func in registered.functions.iter() {
        ctx.register_udf(func.as_ref().clone());
    }
}

struct BuiltinFunctionRegistry {
    scalar: HashMap<String, Arc<ScalarUDF>>,
    higher_order: HashMap<String, Arc<HigherOrderUDF>>,
}

fn builtin_json_udfs() -> &'static [ScalarUDF] {
    static JSON_UDFS: OnceLock<Vec<ScalarUDF>> = OnceLock::new();
    JSON_UDFS.get_or_init(|| {
        vec![
            json::json_extract_udf(),
            json::json_extract_with_type_udf(),
            json::json_extract_string_udf(),
            json::json_extract_int_udf(),
            json::json_extract_float_udf(),
            json::json_extract_bool_udf(),
            json::json_exists_udf(),
            json::json_get_udf(),
            json::json_get_string_udf(),
            json::json_get_int_udf(),
            json::json_get_float_udf(),
            json::json_get_bool_udf(),
            json::json_array_contains_udf(),
            json::json_array_length_udf(),
        ]
    })
}

fn builtin_function_registry() -> &'static BuiltinFunctionRegistry {
    static REGISTRY: OnceLock<BuiltinFunctionRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| {
        let ctx = SessionContext::new();
        register_builtin_functions(&ctx);
        let state = ctx.state();
        let mut scalar: HashMap<String, Arc<ScalarUDF>> = state
            .scalar_functions()
            .iter()
            .map(|(name, udf)| (name.to_ascii_lowercase(), Arc::clone(udf)))
            .collect();
        let compare_floats = Arc::clone(&crate::signed_zero::COMPARE_FLOATS_UDF);
        scalar.insert(compare_floats.name().to_ascii_lowercase(), compare_floats);
        let cast_list_f16 = Arc::new(ScalarUDF::new_from_impl(
            crate::planner::CastListF16Udf::new(),
        ));
        scalar.insert(cast_list_f16.name().to_ascii_lowercase(), cast_list_f16);
        let higher_order = state
            .higher_order_functions()
            .iter()
            .map(|(name, udf)| (name.to_ascii_lowercase(), Arc::clone(udf)))
            .collect();
        BuiltinFunctionRegistry {
            scalar,
            higher_order,
        }
    })
}

/// Returns true iff `func` is a built-in DataFusion or Lance scalar UDF whose
/// implementation matches the canonical built-in definition (`PartialEq`/`dyn_eq`).
/// Dynamically registered or ad-hoc custom UDFs return `false`.
pub fn is_builtin_scalar_udf(func: &ScalarUDF) -> bool {
    builtin_function_registry()
        .scalar
        .get(&func.name().to_ascii_lowercase())
        .is_some_and(|known| known.as_ref() == func)
}

/// Returns true iff `func` is a built-in DataFusion higher-order UDF whose
/// implementation matches the canonical built-in definition (`PartialEq`/`dyn_eq`).
pub fn is_builtin_higher_order_udf(func: &HigherOrderUDF) -> bool {
    builtin_function_registry()
        .higher_order
        .get(&func.name().to_ascii_lowercase())
        .is_some_and(|known| known.as_ref() == func)
}

fn register_builtin_functions(ctx: &SessionContext) {
    ctx.register_udf(CONTAINS_TOKENS_UDF.clone());
    ctx.register_udf(nvl::nvl_udf());
    // JSON functions (cached once so every SessionContext shares identical UDF instances)
    for udf in builtin_json_udfs() {
        ctx.register_udf(udf.clone());
    }
    // Predicates on the elements of a list<struct> column
    ctx.register_udf(element::any_element_udf());
    ctx.register_udf(element::all_elements_udf());
    ctx.register_udf(element::count_elements_udf());
    ctx.register_udf(element::find_element_udf());
    ctx.register_udf(element::filter_elements_udf());
    ctx.register_udf(element::transform_elements_udf());
    // GEO functions
    #[cfg(feature = "geo")]
    {
        geodatafusion::register(ctx);
        geo::register_functions(ctx);
    }
    #[cfg(not(feature = "geo"))]
    register_geo_stub_functions(ctx);
}

/// When the `geo` feature is disabled, register stub UDFs for spatial SQL functions
/// so that users get a clear error mentioning the feature flag instead of
/// DataFusion's generic "Unknown function" error.
#[cfg(not(feature = "geo"))]
fn register_geo_stub_functions(ctx: &SessionContext) {
    let geo_funcs = [
        "st_intersects",
        "st_contains",
        "st_within",
        "st_touches",
        "st_crosses",
        "st_overlaps",
        "st_covers",
        "st_coveredby",
        "st_distance",
        "st_area",
        "st_length",
    ];

    for name in geo_funcs {
        let func_name = name.to_string();
        let stub = Arc::new(make_scalar_function(
            move |_args: &[ArrayRef]| {
                Err(datafusion::error::DataFusionError::Plan(format!(
                    "Function '{}' requires the `geo` feature. \
                     Rebuild with `--features geo` to enable geospatial functions.",
                    func_name
                )))
            },
            vec![],
        ));

        ctx.register_udf(create_udf(
            name,
            vec![DataType::Binary, DataType::Binary],
            DataType::Boolean,
            Volatility::Immutable,
            stub,
        ));
    }
}
