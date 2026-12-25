// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

pub mod aggregate;
#[doc(hidden)]
pub mod cast_preservation;
pub use lance_datafusion_exec::chunker;
pub mod dataframe;
#[cfg(feature = "datagen")]
pub use lance_datafusion_exec::datagen;
#[doc(hidden)]
pub mod dictionary_keys;
pub mod exec;
pub use lance_datafusion_exec::expr;
pub mod logical_expr;
#[doc(hidden)]
pub mod membership;
pub mod planner;
pub mod projection;
pub mod pb {
    #![allow(clippy::all)]
    #![allow(non_upper_case_globals)]
    #![allow(non_camel_case_types)]
    #![allow(non_snake_case)]
    #![allow(unused)]
    #![allow(improper_ctypes)]
    #![allow(clippy::upper_case_acronyms)]
    #![allow(clippy::use_self)]
    include!("pb/lance.datafusion.rs");
}
mod numeric_coercion;
mod orderable_scalar;
pub use orderable_scalar::OrderableScalarValue;
#[doc(hidden)]
pub mod signed_zero;
#[doc(hidden)]
pub mod simplify_expressions;
pub mod spill;
pub mod sql;
#[cfg(feature = "substrait")]
pub mod substrait;
mod timestamp_coercion;
pub mod udf;
pub use lance_datafusion_exec::utils;
