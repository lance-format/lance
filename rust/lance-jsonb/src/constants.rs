// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
// SPDX-FileCopyrightText: Copyright 2023 Datafuse Labs
// Adapted from databendlabs/jsonb at commit fba895c5ebe77ce2539e187f9c652f51cbf195c3.

// JSON text constants
pub const UNICODE_LEN: usize = 4;

// JSON text escape characters constants
pub const BS: char = '\x5C'; // \\ Backslash
pub const QU: char = '\x22'; // \" Double quotation mark
pub const SD: char = '\x2F'; // \/ Slash or divide
pub const BB: char = '\x08'; // \b Backspace
pub const FF: char = '\x0C'; // \f Formfeed Page Break
pub const NN: char = '\x0A'; // \n Newline
pub const RR: char = '\x0D'; // \r Carriage Return
pub const TT: char = '\x09'; // \t Horizontal Tab

pub const MAX_DECIMAL128_PRECISION: usize = 38;
pub const MAX_DECIMAL256_PRECISION: usize = 76;

/// The greatest number of arrays and objects that may enclose one value, in
/// JSON text being parsed, in JSONB being serialized and in JSONB being
/// deserialized. Deeper input is rejected instead of recursing until the
/// stack overflows.
///
/// This is what `serde_json` accepts: its recursion limit is 128 and it
/// rejects the 128th nested container. Matching it keeps anything Lance
/// accepts readable by `serde_json`. It is also well inside what the
/// recursive paths fit on a 2 MiB thread stack, the default for Tokio workers
/// and test threads: in a debug build `RawJsonb::to_string` needs about
/// 5.5 KiB of stack per level and overflows between 377 and 384 levels, so a
/// limit of 512 would leave that path unprotected.
pub const MAX_NESTING_DEPTH: usize = 127;

/// The nesting depth after entering one more array or object, or `None` when
/// that would exceed [`MAX_NESTING_DEPTH`].
#[inline]
pub fn enter_container(depth: usize) -> Option<usize> {
    if depth >= MAX_NESTING_DEPTH {
        None
    } else {
        Some(depth + 1)
    }
}

pub const UINT64_MIN: i128 = 0i128;
pub const UINT64_MAX: i128 = 18_446_744_073_709_551_615i128;
pub const INT64_MIN: i128 = -9_223_372_036_854_775_808i128;
pub const INT64_MAX: i128 = 9_223_372_036_854_775_807i128;
