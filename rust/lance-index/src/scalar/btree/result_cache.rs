// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::{
    borrow::Cow,
    hash::{DefaultHasher, Hash, Hasher},
    mem::size_of,
    ops::Bound,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use datafusion_common::ScalarValue;
use lance_core::{
    cache::{CacheKey, CacheKeySchema, CacheNamespace, InternalCacheKey, KeyBuilder},
    deepsize::DeepSizeOf,
};
use lance_select::NullableRowAddrSet;

use crate::scalar::{SargableQuery, SearchOptions};

/// Below this page count, the native search avoids the extra cache access.
pub(super) const MIN_MATCHED_PAGES: usize = 128;
/// Limit key construction for wide string literals. A range has at most two.
const MAX_LITERAL_BYTES: usize = 4 * 1024;
/// Base per-entry ceiling for small-to-medium index caches (<= 1 GiB).
const BASE_MAX_RESULT_BYTES: usize = 16 * 1024 * 1024;
/// Upper per-entry ceiling for multi-GiB caches where a single high-frequency
/// scalar bitmap can exceed 16 MiB while still staying a tiny share (<= 1.56%)
/// of the overall index cache.
const LARGE_CACHE_MAX_RESULT_BYTES: usize = 128 * 1024 * 1024;
/// Keep 512 bytes of recent filter fingerprints per resident BTree state.
const RECENT_FILTER_SLOTS: usize = 64;

/// Shared by warm opens of the same immutable BTree state.
#[derive(Debug)]
pub(super) struct ResultCacheState {
    pub(super) identity: Arc<()>,
    recent_filters: [AtomicU64; RECENT_FILTER_SLOTS],
}

impl Default for ResultCacheState {
    fn default() -> Self {
        Self {
            identity: Arc::new(()),
            recent_filters: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl DeepSizeOf for ResultCacheState {
    fn deep_size_of_children(&self, context: &mut lance_core::deepsize::Context) -> usize {
        self.identity.deep_size_of_children(context)
    }
}

impl ResultCacheState {
    /// Preserve page-cache capacity by admitting only recently repeated filters.
    /// This is an admission hint: collisions can affect insertion, never reuse.
    pub(super) fn should_admit(&self, key: &QueryResultKey<'_>) -> bool {
        let mut hasher = DefaultHasher::new();
        key.hash(&mut hasher);
        let fingerprint = hasher.finish();
        let slot = (fingerprint as usize) % RECENT_FILTER_SLOTS;
        let marker = fingerprint | 1; // Zero denotes a slot that has never been written.
        self.recent_filters[slot].swap(marker, Ordering::Relaxed) == marker
    }
}

#[derive(Clone, Copy, Hash)]
pub(super) struct QueryResultKey<'a> {
    // The index namespace isolates segments. A resident state shares this
    // token across opens, while another physical load gets a new token.
    identity: usize,
    track_nulls: bool,
    predicate: Predicate<'a>,
}

#[derive(Clone, Copy, Hash)]
enum Predicate<'a> {
    Equals(Literal<'a>),
    Range(Bound<Literal<'a>>, Bound<Literal<'a>>),
    IsNull,
}

#[derive(Clone, Copy, Hash)]
enum Literal<'a> {
    Int32(i32),
    Int64(i64),
    UInt32(u32),
    UInt64(u64),
    Date32(i32),
    Date64(i64),
    TimestampSecond(i64, Option<&'a str>),
    TimestampMillisecond(i64, Option<&'a str>),
    TimestampMicrosecond(i64, Option<&'a str>),
    TimestampNanosecond(i64, Option<&'a str>),
    Utf8(&'a str),
    LargeUtf8(&'a str),
}

fn read_timezone(tz: &Option<Arc<str>>) -> Option<Option<&str>> {
    match tz.as_deref() {
        Some(tz) if tz.len() > MAX_LITERAL_BYTES => None,
        other => Some(other),
    }
}

fn write_optional_str(value: Option<&str>, builder: &mut KeyBuilder) {
    match value {
        Some(s) => {
            builder.write_bool(true);
            builder.write_str(s);
        }
        None => builder.write_bool(false),
    }
}

impl<'a> Literal<'a> {
    fn read(value: &'a ScalarValue) -> Option<Self> {
        match value {
            ScalarValue::Int32(Some(value)) => Some(Self::Int32(*value)),
            ScalarValue::Int64(Some(value)) => Some(Self::Int64(*value)),
            ScalarValue::UInt32(Some(value)) => Some(Self::UInt32(*value)),
            ScalarValue::UInt64(Some(value)) => Some(Self::UInt64(*value)),
            ScalarValue::Date32(Some(value)) => Some(Self::Date32(*value)),
            ScalarValue::Date64(Some(value)) => Some(Self::Date64(*value)),
            ScalarValue::TimestampSecond(Some(value), tz) => {
                Some(Self::TimestampSecond(*value, read_timezone(tz)?))
            }
            ScalarValue::TimestampMillisecond(Some(value), tz) => {
                Some(Self::TimestampMillisecond(*value, read_timezone(tz)?))
            }
            ScalarValue::TimestampMicrosecond(Some(value), tz) => {
                Some(Self::TimestampMicrosecond(*value, read_timezone(tz)?))
            }
            ScalarValue::TimestampNanosecond(Some(value), tz) => {
                Some(Self::TimestampNanosecond(*value, read_timezone(tz)?))
            }
            ScalarValue::Utf8(Some(value)) if value.len() <= MAX_LITERAL_BYTES => {
                Some(Self::Utf8(value))
            }
            ScalarValue::LargeUtf8(Some(value)) if value.len() <= MAX_LITERAL_BYTES => {
                Some(Self::LargeUtf8(value))
            }
            _ => None,
        }
    }

    fn write(&self, builder: &mut KeyBuilder) {
        match self {
            Self::Int32(value) => {
                builder.write_u8(1);
                builder.write_i32(*value);
            }
            Self::Int64(value) => {
                builder.write_u8(2);
                builder.write_i64(*value);
            }
            Self::UInt32(value) => {
                builder.write_u8(3);
                builder.write_u32(*value);
            }
            Self::UInt64(value) => {
                builder.write_u8(4);
                builder.write_u64(*value);
            }
            Self::Utf8(value) => {
                builder.write_u8(5);
                builder.write_str(value);
            }
            Self::LargeUtf8(value) => {
                builder.write_u8(6);
                builder.write_str(value);
            }
            Self::Date32(value) => {
                builder.write_u8(7);
                builder.write_i32(*value);
            }
            Self::Date64(value) => {
                builder.write_u8(8);
                builder.write_i64(*value);
            }
            Self::TimestampSecond(value, tz) => {
                builder.write_u8(9);
                builder.write_i64(*value);
                write_optional_str(*tz, builder);
            }
            Self::TimestampMillisecond(value, tz) => {
                builder.write_u8(10);
                builder.write_i64(*value);
                write_optional_str(*tz, builder);
            }
            Self::TimestampMicrosecond(value, tz) => {
                builder.write_u8(11);
                builder.write_i64(*value);
                write_optional_str(*tz, builder);
            }
            Self::TimestampNanosecond(value, tz) => {
                builder.write_u8(12);
                builder.write_i64(*value);
                write_optional_str(*tz, builder);
            }
        }
    }
}

fn read_bound(bound: &Bound<ScalarValue>) -> Option<Bound<Literal<'_>>> {
    match bound {
        Bound::Included(value) => Some(Bound::Included(Literal::read(value)?)),
        Bound::Excluded(value) => Some(Bound::Excluded(Literal::read(value)?)),
        Bound::Unbounded => Some(Bound::Unbounded),
    }
}

fn write_bound(bound: &Bound<Literal<'_>>, builder: &mut KeyBuilder) {
    match bound {
        Bound::Included(value) => {
            builder.write_u8(1);
            value.write(builder);
        }
        Bound::Excluded(value) => {
            builder.write_u8(2);
            value.write(builder);
        }
        Bound::Unbounded => builder.write_u8(0),
    }
}

impl<'a> QueryResultKey<'a> {
    pub(super) fn new(
        identity: &Arc<()>,
        query: &'a SargableQuery,
        options: SearchOptions,
    ) -> Option<Self> {
        let predicate = match query {
            SargableQuery::Equals(value) => Predicate::Equals(Literal::read(value)?),
            SargableQuery::Range(lower, upper) => {
                Predicate::Range(read_bound(lower)?, read_bound(upper)?)
            }
            SargableQuery::IsNull() => Predicate::IsNull,
            _ => return None,
        };
        Some(Self {
            identity: Arc::as_ptr(identity) as usize,
            track_nulls: options.track_nulls(),
            predicate,
        })
    }
}

impl CacheKey for QueryResultKey<'_> {
    type ValueType = CachedResult;

    fn key(&self) -> Cow<'_, str> {
        let mut builder = KeyBuilder::new(
            CacheNamespace::root(),
            Self::stable_type_id(),
            Self::schema(),
        );
        self.write_key(&mut builder);
        format!("{:?}", builder.finish()).into()
    }

    fn type_name() -> &'static str {
        "BTreeQueryResult"
    }

    fn schema() -> CacheKeySchema {
        CacheKeySchema::new("lance.scalar.btree-query-result-key", 1)
    }

    fn write_key(&self, builder: &mut KeyBuilder) {
        builder.write_u64(self.identity as u64);
        builder.write_bool(self.track_nulls);
        match &self.predicate {
            Predicate::Equals(value) => {
                builder.write_u8(1);
                value.write(builder);
            }
            Predicate::Range(lower, upper) => {
                builder.write_u8(2);
                write_bound(lower, builder);
                write_bound(upper, builder);
            }
            Predicate::IsNull => {
                builder.write_u8(3);
            }
        }
    }

    // Process-local identity deliberately uses the default (no disk codec).
}

#[derive(DeepSizeOf)]
pub(super) struct CachedResult {
    pub(super) rows: NullableRowAddrSet,
    // Keep the token alive for the lifetime of the cache entry so its address
    // cannot be assigned to a later load.
    pub(super) identity: Arc<()>,
}

impl CachedResult {
    pub(super) fn max_entry_bytes(capacity: usize) -> usize {
        // Keep the existing 16 MiB cap (and capacity / 16 scaling) for caches
        // up to 1 GiB; above 1 GiB, allow up to capacity / 64 (<= 1.56% of the
        // cache) capped at 128 MiB so high-frequency keys on 100M+ row tables
        // do not thrash by repeatedly rescanning thousands of resident pages.
        let small_cap = BASE_MAX_RESULT_BYTES.min(capacity / 16);
        let large_cap = (capacity / 64).min(LARGE_CACHE_MAX_RESULT_BYTES);
        small_cap.max(large_cap)
    }

    pub(super) fn fits(rows: &NullableRowAddrSet, capacity: usize) -> bool {
        let overhead =
            size_of::<Arc<()>>() + 4 * size_of::<usize>() + size_of::<InternalCacheKey>();
        rows.deep_size_of().saturating_add(overhead) <= Self::max_entry_bytes(capacity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_preserves_literal_types_bounds_and_null_tracking() {
        let identity = Arc::new(());
        let options = SearchOptions::default();
        let key = |query: &SargableQuery, options| {
            QueryResultKey::new(&identity, query, options)
                .unwrap()
                .key()
                .into_owned()
        };
        let int32 = SargableQuery::Equals(ScalarValue::Int32(Some(42)));
        assert_ne!(
            key(&int32, options),
            key(&int32, options.with_track_nulls(false))
        );
        assert_ne!(
            key(&int32, options),
            key(
                &SargableQuery::Equals(ScalarValue::UInt32(Some(42))),
                options
            ),
        );
        let text = ScalarValue::Utf8(Some("same text".to_string()));
        assert_ne!(
            key(
                &SargableQuery::Range(Bound::Unbounded, Bound::Included(text.clone())),
                options
            ),
            key(
                &SargableQuery::Range(Bound::Unbounded, Bound::Excluded(text.clone())),
                options
            ),
        );
        assert_ne!(
            key(&SargableQuery::Equals(text), options),
            key(
                &SargableQuery::Equals(ScalarValue::LargeUtf8(Some("same text".to_string()))),
                options
            ),
        );
        assert!(
            QueryResultKey::new(
                &identity,
                &SargableQuery::Equals(ScalarValue::Utf8(Some("a".repeat(MAX_LITERAL_BYTES + 1)))),
                options,
            )
            .is_none()
        );
    }

    #[test]
    fn key_supports_temporal_literals_and_is_null_distinctly() {
        let identity = Arc::new(());
        let options = SearchOptions::default();
        let key = |query: &SargableQuery| {
            QueryResultKey::new(&identity, query, options)
                .expect("expected cacheable query key")
                .key()
                .into_owned()
        };

        let i64_k = key(&SargableQuery::Equals(ScalarValue::Int64(Some(1000))));
        let d32_k = key(&SargableQuery::Equals(ScalarValue::Date32(Some(1000))));
        let d64_k = key(&SargableQuery::Equals(ScalarValue::Date64(Some(1000))));
        let ts_s = key(&SargableQuery::Equals(ScalarValue::TimestampSecond(
            Some(1000),
            None,
        )));
        let ts_ms_none = key(&SargableQuery::Equals(ScalarValue::TimestampMillisecond(
            Some(1000),
            None,
        )));
        let ts_ms_utc = key(&SargableQuery::Equals(ScalarValue::TimestampMillisecond(
            Some(1000),
            Some(Arc::from("UTC")),
        )));
        let ts_ms_sh = key(&SargableQuery::Equals(ScalarValue::TimestampMillisecond(
            Some(1000),
            Some(Arc::from("Asia/Shanghai")),
        )));
        let ts_us = key(&SargableQuery::Equals(ScalarValue::TimestampMicrosecond(
            Some(1000),
            None,
        )));
        let ts_ns = key(&SargableQuery::Equals(ScalarValue::TimestampNanosecond(
            Some(1000),
            None,
        )));
        let is_null_k = key(&SargableQuery::IsNull());

        let all = [
            i64_k, d32_k, d64_k, ts_s, ts_ms_none, ts_ms_utc, ts_ms_sh, ts_us, ts_ns, is_null_k,
        ];
        let unique: std::collections::HashSet<_> = all.iter().collect();
        assert_eq!(unique.len(), all.len());

        // Oversized timezone strings bypass caching safely.
        assert!(
            QueryResultKey::new(
                &identity,
                &SargableQuery::Equals(ScalarValue::TimestampMillisecond(
                    Some(1000),
                    Some(Arc::from("z".repeat(MAX_LITERAL_BYTES + 1))),
                )),
                options,
            )
            .is_none()
        );
    }

    #[test]
    fn adaptive_entry_cap_preserves_small_caches_and_scales_large_caches() {
        const MIB: usize = 1024 * 1024;
        const GIB: usize = 1024 * MIB;

        assert_eq!(CachedResult::max_entry_bytes(0), 0);
        assert_eq!(CachedResult::max_entry_bytes(64 * MIB), 4 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(256 * MIB), 16 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(GIB), 16 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(2 * GIB), 32 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(4 * GIB), 64 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(8 * GIB), 128 * MIB);
        assert_eq!(CachedResult::max_entry_bytes(50 * GIB), 128 * MIB);
    }
}
