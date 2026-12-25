// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Canonical fixed-size cache key construction.
//!
//! Cache keys are BLAKE3 digests truncated to 128 bits. Logical key fields are
//! encoded with explicit type tags, fixed-width little-endian integers, and
//! length framing for variable-width values. This makes the pre-hash encoding
//! unambiguous and stable across processes, platforms, and builds.
//!
//! The digest is a cache identity, not an authentication or access-control
//! primitive: namespace derivation keys are deterministic and not secret.
//! Truncating to 128 bits gives generic birthday resistance of approximately
//! 64 bits. This protocol does not introduce a FIPS mode; BLAKE3 is the
//! repository's selected cache-key algorithm.

use std::fmt;
use std::mem::MaybeUninit;

/// Storage namespace identifier for canonical cache keys.
///
/// Persistent backends should include this identifier in their physical
/// namespace so future algorithm or framing changes produce cold misses.
pub const CACHE_KEY_FORMAT: &str = "blake3-128-v1";

const KEY_FORMAT_VERSION: u32 = 1;
const NAMESPACE_CONTEXT: &str = "lance-format/lance 2026-07-17 cache namespace v1";
const NAMESPACE_DOMAIN: &[u8] = b"lance-cache-namespace\0";
const ENTRY_DOMAIN: &[u8] = b"lance-cache-entry\0";
const KEY_BUFFER_CAPACITY: usize = 256;

// Pre-framed `ENTRY_DOMAIN` length (u64 LE) + `ENTRY_DOMAIN` + `KEY_FORMAT_VERSION` (u32 LE).
const ENTRY_PREFIX_LEN: usize = 8 + ENTRY_DOMAIN.len() + 4;
const _: () = assert!(ENTRY_PREFIX_LEN <= KEY_BUFFER_CAPACITY);
const ENTRY_PREFIX: [u8; ENTRY_PREFIX_LEN] = {
    let mut prefix = [0u8; ENTRY_PREFIX_LEN];
    let domain_len = (ENTRY_DOMAIN.len() as u64).to_le_bytes();
    let version = KEY_FORMAT_VERSION.to_le_bytes();
    let mut i = 0;
    while i < 8 {
        prefix[i] = domain_len[i];
        i += 1;
    }
    let mut j = 0;
    while j < ENTRY_DOMAIN.len() {
        prefix[i + j] = ENTRY_DOMAIN[j];
        j += 1;
    }
    i += ENTRY_DOMAIN.len();
    let mut k = 0;
    while k < 4 {
        prefix[i + k] = version[k];
        k += 1;
    }
    prefix
};

/// One-byte type discriminants in the stable key encoding.
#[derive(Clone, Copy)]
#[repr(u8)]
enum FieldTag {
    U8 = 1,
    U16 = 2,
    U32 = 3,
    U64 = 4,
    I32 = 5,
    I64 = 6,
    Bool = 7,
    Str = 8,
    Bytes = 9,
    FixedBytes = 10,
    None = 11,
    Some = 12,
    Variant = 13,
    Sequence = 14,
}

impl FieldTag {
    const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// Versioned schema identity for fields emitted by a cache key.
///
/// Change the version whenever the encoded fields or their meaning changes.
/// The identifier must be stable and globally unique to the logical layout.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheKeySchema {
    id: &'static str,
    version: u32,
}

impl CacheKeySchema {
    /// Compatibility schema used by the default string-key bridge.
    pub const LEGACY_TEXT: Self = Self::new("lance.cache.legacy-text", 1);

    /// Create a stable schema identifier and encoding version.
    pub const fn new(id: &'static str, version: u32) -> Self {
        Self { id, version }
    }

    /// Return the author-assigned schema identifier.
    pub const fn id(self) -> &'static str {
        self.id
    }

    /// Return the schema encoding version.
    pub const fn version(self) -> u32 {
        self.version
    }
}

/// Opaque 128-bit key passed to cache backends.
///
/// The byte representation is canonical. It can be persisted directly and is
/// independent of the host's native integer endianness.
#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct InternalCacheKey([u8; 16]);

impl InternalCacheKey {
    /// Reconstruct a key from its canonical bytes.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Borrow the canonical byte representation.
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Consume the key and return its canonical bytes.
    pub const fn into_bytes(self) -> [u8; 16] {
        self.0
    }
}

impl fmt::Debug for InternalCacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("InternalCacheKey(")?;
        for byte in self.0 {
            write!(f, "{byte:02x}")?;
        }
        f.write_str(")")
    }
}

/// Pre-derived namespace key shared by entries in one logical cache scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheNamespace([u8; 32]);

impl CacheNamespace {
    /// Construct the stable root namespace.
    pub fn root() -> Self {
        Self(blake3::derive_key(NAMESPACE_CONTEXT, b""))
    }

    /// Derive a child namespace from one framed hierarchy segment.
    pub fn child(self, segment: &str) -> Self {
        let mut hasher = blake3::Hasher::new_keyed(&self.0);
        write_framed(&mut hasher, NAMESPACE_DOMAIN);
        hasher.update(&KEY_FORMAT_VERSION.to_le_bytes());
        write_framed(&mut hasher, segment.as_bytes());
        Self(hasher.finalize().into())
    }
}

/// Streams typed logical fields into a canonical cache key.
///
/// Integer methods use little-endian fixed-width encoding. Variable-width
/// strings and bytes are type-tagged and length-prefixed. There is deliberately
/// no `usize` method because cache identities must not depend on target width.
///
/// # Examples
///
/// ```
/// use lance_core::cache::{CacheKeySchema, CacheNamespace, KeyBuilder};
///
/// let namespace = CacheNamespace::root().child("dataset");
/// let mut builder = KeyBuilder::new(
///     namespace,
///     "example.Page",
///     CacheKeySchema::new("example.page-key", 1),
/// );
/// builder.write_u32(7);
/// builder.write_str("values");
/// let key = builder.finish();
/// assert_eq!(key.as_bytes().len(), 16);
/// ```
pub struct KeyBuilder {
    state: KeyBuilderState,
}

// `Buffered` is the hot zero-allocation path; boxing it would defeat the stack buffer.
#[allow(clippy::large_enum_variant)]
enum KeyBuilderState {
    Buffered {
        key: [u8; 32],
        buf: [MaybeUninit<u8>; KEY_BUFFER_CAPACITY],
        len: usize,
    },
    Streaming(Box<blake3::Hasher>),
}

impl KeyBuilder {
    /// Start a key in a namespace with a stable value type and key schema.
    pub fn new(
        namespace: CacheNamespace,
        stable_type_id: &'static str,
        schema: CacheKeySchema,
    ) -> Self {
        let mut buf = [MaybeUninit::uninit(); KEY_BUFFER_CAPACITY];
        // SAFETY: ENTRY_PREFIX_LEN (30) <= KEY_BUFFER_CAPACITY (256), asserted at compile time.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ENTRY_PREFIX.as_ptr(),
                buf.as_mut_ptr().cast::<u8>(),
                ENTRY_PREFIX_LEN,
            );
        }
        let mut builder = Self {
            state: KeyBuilderState::Buffered {
                key: namespace.0,
                buf,
                len: ENTRY_PREFIX_LEN,
            },
        };
        builder.write_framed(stable_type_id.as_bytes());
        builder.write_framed(schema.id().as_bytes());
        builder.update_bytes(&schema.version().to_le_bytes());
        builder
    }

    /// Append a tagged, fixed-width `u8`.
    #[inline]
    pub fn write_u8(&mut self, value: u8) {
        self.update_bytes(&[FieldTag::U8.as_u8(), value]);
    }

    /// Append a tagged, little-endian `u16`.
    #[inline]
    pub fn write_u16(&mut self, value: u16) {
        let mut encoded = [0; 3];
        encoded[0] = FieldTag::U16.as_u8();
        encoded[1..].copy_from_slice(&value.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append a tagged, little-endian `u32`.
    #[inline]
    pub fn write_u32(&mut self, value: u32) {
        let mut encoded = [0; 5];
        encoded[0] = FieldTag::U32.as_u8();
        encoded[1..].copy_from_slice(&value.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append a tagged, little-endian `u64`.
    #[inline]
    pub fn write_u64(&mut self, value: u64) {
        let mut encoded = [0; 9];
        encoded[0] = FieldTag::U64.as_u8();
        encoded[1..].copy_from_slice(&value.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append a tagged, little-endian `i32`.
    #[inline]
    pub fn write_i32(&mut self, value: i32) {
        let mut encoded = [0; 5];
        encoded[0] = FieldTag::I32.as_u8();
        encoded[1..].copy_from_slice(&value.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append a tagged, little-endian `i64`.
    #[inline]
    pub fn write_i64(&mut self, value: i64) {
        let mut encoded = [0; 9];
        encoded[0] = FieldTag::I64.as_u8();
        encoded[1..].copy_from_slice(&value.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append a tagged boolean.
    #[inline]
    pub fn write_bool(&mut self, value: bool) {
        self.update_bytes(&[FieldTag::Bool.as_u8(), u8::from(value)]);
    }

    /// Append a tagged, length-prefixed UTF-8 string.
    #[inline]
    pub fn write_str(&mut self, value: &str) {
        self.write_variable(FieldTag::Str, value.as_bytes());
    }

    /// Append tagged, length-prefixed bytes.
    #[inline]
    pub fn write_bytes(&mut self, value: &[u8]) {
        self.write_variable(FieldTag::Bytes, value);
    }

    /// Append a tagged fixed-size byte array, including its length.
    #[inline]
    pub fn write_fixed_bytes<const N: usize>(&mut self, value: &[u8; N]) {
        self.write_variable(FieldTag::FixedBytes, value);
    }

    /// Append the canonical marker for an absent optional value.
    #[inline]
    pub fn write_none(&mut self) {
        self.update_bytes(&[FieldTag::None.as_u8()]);
    }

    /// Append the canonical marker for a present optional value.
    #[inline]
    pub fn write_some(&mut self) {
        self.update_bytes(&[FieldTag::Some.as_u8()]);
    }

    /// Append a tagged enum variant ordinal.
    #[inline]
    pub fn write_variant(&mut self, variant: u32) {
        let mut encoded = [0; 5];
        encoded[0] = FieldTag::Variant.as_u8();
        encoded[1..].copy_from_slice(&variant.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Append the length of a following sequence.
    #[inline]
    pub fn write_sequence_len(&mut self, len: u64) {
        let mut encoded = [0; 9];
        encoded[0] = FieldTag::Sequence.as_u8();
        encoded[1..].copy_from_slice(&len.to_le_bytes());
        self.update_bytes(&encoded);
    }

    /// Finalize and return the canonical 128-bit key.
    #[inline]
    pub fn finish(self) -> InternalCacheKey {
        let hash = match self.state {
            KeyBuilderState::Buffered { key, buf, len } => {
                // SAFETY: Every byte in `buf[..len]` was initialized before `len` was advanced.
                let data = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len) };
                blake3::keyed_hash(&key, data)
            }
            KeyBuilderState::Streaming(hasher) => hasher.finalize(),
        };
        let mut bytes = [0; 16];
        bytes.copy_from_slice(&hash.as_bytes()[..16]);
        InternalCacheKey(bytes)
    }

    #[inline]
    fn write_framed(&mut self, value: &[u8]) {
        self.update_bytes(&encoded_len(value));
        self.update_bytes(value);
    }

    #[inline]
    fn write_variable(&mut self, tag: FieldTag, value: &[u8]) {
        let mut header = [0; 9];
        header[0] = tag.as_u8();
        header[1..].copy_from_slice(&encoded_len(value));
        self.update_bytes(&header);
        self.update_bytes(value);
    }

    #[inline]
    fn update_bytes(&mut self, value: &[u8]) {
        if value.is_empty() {
            return;
        }
        match &mut self.state {
            KeyBuilderState::Buffered { key, buf, len } => {
                let remaining = KEY_BUFFER_CAPACITY - *len;
                if value.len() <= remaining {
                    // SAFETY: `value.len() <= KEY_BUFFER_CAPACITY - *len`, so the write stays
                    // in bounds and initializes `buf[*len..*len + value.len()]`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            value.as_ptr(),
                            buf.as_mut_ptr().add(*len).cast::<u8>(),
                            value.len(),
                        );
                    }
                    *len += value.len();
                } else {
                    let mut hasher = Box::new(blake3::Hasher::new_keyed(key));
                    // SAFETY: Every byte in `buf[..*len]` was initialized before `*len` was advanced.
                    let pending =
                        unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), *len) };
                    hasher.update(pending);
                    hasher.update(value);
                    self.state = KeyBuilderState::Streaming(hasher);
                }
            }
            KeyBuilderState::Streaming(hasher) => {
                hasher.update(value);
            }
        }
    }
}

#[inline]
fn write_framed(hasher: &mut blake3::Hasher, value: &[u8]) {
    hasher.update(&encoded_len(value));
    hasher.update(value);
}

#[inline]
fn encoded_len(value: &[u8]) -> [u8; 8] {
    (value.len() as u64).to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEMA: CacheKeySchema = CacheKeySchema::new("test.key", 1);

    fn builder() -> KeyBuilder {
        KeyBuilder::new(
            CacheNamespace::root().child("s3://bucket/dataset"),
            "test.Value",
            SCHEMA,
        )
    }

    fn key_with(write: impl FnOnce(&mut KeyBuilder)) -> InternalCacheKey {
        let mut key = builder();
        write(&mut key);
        key.finish()
    }

    #[test]
    fn key_and_namespace_have_fixed_sizes() {
        assert_eq!(std::mem::size_of::<InternalCacheKey>(), 16);
        assert_eq!(std::mem::size_of::<CacheNamespace>(), 32);
        assert_eq!(std::mem::size_of::<FieldTag>(), 1);
    }

    #[test]
    fn blake3_matches_official_empty_keyed_hash_vector() {
        let key = *b"whats the Elvish word for friend";
        assert_eq!(
            blake3::keyed_hash(&key, b"").as_bytes(),
            &[
                0x92, 0xb2, 0xb7, 0x56, 0x04, 0xed, 0x3c, 0x76, 0x1f, 0x9d, 0x6f, 0x62, 0x39, 0x2c,
                0x8a, 0x92, 0x27, 0xad, 0x0e, 0xa3, 0xf0, 0x95, 0x73, 0xe7, 0x83, 0xf1, 0x49, 0x8a,
                0x4e, 0xd6, 0x0d, 0x26,
            ]
        );
    }

    #[test]
    fn typed_fields_and_boundaries_are_unambiguous() {
        let cases = [
            key_with(|key| {
                key.write_str("ab");
                key.write_str("c");
            }),
            key_with(|key| {
                key.write_str("a");
                key.write_str("bc");
            }),
            key_with(|key| key.write_str("")),
            key_with(|key| key.write_bytes(b"")),
            key_with(|key| key.write_fixed_bytes(b"")),
            key_with(|key| key.write_u8(1)),
            key_with(|key| key.write_u16(1)),
            key_with(|key| key.write_u32(1)),
            key_with(|key| key.write_u64(1)),
            key_with(|key| key.write_i32(1)),
            key_with(|key| key.write_i64(1)),
            key_with(|key| key.write_bool(false)),
            key_with(|key| key.write_bool(true)),
            key_with(KeyBuilder::write_none),
            key_with(KeyBuilder::write_some),
            key_with(|key| key.write_variant(0)),
            key_with(|key| key.write_variant(1)),
        ];
        assert_eq!(std::collections::BTreeSet::from(cases).len(), cases.len());

        assert_ne!(
            key_with(|key| {
                key.write_sequence_len(2);
                key.write_u32(1);
                key.write_u32(2);
            }),
            key_with(|key| {
                key.write_u32(1);
                key.write_u32(2);
            })
        );
    }

    #[test]
    fn namespace_type_schema_and_version_are_domain_separated() {
        let root = CacheNamespace::root();
        let namespace = root.child("dataset").child("index");
        let nested = KeyBuilder::new(namespace, "test.Value", SCHEMA).finish();
        let combined = KeyBuilder::new(root.child("dataset/index"), "test.Value", SCHEMA).finish();
        assert_ne!(nested, combined);

        assert_ne!(
            nested,
            KeyBuilder::new(namespace, "test.OtherValue", SCHEMA).finish()
        );
        assert_ne!(
            nested,
            KeyBuilder::new(
                namespace,
                "test.Value",
                CacheKeySchema::new("test.other-key", 1),
            )
            .finish()
        );
        assert_ne!(
            nested,
            KeyBuilder::new(namespace, "test.Value", CacheKeySchema::new("test.key", 2),).finish()
        );

        let tenant_a_memory =
            KeyBuilder::new(root.child("tenant-a").child("memory"), "test.Value", SCHEMA).finish();
        assert_ne!(
            tenant_a_memory,
            KeyBuilder::new(root.child("tenant-b").child("memory"), "test.Value", SCHEMA,).finish()
        );
        assert_ne!(
            tenant_a_memory,
            KeyBuilder::new(
                root.child("tenant-a").child("persistent"),
                "test.Value",
                SCHEMA,
            )
            .finish()
        );
    }

    #[test]
    fn integers_use_fixed_width_little_endian_encoding() {
        let namespace = CacheNamespace::root().child("endianness");
        let mut key = KeyBuilder::new(namespace, "test.Value", SCHEMA);
        key.write_u32(0x0102_0304);
        let actual = key.finish();

        let mut reference = blake3::Hasher::new_keyed(&namespace.0);
        write_framed(&mut reference, ENTRY_DOMAIN);
        reference.update(&KEY_FORMAT_VERSION.to_le_bytes());
        write_framed(&mut reference, b"test.Value");
        write_framed(&mut reference, SCHEMA.id().as_bytes());
        reference.update(&SCHEMA.version().to_le_bytes());
        reference.update(&[FieldTag::U32.as_u8(), 0x04, 0x03, 0x02, 0x01]);
        let mut expected = [0; 16];
        expected.copy_from_slice(&reference.finalize().as_bytes()[..16]);

        assert_eq!(actual, InternalCacheKey::from_bytes(expected));
    }

    #[test]
    fn key_has_stable_golden_vector() {
        let mut key = builder();
        key.write_u32(7);
        key.write_str("page");
        key.write_some();
        key.write_fixed_bytes(&[0xAB; 16]);
        assert_eq!(
            key.finish().into_bytes(),
            [
                0xc4, 0x38, 0xff, 0x22, 0x30, 0x55, 0x30, 0xfc, 0x74, 0x16, 0x38, 0xe9, 0x7d, 0x45,
                0xa5, 0x68,
            ]
        );
    }

    struct ReferenceKeyBuilder(blake3::Hasher);

    impl ReferenceKeyBuilder {
        fn new(
            namespace: CacheNamespace,
            stable_type_id: &'static str,
            schema: CacheKeySchema,
        ) -> Self {
            let mut hasher = blake3::Hasher::new_keyed(&namespace.0);
            write_framed(&mut hasher, ENTRY_DOMAIN);
            hasher.update(&KEY_FORMAT_VERSION.to_le_bytes());
            write_framed(&mut hasher, stable_type_id.as_bytes());
            write_framed(&mut hasher, schema.id().as_bytes());
            hasher.update(&schema.version().to_le_bytes());
            Self(hasher)
        }

        fn write_variable(&mut self, tag: FieldTag, value: &[u8]) {
            self.0.update(&[tag.as_u8()]);
            self.0.update(&encoded_len(value));
            self.0.update(value);
        }

        fn write_all_types(&mut self, payload: &[u8]) {
            self.0.update(&[FieldTag::U8.as_u8(), 0x7f]);
            let mut u16_buf = [0; 3];
            u16_buf[0] = FieldTag::U16.as_u8();
            u16_buf[1..].copy_from_slice(&0x1234_u16.to_le_bytes());
            self.0.update(&u16_buf);
            let mut u32_buf = [0; 5];
            u32_buf[0] = FieldTag::U32.as_u8();
            u32_buf[1..].copy_from_slice(&0x1234_5678_u32.to_le_bytes());
            self.0.update(&u32_buf);
            let mut u64_buf = [0; 9];
            u64_buf[0] = FieldTag::U64.as_u8();
            u64_buf[1..].copy_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
            self.0.update(&u64_buf);
            let mut i32_buf = [0; 5];
            i32_buf[0] = FieldTag::I32.as_u8();
            i32_buf[1..].copy_from_slice(&(-42_i32).to_le_bytes());
            self.0.update(&i32_buf);
            let mut i64_buf = [0; 9];
            i64_buf[0] = FieldTag::I64.as_u8();
            i64_buf[1..].copy_from_slice(&(-999_999_i64).to_le_bytes());
            self.0.update(&i64_buf);
            self.0.update(&[FieldTag::Bool.as_u8(), 1]);
            self.0.update(&[FieldTag::Bool.as_u8(), 0]);
            self.write_variable(FieldTag::Str, b"hello");
            self.write_variable(FieldTag::Str, b"");
            self.write_variable(FieldTag::Bytes, payload);
            self.write_variable(FieldTag::Bytes, b"");
            self.write_variable(FieldTag::FixedBytes, &[0x5a; 8]);
            self.write_variable(FieldTag::FixedBytes, b"");
            self.0.update(&[FieldTag::None.as_u8()]);
            self.0.update(&[FieldTag::Some.as_u8()]);
            let mut var_buf = [0; 5];
            var_buf[0] = FieldTag::Variant.as_u8();
            var_buf[1..].copy_from_slice(&7_u32.to_le_bytes());
            self.0.update(&var_buf);
            let mut seq_buf = [0; 9];
            seq_buf[0] = FieldTag::Sequence.as_u8();
            seq_buf[1..].copy_from_slice(&3_u64.to_le_bytes());
            self.0.update(&seq_buf);
        }

        fn finish(self) -> InternalCacheKey {
            let hash = self.0.finalize();
            let mut bytes = [0; 16];
            bytes.copy_from_slice(&hash.as_bytes()[..16]);
            InternalCacheKey(bytes)
        }
    }

    fn write_all_types(builder: &mut KeyBuilder, payload: &[u8]) {
        builder.write_u8(0x7f);
        builder.write_u16(0x1234);
        builder.write_u32(0x1234_5678);
        builder.write_u64(0x0102_0304_0506_0708);
        builder.write_i32(-42);
        builder.write_i64(-999_999);
        builder.write_bool(true);
        builder.write_bool(false);
        builder.write_str("hello");
        builder.write_str("");
        builder.write_bytes(payload);
        builder.write_bytes(b"");
        builder.write_fixed_bytes(&[0x5a; 8]);
        builder.write_fixed_bytes(b"");
        builder.write_none();
        builder.write_some();
        builder.write_variant(7);
        builder.write_sequence_len(3);
    }

    #[test]
    fn stack_buffer_matches_reference_at_boundaries() {
        let namespace = CacheNamespace::root().child("boundaries");
        let type_id = "lance.scalar.bloomfilter.TransposedSlab";
        let schema = CacheKeySchema::new("lance.scalar.bloomfilter.transposed-slab-key", 1);
        let header_len = ENTRY_PREFIX_LEN + 8 + type_id.len() + 8 + schema.id().len() + 4;
        assert!(header_len < KEY_BUFFER_CAPACITY);

        let exact_fit = KEY_BUFFER_CAPACITY - header_len - 9;
        let payload_sizes = [
            0,
            1,
            exact_fit - 1,
            exact_fit,
            exact_fit + 1,
            KEY_BUFFER_CAPACITY,
            KEY_BUFFER_CAPACITY + 1,
            2048,
        ];

        for size in payload_sizes {
            let payload: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
            let mut actual = KeyBuilder::new(namespace, type_id, schema);
            actual.write_bytes(&payload);
            if size <= exact_fit {
                assert!(
                    matches!(actual.state, KeyBuilderState::Buffered { .. }),
                    "expected buffered state for size={size}"
                );
            } else {
                assert!(
                    matches!(actual.state, KeyBuilderState::Streaming(_)),
                    "expected streaming state for size={size}"
                );
            }

            let mut expected = ReferenceKeyBuilder::new(namespace, type_id, schema);
            expected.write_variable(FieldTag::Bytes, &payload);

            assert_eq!(
                actual.finish(),
                expected.finish(),
                "mismatch at size={size}"
            );
        }
    }

    #[test]
    fn stack_buffer_matches_reference_all_types_buffered_and_streaming() {
        let namespace = CacheNamespace::root().child("all-types");
        let short_schema = CacheKeySchema::new("test.short-key", 1);

        for payload_len in [0, 16, 128, 512] {
            let payload = vec![0xcd; payload_len];
            let mut actual = KeyBuilder::new(namespace, "test.Value", short_schema);
            write_all_types(&mut actual, &payload);

            let mut expected = ReferenceKeyBuilder::new(namespace, "test.Value", short_schema);
            expected.write_all_types(&payload);

            assert_eq!(
                actual.finish(),
                expected.finish(),
                "mismatch for payload_len={payload_len}"
            );
        }

        // Force overflow during `KeyBuilder::new` itself.
        let long_type: &'static str =
            Box::leak("t".repeat(KEY_BUFFER_CAPACITY + 32).into_boxed_str());
        let long_schema = CacheKeySchema::new(
            Box::leak("s".repeat(KEY_BUFFER_CAPACITY + 16).into_boxed_str()),
            9,
        );
        let mut actual = KeyBuilder::new(namespace, long_type, long_schema);
        write_all_types(&mut actual, b"after-header-overflow");
        let mut expected = ReferenceKeyBuilder::new(namespace, long_type, long_schema);
        expected.write_all_types(b"after-header-overflow");
        assert_eq!(actual.finish(), expected.finish());
    }

    #[test]
    fn key_builder_stays_compact_on_stack() {
        assert!(
            std::mem::size_of::<KeyBuilder>() <= 512,
            "KeyBuilder grew unexpectedly: {}",
            std::mem::size_of::<KeyBuilder>()
        );
    }
}
