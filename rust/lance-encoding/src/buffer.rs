// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities for byte arrays

use std::{ops::Deref, panic::RefUnwindSafe, ptr::NonNull, sync::Arc};

use arrow_buffer::{ArrowNativeType, Buffer, MutableBuffer, ScalarBuffer};
use lance_core::{Error, Result, utils::bit::is_pwr_two};
use std::borrow::Cow;

/// A copy-on-write byte buffer.
///
/// It wraps arrow_buffer::Buffer which provides:
/// - Cheap cloning (reference counted)
/// - Zero-copy slicing
/// - Automatic memory alignment
///
/// LanceBuffer is designed to be used in situations where you might need to
/// pass around byte buffers efficiently without worrying about ownership.
#[derive(Clone, Debug)]
pub struct LanceBuffer(Buffer, Option<Arc<crate::data::DictionaryValidation>>);

impl PartialEq for LanceBuffer {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for LanceBuffer {}

impl LanceBuffer {
    // Only exact clones share this state. Slicing, copying and converting back
    // from Arrow all create a fresh view without a validation history.
    pub(crate) fn enable_dictionary_validation(
        &mut self,
        validation: crate::data::DictionaryValidation,
    ) {
        self.1 = Some(Arc::new(validation));
    }

    pub(crate) fn dictionary_validation(&self) -> Option<&crate::data::DictionaryValidation> {
        self.1.as_deref()
    }

    /// Convert into an Arrow buffer. Never copies data.
    pub fn into_buffer(self) -> Buffer {
        self.0
    }

    /// Returns a buffer of the given size with all bits set to 0
    pub fn all_unset(len: usize) -> Self {
        Self::from(Buffer::from_vec(vec![0; len]))
    }

    /// Returns a buffer of the given size with all bits set to 1
    pub fn all_set(len: usize) -> Self {
        Self::from(Buffer::from_vec(vec![0xff; len]))
    }

    /// Creates an empty buffer
    pub fn empty() -> Self {
        Self::from(Buffer::from_vec(Vec::<u8>::new()))
    }

    /// Converts the buffer into a hex string
    pub fn as_hex(&self) -> String {
        hex::encode_upper(self)
    }

    /// Combine multiple buffers into a single buffer
    ///
    /// This does involve a data copy (and allocation of a new buffer)
    pub fn concat(buffers: &[Self]) -> Self {
        let total_len = buffers.iter().map(|b| b.len()).sum();
        let mut data = Vec::with_capacity(total_len);
        for buffer in buffers {
            data.extend_from_slice(buffer.as_ref());
        }
        Self::from(Buffer::from_vec(data))
    }

    /// Converts the buffer into a hex string, inserting a space
    /// between words.
    ///
    /// A zero word size returns the unspaced hex string.
    pub fn as_spaced_hex(&self, bytes_per_word: u32) -> String {
        if bytes_per_word == 0 {
            return self.as_hex();
        }
        let hex = self.as_hex();
        let chars_per_word = bytes_per_word as usize * 2;
        let num_words = hex.len() / chars_per_word;
        let mut spaced_hex = String::with_capacity(hex.len() + num_words);
        for (i, c) in hex.chars().enumerate() {
            if i % chars_per_word == 0 && i != 0 {
                spaced_hex.push(' ');
            }
            spaced_hex.push(c);
        }
        spaced_hex
    }

    /// Create a LanceBuffer from a bytes::Bytes object
    ///
    /// The alignment must be specified (as `bytes_per_value`) since we want to make
    /// sure we can safely reinterpret the buffer.
    ///
    /// If the buffer is properly aligned this will be zero-copy.  If not, a copy
    /// will be made.
    ///
    /// If `bytes_per_value` is not a power of two, then we assume the buffer is
    /// never going to be reinterpret into another type and we can safely
    /// ignore the alignment.
    ///
    /// Properly aligned buffers do not require a new allocation. A uniquely
    /// owned byte slice may be rebased within its original allocation so its
    /// full capacity remains visible to Arrow consumers.
    pub fn from_bytes(bytes: bytes::Bytes, bytes_per_value: u64) -> Self {
        // Preserve standard allocation ownership for byte payloads. Wrapping
        // every Bytes in a custom Arrow owner hides its allocation capacity
        // and prevents consumers from safely reusing uniquely owned decodes.
        // The consuming conversion rejects shared and external owners. A
        // sliced Vec may move within its allocation, so restrict this path to
        // bytes: wider values must preserve the alignment checked below.
        let bytes = if bytes_per_value == 1 {
            match bytes.try_into_mut() {
                Ok(bytes) => return Self::from(Buffer::from_vec(Vec::<u8>::from(bytes))),
                Err(bytes) => bytes,
            }
        } else {
            bytes
        };
        if is_pwr_two(bytes_per_value) && bytes.as_ptr().align_offset(bytes_per_value as usize) != 0
        {
            // The original buffer is not aligned, cannot zero-copy
            let mut buf = Vec::with_capacity(bytes.len());
            buf.extend_from_slice(&bytes);
            Self::from(Buffer::from_vec(buf))
        } else {
            // The original buffer is aligned, can zero-copy
            // SAFETY: the pointer is valid for `bytes.len()` bytes, and `bytes` moves into the
            // owner, which keeps them alive and unchanged for as long as the buffer exists.
            unsafe {
                Self::from(Buffer::from_custom_allocation(
                    NonNull::new(bytes.as_ptr() as _).expect("should be a valid pointer"),
                    bytes.len(),
                    Arc::new(bytes),
                ))
            }
        }
    }

    /// Make an owned copy of the buffer (always does a copy of the data)
    pub fn deep_copy(&self) -> Self {
        Self::from(Buffer::from_vec(self.0.to_vec()))
    }

    /// Reinterprets a `Vec<T>` as a LanceBuffer
    ///
    /// This is a zero-copy operation. We can safely reinterpret `Vec<T>` into `&[u8]` which is what happens here.
    /// However, we cannot safely reinterpret a `Vec<T>` into a `Vec<u8>` in rust due to alignment constraints
    /// from [`Vec::from_raw_parts`]:
    ///
    /// > `T` needs to have the same alignment as what `ptr` was allocated with.
    /// > (`T` having a less strict alignment is not sufficient, the alignment really
    /// > needs to be equal to satisfy the `dealloc` requirement that memory must be
    /// > allocated and deallocated with the same layout.)
    pub fn reinterpret_vec<T: ArrowNativeType>(vec: Vec<T>) -> Self {
        Self::from(Buffer::from_vec(vec))
    }

    /// Reinterprets `Arc<[T]>` as a LanceBuffer
    ///
    /// This is similar to [`Self::reinterpret_vec`] but for `Arc<[T]>` instead of `Vec<T>`
    ///
    /// The same alignment constraints apply
    pub fn reinterpret_slice<T: ArrowNativeType + RefUnwindSafe>(arc: Arc<[T]>) -> Self {
        let slice = arc.as_ref();
        let data = NonNull::new(slice.as_ptr() as _).unwrap_or(NonNull::dangling());
        let len = std::mem::size_of_val(slice);
        // SAFETY: the pointer is valid for `len` bytes, and the `Arc<[T]>` moves into the owner,
        // which keeps them alive and unchanged for as long as the buffer exists.
        let buffer = unsafe { Buffer::from_custom_allocation(data, len, Arc::new(arc)) };
        Self::from(buffer)
    }

    /// Reinterprets a LanceBuffer into a `Vec<T>`
    ///
    /// If the underlying buffer is not properly aligned, this will involve a copy of the data
    ///
    /// Note: doing this sort of re-interpretation generally makes assumptions about the endianness
    /// of the data.  Lance does not support big-endian machines so this is safe.  However, if we end
    /// up supporting big-endian machines in the future, then any use of this method will need to be
    /// carefully reviewed.
    pub fn borrow_to_typed_slice<T: ArrowNativeType>(&self) -> ScalarBuffer<T> {
        let align = std::mem::align_of::<T>();
        let is_aligned = self.as_ptr().align_offset(align) == 0;
        if !self.len().is_multiple_of(std::mem::size_of::<T>()) {
            panic!(
                "attempt to borrow_to_typed_slice to data type of size {} but we have {} bytes which isn't evenly divisible",
                std::mem::size_of::<T>(),
                self.len()
            );
        }

        if is_aligned {
            ScalarBuffer::<T>::from(self.clone().into_buffer())
        } else {
            let num_values = self.len() / std::mem::size_of::<T>();
            let vec = Vec::<T>::with_capacity(num_values);
            let mut bytes = MutableBuffer::from(vec);
            bytes.extend_from_slice(self);
            ScalarBuffer::<T>::from(Buffer::from(bytes))
        }
    }

    /// Reinterprets a LanceBuffer into a `&[T]`
    ///
    /// Unlike [`Self::borrow_to_typed_slice`], this function returns a `Cow<'_, [T]>` instead of an owned
    /// buffer. It saves the cost of Arc creation and destruction, which can be really helpful when
    /// we borrow data and just drop it without reusing it.
    ///
    /// Caller should decide which way to use based on their own needs.
    ///
    /// If the underlying buffer is not properly aligned, this will involve a copy of the data
    ///
    /// Note: doing this sort of re-interpretation generally makes assumptions about the endianness
    /// of the data.  Lance does not support big-endian machines so this is safe.  However, if we end
    /// up supporting big-endian machines in the future, then any use of this method will need to be
    /// carefully reviewed.
    pub fn borrow_to_typed_view<T: ArrowNativeType + bytemuck::Pod>(&self) -> Cow<'_, [T]> {
        let align = std::mem::align_of::<T>();
        if !self.len().is_multiple_of(std::mem::size_of::<T>()) {
            panic!(
                "attempt to view data type of size {} but we have {} bytes which isn't evenly divisible",
                std::mem::size_of::<T>(),
                self.len()
            );
        }

        if self.as_ptr().align_offset(align) == 0 {
            Cow::Borrowed(bytemuck::cast_slice(&self.0))
        } else {
            Cow::Owned(bytemuck::pod_collect_to_vec(self.0.as_slice()))
        }
    }

    /// Concatenates multiple buffers into a single buffer, consuming the input buffers
    ///
    /// If there is only one buffer, it will be returned as is
    pub fn concat_into_one(buffers: Vec<Self>) -> Self {
        if buffers.len() == 1 {
            return buffers.into_iter().next().unwrap();
        }

        let mut total_len = 0;
        for buffer in &buffers {
            total_len += buffer.len();
        }

        let mut data = Vec::with_capacity(total_len);
        for buffer in buffers {
            data.extend_from_slice(buffer.as_ref());
        }

        Self::from(Buffer::from_vec(data))
    }

    /// Zips multiple buffers into a single buffer, consuming the input buffers
    ///
    /// Unlike concat_into_one this "zips" the buffers, interleaving the values
    pub fn zip_into_one(buffers: Vec<(Self, u64)>, num_values: u64) -> Result<Self> {
        for (_, bits_per_value) in &buffers {
            if bits_per_value % 8 != 0 {
                return Err(Error::invalid_input_source(
                    format!(
                        "LanceBuffer::zip_into_one only supports full-byte buffers currently \
                         and received a buffer with {} bits per value",
                        bits_per_value
                    )
                    .into(),
                ));
            }
        }
        // The copy loops below read `num_values` values from every buffer through raw pointers.
        let mut row_bytes = Some(0_u64);
        for (index, (buffer, bits_per_value)) in buffers.iter().enumerate() {
            let bytes_per_value = bits_per_value / 8;
            if bytes_per_value
                .checked_mul(num_values)
                .is_none_or(|needed| needed > buffer.len() as u64)
            {
                return Err(Error::invalid_input(format!(
                    "LanceBuffer::zip_into_one buffer {index} has {} bytes, too few for \
                     {num_values} values of {bytes_per_value} bytes",
                    buffer.len()
                )));
            }
            row_bytes = row_bytes.and_then(|acc| acc.checked_add(bytes_per_value));
        }
        let total_bytes = row_bytes
            .and_then(|row_bytes| row_bytes.checked_mul(num_values))
            .and_then(|total_bytes| usize::try_from(total_bytes).ok())
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "LanceBuffer::zip_into_one cannot allocate {num_values} rows of {} buffers",
                    buffers.len()
                ))
            })?;

        if total_bytes == 0 {
            return Ok(Self::empty());
        }

        if buffers.len() == 1 {
            let (buffer, _) = buffers.into_iter().next().unwrap();
            return Ok(buffer.slice_with_length(0, total_bytes));
        }

        // Since `total_bytes > 0`, `num_values` fits in `usize`.
        let num_values_usize = num_values as usize;
        let mut zipped = Vec::<u8>::with_capacity(total_bytes);
        let dst = zipped.as_mut_ptr();

        // SAFETY: `zipped` is a fresh allocation with capacity `total_bytes = row_bytes *
        // num_values`, so it cannot overlap any input buffer. Every source buffer was checked
        // above to hold at least `num_values * bytes_per_value` bytes. Each branch below writes
        // every byte in `0..total_bytes` exactly once before `set_len(total_bytes)`.
        unsafe {
            match buffers.as_slice() {
                [(b0, w0), (b1, w1)] => match (*w0 / 8, *w1 / 8) {
                    (1, 1) => zip_two::<1, 1>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (1, 2) => zip_two::<1, 2>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (1, 4) => zip_two::<1, 4>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (1, 8) => zip_two::<1, 8>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (2, 1) => zip_two::<2, 1>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (2, 2) => zip_two::<2, 2>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (2, 4) => zip_two::<2, 4>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (2, 8) => zip_two::<2, 8>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (4, 1) => zip_two::<4, 1>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (4, 2) => zip_two::<4, 2>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (4, 4) => zip_two::<4, 4>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (4, 8) => zip_two::<4, 8>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (8, 1) => zip_two::<8, 1>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (8, 2) => zip_two::<8, 2>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (8, 4) => zip_two::<8, 4>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    (8, 8) => zip_two::<8, 8>(b0.as_ptr(), b1.as_ptr(), dst, num_values_usize),
                    _ => zip_generic(&buffers, dst, num_values_usize),
                },
                [(b0, w0), (b1, w1), (b2, w2)] => match (*w0 / 8, *w1 / 8, *w2 / 8) {
                    (1, 1, 1) => zip_three::<1, 1, 1>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (1, 2, 4) => zip_three::<1, 2, 4>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (1, 4, 4) => zip_three::<1, 4, 4>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (2, 2, 2) => zip_three::<2, 2, 2>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (2, 2, 4) => zip_three::<2, 2, 4>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (2, 4, 4) => zip_three::<2, 4, 4>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (4, 4, 4) => zip_three::<4, 4, 4>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (4, 4, 8) => zip_three::<4, 4, 8>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    (8, 8, 8) => zip_three::<8, 8, 8>(
                        b0.as_ptr(),
                        b1.as_ptr(),
                        b2.as_ptr(),
                        dst,
                        num_values_usize,
                    ),
                    _ => zip_generic(&buffers, dst, num_values_usize),
                },
                _ => zip_generic(&buffers, dst, num_values_usize),
            }
            zipped.set_len(total_bytes);
        }

        Ok(Self::from(Buffer::from_vec(zipped)))
    }

    /// Create a LanceBuffer from a slice
    ///
    /// This is NOT a zero-copy operation.  We can't create a borrowed buffer because
    /// we have no way of extending the lifetime of the slice.
    pub fn copy_slice(slice: &[u8]) -> Self {
        Self::from(Buffer::from_vec(slice.to_vec()))
    }

    /// Create a LanceBuffer from an array (fixed-size slice)
    ///
    /// This is NOT a zero-copy operation.  The slice memory could be on the stack and
    /// thus we can't forget it.
    pub fn copy_array<const N: usize>(array: [u8; N]) -> Self {
        Self::from(Buffer::from_vec(Vec::from(array)))
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns a new [LanceBuffer] that is a slice of this buffer starting at `offset`,
    /// with `length` bytes.
    /// Doing so allows the same memory region to be shared between lance buffers.
    /// # Panics
    /// Panics if `(offset + length)` is larger than the existing length.
    pub fn slice_with_length(&self, offset: usize, length: usize) -> Self {
        let original_buffer_len = self.len();
        assert!(
            offset.saturating_add(length) <= original_buffer_len,
            "the offset + length of the sliced Buffer cannot exceed the existing length"
        );
        Self::from(self.0.slice_with_length(offset, length))
    }

    /// Returns a new [LanceBuffer] that is a slice of this buffer starting at bit `offset`
    /// with `length` bits.
    ///
    /// Unlike `slice_with_length`, this method allows for slicing at a bit level but always
    /// requires a copy of the data (unless offset is byte-aligned)
    ///
    /// This method performs the bit slice using the Arrow convention of *bitwise* little-endian
    ///
    /// This means, given the bit buffer 0bABCDEFGH_HIJKLMNOP and the slice starting at bit 3 and
    /// with length 8, the result will be 0bNOPABCDE
    pub fn bit_slice_le_with_length(&self, offset: usize, length: usize) -> Self {
        let sliced = self.0.bit_slice(offset, length);
        Self::from(sliced)
    }

    /// Get a pointer to the underlying data
    pub fn as_ptr(&self) -> *const u8 {
        self.0.as_ptr()
    }
}

/// Copies `num_values` interleaved rows from two fixed-width source buffers into `dst`.
///
/// # Safety
/// - `a` must be valid for reads of `num_values * A` bytes.
/// - `b` must be valid for reads of `num_values * B` bytes.
/// - `dst` must be valid for writes of `num_values * (A + B)` bytes and must not overlap `a` or `b`.
/// - `num_values * (A + B)` must not overflow `usize`.
unsafe fn zip_two<const A: usize, const B: usize>(
    mut a: *const u8,
    mut b: *const u8,
    mut dst: *mut u8,
    num_values: usize,
) {
    for _ in 0..num_values {
        // SAFETY: caller guarantees `a`, `b`, and `dst` are non-overlapping and large enough for
        // `num_values` rows of widths `A`, `B`, and `A + B`.
        unsafe {
            std::ptr::copy_nonoverlapping(a, dst, A);
            std::ptr::copy_nonoverlapping(b, dst.add(A), B);
            a = a.add(A);
            b = b.add(B);
            dst = dst.add(A + B);
        }
    }
}

/// Copies `num_values` interleaved rows from three fixed-width source buffers into `dst`.
///
/// # Safety
/// - `a`, `b`, and `c` must be valid for reads of `num_values * A`, `num_values * B`, and
///   `num_values * C` bytes respectively.
/// - `dst` must be valid for writes of `num_values * (A + B + C)` bytes and must not overlap
///   `a`, `b`, or `c`.
/// - `num_values * (A + B + C)` must not overflow `usize`.
unsafe fn zip_three<const A: usize, const B: usize, const C: usize>(
    mut a: *const u8,
    mut b: *const u8,
    mut c: *const u8,
    mut dst: *mut u8,
    num_values: usize,
) {
    for _ in 0..num_values {
        // SAFETY: caller guarantees `a`, `b`, `c`, and `dst` are non-overlapping and large enough
        // for `num_values` rows of widths `A`, `B`, `C`, and `A + B + C`.
        unsafe {
            std::ptr::copy_nonoverlapping(a, dst, A);
            std::ptr::copy_nonoverlapping(b, dst.add(A), B);
            std::ptr::copy_nonoverlapping(c, dst.add(A + B), C);
            a = a.add(A);
            b = b.add(B);
            c = c.add(C);
            dst = dst.add(A + B + C);
        }
    }
}

/// Copies `num_values` interleaved rows from arbitrary full-byte source buffers into `dst`.
///
/// # Safety
/// - Every `bits_per_value` must be a multiple of 8.
/// - Every buffer must hold at least `num_values * (bits_per_value / 8)` bytes.
/// - `dst` must be valid for writes of `num_values * sum(bits_per_value / 8)` bytes and must not
///   overlap any source buffer.
unsafe fn zip_generic(buffers: &[(LanceBuffer, u64)], mut dst: *mut u8, num_values: usize) {
    let mut buffer_ptrs = buffers
        .iter()
        .map(|(buffer, bits_per_value)| (buffer.as_ptr(), (*bits_per_value / 8) as usize))
        .collect::<Vec<_>>();

    for _ in 0..num_values {
        for (buf, bytes_per_value) in &mut buffer_ptrs {
            // SAFETY: caller guarantees every source buffer holds at least `num_values` values and
            // `dst` is non-overlapping with space for all `num_values` interleaved rows.
            unsafe {
                std::ptr::copy_nonoverlapping(*buf, dst, *bytes_per_value);
                dst = dst.add(*bytes_per_value);
                *buf = buf.add(*bytes_per_value);
            }
        }
    }
}

impl AsRef<[u8]> for LanceBuffer {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

impl Deref for LanceBuffer {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

// All `From` implementations are zero-copy

impl From<Vec<u8>> for LanceBuffer {
    fn from(buffer: Vec<u8>) -> Self {
        Self::from(Buffer::from_vec(buffer))
    }
}

impl From<Buffer> for LanceBuffer {
    fn from(buffer: Buffer) -> Self {
        Self(buffer, None)
    }
}

// An iterator that keeps a clone of a borrowed LanceBuffer so we
// can have a 'static lifetime
pub struct LanceBufferIter {
    buffer: Buffer,
    index: usize,
}

impl Iterator for LanceBufferIter {
    type Item = u8;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.buffer.len() {
            None
        } else {
            // SAFETY: we just checked that index is in bounds
            let byte = unsafe { self.buffer.get_unchecked(self.index) };
            self.index += 1;
            Some(*byte)
        }
    }
}

impl IntoIterator for LanceBuffer {
    type Item = u8;
    type IntoIter = LanceBufferIter;

    fn into_iter(self) -> Self::IntoIter {
        LanceBufferIter {
            buffer: self.0,
            index: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use arrow_buffer::Buffer;
    use lance_core::Error;

    use super::LanceBuffer;

    #[rstest::rstest]
    #[case::exact(0, 1024)]
    #[case::spare_capacity(0, 4096)]
    #[case::sliced(64, 4096)]
    fn test_from_bytes_preserves_owned_capacity(#[case] offset: usize, #[case] capacity: usize) {
        let mut data = Vec::with_capacity(capacity);
        data.extend((0..offset + 1024).map(|i| (i % 251) as u8));
        let expected = data[offset..].to_vec();
        let pointer = data.as_ptr();
        let capacity = data.capacity();
        let bytes = bytes::Bytes::from(data).slice(offset..offset + 1024);
        let buffer = LanceBuffer::from_bytes(bytes, 1).into_buffer();
        assert_eq!(buffer.as_slice(), expected);
        assert_eq!(buffer.as_ptr(), pointer, "reuse the original allocation");
        assert_eq!(buffer.capacity(), capacity, "charge its full capacity");
        let data = buffer.into_vec::<u8>().unwrap();
        assert_eq!(data, expected);
        assert_eq!(data.capacity(), capacity);
    }

    #[test]
    fn test_from_bytes_preserves_shared_owner() {
        let bytes = bytes::Bytes::from(vec![7_u8; 1024]);
        let alias = bytes.clone();
        let pointer = bytes.as_ptr();
        let buffer = LanceBuffer::from_bytes(bytes, 1).into_buffer();
        assert_eq!(buffer.as_ptr(), pointer);
        let buffer = buffer.into_vec::<u8>().unwrap_err();
        drop(alias);
        assert_eq!(buffer.as_slice(), &[7_u8; 1024]);
    }

    #[test]
    fn test_eq() {
        let buf = LanceBuffer::from(Buffer::from_vec(vec![1_u8, 2, 3]));
        let buf2 = LanceBuffer::from(vec![1, 2, 3]);
        assert_eq!(buf, buf2);
    }

    #[test]
    fn test_reinterpret_vec() {
        let vec = vec![1_u32, 2, 3];
        let buf = LanceBuffer::reinterpret_vec(vec);

        let mut expected = Vec::with_capacity(12);
        expected.extend_from_slice(&1_u32.to_ne_bytes());
        expected.extend_from_slice(&2_u32.to_ne_bytes());
        expected.extend_from_slice(&3_u32.to_ne_bytes());
        let expected = LanceBuffer::from(expected);

        assert_eq!(expected, buf);
        assert_eq!(buf.borrow_to_typed_slice::<u32>().as_ref(), vec![1, 2, 3]);
    }

    #[test]
    fn test_concat() {
        let buf1 = LanceBuffer::from(vec![1_u8, 2, 3]);
        let buf2 = LanceBuffer::from(vec![4_u8, 5, 6]);
        let buf3 = LanceBuffer::from(vec![7_u8, 8, 9]);

        let expected = LanceBuffer::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(
            expected,
            LanceBuffer::concat_into_one(vec![buf1, buf2, buf3])
        );

        let empty = LanceBuffer::empty();
        assert_eq!(
            LanceBuffer::empty(),
            LanceBuffer::concat_into_one(vec![empty])
        );

        let expected = LanceBuffer::from(vec![1, 2, 3]);
        assert_eq!(
            expected,
            LanceBuffer::concat_into_one(vec![expected.deep_copy(), LanceBuffer::empty()])
        );
    }

    #[test]
    fn test_zip() {
        let buf1 = LanceBuffer::from(vec![1_u8, 2, 3]);
        let buf2 = LanceBuffer::reinterpret_vec(vec![1_u16, 2, 3]);
        let buf3 = LanceBuffer::reinterpret_vec(vec![1_u32, 2, 3]);

        let zipped = LanceBuffer::zip_into_one(vec![(buf1, 8), (buf2, 16), (buf3, 32)], 3).unwrap();

        assert_eq!(zipped.len(), 21);

        let mut expected = Vec::with_capacity(21);
        for i in 1..4 {
            expected.push(i as u8);
            expected.extend_from_slice(&(i as u16).to_ne_bytes());
            expected.extend_from_slice(&(i as u32).to_ne_bytes());
        }
        let expected = LanceBuffer::from(expected);

        assert_eq!(expected, zipped);
    }

    #[test]
    fn test_zip_rejects_short_buffer() {
        let buf1 = LanceBuffer::from(vec![1_u8, 2, 3]);
        let buf2 = LanceBuffer::reinterpret_vec(vec![1_u16, 2]);

        let error = LanceBuffer::zip_into_one(vec![(buf1, 8), (buf2, 16)], 3).unwrap_err();

        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(
            error
                .to_string()
                .contains("buffer 1 has 4 bytes, too few for 3 values of 2 bytes"),
            "unexpected message: {error}"
        );
    }

    fn reference_zip(buffers: &[(Vec<u8>, u64)], num_values: usize) -> Vec<u8> {
        let widths: Vec<usize> = buffers.iter().map(|(_, b)| (*b / 8) as usize).collect();
        let row_bytes: usize = widths.iter().sum();
        let mut out = Vec::with_capacity(row_bytes * num_values);
        for row in 0..num_values {
            for ((data, _), &w) in buffers.iter().zip(&widths) {
                out.extend_from_slice(&data[row * w..(row + 1) * w]);
            }
        }
        out
    }

    #[test]
    fn test_zip_matches_reference_across_widths() {
        let num_values = 17_usize;
        let make_buf = |seed: u8, width: usize, offset: usize| -> (Vec<u8>, LanceBuffer) {
            let len = num_values * width;
            let raw: Vec<u8> = (0..(len + offset))
                .map(|i| seed.wrapping_mul(31).wrapping_add(i as u8))
                .collect();
            let expected = raw[offset..offset + len].to_vec();
            let buf = LanceBuffer::from(raw).slice_with_length(offset, len);
            (expected, buf)
        };

        // All specialized 2-buffer width combinations (including unaligned slices at offset 1).
        let widths2 = [1_usize, 2, 4, 8];
        for &a in &widths2 {
            for &b in &widths2 {
                let (data_a, buf_a) = make_buf(a as u8, a, 1);
                let (data_b, buf_b) = make_buf(b as u8 + 10, b, 1);
                let zipped = LanceBuffer::zip_into_one(
                    vec![(buf_a, (a * 8) as u64), (buf_b, (b * 8) as u64)],
                    num_values as u64,
                )
                .unwrap();
                let expected = reference_zip(
                    &[(data_a, (a * 8) as u64), (data_b, (b * 8) as u64)],
                    num_values,
                );
                assert_eq!(
                    zipped.as_ref(),
                    expected.as_slice(),
                    "mismatch for ({a}, {b})"
                );
            }
        }

        // Specialized and fallback 3-buffer combinations.
        let triples = [
            (1, 1, 1),
            (1, 2, 4),
            (1, 4, 4),
            (2, 2, 2),
            (2, 2, 4),
            (2, 4, 4),
            (4, 4, 4),
            (4, 4, 8),
            (8, 8, 8),
            (3, 5, 7),
            (1, 3, 2),
            (0, 2, 4),
        ];
        for (a, b, c) in triples {
            let (data_a, buf_a) = make_buf(1, a, 1);
            let (data_b, buf_b) = make_buf(2, b, 1);
            let (data_c, buf_c) = make_buf(3, c, 1);
            let zipped = LanceBuffer::zip_into_one(
                vec![
                    (buf_a, (a * 8) as u64),
                    (buf_b, (b * 8) as u64),
                    (buf_c, (c * 8) as u64),
                ],
                num_values as u64,
            )
            .unwrap();
            let expected = reference_zip(
                &[
                    (data_a, (a * 8) as u64),
                    (data_b, (b * 8) as u64),
                    (data_c, (c * 8) as u64),
                ],
                num_values,
            );
            assert_eq!(
                zipped.as_ref(),
                expected.as_slice(),
                "mismatch for ({a}, {b}, {c})"
            );
        }

        // 4+ buffer fallback with mixed odd and even widths.
        let widths4 = [1_usize, 3, 4, 5];
        let mut ref_in = Vec::new();
        let mut zip_in = Vec::new();
        for (i, &w) in widths4.iter().enumerate() {
            let (d, b) = make_buf(i as u8 + 7, w, 1);
            ref_in.push((d, (w * 8) as u64));
            zip_in.push((b, (w * 8) as u64));
        }
        let zipped = LanceBuffer::zip_into_one(zip_in, num_values as u64).unwrap();
        assert_eq!(
            zipped.as_ref(),
            reference_zip(&ref_in, num_values).as_slice()
        );
    }

    #[test]
    fn test_zip_edge_and_error_cases() {
        // Empty buffers list.
        assert_eq!(
            LanceBuffer::zip_into_one(vec![], 0).unwrap(),
            LanceBuffer::empty()
        );
        assert_eq!(
            LanceBuffer::zip_into_one(vec![], 10).unwrap(),
            LanceBuffer::empty()
        );

        // num_values == 0 with non-empty buffer list (including empty source buffers).
        assert_eq!(
            LanceBuffer::zip_into_one(
                vec![(LanceBuffer::empty(), 16), (LanceBuffer::empty(), 32)],
                0
            )
            .unwrap(),
            LanceBuffer::empty()
        );

        // All buffers have bits_per_value == 0.
        assert_eq!(
            LanceBuffer::zip_into_one(
                vec![(LanceBuffer::empty(), 0), (LanceBuffer::empty(), 0)],
                5
            )
            .unwrap(),
            LanceBuffer::empty()
        );

        // Single buffer: exact length and oversized buffer are truncated to num_values * width.
        let single = LanceBuffer::from(vec![10_u8, 20, 30, 40]);
        assert_eq!(
            LanceBuffer::zip_into_one(vec![(single.clone(), 16)], 2)
                .unwrap()
                .as_ref(),
            &[10, 20, 30, 40]
        );
        assert_eq!(
            LanceBuffer::zip_into_one(vec![(single, 16)], 1)
                .unwrap()
                .as_ref(),
            &[10, 20]
        );

        // Non-byte-aligned bits_per_value error takes precedence over short buffer error.
        let err = LanceBuffer::zip_into_one(
            vec![(LanceBuffer::empty(), 8), (LanceBuffer::empty(), 12)],
            2,
        )
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("only supports full-byte buffers currently and received a buffer with 12 bits per value"),
            "unexpected message: {err}"
        );

        // Overflow in `bytes_per_value * num_values` is reported as a short buffer error.
        let err =
            LanceBuffer::zip_into_one(vec![(LanceBuffer::empty(), u64::MAX - 7)], 2).unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string().contains("too few for 2 values"),
            "unexpected message: {err}"
        );
    }

    #[test]
    fn test_hex() {
        let buf = LanceBuffer::from(vec![1, 2, 15, 20]);
        assert_eq!("01020F14", buf.as_hex());
        assert_eq!("01 02 0F 14", buf.as_spaced_hex(1));
        assert_eq!("01020F14", buf.as_spaced_hex(0));
    }

    #[test]
    #[should_panic]
    fn test_to_typed_slice_invalid() {
        let buf = LanceBuffer::from(vec![0, 1, 2]);
        buf.borrow_to_typed_slice::<u16>();
    }

    #[test]
    fn test_to_typed_slice() {
        // Buffer is aligned, no copy will be made, both calls
        // should get same ptr
        let buf = LanceBuffer::from(vec![0, 1]);
        let borrow = buf.borrow_to_typed_slice::<u16>();
        let view_ptr = borrow.as_ref().as_ptr();
        let borrow2 = buf.borrow_to_typed_slice::<u16>();
        let view_ptr2 = borrow2.as_ref().as_ptr();

        assert_eq!(view_ptr, view_ptr2);

        let bytes = bytes::Bytes::from(vec![0, 1, 2]);
        let sliced = bytes.slice(1..3);
        // Intentionally LYING about alignment here to trigger test
        let buf = LanceBuffer::from_bytes(sliced, 1);
        let borrow = buf.borrow_to_typed_slice::<u16>();
        let view_ptr = borrow.as_ref().as_ptr();
        let borrow2 = buf.borrow_to_typed_slice::<u16>();
        let view_ptr2 = borrow2.as_ref().as_ptr();

        assert_ne!(view_ptr, view_ptr2);
    }

    #[test]
    fn test_bit_slice_le() {
        let buf = LanceBuffer::from(vec![0x0F, 0x0B]);

        // Keep in mind that validity buffers are *bitwise* little-endian
        assert_eq!(buf.bit_slice_le_with_length(0, 4).as_ref(), &[0x0F]);
        assert_eq!(buf.bit_slice_le_with_length(4, 4).as_ref(), &[0x00]);
        assert_eq!(buf.bit_slice_le_with_length(3, 8).as_ref(), &[0x61]);
        assert_eq!(buf.bit_slice_le_with_length(0, 8).as_ref(), &[0x0F]);
        assert_eq!(buf.bit_slice_le_with_length(4, 8).as_ref(), &[0xB0]);
        assert_eq!(buf.bit_slice_le_with_length(4, 12).as_ref(), &[0xB0, 0x00]);
    }
}
