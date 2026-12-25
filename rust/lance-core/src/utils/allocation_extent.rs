// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The extent of the allocations behind read buffers.
//!
//! A [`bytes::Bytes`] or an Arrow `Buffer` built from one describes only the bytes the
//! caller sees. Whatever allocation sits behind it stays alive as long as any view of it
//! does, and neither type can say how large that allocation is. A reader that hands out a
//! view of a bigger allocation, for example the aligned buffer of a direct read, can
//! register that allocation here. A consumer that is about to keep such a view as its
//! result can then ask how much memory the view really retains, from nothing but the
//! address of its first byte. An address no live registration contains means the extent
//! is unknown.
//!
//! The lookup works through any slicing, cloning or merging of the views, because it only
//! looks at where the bytes are. It does not say who owns them.

use std::collections::BTreeMap;
use std::sync::RwLock;

/// The alignment unit of a direct read and of the buffers it reads into.
const READ_ALIGNMENT: usize = 4096;

/// The most bytes a registered read buffer may hold beyond the range it was asked for.
///
/// A reader registers an allocation only if the padding it adds around a requested range
/// stays within this. A consumer that keeps the whole range as its result can then treat
/// a registered allocation with no more spare bytes than this as compact. Three
/// alignment units add up to it:
///
/// - Two for the direct read itself, which widens the requested range to the 4 KiB
///   alignment it falls back to: under one unit at each end.
/// - One for an allocator that cannot hand out buffers aligned to 4 KiB. It has to
///   allocate that much more and round the pointer up, which leaves under one unit of
///   spare bytes in the block it reports. A pinned memory pool built on CCCL is one: it
///   only accepts alignments up to 256 bytes.
pub const MAX_READ_PADDING: usize = 3 * READ_ALIGNMENT;

/// Live registrations: start address to length.
static EXTENTS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());

/// The extent of a registered allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocationExtent {
    /// Address of the first byte of the allocation.
    pub start: usize,
    /// Length of the allocation in bytes.
    pub len: usize,
}

impl AllocationExtent {
    /// Address one past the last byte of the allocation.
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// Keeps an allocation registered until it is dropped.
///
/// Drop it before the memory is freed or returned to a pool. Another allocation may
/// reuse the address as soon as the memory is released, and its registration must not
/// collide with this one.
#[derive(Debug)]
pub struct ExtentRegistration {
    start: usize,
    recorded: bool,
}

/// Registers the allocation of `len` bytes that starts at `start`.
///
/// Empty allocations are not recorded. The caller must keep the allocation alive and must
/// not register overlapping allocations.
pub fn register_extent(start: *const u8, len: usize) -> ExtentRegistration {
    let start = start as usize;
    if len > 0 {
        let mut extents = EXTENTS.write().unwrap_or_else(|e| e.into_inner());
        let previous = extents.insert(start, len);
        debug_assert!(previous.is_none(), "allocation registered twice");
    }
    ExtentRegistration {
        start,
        recorded: len > 0,
    }
}

impl Drop for ExtentRegistration {
    fn drop(&mut self) {
        if !self.recorded {
            return;
        }
        let mut extents = EXTENTS.write().unwrap_or_else(|e| e.into_inner());
        extents.remove(&self.start);
    }
}

/// The registered allocation that contains `ptr`, if there is one.
pub fn extent_containing(ptr: *const u8) -> Option<AllocationExtent> {
    let addr = ptr as usize;
    let extents = EXTENTS.read().unwrap_or_else(|e| e.into_inner());
    let (&start, &len) = extents.range(..=addr).next_back()?;
    (addr - start < len).then_some(AllocationExtent { start, len })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extent_containing_covers_the_whole_allocation_and_nothing_else() {
        let buf = vec![0_u8; 4096];
        let start = buf.as_ptr();
        let registration = register_extent(start, buf.len());
        let expected = AllocationExtent {
            start: start as usize,
            len: 4096,
        };

        assert_eq!(extent_containing(start), Some(expected));
        // SAFETY: both offsets stay within, or one past the end of, `buf`.
        let (last, past_end) = unsafe { (start.add(4095), start.add(4096)) };
        assert_eq!(extent_containing(last), Some(expected));
        assert_eq!(extent_containing(past_end), None);
        assert_eq!(expected.end(), past_end as usize);

        drop(registration);
        assert_eq!(extent_containing(start), None);
    }

    #[test]
    fn test_extent_containing_distinguishes_neighbouring_allocations() {
        let buf = vec![0_u8; 8192];
        let first = register_extent(buf.as_ptr(), 4096);
        // SAFETY: 4096 is within `buf`.
        let second_start = unsafe { buf.as_ptr().add(4096) };
        let second = register_extent(second_start, 4096);

        assert_eq!(extent_containing(buf.as_ptr()).unwrap().len, 4096);
        assert_eq!(
            extent_containing(second_start).unwrap().start,
            second_start as usize
        );

        drop(first);
        assert_eq!(extent_containing(buf.as_ptr()), None);
        assert!(extent_containing(second_start).is_some());
        drop(second);
    }

    #[test]
    fn test_empty_allocations_are_not_recorded() {
        let buf = [0_u8; 1];
        let registration = register_extent(buf.as_ptr(), 0);
        assert_eq!(extent_containing(buf.as_ptr()), None);
        drop(registration);
    }
}
