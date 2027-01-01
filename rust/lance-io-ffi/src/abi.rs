// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! The `#[repr(C)]` types of the interface and the rules for reading them.
//!
//! Only these types, C function pointers and integers cross the boundary. Every function
//! pointer is an `Option` so that an all-zero struct is a valid value: that is what lets a
//! reader zero-fill the fields an older producer did not write. Flags are `u8`, where nonzero
//! means true, so a foreign value can never be an invalid Rust `bool`.
//!
//! Within a major version, append optional fields only at or beyond the preceding version's
//! complete struct size. Never reuse tail padding: it is included in `struct_size` but is
//! uninitialized in older producers. A size check cannot distinguish padding from a field.
//!
//! See the [crate documentation](crate) for the ownership, completion and versioning contract.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::mem::{MaybeUninit, offset_of, size_of};
use std::ptr;

/// Interface major version. A host accepts only providers with the same major version.
pub const ABI_MAJOR: u16 = 1;

/// Interface minor version written by this crate. A minor version only appends fields.
pub const ABI_MINOR: u16 = 0;

/// [`FfiStore::capabilities`] bit: listings return keys in lexical order.
///
/// Lance then reads only as many list pages as it needs, for example to find the newest
/// manifest from the first key of a listing.
pub const STORE_LEXICALLY_ORDERED_LIST: u64 = 1 << 0;

/// [`FfiStore::capabilities`] bit: list pages are native and cheap.
///
/// The host then pushes directory paging down to the store instead of listing a directory in
/// full and paging over the result.
pub const STORE_PAGINATED_LIST: u64 = 1 << 1;

/// Name of the Python capsule that carries a `*const FfiProvider` for this major version.
///
/// A new major version gets a new name, so a host rejects an incompatible provider by name
/// before it reads anything.
pub const PYTHON_CAPSULE_NAME: &CStr = c"lance_object_store_provider_abi_v1";

/// Method a Python object implements to hand its provider to Lance. It returns a capsule named
/// [`PYTHON_CAPSULE_NAME`] whose pointer stays valid while the capsule is alive.
pub const PYTHON_PROTOCOL_METHOD: &str = "__lance_object_store_provider__";

/// Releases the resource `data` points to. Called exactly once, possibly from any thread.
pub type FfiReleaseFn = unsafe extern "C" fn(data: *mut c_void);

/// Adds one reference to a provider. Each reference is later given back with one release.
pub type FfiRetainFn = unsafe extern "C" fn(data: *mut c_void);

/// Asks the provider to cancel an operation. The operation still completes exactly once.
pub type FfiCancelFn = unsafe extern "C" fn(data: *mut c_void);

/// Starts opening a store. See [`FfiProvider::open_store`].
pub type FfiOpenStoreFn = unsafe extern "C" fn(
    data: *mut c_void,
    request: *const FfiOpenStoreRequest,
    done: FfiOpenStoreCompletion,
) -> FfiOperation;

/// Starts a get. `path` is a raw UTF-8 object key, as in [`FfiObjectMeta::location`].
/// See [`FfiStore::get`].
pub type FfiGetFn = unsafe extern "C" fn(
    data: *mut c_void,
    path: FfiStr,
    options: *const FfiGetOptions,
    done: FfiGetCompletion,
) -> FfiOperation;

/// Starts listing one page. See [`FfiStore::list`].
pub type FfiListFn = unsafe extern "C" fn(
    data: *mut c_void,
    request: *const FfiListRequest,
    done: FfiListCompletion,
) -> FfiOperation;

/// Starts reading the next body chunk. See [`FfiByteStream::next`].
pub type FfiNextChunkFn =
    unsafe extern "C" fn(data: *mut c_void, done: FfiChunkCompletion) -> FfiOperation;

/// Delivers the outcome of [`FfiProvider::open_store`].
pub type FfiOpenStoreCompleteFn =
    unsafe extern "C" fn(ctx: *mut c_void, store: *mut FfiStore, error: *mut FfiError);

/// Delivers the outcome of [`FfiStore::get`].
pub type FfiGetCompleteFn =
    unsafe extern "C" fn(ctx: *mut c_void, result: *mut FfiGetResult, error: *mut FfiError);

/// Delivers the outcome of [`FfiStore::list`].
pub type FfiListCompleteFn =
    unsafe extern "C" fn(ctx: *mut c_void, page: *mut FfiListPage, error: *mut FfiError);

/// Delivers the outcome of [`FfiByteStream::next`]. Both pointers null means end of stream.
pub type FfiChunkCompleteFn =
    unsafe extern "C" fn(ctx: *mut c_void, chunk: *mut FfiBuffer, error: *mut FfiError);

/// First field of every struct that a later minor version may extend.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfiHeader {
    /// Interface major version of the producer. Must equal [`ABI_MAJOR`].
    pub abi_major: u16,
    /// Interface minor version of the producer.
    pub abi_minor: u16,
    /// Size in bytes of the whole struct as its producer compiled it.
    pub struct_size: u32,
}

impl FfiHeader {
    /// The header this crate writes for `T`.
    pub const fn of<T>() -> Self {
        Self {
            abi_major: ABI_MAJOR,
            abi_minor: ABI_MINOR,
            struct_size: size_of::<T>() as u32,
        }
    }
}

/// A borrowed UTF-8 string.
///
/// It is valid for the duration of the call it is passed to or, inside a result, until that
/// result is released. A null `ptr` means the value is absent; a non-null `ptr` with
/// `len == 0` is the empty string.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiStr {
    /// First byte, or null when absent.
    pub ptr: *const u8,
    /// Length in bytes.
    pub len: usize,
}

impl FfiStr {
    /// The absent value.
    pub const ABSENT: Self = Self {
        ptr: ptr::null(),
        len: 0,
    };

    /// Borrow `value`.
    pub fn new(value: &str) -> Self {
        Self {
            ptr: value.as_ptr(),
            len: value.len(),
        }
    }

    /// Borrow `value`, or the absent value for `None`.
    pub fn from_option(value: Option<&str>) -> Self {
        value.map_or(Self::ABSENT, Self::new)
    }

    /// Whether the value is absent.
    pub fn is_absent(&self) -> bool {
        self.ptr.is_null()
    }

    /// Read the string, `None` when absent.
    ///
    /// # Safety
    ///
    /// Unless absent, `ptr` must be valid for reads of `len` bytes for `'a`.
    pub unsafe fn as_str<'a>(&self) -> Result<Option<&'a str>, std::str::Utf8Error> {
        if self.ptr.is_null() {
            return Ok(None);
        }
        let bytes = std::slice::from_raw_parts(self.ptr, self.len);
        std::str::from_utf8(bytes).map(Some)
    }
}

/// Owned bytes.
///
/// The receiver calls `release(owner)` exactly once when it no longer needs the bytes; until
/// then they are valid and immutable. `release` may be null only for an empty buffer that
/// owns nothing. Because the bytes are freed by the code that allocated them, the two sides never
/// need to share an allocator.
#[repr(C)]
#[derive(Debug)]
pub struct FfiBuffer {
    /// First byte. May be null when `len == 0`.
    pub ptr: *const u8,
    /// Length in bytes.
    pub len: usize,
    /// Passed to `release`.
    pub owner: *mut c_void,
    /// Frees the bytes.
    pub release: Option<FfiReleaseFn>,
}

impl FfiBuffer {
    /// An empty buffer that owns nothing.
    pub const EMPTY: Self = Self {
        ptr: ptr::null(),
        len: 0,
        owner: ptr::null_mut(),
        release: None,
    };
}

/// Why an operation failed. Values of [`FfiError::kind`].
///
/// The interface carries the kind as a `u32`; [`Self::from_raw`] reads any value, mapping kinds
/// added by later versions to [`Self::Generic`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ErrorKind {
    /// Any other failure.
    Generic = 1,
    /// The object does not exist.
    NotFound = 2,
    /// The path is not valid for the store.
    InvalidPath = 3,
    /// The store cannot perform this operation or honour this option.
    NotSupported = 4,
    /// The object already exists.
    AlreadyExists = 5,
    /// A precondition (`if_match`, `if_unmodified_since`) failed.
    Precondition = 6,
    /// The object was not modified (`if_none_match`, `if_modified_since`).
    NotModified = 7,
    /// The store does not implement this operation yet.
    NotImplemented = 8,
    /// The caller is not allowed to perform the operation.
    PermissionDenied = 9,
    /// The caller has no valid credentials.
    Unauthenticated = 10,
    /// The operation was cancelled before it finished.
    Cancelled = 11,
    /// Provider code panicked while running the operation.
    Panicked = 12,
    /// The interface was misused (invalid UTF-8, a struct that is too small, an unknown option),
    /// or the provider rejected the request as invalid, such as a malformed URL or storage option.
    InvalidArgument = 13,
}

impl ErrorKind {
    /// Read a kind from the interface. Unknown values are [`Self::Generic`].
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            2 => Self::NotFound,
            3 => Self::InvalidPath,
            4 => Self::NotSupported,
            5 => Self::AlreadyExists,
            6 => Self::Precondition,
            7 => Self::NotModified,
            8 => Self::NotImplemented,
            9 => Self::PermissionDenied,
            10 => Self::Unauthenticated,
            11 => Self::Cancelled,
            12 => Self::Panicked,
            13 => Self::InvalidArgument,
            _ => Self::Generic,
        }
    }

    /// The value written to the interface.
    pub fn as_raw(self) -> u32 {
        self as u32
    }
}

/// A failed operation. The receiver takes ownership of `message`.
#[repr(C)]
#[derive(Debug)]
pub struct FfiError {
    /// An [`ErrorKind`] value.
    pub kind: u32,
    /// UTF-8 description.
    pub message: FfiBuffer,
}

/// Handle to a submitted operation, returned by every function that starts one.
///
/// `data == null` means there is nothing to cancel or release, for example because the
/// operation already completed. Otherwise the host calls `cancel` at most once and only before
/// `release`, and calls `release` exactly once. Cancelling is a request: the operation still
/// completes exactly once, with [`ErrorKind::Cancelled`] or with its real outcome.
#[repr(C)]
#[derive(Debug)]
pub struct FfiOperation {
    /// Passed to `cancel` and `release`.
    pub data: *mut c_void,
    /// Requests cancellation.
    pub cancel: Option<FfiCancelFn>,
    /// Frees the handle.
    pub release: Option<FfiReleaseFn>,
}

impl FfiOperation {
    /// A handle with nothing to cancel or release.
    pub const NONE: Self = Self {
        data: ptr::null_mut(),
        cancel: None,
        release: None,
    };
}

/// A point in time, UTC, as seconds and nanoseconds since the Unix epoch.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfiTimestamp {
    /// Whole seconds since 1970-01-01T00:00:00Z. Negative before the epoch.
    pub seconds: i64,
    /// Nanoseconds within the second, below 1_000_000_000.
    pub nanos: u32,
}

/// An optional [`FfiTimestamp`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfiOptionalTimestamp {
    /// Whole seconds since 1970-01-01T00:00:00Z.
    pub seconds: i64,
    /// Nanoseconds within the second.
    pub nanos: u32,
    /// Nonzero when the timestamp is set.
    pub is_set: u32,
}

/// A borrowed key and value.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiKeyValue {
    /// The key.
    pub key: FfiStr,
    /// The value.
    pub value: FfiStr,
}

/// Metadata of one object. Strings are borrowed from the result that carries it.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfiObjectMeta {
    /// Raw UTF-8 object key in `object_store` path form, with no leading or trailing `/`.
    /// Spaces and percent characters are literal: `a b` and `a%20b` are distinct keys.
    pub location: FfiStr,
    /// When the object was last written.
    pub last_modified: FfiTimestamp,
    /// Size in bytes.
    pub size: u64,
    /// Entity tag, or absent.
    pub e_tag: FfiStr,
    /// Version identifier, or absent.
    pub version: FfiStr,
}

/// How [`FfiRange`] selects bytes. Values of [`FfiRange::kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RangeKind {
    /// The whole object.
    All = 0,
    /// Bytes `[start, end)`.
    Bounded = 1,
    /// Bytes from `start` to the end of the object.
    Offset = 2,
    /// The last `start` bytes of the object.
    Suffix = 3,
}

impl RangeKind {
    /// Read a kind from the interface, `None` for an unknown value.
    pub fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::All),
            1 => Some(Self::Bounded),
            2 => Some(Self::Offset),
            3 => Some(Self::Suffix),
            _ => None,
        }
    }
}

/// A byte range of an object.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfiRange {
    /// A [`RangeKind`] value.
    pub kind: u32,
    /// Start offset, or the suffix length for [`RangeKind::Suffix`].
    pub start: u64,
    /// Exclusive end offset for [`RangeKind::Bounded`]; otherwise unused.
    pub end: u64,
}

/// Receives the store [`FfiProvider::open_store`] opened.
///
/// `complete` is called exactly once, from any thread, possibly before `open_store` returns.
/// Exactly one of `store` and `error` is non-null. The receiver moves the pointee out during
/// the call and owns what it references from then on.
#[repr(C)]
#[derive(Debug)]
pub struct FfiOpenStoreCompletion {
    /// Host context, freed by `complete`.
    pub ctx: *mut c_void,
    /// Receives the outcome.
    pub complete: Option<FfiOpenStoreCompleteFn>,
}

/// Receives the result of [`FfiStore::get`], under the rules of [`FfiOpenStoreCompletion`].
#[repr(C)]
#[derive(Debug)]
pub struct FfiGetCompletion {
    /// Host context, freed by `complete`.
    pub ctx: *mut c_void,
    /// Receives the outcome.
    pub complete: Option<FfiGetCompleteFn>,
}

/// Receives one page of [`FfiStore::list`], under the rules of [`FfiOpenStoreCompletion`].
#[repr(C)]
#[derive(Debug)]
pub struct FfiListCompletion {
    /// Host context, freed by `complete`.
    pub ctx: *mut c_void,
    /// Receives the outcome.
    pub complete: Option<FfiListCompleteFn>,
}

/// Receives one chunk of [`FfiByteStream::next`], under the rules of [`FfiOpenStoreCompletion`],
/// except that both pointers null means the stream has ended.
#[repr(C)]
#[derive(Debug)]
pub struct FfiChunkCompletion {
    /// Host context, freed by `complete`.
    pub ctx: *mut c_void,
    /// Receives the outcome.
    pub complete: Option<FfiChunkCompleteFn>,
}

/// A storage provider: opens stores for URLs.
///
/// A value of this struct carries one reference. Whoever holds a copy calls `release` once; to
/// share, copy the struct and call `retain`. All functions are thread-safe.
#[repr(C)]
#[derive(Debug)]
pub struct FfiProvider {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Passed to every function.
    pub data: *mut c_void,
    /// Required. Adds a reference.
    pub retain: Option<FfiRetainFn>,
    /// Required. Gives back a reference.
    pub release: Option<FfiReleaseFn>,
    /// Required. Opens the store rooted at the request URL's authority, whose keys are paths
    /// relative to it, as with bucket stores: for `scheme://bucket/a/b` the store serves keys
    /// such as `a/b/_versions/1.manifest`.
    pub open_store: Option<FfiOpenStoreFn>,
    /// Optional. Name for messages and logs, borrowed for the provider's lifetime.
    pub name: FfiStr,
}

/// Arguments of [`FfiProvider::open_store`], borrowed for the duration of the call.
#[repr(C)]
#[derive(Debug)]
pub struct FfiOpenStoreRequest {
    /// Interface version and size.
    pub header: FfiHeader,
    /// The URL Lance opens, such as `scheme://bucket/path/to/table`.
    pub url: FfiStr,
    /// Storage options as given to Lance.
    pub storage_options: *const FfiKeyValue,
    /// Number of storage options.
    pub storage_options_len: usize,
}

/// An open store. The host owns one reference and releases it once.
///
/// Releasing the last reference to a provider's stores and the provider cancels the operations
/// still running.
#[repr(C)]
#[derive(Debug)]
pub struct FfiStore {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Passed to every function.
    pub data: *mut c_void,
    /// Required. Releases the store.
    pub release: Option<FfiReleaseFn>,
    /// Preferred read block size in bytes, or 0 for the host default.
    pub block_size: u64,
    /// Default number of concurrent requests, or 0 for the host default.
    pub io_parallelism: u64,
    /// [`STORE_LEXICALLY_ORDERED_LIST`] and [`STORE_PAGINATED_LIST`] bits. Unknown bits are
    /// ignored.
    pub capabilities: u64,
    /// Required. Reads an object, a byte range of it, or only its metadata.
    pub get: Option<FfiGetFn>,
    /// Optional. Lists one page of keys. Without it, listing is not supported.
    pub list: Option<FfiListFn>,
}

/// Options of [`FfiStore::get`], borrowed for the duration of the call.
///
/// A store that cannot honour a set option fails with [`ErrorKind::NotSupported`].
#[repr(C)]
#[derive(Debug)]
pub struct FfiGetOptions {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Bytes to read.
    pub range: FfiRange,
    /// Succeed only if the entity tag matches.
    pub if_match: FfiStr,
    /// Succeed only if the entity tag does not match.
    pub if_none_match: FfiStr,
    /// Succeed only if modified after this time.
    pub if_modified_since: FfiOptionalTimestamp,
    /// Succeed only if not modified after this time.
    pub if_unmodified_since: FfiOptionalTimestamp,
    /// Read this version instead of the latest. The result's `meta.version` must name it: a
    /// store that cannot confirm it read this version fails with [`ErrorKind::NotSupported`]
    /// rather than return another version.
    pub version: FfiStr,
    /// Nonzero: return metadata only, with no body.
    pub head: u8,
}

/// A body stream: the rest of a body after the chunks a [`FfiGetResult`] carries inline.
///
/// `data == null` means there is no stream. Otherwise the host calls `next` at most once at a
/// time until it receives end of stream or an error, and calls `release` exactly once, which
/// cancels the rest of the body if it has not been read. A `next` still running when the stream
/// is released completes with [`ErrorKind::Cancelled`] unless its chunk is already on its way.
#[repr(C)]
#[derive(Debug)]
pub struct FfiByteStream {
    /// Passed to `next` and `release`.
    pub data: *mut c_void,
    /// Reads the next chunk.
    pub next: Option<FfiNextChunkFn>,
    /// Releases the stream.
    pub release: Option<FfiReleaseFn>,
}

impl FfiByteStream {
    /// No stream.
    pub const NONE: Self = Self {
        data: ptr::null_mut(),
        next: None,
        release: None,
    };
}

/// Result of [`FfiStore::get`].
///
/// The body is `body` (in order) followed by whatever `body_rest` yields. The host takes
/// ownership of each `body` element, then calls `release(owner)`, which frees the metadata
/// strings and the storage of the `body` array but not the elements.
#[repr(C)]
#[derive(Debug)]
pub struct FfiGetResult {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Object metadata.
    pub meta: FfiObjectMeta,
    /// First byte the body covers.
    pub range_start: u64,
    /// End (exclusive) of the bytes the body covers.
    pub range_end: u64,
    /// Leading body chunks.
    pub body: *mut FfiBuffer,
    /// Number of leading body chunks.
    pub body_len: usize,
    /// The rest of the body, if any.
    pub body_rest: FfiByteStream,
    /// Passed to `release`.
    pub owner: *mut c_void,
    /// Frees the metadata strings and the `body` array.
    pub release: Option<FfiReleaseFn>,
}

/// Arguments of [`FfiStore::list`], borrowed for the duration of the call.
#[repr(C)]
#[derive(Debug)]
pub struct FfiListRequest {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Raw UTF-8 key prefix, without URL encoding; absent or empty lists every key.
    /// `a/b/` lists keys under `a/b`, while `a/b` also matches `a/bc`.
    pub prefix: FfiStr,
    /// Return only raw UTF-8 keys strictly greater than this one, or absent.
    /// Common prefixes are compared with their trailing `/`.
    pub offset: FfiStr,
    /// Token of the previous page of the same listing, or absent for the first page.
    pub page_token: FfiStr,
    /// Maximum number of objects and common prefixes in the page, or 0 to let the store choose
    /// (it may return everything in one page).
    pub max_keys: u64,
    /// Nonzero: group keys by `/` after the prefix into common prefixes.
    pub delimiter: u8,
}

/// One page of [`FfiStore::list`]. Arrays and strings are freed by `release(owner)`.
#[repr(C)]
#[derive(Debug)]
pub struct FfiListPage {
    /// Interface version and size.
    pub header: FfiHeader,
    /// Objects in the page.
    pub objects: *const FfiObjectMeta,
    /// Number of objects.
    pub objects_len: usize,
    /// Common prefixes as raw UTF-8 keys, without URL encoding or a trailing `/`.
    pub common_prefixes: *const FfiStr,
    /// Number of common prefixes.
    pub common_prefixes_len: usize,
    /// Token for the next page, or absent if this is the last page.
    pub next_page_token: FfiStr,
    /// Passed to `release`.
    pub owner: *mut c_void,
    /// Frees the page.
    pub release: Option<FfiReleaseFn>,
}

/// A header-prefixed struct that later minor versions may extend by appending fields.
///
/// # Safety
///
/// Implementors are `#[repr(C)]`, start with an [`FfiHeader`] and are valid when all bytes
/// are zero.
pub unsafe trait Versioned: Sized {
    /// Bytes every producer of this major version writes: the end of the last required field.
    ///
    /// Fixed for the whole major version. It excludes tail padding and never follows the
    /// struct's size as minor versions append fields, or a newer reader would refuse every
    /// older producer.
    const MIN_SIZE: usize;

    /// Reset the optional fields that `struct_size` does not fully cover.
    fn clear_uncovered(&mut self, struct_size: usize) {
        let _ = struct_size;
    }
}

/// Whether a producer that wrote `struct_size` bytes wrote a field of type `F` at `offset`.
fn covers<F>(struct_size: usize, offset: usize) -> bool {
    struct_size >= offset + size_of::<F>()
}

unsafe impl Versioned for FfiProvider {
    const MIN_SIZE: usize = offset_of!(Self, name);

    fn clear_uncovered(&mut self, struct_size: usize) {
        if !covers::<FfiStr>(struct_size, offset_of!(Self, name)) {
            self.name = FfiStr::ABSENT;
        }
    }
}

unsafe impl Versioned for FfiStore {
    const MIN_SIZE: usize = offset_of!(Self, list);

    fn clear_uncovered(&mut self, struct_size: usize) {
        if !covers::<Option<FfiListFn>>(struct_size, offset_of!(Self, list)) {
            self.list = None;
        }
    }
}

unsafe impl Versioned for FfiOpenStoreRequest {
    const MIN_SIZE: usize = offset_of!(Self, storage_options_len) + size_of::<usize>();
}

unsafe impl Versioned for FfiGetOptions {
    const MIN_SIZE: usize = offset_of!(Self, head) + size_of::<u8>();
}

unsafe impl Versioned for FfiGetResult {
    const MIN_SIZE: usize = offset_of!(Self, release) + size_of::<Option<FfiReleaseFn>>();
}

unsafe impl Versioned for FfiListRequest {
    const MIN_SIZE: usize = offset_of!(Self, delimiter) + size_of::<u8>();
}

unsafe impl Versioned for FfiListPage {
    const MIN_SIZE: usize = offset_of!(Self, release) + size_of::<Option<FfiReleaseFn>>();
}

/// Why [`read_versioned`] refused a struct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VersionError {
    /// The pointer was null.
    Null,
    /// The producer speaks another major version.
    Major {
        /// The producer's major version.
        found: u16,
    },
    /// The producer wrote fewer bytes than every producer of this major version must.
    TooSmall {
        /// The producer's `struct_size`.
        struct_size: u32,
        /// The minimum for this struct.
        min_size: usize,
    },
}

impl fmt::Display for VersionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null interface struct"),
            Self::Major { found } => write!(
                f,
                "interface major version {found} is not supported; this build speaks major version {ABI_MAJOR}"
            ),
            Self::TooSmall {
                struct_size,
                min_size,
            } => write!(
                f,
                "interface struct_size {struct_size} is smaller than the minimum {min_size} for major version {ABI_MAJOR}"
            ),
        }
    }
}

impl std::error::Error for VersionError {}

/// Copy a struct written by a producer of any minor version of this major version.
///
/// Reads `min(struct_size, size_of::<T>())` bytes and leaves the rest zero, so fields an older
/// producer did not write read as absent, while fields a newer producer appended are ignored.
///
/// # Safety
///
/// `ptr` is null or points to a readable [`FfiHeader`] followed by the rest of the
/// `struct_size` bytes the header announces.
pub unsafe fn read_versioned<T: Versioned>(ptr: *const T) -> Result<T, VersionError> {
    if ptr.is_null() {
        return Err(VersionError::Null);
    }
    let header = ptr.cast::<FfiHeader>().read();
    if header.abi_major != ABI_MAJOR {
        return Err(VersionError::Major {
            found: header.abi_major,
        });
    }
    let struct_size = header.struct_size as usize;
    if struct_size < T::MIN_SIZE {
        return Err(VersionError::TooSmall {
            struct_size: header.struct_size,
            min_size: T::MIN_SIZE,
        });
    }
    let mut value = MaybeUninit::<T>::zeroed();
    ptr::copy_nonoverlapping(
        ptr.cast::<u8>(),
        value.as_mut_ptr().cast::<u8>(),
        struct_size.min(size_of::<T>()),
    );
    // SAFETY: every byte is either zero or copied from a producer's value of the same layout,
    // and every field type of an interface struct is valid for any bit pattern.
    let mut value = value.assume_init();
    value.clear_uncovered(struct_size);
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    // These sizes and offsets are the interface. A failure here means the layout changed,
    // which breaks every provider built against an earlier minor version.
    // A future field must start at or beyond the old size, including tail padding. The
    // `head` and `delimiter` bytes below leave tail padding that must never become fields.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_layout_is_frozen() {
        assert_eq!(size_of::<FfiHeader>(), 8);
        assert_eq!(size_of::<FfiStr>(), 16);
        assert_eq!(size_of::<FfiBuffer>(), 32);
        assert_eq!(size_of::<FfiError>(), 40);
        assert_eq!(size_of::<FfiOperation>(), 24);
        assert_eq!(size_of::<FfiTimestamp>(), 16);
        assert_eq!(size_of::<FfiOptionalTimestamp>(), 16);
        assert_eq!(size_of::<FfiKeyValue>(), 32);
        assert_eq!(size_of::<FfiObjectMeta>(), 72);
        assert_eq!(size_of::<FfiRange>(), 24);
        assert_eq!(size_of::<FfiOpenStoreCompletion>(), 16);
        assert_eq!(size_of::<FfiGetCompletion>(), 16);
        assert_eq!(size_of::<FfiListCompletion>(), 16);
        assert_eq!(size_of::<FfiChunkCompletion>(), 16);
        assert_eq!(size_of::<FfiByteStream>(), 24);

        assert_eq!(size_of::<FfiProvider>(), 56);
        assert_eq!(offset_of!(FfiProvider, data), 8);
        assert_eq!(offset_of!(FfiProvider, retain), 16);
        assert_eq!(offset_of!(FfiProvider, release), 24);
        assert_eq!(offset_of!(FfiProvider, open_store), 32);
        assert_eq!(offset_of!(FfiProvider, name), 40);

        assert_eq!(size_of::<FfiOpenStoreRequest>(), 40);
        assert_eq!(offset_of!(FfiOpenStoreRequest, storage_options), 24);

        assert_eq!(size_of::<FfiStore>(), 64);
        assert_eq!(offset_of!(FfiStore, release), 16);
        assert_eq!(offset_of!(FfiStore, block_size), 24);
        assert_eq!(offset_of!(FfiStore, io_parallelism), 32);
        assert_eq!(offset_of!(FfiStore, capabilities), 40);
        assert_eq!(offset_of!(FfiStore, get), 48);
        assert_eq!(offset_of!(FfiStore, list), 56);

        assert_eq!(size_of::<FfiGetOptions>(), 120);
        assert_eq!(offset_of!(FfiGetOptions, range), 8);
        assert_eq!(offset_of!(FfiGetOptions, if_match), 32);
        assert_eq!(offset_of!(FfiGetOptions, if_none_match), 48);
        assert_eq!(offset_of!(FfiGetOptions, if_modified_since), 64);
        assert_eq!(offset_of!(FfiGetOptions, if_unmodified_since), 80);
        assert_eq!(offset_of!(FfiGetOptions, version), 96);
        assert_eq!(offset_of!(FfiGetOptions, head), 112);

        assert_eq!(size_of::<FfiGetResult>(), 152);
        assert_eq!(offset_of!(FfiGetResult, meta), 8);
        assert_eq!(offset_of!(FfiGetResult, range_start), 80);
        assert_eq!(offset_of!(FfiGetResult, body), 96);
        assert_eq!(offset_of!(FfiGetResult, body_rest), 112);
        assert_eq!(offset_of!(FfiGetResult, owner), 136);
        assert_eq!(offset_of!(FfiGetResult, release), 144);

        assert_eq!(size_of::<FfiListRequest>(), 72);
        assert_eq!(offset_of!(FfiListRequest, page_token), 40);
        assert_eq!(offset_of!(FfiListRequest, max_keys), 56);
        assert_eq!(offset_of!(FfiListRequest, delimiter), 64);

        assert_eq!(size_of::<FfiListPage>(), 72);
        assert_eq!(offset_of!(FfiListPage, next_page_token), 40);
        assert_eq!(offset_of!(FfiListPage, release), 64);
    }

    // Every producer of major version 1 writes at least these bytes. Unlike the sizes above,
    // they stay fixed when a minor version appends fields, so a newer reader still accepts
    // every older producer.
    #[cfg(target_pointer_width = "64")]
    #[test]
    fn test_required_prefixes_are_frozen() {
        fn zeroed<T: Versioned>() -> T {
            // SAFETY: a `Versioned` struct is valid when all bytes are zero.
            unsafe { MaybeUninit::zeroed().assume_init() }
        }

        /// Read `value` as a producer that wrote exactly `required_end` bytes, after checking
        /// that one byte less is refused.
        fn read_required_prefix<T: Versioned + fmt::Debug>(mut value: T, required_end: usize) -> T {
            let announce_size = |value: &mut T, struct_size: usize| {
                let header = FfiHeader {
                    abi_major: ABI_MAJOR,
                    abi_minor: ABI_MINOR,
                    struct_size: struct_size as u32,
                };
                // SAFETY: a `Versioned` struct starts with an `FfiHeader`.
                unsafe { ptr::from_mut(value).cast::<FfiHeader>().write(header) }
            };
            assert_eq!(T::MIN_SIZE, required_end, "{}", std::any::type_name::<T>());
            announce_size(&mut value, required_end - 1);
            assert_eq!(
                unsafe { read_versioned(&value) }.unwrap_err(),
                VersionError::TooSmall {
                    struct_size: required_end as u32 - 1,
                    min_size: required_end,
                }
            );
            announce_size(&mut value, required_end);
            unsafe { read_versioned(&value) }.unwrap()
        }

        read_required_prefix(zeroed::<FfiProvider>(), 40);
        read_required_prefix(zeroed::<FfiStore>(), 56);
        read_required_prefix(zeroed::<FfiOpenStoreRequest>(), 40);
        read_required_prefix(zeroed::<FfiGetResult>(), 152);
        read_required_prefix(zeroed::<FfiListPage>(), 72);

        // The last field ends before the tail padding; a producer that stops there is whole.
        let mut options = zeroed::<FfiGetOptions>();
        options.head = 1;
        assert_eq!(read_required_prefix(options, 113).head, 1);
        let mut request = zeroed::<FfiListRequest>();
        request.delimiter = 1;
        assert_eq!(read_required_prefix(request, 65).delimiter, 1);
    }

    #[test]
    fn test_error_kind_round_trip() {
        for raw in 1..=13 {
            assert_eq!(ErrorKind::from_raw(raw).as_raw(), raw);
        }
        assert_eq!(ErrorKind::from_raw(0), ErrorKind::Generic);
        assert_eq!(ErrorKind::from_raw(9_999), ErrorKind::Generic);
        assert_eq!(RangeKind::from_raw(4), None);
    }

    #[test]
    fn test_ffi_str() {
        let absent = FfiStr::ABSENT;
        assert!(absent.is_absent());
        assert_eq!(unsafe { absent.as_str() }.unwrap(), None);
        let empty = FfiStr::new("");
        assert!(!empty.is_absent());
        assert_eq!(unsafe { empty.as_str() }.unwrap(), Some(""));
        let text = "a/b";
        assert_eq!(unsafe { FfiStr::new(text).as_str() }.unwrap(), Some("a/b"));
        let invalid = [0xff_u8, 0xfe];
        let invalid = FfiStr {
            ptr: invalid.as_ptr(),
            len: invalid.len(),
        };
        assert!(unsafe { invalid.as_str() }.is_err());
    }

    fn store_with_size(struct_size: u32, abi_major: u16) -> FfiStore {
        unsafe extern "C" fn release(_: *mut c_void) {}
        unsafe extern "C" fn list(
            _: *mut c_void,
            _: *const FfiListRequest,
            _: FfiListCompletion,
        ) -> FfiOperation {
            FfiOperation::NONE
        }
        FfiStore {
            header: FfiHeader {
                abi_major,
                abi_minor: ABI_MINOR,
                struct_size,
            },
            data: ptr::null_mut(),
            release: Some(release),
            block_size: 4096,
            io_parallelism: 8,
            capabilities: 0,
            get: None,
            list: Some(list),
        }
    }

    #[test]
    fn test_read_versioned_store_sizes() {
        let full = size_of::<FfiStore>() as u32;
        let store = unsafe { read_versioned(&store_with_size(full, ABI_MAJOR)) }.unwrap();
        assert!(store.list.is_some());
        assert_eq!(store.block_size, 4096);

        // A producer that stops before `list` (or in the middle of it) has no `list`.
        let without_list = offset_of!(FfiStore, list) as u32;
        for size in [without_list, without_list + 4] {
            let store = unsafe { read_versioned(&store_with_size(size, ABI_MAJOR)) }.unwrap();
            assert!(store.list.is_none(), "struct_size {size}");
            assert_eq!(store.io_parallelism, 8);
        }

        let error =
            unsafe { read_versioned(&store_with_size(without_list - 8, ABI_MAJOR)) }.unwrap_err();
        assert_eq!(
            error,
            VersionError::TooSmall {
                struct_size: without_list - 8,
                min_size: offset_of!(FfiStore, list),
            }
        );
        assert!(error.to_string().contains("smaller than the minimum"));

        let error = unsafe { read_versioned(&store_with_size(full, 2)) }.unwrap_err();
        assert_eq!(error, VersionError::Major { found: 2 });
        assert!(error.to_string().contains("major version 2"));

        let error = unsafe { read_versioned(ptr::null::<FfiStore>()) }.unwrap_err();
        assert_eq!(error, VersionError::Null);
    }

    #[test]
    fn test_read_versioned_ignores_appended_fields() {
        // A newer producer appended a field this build does not know.
        #[repr(C)]
        struct NewerStore {
            store: FfiStore,
            appended: u64,
        }
        let mut newer = NewerStore {
            store: store_with_size(size_of::<NewerStore>() as u32, ABI_MAJOR),
            appended: 7,
        };
        newer.store.header.abi_minor = ABI_MINOR + 1;
        let store = unsafe { read_versioned(ptr::from_ref(&newer).cast::<FfiStore>()) }.unwrap();
        assert!(store.list.is_some());
        assert_eq!(store.header.abi_minor, ABI_MINOR + 1);
        assert_eq!(newer.appended, 7);
    }
}
