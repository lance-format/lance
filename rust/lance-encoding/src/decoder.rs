// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Utilities and traits for scheduling & decoding data
//!
//! Reading data involves two steps: scheduling and decoding.  The
//! scheduling step is responsible for figuring out what data is needed
//! and issuing the appropriate I/O requests.  The decoding step is
//! responsible for taking the loaded data and turning it into Arrow
//! arrays.
//!
//! # Scheduling
//!
//! Scheduling is split into `FieldScheduler` and `PageScheduler`.
//! There is one field scheduler for each output field, which may map to many
//! columns of actual data.  A field scheduler is responsible for figuring out
//! the order in which pages should be scheduled.  Field schedulers then delegate
//! to page schedulers to figure out the I/O requests that need to be made for
//! the page.
//!
//! Page schedulers also create the decoders that will be used to decode the
//! scheduled data.
//!
//! # Decoding
//!
//! Decoders are split into `PhysicalPageDecoder` and
//! [`LogicalPageDecoder`].  Note that both physical and logical decoding
//! happens on a per-page basis.  There is no concept of a "field decoder" or
//! "column decoder".
//!
//! The physical decoders handle lower level encodings.  They have a few advantages:
//!
//!  * They do not need to decode into an Arrow array and so they don't need
//!    to be enveloped into the Arrow filesystem (e.g. Arrow doesn't have a
//!    bit-packed type.  We can use variable-length binary but that is kind
//!    of awkward)
//!  * They can decode into an existing allocation.  This can allow for "page
//!    bridging".  If we are trying to decode into a batch of 1024 rows and
//!    the rows 0..1024 are spread across two pages then we can avoid a memory
//!    copy by allocating once and decoding each page into the outer allocation.
//!    Variable-width full-zip tasks can opt into this path.
//!
//! However, there are some limitations for physical decoders:
//!
//!  * They are constrained to a single column
//!  * The API is more complex
//!
//! The logical decoders are designed to map one or more columns of Lance
//! data into an Arrow array.
//!
//! Typically, a "logical encoding" will have both a logical decoder and a field scheduler.
//! Meanwhile, a "physical encoding" will have a physical decoder but no corresponding field
//! scheduler.
//!
//!
//! # General notes
//!
//! Encodings are typically nested into each other to form a tree.  The top of the tree is
//! the user requested schema.  Each field in that schema is assigned to one top-level logical
//! encoding.  That encoding can then contain other logical encodings or physical encodings.
//! Physical encodings can also contain other physical encodings.
//!
//! So, for example, a single field in the Arrow schema might have the type `List<UInt32>`
//!
//! The encoding tree could then be:
//!
//! root: List (logical encoding)
//!  - indices: Primitive (logical encoding)
//!    - column: Basic (physical encoding)
//!      - validity: Bitmap (physical encoding)
//!      - values: RLE (physical encoding)
//!        - runs: Value (physical encoding)
//!        - values: Value (physical encoding)
//!  - items: Primitive (logical encoding)
//!    - column: Basic (physical encoding)
//!      - values: Value (physical encoding)
//!
//! Note that, in this example, root.items.column does not have a validity because there were
//! no nulls in the page.
//!
//! ## Multiple buffers or multiple columns?
//!
//! Note that there are many different ways we can write encodings.  For example, we might
//! store primitive fields in a single column with two buffers (one for validity and one for
//! values)
//!
//! On the other hand, we could also store a primitive field as two different columns.  One
//! that yields a non-nullable boolean array and one that yields a non-nullable array of items.
//! Then we could combine these two arrays into a single array where the boolean array is the
//! bitmap.  There are a few subtle differences between the approaches:
//!
//! * Storing things as multiple buffers within the same column is generally more efficient and
//!   easier to schedule.  For example, in-batch coalescing is very easy but can only be done
//!   on data that is in the same page.
//! * When things are stored in multiple columns you have to worry about their pages not being
//!   in sync.  In our previous validity / values example this means we might have to do some
//!   memory copies to get the validity array and values arrays to be the same length as
//!   decode.
//! * When things are stored in a single column, projection is impossible.  For example, if we
//!   tried to store all the struct fields in a single column with lots of buffers then we wouldn't
//!   be able to read back individual fields of the struct.
//!
//! The fixed size list decoding is an interesting example because it is actually both a physical
//! encoding and a logical encoding.  A fixed size list of a physical encoding is, itself, a physical
//! encoding (e.g. a fixed size list of doubles).  However, a fixed size list of a logical encoding
//! is a logical encoding (e.g. a fixed size list of structs).
//!
//! # The scheduling loop
//!
//! Reading a Lance file involves both scheduling and decoding.  Its generally expected that these
//! will run as two separate threads.
//!
//! ```text
//!
//!                                    I/O PARALLELISM
//!                       Issues
//!                       Requests   ┌─────────────────┐
//!                                  │                 │        Wait for
//!                       ┌──────────►   I/O Service   ├─────►  Enough I/O ◄─┐
//!                       │          │                 │        For batch    │
//!                       │          └─────────────────┘             │3      │
//!                       │                                          │       │
//!                       │                                          │       │2
//! ┌─────────────────────┴─┐                              ┌─────────▼───────┴┐
//! │                       │                              │                  │Poll
//! │       Batch Decode    │ Decode tasks sent via channel│   Batch Decode   │1
//! │       Scheduler       ├─────────────────────────────►│   Stream         ◄─────
//! │                       │                              │                  │
//! └─────▲─────────────┬───┘                              └─────────┬────────┘
//!       │             │                                            │4
//!       │             │                                            │
//!       └─────────────┘                                   ┌────────┴────────┐
//!  Caller of schedule_range                Buffer polling │                 │
//!  will be scheduler thread                to achieve CPU │ Decode Batch    ├────►
//!  and schedule one decode                 parallelism    │ Task            │
//!  task (and all needed I/O)               (thread per    │                 │
//!  per logical page                         batch)        └─────────────────┘
//! ```
//!
//! The scheduling thread will work through the file from the
//! start to the end as quickly as possible.  Data is scheduled one page at a time in a row-major
//! fashion.  For example, imagine we have a file with the following page structure:
//!
//! ```text
//! Score (Float32)     | C0P0 |
//! Id (16-byte UUID)   | C1P0 | C1P1 | C1P2 | C1P3 |
//! Vector (4096 bytes) | C2P0 | C2P1 | C2P2 | C2P3 | .. | C2P1024 |
//! ```
//!
//! This would be quite common as each of these pages has the same number of bytes.  Let's pretend
//! each page is 1MiB and so there are 256Ki rows of data.  Each page of `Score` has 256Ki rows.
//! Each page of `Id` has 64Ki rows.  Each page of `Vector` has 256 rows.  The scheduler would then
//! schedule in the following order:
//!
//! C0 P0
//! C1 P0
//! C2 P0
//! C2 P1
//! ... (254 pages omitted)
//! C2 P255
//! C1 P1
//! C2 P256
//! ... (254 pages omitted)
//! C2 P511
//! C1 P2
//! C2 P512
//! ... (254 pages omitted)
//! C2 P767
//! C1 P3
//! C2 P768
//! ... (254 pages omitted)
//! C2 P1024
//!
//! This is the ideal scheduling order because it means we can decode complete rows as quickly as possible.
//! Note that the scheduler thread does not need to wait for I/O to happen at any point.  As soon as it starts
//! it will start scheduling one page of I/O after another until it has scheduled the entire file's worth of
//! I/O.  This is slightly different than other file readers which have "row group parallelism" and will
//! typically only schedule X row groups worth of reads at a time.
//!
//! In the near future there will be a backpressure mechanism and so it may need to stop/pause if the compute
//! falls behind.
//!
//! ## Indirect I/O
//!
//! Regrettably, there are times where we cannot know exactly what data we need until we have partially decoded
//! the file.  This happens when we have variable sized list data.  In that case the scheduling task for that
//! page will only schedule the first part of the read (loading the list offsets).  It will then immediately
//! spawn a new tokio task to wait for that I/O and decode the list offsets.  That follow-up task is not part
//! of the scheduling loop or the decode loop.  It is a free task.  Once the list offsets are decoded we submit
//! a follow-up I/O task.  This task is scheduled at a high priority because the decoder is going to need it soon.
//!
//! # The decode loop
//!
//! As soon as the scheduler starts we can start decoding.  Each time we schedule a page we
//! push a decoder for that page's data into a channel.  The decode loop
//! ([`BatchDecodeStream`]) reads from that channel.  Each time it receives a decoder it
//! waits until the decoder has all of its data.  Then it grabs the next decoder.  Once it has
//! enough loaded decoders to complete a batch worth of rows it will spawn a "decode batch task".
//!
//! These batch decode tasks perform the actual CPU work of decoding the loaded data into Arrow
//! arrays.  This may involve signifciant CPU processing like decompression or arithmetic in order
//! to restore the data to its correct in-memory representation.
//!
//! ## Batch size
//!
//! The `BatchDecodeStream` is configured with a batch size.  This does not need to have any
//! relation to the page size(s) used to write the data.  This keeps our compute work completely
//! independent of our I/O work.  We suggest using small batch sizes:
//!
//!  * Batches should fit in CPU cache (at least L3)
//!  * More batches means more opportunity for parallelism
//!  * The "batch overhead" is very small in Lance compared to other formats because it has no
//!    relation to the way the data is stored.

use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, Once, OnceLock};
use std::{ops::Range, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::{ArrayRef, RecordBatch, RecordBatchIterator, RecordBatchReader};
use arrow_schema::{ArrowError, DataType, Field as ArrowField, Fields, Schema as ArrowSchema};
use bytes::Bytes;
use futures::channel::oneshot;
use futures::future::{BoxFuture, Shared};
use futures::stream::{self, BoxStream};
use futures::{FutureExt, StreamExt};
use lance_arrow::DataTypeExt;
use lance_core::cache::{Context, DeepSizeOf, LanceCache};
use lance_core::datatypes::{
    BLOB_DESC_LANCE_FIELD, Field, Schema, validate_fixed_size_list_dimensions,
};
use lance_core::utils::futures::{FinallyStreamExt, StreamOnDropExt};
use lance_core::utils::parse::parse_env_as_bool;
use log::{debug, trace, warn};
use prost::Message;
use tokio::sync::mpsc::error::SendError;
use tokio::sync::mpsc::{self, unbounded_channel};

use lance_core::error::{CloneableError, LanceOptionExt};
use lance_core::{ArrowResult, Error, Result};
use tracing::instrument;

use crate::array_encoding::logical::list::OffsetPageInfo;
use crate::array_encoding::logical::r#struct::{SimpleStructDecoder, SimpleStructScheduler};
use crate::array_encoding::logical::{
    binary::BinaryFieldScheduler, blob::BlobFieldScheduler, list::ListFieldScheduler,
    primitive::PrimitiveFieldScheduler,
};
use crate::array_encoding::v20_budget::{
    V20AdmissionController, V20BudgetConfig, V20CodecMemoryPool,
};
use crate::compression::{
    DecompressionStrategy, DefaultDecompressionStrategy, VariableWidthOffsets,
};
use crate::data::DataBlock;
use crate::encoder::EncodedBatch;
use crate::encodings::logical::fixed_size_list::{
    ReusableFixedSizeListScheduler, StructuralFixedSizeListScheduler,
};
use crate::encodings::logical::list::{ReusableListScheduler, StructuralListScheduler};
use crate::encodings::logical::map::{ReusableMapScheduler, StructuralMapScheduler};
pub use crate::encodings::logical::primitive::PageSchedulerPool as StructuralPageSchedulerPool;
use crate::encodings::logical::primitive::{
    PageSchedulerPool, StructuralPrimitiveFieldScheduler, StructuralSelection,
};
use crate::encodings::logical::r#struct::{
    ReusableStructScheduler, StructuralStructDecoder, StructuralStructScheduler,
};
use crate::format::metadata;
use crate::format::pb::{self, column_encoding};
use crate::repdef::{CompositeRepDefUnraveler, RepDefUnraveler};
use crate::{BufferScheduler, EncodingsIo, SubmittedIoRequest};

pub(crate) mod byte_views;
pub use byte_views::schema as byte_view_schema;
mod late_reads;
mod reservation;

#[doc(hidden)]
pub use reservation::{
    BatchDecodeReservation, BatchDecodeWorkspace, batch_decode_workspace, retain_batch_reservation,
};
use reservation::{DecodeReservation, reserve_batch, run_batch_decode};

pub(crate) use late_reads::LateReadGuard;
use late_reads::{Charge, LateWindow};

/// Candidate batch sizes evaluated during byte-budget planning.
/// Powers of 4, covering 1–16Ki rows in 8 probes.
pub const CANDIDATE_BATCH_SIZES: [u32; 8] = [1, 4, 16, 64, 256, 1024, 4096, 16384];

pub trait SchedulingJob: std::fmt::Debug {
    fn schedule_next(
        &mut self,
        context: &mut SchedulerContext,
        priority: &dyn PriorityRange,
    ) -> Result<ScheduledScanLine>;

    fn num_rows(&self) -> u64;
}

/// Schedules the I/O needed to decode one field.
pub trait FieldScheduler: Send + Sync + std::fmt::Debug {
    fn initialize<'a>(
        &'a self,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>>;

    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn SchedulingJob + 'a>>;

    fn num_rows(&self) -> u64;
}

#[derive(Debug)]
pub struct DecoderReady {
    pub decoder: Box<dyn LogicalPageDecoder>,
    pub path: VecDeque<u32>,
}

/// Stateful decoder for one logical page.
pub trait LogicalPageDecoder: std::fmt::Debug + Send {
    fn accept_child(&mut self, _child: DecoderReady) -> Result<()> {
        Err(Error::internal(format!(
            "The decoder {:?} does not expect children but received a child",
            self
        )))
    }

    fn wait_for_loaded(&'_ mut self, loaded_need: u64) -> BoxFuture<'_, Result<()>>;

    fn rows_loaded(&self) -> u64;

    fn rows_unloaded(&self) -> u64 {
        self.num_rows() - self.rows_loaded()
    }

    fn num_rows(&self) -> u64;

    fn rows_drained(&self) -> u64;

    fn rows_left(&self) -> u64 {
        self.num_rows() - self.rows_drained()
    }

    fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask>;

    /// Plans how many of the requested rows can be decoded into one Arrow array.
    ///
    /// `DrainLimit::rows` and `DrainLimit::bytes` describe the largest prefix
    /// that fits the i32 offset budget. Independent batch-level constraints,
    /// such as dictionary key capacity, are reported separately in
    /// `DrainLimit::dictionary_rows`.
    ///
    /// Most page decoders can always drain the full request and consume no budget.
    /// Decoders that build arrays with i32 offsets (Utf8 / Binary / List) may return
    /// fewer rows so that the concatenated array's offsets stay representable, and
    /// report the budget those rows consume so callers can accumulate across pages.
    fn max_rows_to_drain(&self, num_rows: u64, _byte_budget: u64) -> Result<DrainLimit> {
        Ok(DrainLimit {
            rows: num_rows,
            bytes: 0,
            dictionary_rows: None,
        })
    }

    fn data_type(&self) -> &DataType;
}

/// Result of limiting a drain request to one output array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainLimit {
    /// How many requested rows fit the byte-based i32 offset budget.
    pub rows: u64,
    /// The variable-width bytes (at the most constrained i32-offset nesting level)
    /// those rows consume from the caller's budget.
    pub bytes: u64,
    /// An independent batch-level row limit imposed by dictionary key capacity.
    /// Unlike `rows`, this limit does not accumulate across pages.
    /// Composites that change row coordinates must translate this limit rather
    /// than forwarding it.
    pub dictionary_rows: Option<u64>,
}

/// The byte budget applied to each output batch of an i32-offset column.
///
/// Concatenating decoded pages into one Arrow array fails when a variable-width
/// buffer's offsets exceed `i32::MAX`, so batches are split before that point.
pub(crate) const I32_OFFSET_BYTE_BUDGET: u64 = i32::MAX as u64;

/// Apply a plan to the requested batch size and reserve the selected rows.
///
/// A batch always advances by at least one row: a first row whose (possibly
/// over-estimated) size exceeds the whole budget, or whose nested child cannot fit
/// a declared dictionary key type, is emitted alone. A genuinely oversized value
/// or dictionary then surfaces the same decoding error it always did, while an
/// over-estimated value decodes fine.
fn apply_drain_limit(limit: DrainLimit, requested_rows: u64, rows_remaining: &mut u64) -> u64 {
    if requested_rows == 0 {
        return 0;
    }
    let planned_rows = limit
        .dictionary_rows
        .map(|dictionary_rows| limit.rows.min(dictionary_rows))
        .unwrap_or(limit.rows);
    let rows = planned_rows.clamp(1, requested_rows);
    debug_assert!(rows <= *rows_remaining);
    *rows_remaining -= rows;
    rows
}

/// Returns whether concatenating arrays of this type can overflow an i32 offset buffer.
pub(crate) fn has_i32_offsets(data_type: &DataType) -> bool {
    match data_type {
        DataType::Binary | DataType::Utf8 | DataType::List(_) | DataType::ListView(_) => true,
        DataType::Map(_, _) => true,
        DataType::LargeList(field)
        | DataType::LargeListView(field)
        | DataType::FixedSizeList(field, _) => has_i32_offsets(field.data_type()),
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| has_i32_offsets(field.data_type())),
        DataType::Dictionary(_, values) => has_i32_offsets(values),
        DataType::RunEndEncoded(_, values) => has_i32_offsets(values.data_type()),
        _ => false,
    }
}

// If users are getting batches over 10MiB large then it's time to reduce the batch size
const BATCH_SIZE_BYTES_WARNING: u64 = 10 * 1024 * 1024;
const ENV_LANCE_STRUCTURAL_BATCH_DECODE_SPAWN_MODE: &str =
    "LANCE_STRUCTURAL_BATCH_DECODE_SPAWN_MODE";
const ENV_LANCE_READ_CACHE_REPETITION_INDEX: &str = "LANCE_READ_CACHE_REPETITION_INDEX";
const ENV_LANCE_INLINE_SCHEDULING_THRESHOLD: &str = "LANCE_INLINE_SCHEDULING_THRESHOLD";

// If a request is for at most this many rows we skip the scheduler-task spawn
// and run scheduling inline as part of the `schedule_and_decode` await.
const DEFAULT_INLINE_SCHEDULING_THRESHOLD: u64 = 16 * 1024;

fn default_cache_repetition_index() -> bool {
    static DEFAULT_CACHE_REPETITION_INDEX: OnceLock<bool> = OnceLock::new();
    *DEFAULT_CACHE_REPETITION_INDEX
        .get_or_init(|| parse_env_as_bool(ENV_LANCE_READ_CACHE_REPETITION_INDEX, true))
}

fn structural_batch_decode_spawn_mode() -> Option<bool> {
    static MODE: OnceLock<Option<bool>> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var(ENV_LANCE_STRUCTURAL_BATCH_DECODE_SPAWN_MODE)
            .ok()
            .as_deref()
        {
            Some("always") => Some(true),
            Some("never") => Some(false),
            _ => None,
        }
    })
}

fn inline_scheduling_threshold() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var(ENV_LANCE_INLINE_SCHEDULING_THRESHOLD)
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_INLINE_SCHEDULING_THRESHOLD)
    })
}

/// A page encoding and the metadata used to execute it.
///
/// A file uses the metadata grammar associated with its version: array encodings
/// in 2.0, structural page layouts in 2.1/2.2, and planar page layouts in 2.3.
#[derive(Debug, Clone)]
pub enum PageEncoding {
    /// The frozen 2.0 array grammar.
    Legacy(pb::ArrayEncoding),
    /// Execution metadata decoded from or destined for the stable 2.1/2.2 grammar.
    Structural(Box<metadata::PageLayout>),
    /// The unstable 2.3 independent structure and value planes.
    Planar(Box<crate::format::pb23::PlanarLayout>),
}

impl From<metadata::PageLayout> for PageEncoding {
    fn from(layout: metadata::PageLayout) -> Self {
        Self::Structural(Box::new(layout))
    }
}

impl TryFrom<crate::format::pb21::PageLayout> for PageEncoding {
    type Error = Error;

    fn try_from(layout: crate::format::pb21::PageLayout) -> Result<Self> {
        Ok(Self::Structural(Box::new(layout.try_into()?)))
    }
}

impl From<crate::format::pb23::PlanarLayout> for PageEncoding {
    fn from(layout: crate::format::pb23::PlanarLayout) -> Self {
        Self::Planar(Box::new(layout))
    }
}

impl DeepSizeOf for PageEncoding {
    fn deep_size_of_children(&self, _context: &mut Context) -> usize {
        match self {
            Self::Legacy(encoding) => encoding.encoded_len() * 4,
            Self::Structural(encoding) => encoding.estimated_size(),
            Self::Planar(encoding) => {
                std::mem::size_of::<crate::format::pb23::PlanarLayout>()
                    + encoding.encoded_len() * 4
            }
        }
    }
}

impl PageEncoding {
    pub fn as_legacy(&self) -> &pb::ArrayEncoding {
        match self {
            Self::Legacy(enc) => enc,
            Self::Structural(_) | Self::Planar(_) => panic!("Expected a legacy encoding"),
        }
    }

    pub fn as_structural(&self) -> &metadata::PageLayout {
        match self {
            Self::Structural(enc) => enc,
            Self::Legacy(_) | Self::Planar(_) => panic!("Expected a structural encoding"),
        }
    }

    pub fn is_structural(&self) -> bool {
        matches!(self, Self::Structural(_) | Self::Planar(_))
    }
}

#[doc(hidden)]
pub use crate::encodings::logical::primitive::bounded_count::{
    PageDecodeSizing, bounded_page_decode_bytes, bounded_page_ranges_decode_bytes,
    bounded_page_ranges_decode_bytes_with_sizing, can_inspect_dictionary_keys,
};

/// Metadata describing a page in a file
///
/// This is typically created by reading the metadata section of a Lance file
#[derive(Debug)]
pub struct PageInfo {
    /// The number of rows in the page
    pub num_rows: u64,
    /// The priority (top level row number) of the page
    ///
    /// This is only set in 2.1 files and will be 0 for 2.0 files
    pub priority: u64,
    /// The encoding that explains the buffers in the page
    pub encoding: PageEncoding,
    /// The offsets and sizes of the buffers in the file
    pub buffer_offsets_and_sizes: Arc<[(u64, u64)]>,
}

impl DeepSizeOf for PageInfo {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.encoding.deep_size_of_children(context)
            + self.buffer_offsets_and_sizes.deep_size_of_children(context)
    }
}

/// Metadata describing a column in a file
///
/// This is typically created by reading the metadata section of a Lance file
#[derive(Debug, Clone)]
pub struct ColumnInfo {
    /// The index of the column in the file
    pub index: u32,
    /// The metadata for each page in the column
    pub page_infos: Arc<[PageInfo]>,
    /// File positions and their sizes of the column-level buffers
    pub buffer_offsets_and_sizes: Arc<[(u64, u64)]>,
    pub encoding: pb::ColumnEncoding,
}

impl DeepSizeOf for ColumnInfo {
    fn deep_size_of_children(&self, context: &mut Context) -> usize {
        self.page_infos.deep_size_of_children(context)
            + self.buffer_offsets_and_sizes.deep_size_of_children(context)
            + self.encoding.encoded_len() * 4
    }
}

impl ColumnInfo {
    /// Create a new instance
    pub fn new(
        index: u32,
        page_infos: Arc<[PageInfo]>,
        buffer_offsets_and_sizes: Vec<(u64, u64)>,
        encoding: pb::ColumnEncoding,
    ) -> Self {
        Self {
            index,
            page_infos,
            buffer_offsets_and_sizes: buffer_offsets_and_sizes.into_boxed_slice().into(),
            encoding,
        }
    }

    pub fn is_structural(&self) -> bool {
        self.page_infos
            // Can just look at the first since all should be the same
            .first()
            .map(|page| page.encoding.is_structural())
            .unwrap_or(false)
    }
}

enum RootScheduler {
    Structural(Box<dyn StructuralFieldScheduler>),
    Array(Arc<dyn FieldScheduler>),
}

impl RootScheduler {
    fn as_array(&self) -> &Arc<dyn FieldScheduler> {
        match self {
            Self::Structural(_) => panic!("Expected an array scheduler"),
            Self::Array(s) => s,
        }
    }

    fn as_structural(&self) -> &dyn StructuralFieldScheduler {
        match self {
            Self::Structural(s) => s.as_ref(),
            Self::Array(_) => panic!("Expected a structural scheduler"),
        }
    }
}

/// The scheduler for decoding batches
///
/// Lance decoding is done in two steps, scheduling, and decoding.  The
/// scheduling tends to be lightweight and should quickly figure what data
/// is needed from the disk issue the appropriate I/O requests.  A decode task is
/// created to eventually decode the data (once it is loaded) and scheduling
/// moves on to scheduling the next page.
///
/// Meanwhile, it's expected that a decode stream will be setup to run at the
/// same time.  Decode tasks take the data that is loaded and turn it into
/// Arrow arrays.
///
/// This approach allows us to keep our I/O parallelism and CPU parallelism
/// completely separate since those are often two very different values.
///
/// Backpressure should be achieved via the I/O service.  Requests that are
/// issued will pile up if the decode stream is not polling quickly enough.
/// The [`crate::EncodingsIo::submit_request`] function should return a pending
/// future once there are too many I/O requests in flight.
///
/// TODO: Implement backpressure
pub struct DecodeBatchScheduler {
    root_scheduler: RootScheduler,
    pub root_fields: Fields,
    cache: Arc<LanceCache>,
    /// For a 2.0 list page's items, the batch of the run that scheduled the list,
    /// which is also the `io` the items are scheduled on. `None` for any other run
    /// and for list items whose reads bypass backpressure; those runs collect their
    /// reads in a batch of their own.
    outer_batch: Option<Arc<RequestBatch>>,
    v20_admission: Option<Arc<V20AdmissionController>>,
}

pub struct ColumnInfoIter<'a> {
    column_infos: Vec<Arc<ColumnInfo>>,
    column_indices: &'a [u32],
    column_info_pos: usize,
    column_indices_pos: usize,
}

impl<'a> ColumnInfoIter<'a> {
    pub fn new(column_infos: Vec<Arc<ColumnInfo>>, column_indices: &'a [u32]) -> Self {
        let initial_pos = column_indices.first().copied().unwrap_or(0) as usize;
        Self {
            column_infos,
            column_indices,
            column_info_pos: initial_pos,
            column_indices_pos: 0,
        }
    }

    pub fn peek(&self) -> &Arc<ColumnInfo> {
        &self.column_infos[self.column_info_pos]
    }

    pub fn peek_transform(&mut self, transform: impl FnOnce(Arc<ColumnInfo>) -> Arc<ColumnInfo>) {
        let column_info = self.column_infos[self.column_info_pos].clone();
        let transformed = transform(column_info);
        self.column_infos[self.column_info_pos] = transformed;
    }

    pub fn expect_next(&mut self) -> Result<&Arc<ColumnInfo>> {
        self.next().ok_or_else(|| {
            Error::invalid_input(
                "there were more fields in the schema than provided column indices / infos",
            )
        })
    }

    fn next(&mut self) -> Option<&Arc<ColumnInfo>> {
        if self.column_info_pos < self.column_infos.len() {
            let info = &self.column_infos[self.column_info_pos];
            self.column_info_pos += 1;
            Some(info)
        } else {
            None
        }
    }

    pub(crate) fn next_top_level(&mut self) {
        self.column_indices_pos += 1;
        if self.column_indices_pos < self.column_indices.len() {
            self.column_info_pos = self.column_indices[self.column_indices_pos] as usize;
        } else {
            self.column_info_pos = self.column_infos.len();
        }
    }
}

/// These contain the file buffers shared across the entire file
#[derive(Clone, Copy, Debug)]
pub struct FileBuffers<'a> {
    pub positions_and_sizes: &'a [(u64, u64)],
}

/// These contain the file buffers and also buffers specific to a column
#[derive(Clone, Copy, Debug)]
pub struct ColumnBuffers<'a, 'b> {
    pub file_buffers: FileBuffers<'a>,
    pub positions_and_sizes: &'b [(u64, u64)],
}

/// These contain the file & column buffers and also buffers specific to a page
#[derive(Clone, Copy, Debug)]
pub struct PageBuffers<'a, 'b, 'c> {
    pub column_buffers: ColumnBuffers<'a, 'b>,
    pub positions_and_sizes: &'c [(u64, u64)],
}

/// The core decoder strategy handles all the various Arrow types
#[derive(Debug)]
pub struct CoreFieldDecoderStrategy {
    pub validate_data: bool,
    pub decompressor_strategy: Arc<dyn DecompressionStrategy>,
    pub cache_repetition_index: bool,
    /// Structural properties requested for list field IDs.
    pub list_structure: Arc<std::collections::BTreeMap<i32, ListReadMode>>,
}

impl Default for CoreFieldDecoderStrategy {
    fn default() -> Self {
        Self {
            validate_data: false,
            decompressor_strategy: Arc::new(DefaultDecompressionStrategy {}),
            cache_repetition_index: false,
            list_structure: Default::default(),
        }
    }
}

impl CoreFieldDecoderStrategy {
    /// Create a new strategy with cache_repetition_index enabled
    pub fn with_cache_repetition_index(mut self, cache_repetition_index: bool) -> Self {
        self.cache_repetition_index = cache_repetition_index;
        self
    }

    /// Create a new strategy from decoder config
    pub fn from_decoder_config(config: &DecoderConfig) -> Self {
        Self {
            validate_data: config.validate_on_decode,
            decompressor_strategy: Arc::new(DefaultDecompressionStrategy {}),
            cache_repetition_index: config.cache_repetition_index,
            list_structure: config.list_structure.clone(),
        }
    }

    /// This is just a sanity check to ensure there is no "wrapped encodings"
    /// that haven't been handled.
    fn ensure_values_encoded(column_info: &ColumnInfo, field_name: &str) -> Result<()> {
        let column_encoding = column_info
            .encoding
            .column_encoding
            .as_ref()
            .ok_or_else(|| {
                Error::invalid_input(format!(
                    "the column at index {} was missing a ColumnEncoding",
                    column_info.index
                ))
            })?;
        if matches!(
            column_encoding,
            pb::column_encoding::ColumnEncoding::Values(_)
        ) {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "the column at index {} mapping to the input field {} has column encoding {:?} and no decoder is registered to handle it",
                column_info.index, field_name, column_encoding
            )))
        }
    }

    fn is_structural_primitive(data_type: &DataType) -> bool {
        if data_type.is_primitive() {
            true
        } else {
            match data_type {
                // DataType::is_primitive doesn't consider these primitive but we do
                DataType::Dictionary(_, value_type) => Self::is_structural_primitive(value_type),
                DataType::Boolean
                | DataType::Null
                | DataType::FixedSizeBinary(_)
                | DataType::Binary
                | DataType::LargeBinary
                | DataType::Utf8
                | DataType::LargeUtf8 => true,
                DataType::FixedSizeList(inner, _) => {
                    Self::is_structural_primitive(inner.data_type())
                }
                _ => false,
            }
        }
    }

    fn is_array_primitive(data_type: &DataType) -> bool {
        if data_type.is_primitive() {
            true
        } else {
            match data_type {
                // DataType::is_primitive doesn't consider these primitive but we do
                DataType::Boolean | DataType::Null | DataType::FixedSizeBinary(_) => true,
                DataType::FixedSizeList(inner, _) => Self::is_array_primitive(inner.data_type()),
                _ => false,
            }
        }
    }

    fn create_primitive_scheduler(
        &self,
        field: &Field,
        column: &ColumnInfo,
        buffers: FileBuffers,
        v20_ctx: Option<(V20BudgetConfig, &Arc<V20CodecMemoryPool>)>,
    ) -> Result<Box<dyn FieldScheduler>> {
        Self::ensure_values_encoded(column, &field.name)?;
        // Primitive fields map to a single column
        let column_buffers = ColumnBuffers {
            file_buffers: buffers,
            positions_and_sizes: &column.buffer_offsets_and_sizes,
        };
        Ok(Box::new(PrimitiveFieldScheduler::new_with_budget(
            column.index,
            field.data_type(),
            column.page_infos.clone(),
            column_buffers,
            self.validate_data,
            v20_ctx.map(|(b, _)| b),
            v20_ctx.map(|(_, p)| p),
        )))
    }

    /// The legacy `ArrayEncoding` carried by a page, if the file provides one.
    ///
    /// Callers in the v2.0 scheduler only see legacy pages, but the encoding comes
    /// from the file: a page that claims a structural layout, or omits the inner
    /// oneof, must be reported rather than unwrapped.
    fn legacy_array_encoding(
        page_encoding: &PageEncoding,
    ) -> Option<&pb::array_encoding::ArrayEncoding> {
        match page_encoding {
            PageEncoding::Legacy(encoding) => encoding.array_encoding.as_ref(),
            PageEncoding::Structural(_) | PageEncoding::Planar(_) => None,
        }
    }

    /// Helper method to verify the page encoding of a struct header column
    fn check_simple_struct(column_info: &ColumnInfo, field_name: &str) -> Result<()> {
        Self::ensure_values_encoded(column_info, field_name)?;
        if column_info.page_infos.len() != 1 {
            return Err(Error::invalid_input_source(format!("Due to schema we expected a struct column but we received a column with {} pages and right now we only support struct columns with 1 page", column_info.page_infos.len()).into()));
        }
        let encoding = &column_info.page_infos[0].encoding;
        let array_encoding = Self::legacy_array_encoding(encoding).ok_or_else(|| {
            Error::invalid_input(format!(
                "the column at index {} mapping to the input field {} is missing a legacy array encoding",
                column_info.index, field_name
            ))
        })?;
        match array_encoding {
            pb::array_encoding::ArrayEncoding::Struct(_) => Ok(()),
            _ => Err(Error::invalid_input_source(format!("Expected a struct encoding because we have a struct field in the schema but got the encoding {:?}", encoding).into())),
        }
    }

    fn check_packed_struct(column_info: &ColumnInfo) -> Result<bool> {
        let Some(page) = column_info.page_infos.first() else {
            return Err(Error::invalid_input(format!(
                "the column at index {} has no pages",
                column_info.index
            )));
        };
        Ok(matches!(
            Self::legacy_array_encoding(&page.encoding),
            Some(pb::array_encoding::ArrayEncoding::PackedStruct(_))
        ))
    }

    fn create_list_scheduler(
        &self,
        list_field: &Field,
        column_infos: &mut ColumnInfoIter,
        buffers: FileBuffers,
        offsets_column: &ColumnInfo,
        v20_ctx: Option<(V20BudgetConfig, &Arc<V20CodecMemoryPool>)>,
    ) -> Result<Box<dyn FieldScheduler>> {
        Self::ensure_values_encoded(offsets_column, &list_field.name)?;
        let offsets_column_buffers = ColumnBuffers {
            file_buffers: buffers,
            positions_and_sizes: &offsets_column.buffer_offsets_and_sizes,
        };
        let items_field = &list_field.children[0];
        let items_scheduler = self
            .create_array_field_scheduler(items_field, column_infos, buffers, v20_ctx)
            .map_err(|source| wrap_scheduler_error(items_field, source))?;

        let mut inner_infos = Vec::with_capacity(offsets_column.page_infos.len());
        let mut null_offset_adjustments = Vec::with_capacity(offsets_column.page_infos.len());
        for (page_index, offsets_page) in offsets_column
            .page_infos
            .iter()
            .enumerate()
            .filter(|(_, offsets_page)| offsets_page.num_rows > 0)
        {
            let PageEncoding::Legacy(pb::ArrayEncoding {
                array_encoding: Some(pb::array_encoding::ArrayEncoding::List(list_encoding)),
            }) = &offsets_page.encoding
            else {
                return Err(Error::invalid_input(format!(
                    "expected list encoding for field '{}' in column {}, page {} but got {:?}",
                    list_field.name, offsets_column.index, page_index, offsets_page.encoding
                )));
            };
            let offsets_encoding = list_encoding.offsets.as_ref().ok_or_else(|| {
                Error::invalid_input(format!(
                    "list encoding for field '{}' in column {}, page {} is missing its offsets encoding",
                    list_field.name, offsets_column.index, page_index
                ))
            })?;
            inner_infos.push(PageInfo {
                buffer_offsets_and_sizes: offsets_page.buffer_offsets_and_sizes.clone(),
                encoding: PageEncoding::Legacy(offsets_encoding.as_ref().clone()),
                num_rows: offsets_page.num_rows,
                priority: 0,
            });
            null_offset_adjustments.push(OffsetPageInfo {
                offsets_in_page: offsets_page.num_rows,
                null_offset_adjustment: list_encoding.null_offset_adjustment,
                num_items_referenced_by_page: list_encoding.num_items,
            });
        }
        let inner = Arc::new(PrimitiveFieldScheduler::new_with_budget(
            offsets_column.index,
            DataType::UInt64,
            Arc::from(inner_infos.into_boxed_slice()),
            offsets_column_buffers,
            self.validate_data,
            v20_ctx.map(|(b, _)| b),
            v20_ctx.map(|(_, p)| p),
        )) as Arc<dyn FieldScheduler>;
        let items_field = match list_field.data_type() {
            DataType::List(inner) => inner,
            DataType::LargeList(inner) => inner,
            _ => unreachable!(),
        };
        let offset_type = if matches!(list_field.data_type(), DataType::List(_)) {
            DataType::Int32
        } else {
            DataType::Int64
        };
        Ok(Box::new(ListFieldScheduler::new(
            inner,
            items_scheduler.into(),
            items_field,
            offset_type,
            null_offset_adjustments,
        )))
    }

    fn unwrap_blob(column_info: &ColumnInfo) -> Result<Option<ColumnInfo>> {
        let Some(column_encoding) = column_info.encoding.column_encoding.as_ref() else {
            return Err(Error::invalid_input(format!(
                "the column at index {} was missing a ColumnEncoding",
                column_info.index
            )));
        };
        let column_encoding::ColumnEncoding::Blob(blob) = column_encoding else {
            return Ok(None);
        };
        let inner = blob.inner.as_ref().ok_or_else(|| {
            Error::invalid_input(format!(
                "the Blob column at index {} is missing its inner encoding",
                column_info.index
            ))
        })?;
        let mut column_info = column_info.clone();
        column_info.encoding = inner.as_ref().clone();
        Ok(Some(column_info))
    }

    fn create_structural_field_scheduler(
        &self,
        field: &Field,
        column_infos: &mut ColumnInfoIter,
    ) -> Result<Box<dyn StructuralFieldScheduler>> {
        self.create_structural_field_scheduler_with_mode(field, column_infos, None, 0)
    }

    fn create_structural_field_scheduler_pooled(
        &self,
        field: &Field,
        column_infos: &mut ColumnInfoIter,
        page_pool: &PageSchedulerPool,
    ) -> Result<Box<dyn ReusableFieldScheduler>> {
        self.create_reusable_field_scheduler_with_mode(field, column_infos, None, 0, page_pool)
    }

    /// `num_layers` is the number of validity and list layers the pages of `field` store:
    /// one for the field and one for each of its parents. It is 0 for the root.
    fn create_reusable_field_scheduler_with_mode(
        &self,
        field: &Field,
        column_infos: &mut ColumnInfoIter,
        inherited_mode: Option<ListReadMode>,
        num_layers: usize,
        page_pool: &PageSchedulerPool,
    ) -> Result<Box<dyn ReusableFieldScheduler>> {
        let mode = self
            .list_structure
            .get(&field.id)
            .copied()
            .or(inherited_mode);
        let data_type = field.data_type();
        validate_fixed_size_list_dimensions(&field.name, &data_type)?;
        if Self::is_structural_primitive(&data_type) {
            let column_info = column_infos.expect_next()?.clone();
            let scheduler = Box::new(StructuralPrimitiveFieldScheduler::try_new_pooled(
                column_info,
                self.decompressor_strategy.clone(),
                self.cache_repetition_index,
                field,
                num_layers,
                mode,
                page_pool,
            )?) as Box<dyn ReusableFieldScheduler>;
            column_infos.next_top_level();
            return Ok(scheduler);
        }
        match &data_type {
            DataType::Struct(fields) => {
                if field.is_packed_struct()
                    || (fields.is_empty() && !field.metadata.contains_key("__lance_decoder_root"))
                {
                    let column_info = column_infos.expect_next()?.clone();
                    let scheduler = Box::new(StructuralPrimitiveFieldScheduler::try_new_pooled(
                        column_info,
                        self.decompressor_strategy.clone(),
                        self.cache_repetition_index,
                        field,
                        num_layers,
                        mode,
                        page_pool,
                    )?) as Box<dyn ReusableFieldScheduler>;
                    column_infos.next_top_level();
                    return Ok(scheduler);
                }
                if field.is_blob() {
                    let column_info = column_infos.peek();
                    if column_info.page_infos.iter().any(|page| {
                        matches!(
                            &page.encoding,
                            PageEncoding::Structural(layout)
                                if matches!(
                                    layout.layout,
                                    Some(metadata::page_layout::Layout::BlobLayout(_))
                                )
                        )
                    }) {
                        let column_info = column_infos.expect_next()?.clone();
                        let scheduler = Box::new(StructuralPrimitiveFieldScheduler::try_new_pooled(
                            column_info,
                            self.decompressor_strategy.clone(),
                            self.cache_repetition_index,
                            field,
                            num_layers,
                            mode,
                            page_pool,
                        )?)
                            as Box<dyn ReusableFieldScheduler>;
                        column_infos.next_top_level();
                        return Ok(scheduler);
                    }
                }

                let mut child_schedulers = Vec::with_capacity(field.children.len());
                for child_field in field.children.iter() {
                    let field_scheduler = self
                        .create_reusable_field_scheduler_with_mode(
                            child_field,
                            column_infos,
                            mode.map(|_| ListReadMode::Length),
                            num_layers + 1,
                            page_pool,
                        )
                        .map_err(|source| wrap_scheduler_error(child_field, source))?;
                    child_schedulers.push(field_scheduler);
                }

                let fields = fields.clone();
                Ok(
                    Box::new(ReusableStructScheduler::new(child_schedulers, fields))
                        as Box<dyn ReusableFieldScheduler>,
                )
            }
            DataType::List(_) | DataType::LargeList(_) => {
                let child = field.children.first().expect_ok()?;
                let child_mode = mode.map(|mode| {
                    if inherited_mode.is_none() {
                        mode
                    } else {
                        ListReadMode::Length
                    }
                });
                let child_scheduler = self
                    .create_reusable_field_scheduler_with_mode(
                        child,
                        column_infos,
                        child_mode,
                        num_layers + 1,
                        page_pool,
                    )
                    .map_err(|source| wrap_scheduler_error(child, source))?;
                Ok(Box::new(ReusableListScheduler::new(child_scheduler))
                    as Box<dyn ReusableFieldScheduler>)
            }
            DataType::FixedSizeList(inner, dimension)
                if matches!(inner.data_type(), DataType::Struct(_)) =>
            {
                let child = field.children.first().expect_ok()?;
                let child_scheduler = self
                    .create_reusable_field_scheduler_with_mode(
                        child,
                        column_infos,
                        mode.map(|_| ListReadMode::Length),
                        num_layers + 1,
                        page_pool,
                    )
                    .map_err(|source| wrap_scheduler_error(child, source))?;
                Ok(Box::new(ReusableFixedSizeListScheduler::new(
                    child_scheduler,
                    *dimension,
                )) as Box<dyn ReusableFieldScheduler>)
            }
            DataType::Map(_, keys_sorted) => {
                if *keys_sorted {
                    return Err(Error::not_supported_source(
                        format!(
                            "Map data type is not supported with keys_sorted=true now, current value is {}",
                            *keys_sorted
                        )
                        .into(),
                    ));
                }
                let entries_child = field.children.first().expect_ok()?;
                let child_scheduler = self
                    .create_reusable_field_scheduler_with_mode(
                        entries_child,
                        column_infos,
                        mode.map(|_| ListReadMode::Length),
                        num_layers + 1,
                        page_pool,
                    )
                    .map_err(|source| wrap_scheduler_error(entries_child, source))?;
                Ok(Box::new(ReusableMapScheduler::new(child_scheduler))
                    as Box<dyn ReusableFieldScheduler>)
            }
            _ => todo!("create_reusable_field_scheduler for {}", data_type),
        }
    }

    fn create_structural_field_scheduler_with_mode(
        &self,
        field: &Field,
        column_infos: &mut ColumnInfoIter,
        inherited_mode: Option<ListReadMode>,
        num_layers: usize,
    ) -> Result<Box<dyn StructuralFieldScheduler>> {
        let mode = self
            .list_structure
            .get(&field.id)
            .copied()
            .or(inherited_mode);
        let data_type = field.data_type();
        validate_fixed_size_list_dimensions(&field.name, &data_type)?;
        if Self::is_structural_primitive(&data_type) {
            let column_info = column_infos.expect_next()?.clone();
            let scheduler = Box::new(
                StructuralPrimitiveFieldScheduler::try_new_lazy(
                    column_info,
                    self.decompressor_strategy.clone(),
                    self.cache_repetition_index,
                    field,
                )?
                .with_optional_list_read_mode(mode),
            ) as Box<dyn StructuralFieldScheduler>;

            // advance to the next top level column
            column_infos.next_top_level();

            return Ok(scheduler);
        }
        match &data_type {
            DataType::Struct(fields) => {
                if field.is_packed_struct()
                    || (fields.is_empty() && !field.metadata.contains_key("__lance_decoder_root"))
                {
                    // Packed struct
                    let column_info = column_infos.expect_next()?.clone();
                    let scheduler = Box::new(
                        StructuralPrimitiveFieldScheduler::try_new_lazy(
                            column_info,
                            self.decompressor_strategy.clone(),
                            self.cache_repetition_index,
                            field,
                        )?
                        .with_num_layers(num_layers)
                        .with_optional_list_read_mode(mode),
                    ) as Box<dyn StructuralFieldScheduler>;

                    // advance to the next top level column
                    column_infos.next_top_level();

                    return Ok(scheduler);
                }
                // Maybe a blob descriptions struct?
                if field.is_blob() {
                    let column_info = column_infos.peek();
                    if column_info.page_infos.iter().any(|page| {
                        matches!(
                            &page.encoding,
                            PageEncoding::Structural(layout)
                                if matches!(
                                    layout.layout,
                                    Some(metadata::page_layout::Layout::BlobLayout(_))
                                )
                        )
                    }) {
                        let column_info = column_infos.expect_next()?.clone();
                        let scheduler = Box::new(
                            StructuralPrimitiveFieldScheduler::try_new_lazy(
                                column_info,
                                self.decompressor_strategy.clone(),
                                self.cache_repetition_index,
                                field,
                            )?
                            .with_optional_list_read_mode(mode),
                        )
                            as Box<dyn StructuralFieldScheduler>;
                        column_infos.next_top_level();
                        return Ok(scheduler);
                    }
                }

                let mut child_schedulers = Vec::with_capacity(field.children.len());
                for child_field in field.children.iter() {
                    let field_scheduler = self
                        .create_structural_field_scheduler_with_mode(
                            child_field,
                            column_infos,
                            mode.map(|_| ListReadMode::Length),
                            num_layers + 1,
                        )
                        .map_err(|source| wrap_scheduler_error(child_field, source))?;
                    child_schedulers.push(field_scheduler);
                }

                let fields = fields.clone();
                Ok(
                    Box::new(StructuralStructScheduler::new(child_schedulers, fields))
                        as Box<dyn StructuralFieldScheduler>,
                )
            }
            DataType::List(_) | DataType::LargeList(_) => {
                let child = field.children.first().expect_ok()?;
                let child_mode = mode.map(|mode| {
                    if inherited_mode.is_none() {
                        mode
                    } else {
                        ListReadMode::Length
                    }
                });
                let child_scheduler = self
                    .create_structural_field_scheduler_with_mode(
                        child,
                        column_infos,
                        child_mode,
                        num_layers + 1,
                    )
                    .map_err(|source| wrap_scheduler_error(child, source))?;
                Ok(Box::new(StructuralListScheduler::new(child_scheduler))
                    as Box<dyn StructuralFieldScheduler>)
            }
            DataType::FixedSizeList(inner, dimension)
                if matches!(inner.data_type(), DataType::Struct(_)) =>
            {
                let child = field.children.first().expect_ok()?;
                let child_scheduler = self
                    .create_structural_field_scheduler_with_mode(
                        child,
                        column_infos,
                        mode.map(|_| ListReadMode::Length),
                        num_layers + 1,
                    )
                    .map_err(|source| wrap_scheduler_error(child, source))?;
                Ok(Box::new(StructuralFixedSizeListScheduler::new(
                    child_scheduler,
                    *dimension,
                )) as Box<dyn StructuralFieldScheduler>)
            }
            DataType::Map(_, keys_sorted) => {
                // TODO: We only support keys_sorted=false for now,
                //  because converting a rust arrow map field to the python arrow field will
                //  lose the keys_sorted property.
                if *keys_sorted {
                    return Err(Error::not_supported_source(format!("Map data type is not supported with keys_sorted=true now, current value is {}", *keys_sorted).into()));
                }
                let entries_child = field.children.first().expect_ok()?;
                let child_scheduler = self
                    .create_structural_field_scheduler_with_mode(
                        entries_child,
                        column_infos,
                        mode.map(|_| ListReadMode::Length),
                        num_layers + 1,
                    )
                    .map_err(|source| wrap_scheduler_error(entries_child, source))?;
                Ok(Box::new(StructuralMapScheduler::new(child_scheduler))
                    as Box<dyn StructuralFieldScheduler>)
            }
            _ => todo!("create_structural_field_scheduler for {}", data_type),
        }
    }

    fn create_array_field_scheduler(
        &self,
        field: &Field,
        column_infos: &mut ColumnInfoIter,
        buffers: FileBuffers,
        v20_ctx: Option<(V20BudgetConfig, &Arc<V20CodecMemoryPool>)>,
    ) -> Result<Box<dyn FieldScheduler>> {
        let data_type = field.data_type();
        validate_fixed_size_list_dimensions(&field.name, &data_type)?;
        if Self::is_array_primitive(&data_type) {
            let column_info = column_infos.expect_next()?;
            let scheduler =
                self.create_primitive_scheduler(field, column_info, buffers, v20_ctx)?;
            return Ok(scheduler);
        } else if data_type.is_binary_like() {
            let column_info = column_infos.expect_next()?.clone();
            // Column is blob and user is asking for binary data
            if let Some(blob_col) = Self::unwrap_blob(column_info.as_ref())? {
                let desc_scheduler = self.create_primitive_scheduler(
                    &BLOB_DESC_LANCE_FIELD,
                    &blob_col,
                    buffers,
                    v20_ctx,
                )?;
                let blob_scheduler = Box::new(BlobFieldScheduler::new(desc_scheduler.into()));
                return Ok(blob_scheduler);
            }
            if let Some(page_info) = column_info.page_infos.first() {
                if matches!(
                    page_info.encoding.as_legacy(),
                    pb::ArrayEncoding {
                        array_encoding: Some(pb::array_encoding::ArrayEncoding::List(..))
                    }
                ) {
                    let list_type = if matches!(data_type, DataType::Utf8 | DataType::Binary) {
                        DataType::List(Arc::new(ArrowField::new("item", DataType::UInt8, false)))
                    } else {
                        DataType::LargeList(Arc::new(ArrowField::new(
                            "item",
                            DataType::UInt8,
                            false,
                        )))
                    };
                    let list_field = Field::try_from(ArrowField::new(
                        field.name.clone(),
                        list_type,
                        field.nullable,
                    ))
                    .unwrap();
                    let list_scheduler = self.create_list_scheduler(
                        &list_field,
                        column_infos,
                        buffers,
                        &column_info,
                        v20_ctx,
                    )?;
                    let binary_scheduler = Box::new(BinaryFieldScheduler::new(
                        list_scheduler.into(),
                        field.data_type(),
                    ));
                    return Ok(binary_scheduler);
                } else {
                    let scheduler =
                        self.create_primitive_scheduler(field, &column_info, buffers, v20_ctx)?;
                    return Ok(scheduler);
                }
            } else {
                return self.create_primitive_scheduler(field, &column_info, buffers, v20_ctx);
            }
        }
        match &data_type {
            DataType::FixedSizeList(inner, _dimension) => {
                // A fixed size list column could either be a physical or a logical decoder
                // depending on the child data type.
                if Self::is_array_primitive(inner.data_type()) {
                    let primitive_col = column_infos.expect_next()?;
                    let scheduler =
                        self.create_primitive_scheduler(field, primitive_col, buffers, v20_ctx)?;
                    Ok(scheduler)
                } else {
                    todo!()
                }
            }
            DataType::Dictionary(_key_type, value_type) => {
                if Self::is_array_primitive(value_type) || value_type.is_binary_like() {
                    let primitive_col = column_infos.expect_next()?;
                    let scheduler =
                        self.create_primitive_scheduler(field, primitive_col, buffers, v20_ctx)?;
                    Ok(scheduler)
                } else {
                    Err(Error::not_supported_source(
                        format!(
                            "No way to decode into a dictionary field of type {}",
                            value_type
                        )
                        .into(),
                    ))
                }
            }
            DataType::List(_) | DataType::LargeList(_) => {
                let offsets_column = column_infos.expect_next()?.clone();
                column_infos.next_top_level();
                self.create_list_scheduler(field, column_infos, buffers, &offsets_column, v20_ctx)
            }
            DataType::Struct(fields) => {
                let column_info = column_infos.expect_next()?;

                // Column is blob and user is asking for descriptions
                if let Some(blob_col) = Self::unwrap_blob(column_info.as_ref())? {
                    // Can use primitive scheduler here since descriptions are always packed struct
                    return self.create_primitive_scheduler(field, &blob_col, buffers, v20_ctx);
                }

                if Self::check_packed_struct(column_info)? {
                    // use packed struct encoding
                    self.create_primitive_scheduler(field, column_info, buffers, v20_ctx)
                } else {
                    // use default struct encoding
                    Self::check_simple_struct(column_info, &field.name)?;
                    let num_rows = column_info
                        .page_infos
                        .iter()
                        .map(|page| page.num_rows)
                        .sum();
                    let mut child_schedulers = Vec::with_capacity(field.children.len());
                    for child_field in &field.children {
                        column_infos.next_top_level();
                        let field_scheduler = self
                            .create_array_field_scheduler(
                                child_field,
                                column_infos,
                                buffers,
                                v20_ctx,
                            )
                            .map_err(|source| wrap_scheduler_error(child_field, source))?;
                        child_schedulers.push(Arc::from(field_scheduler));
                    }

                    let fields = fields.clone();
                    Ok(Box::new(SimpleStructScheduler::new(
                        child_schedulers,
                        fields,
                        num_rows,
                    )))
                }
            }
            // TODO: Still need support for RLE
            _ => todo!(),
        }
    }
}

/// Create's a dummy ColumnInfo for the root column
fn root_column(num_rows: u64) -> ColumnInfo {
    let num_root_pages = num_rows.div_ceil(u32::MAX as u64);
    let final_page_num_rows = num_rows % (u32::MAX as u64);
    let root_pages = (0..num_root_pages)
        .map(|i| PageInfo {
            num_rows: if i == num_root_pages - 1 {
                final_page_num_rows
            } else {
                u64::MAX
            },
            encoding: PageEncoding::Legacy(pb::ArrayEncoding {
                array_encoding: Some(pb::array_encoding::ArrayEncoding::Struct(
                    pb::SimpleStruct {},
                )),
            }),
            priority: 0, // not used by the array scheduler
            buffer_offsets_and_sizes: Arc::new([]),
        })
        .collect::<Vec<_>>();
    ColumnInfo {
        buffer_offsets_and_sizes: Arc::new([]),
        encoding: pb::ColumnEncoding {
            column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
        },
        index: u32::MAX,
        page_infos: Arc::from(root_pages),
    }
}

pub enum RootDecoder {
    Structural(StructuralStructDecoder),
    Array(SimpleStructDecoder),
}

impl RootDecoder {
    pub fn into_structural(self) -> StructuralStructDecoder {
        match self {
            Self::Structural(decoder) => decoder,
            Self::Array(_) => panic!("Expected a structural decoder"),
        }
    }

    pub fn into_array(self) -> SimpleStructDecoder {
        match self {
            Self::Array(decoder) => decoder,
            Self::Structural(_) => panic!("Expected an array decoder"),
        }
    }
}

impl DecodeBatchScheduler {
    /// Creates a new decode scheduler with the expected schema and the column
    /// metadata of the file.
    #[allow(clippy::too_many_arguments)]
    pub async fn try_new<'a>(
        schema: &'a Schema,
        column_indices: &[u32],
        column_infos: &[Arc<ColumnInfo>],
        file_buffer_positions_and_sizes: &'a Vec<(u64, u64)>,
        num_rows: u64,
        decoder_plugins: Arc<DecoderPlugins>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        filter: &FilterExpression,
        decoder_config: &DecoderConfig,
    ) -> Result<Self> {
        Self::try_new_with_ranges(
            schema,
            column_indices,
            column_infos,
            file_buffer_positions_and_sizes,
            num_rows,
            decoder_plugins,
            io,
            cache,
            None,
            filter,
            decoder_config,
        )
        .await
    }

    /// Creates a decode scheduler and initializes only pages overlapping known ranges.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn try_new_with_ranges<'a>(
        schema: &'a Schema,
        column_indices: &[u32],
        column_infos: &[Arc<ColumnInfo>],
        file_buffer_positions_and_sizes: &'a Vec<(u64, u64)>,
        num_rows: u64,
        decoder_plugins: Arc<DecoderPlugins>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        requested_ranges: Option<&[Range<u64>]>,
        filter: &FilterExpression,
        decoder_config: &DecoderConfig,
    ) -> Result<Self> {
        Self::try_new_with_ranges_and_v20_admission(
            schema,
            column_indices,
            column_infos,
            file_buffer_positions_and_sizes,
            num_rows,
            decoder_plugins,
            io,
            cache,
            requested_ranges,
            filter,
            decoder_config,
            None,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn try_new_with_ranges_and_v20_admission<'a>(
        schema: &'a Schema,
        column_indices: &[u32],
        column_infos: &[Arc<ColumnInfo>],
        file_buffer_positions_and_sizes: &'a Vec<(u64, u64)>,
        num_rows: u64,
        _decoder_plugins: Arc<DecoderPlugins>,
        io: Arc<dyn EncodingsIo>,
        cache: Arc<LanceCache>,
        // The top-level row ranges that will be scheduled, if known. This lets
        // the structural path initialize only the pages those ranges touch.
        // `None` preserves `try_new`'s eager initialization behavior.
        requested_ranges: Option<&[Range<u64>]>,
        filter: &FilterExpression,
        decoder_config: &DecoderConfig,
        v20_admission: Option<Arc<V20AdmissionController>>,
    ) -> Result<Self> {
        if num_rows == 0 {
            return Err(Error::invalid_input(
                "Cannot create a decode scheduler for zero rows; empty reads must be \
                 short-circuited by the caller",
            ));
        }
        let buffers = FileBuffers {
            positions_and_sizes: file_buffer_positions_and_sizes,
        };
        let arrow_schema = ArrowSchema::from(schema);
        let root_fields = arrow_schema.fields().clone();
        let mut root_metadata = std::collections::HashMap::with_capacity(1);
        root_metadata.insert("__lance_decoder_root".to_string(), "true".to_string());
        let root_field = Field {
            name: "root".to_string(),
            id: -1,
            parent_id: -1,
            logical_type: lance_core::datatypes::LogicalType::from("struct"),
            metadata: root_metadata,
            encoding: None,
            nullable: false,
            children: schema.fields.clone(),
            dictionary: None,
            unenforced_primary_key_position: None,
            unenforced_clustering_key_position: None,
        };

        if column_infos.is_empty() || column_infos[0].is_structural() {
            let mut column_iter = ColumnInfoIter::new(column_infos.to_vec(), column_indices);

            let strategy = CoreFieldDecoderStrategy::from_decoder_config(decoder_config);
            let mut root_scheduler =
                strategy.create_structural_field_scheduler(&root_field, &mut column_iter)?;

            let context = SchedulerContext::new(io, cache.clone());
            root_scheduler
                .initialize(requested_ranges, filter, &context)
                .await?;

            Ok(Self {
                root_scheduler: RootScheduler::Structural(root_scheduler),
                root_fields,
                cache,
                outer_batch: None,
                v20_admission: None,
            })
        } else {
            // The old encoding style expected a header column for structs and so we
            // need a header column for the top-level struct
            let mut columns = Vec::with_capacity(column_infos.len() + 1);
            columns.push(Arc::new(root_column(num_rows)));
            columns.extend(column_infos.iter().cloned());

            let adjusted_column_indices = [0_u32]
                .into_iter()
                .chain(column_indices.iter().map(|i| i.saturating_add(1)))
                .collect::<Vec<_>>();
            let mut column_iter = ColumnInfoIter::new(columns, &adjusted_column_indices);
            let strategy = CoreFieldDecoderStrategy::from_decoder_config(decoder_config);
            let v20_pool = v20_admission.as_ref().map(|a| a.codec_pool());
            let v20_ctx = v20_admission
                .as_ref()
                .zip(v20_pool.as_ref())
                .map(|(a, p)| (a.config(), p));
            let root_scheduler = strategy.create_array_field_scheduler(
                &root_field,
                &mut column_iter,
                buffers,
                v20_ctx,
            )?;

            let context = SchedulerContext::new(io, cache.clone());
            root_scheduler.initialize(filter, &context).await?;

            Ok(Self {
                root_scheduler: RootScheduler::Array(root_scheduler.into()),
                root_fields,
                cache,
                outer_batch: None,
                v20_admission,
            })
        }
    }

    #[deprecated(since = "0.29.1", note = "This is for v2.0 array-encoding paths")]
    pub fn from_scheduler(
        root_scheduler: Arc<dyn FieldScheduler>,
        root_fields: Fields,
        cache: Arc<LanceCache>,
    ) -> Self {
        Self {
            root_scheduler: RootScheduler::Array(root_scheduler),
            root_fields,
            cache,
            outer_batch: None,
            v20_admission: None,
        }
    }

    /// Attaches a V2.0 admission controller to an indirect scheduler (e.g. list items).
    pub(crate) fn with_v20_admission(
        mut self,
        v20_admission: Option<Arc<V20AdmissionController>>,
    ) -> Self {
        self.v20_admission = v20_admission;
        self
    }

    /// Nests this run's batch in the batch `guard` was taken on, so the late
    /// reads of a 2.0 list page's items share the window of the list's run.
    pub(crate) fn with_outer_batch(mut self, guard: Option<&LateReadGuard>) -> Self {
        self.outer_batch = guard.map(|guard| guard.batch.clone());
        self
    }

    fn do_schedule_ranges_structural(
        &mut self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
        io: Arc<dyn EncodingsIo>,
        mut schedule_action: impl FnMut(Result<DecoderMessage>) -> bool,
    ) {
        let root_scheduler = self.root_scheduler.as_structural();
        let io = io.with_cloud_burst_coalescing().unwrap_or(io);
        let mut context = SchedulerContext::new(io, self.cache.clone());
        let maybe_root_job = root_scheduler.schedule_ranges(ranges, filter);
        if let Err(schedule_ranges_err) = maybe_root_job {
            schedule_action(Err(schedule_ranges_err));
            return;
        }
        let mut root_job = maybe_root_job.unwrap();
        let mut num_rows_scheduled = 0;
        loop {
            let maybe_next_scan_lines = root_job.schedule_next(&mut context);
            if let Err(err) = maybe_next_scan_lines {
                schedule_action(Err(err));
                return;
            }
            let next_scan_lines = maybe_next_scan_lines.unwrap();
            context.flush_io();
            if next_scan_lines.is_empty() {
                return;
            }
            for next_scan_line in next_scan_lines {
                trace!(
                    "Scheduled scan line of {} rows and {} decoders",
                    next_scan_line.rows_scheduled,
                    next_scan_line.decoders.len()
                );
                num_rows_scheduled += next_scan_line.rows_scheduled;
                if !schedule_action(Ok(DecoderMessage {
                    scheduled_so_far: num_rows_scheduled,
                    decoders: next_scan_line.decoders,
                })) {
                    // Decoder has disconnected
                    return;
                }
            }
        }
    }

    fn do_schedule_ranges_array(
        &mut self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
        io: Arc<dyn EncodingsIo>,
        mut schedule_action: impl FnMut(Result<DecoderMessage>) -> bool,
        // If specified, this will be used as the top_level_row for all scheduling
        // tasks.  This is used by list scheduling to ensure all items scheduling
        // tasks are scheduled at the same top level row.
        priority: Option<Box<dyn PriorityRange>>,
    ) {
        let root_scheduler = self.root_scheduler.as_array();
        // An empty selection schedules no rows. Guard the log bounds instead of
        // indexing them so callers may pass an empty slice without panicking.
        let Some((first_range, last_range)) = ranges.first().zip(ranges.last()) else {
            return;
        };
        let rows_requested = ranges.iter().map(|r| r.end - r.start).sum::<u64>();
        trace!(
            "Scheduling {} ranges across {}..{} ({} rows){}",
            ranges.len(),
            first_range.start,
            last_range.end,
            rows_requested,
            priority
                .as_ref()
                .map(|p| format!(" (priority={:?})", p))
                .unwrap_or_default()
        );

        let batch = match &self.outer_batch {
            Some(outer) => RequestBatch::nested_in(outer.clone()),
            None => RequestBatch::new(io),
        };
        let mut context = SchedulerContext::from_batch(batch, self.cache.clone());
        context.restore_v20_admission(self.v20_admission.clone());
        let maybe_root_job = root_scheduler.schedule_ranges(ranges, filter);
        if let Err(schedule_ranges_err) = maybe_root_job {
            schedule_action(Err(schedule_ranges_err));
            return;
        }
        let mut root_job = maybe_root_job.unwrap();
        let mut num_rows_scheduled = 0;
        let mut rows_to_schedule = root_job.num_rows();
        let mut priority = priority.unwrap_or(Box::new(SimplePriorityRange::new(0)));
        trace!("Scheduled ranges refined to {} rows", rows_to_schedule);
        while rows_to_schedule > 0 {
            let maybe_next_scan_line = root_job.schedule_next(&mut context, priority.as_ref());
            if let Err(schedule_next_err) = maybe_next_scan_line {
                schedule_action(Err(schedule_next_err));
                return;
            }
            let next_scan_line = maybe_next_scan_line.unwrap();
            context.flush_io();
            priority.advance(next_scan_line.rows_scheduled);
            num_rows_scheduled += next_scan_line.rows_scheduled;
            rows_to_schedule -= next_scan_line.rows_scheduled;
            trace!(
                "Scheduled scan line of {} rows and {} decoders",
                next_scan_line.rows_scheduled,
                next_scan_line.decoders.len()
            );
            if !schedule_action(Ok(DecoderMessage {
                scheduled_so_far: num_rows_scheduled,
                decoders: next_scan_line.decoders,
            })) {
                // Decoder has disconnected
                return;
            }

            trace!("Finished scheduling {} ranges", ranges.len());
        }
        // The pages' background tasks can still queue indirect reads; send them
        // without waiting for the decoder.
        context.batch.finish_scheduling();
    }

    fn do_schedule_ranges(
        &mut self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
        io: Arc<dyn EncodingsIo>,
        schedule_action: impl FnMut(Result<DecoderMessage>) -> bool,
        // If specified, this will be used as the top_level_row for all scheduling
        // tasks.  This is used by list scheduling to ensure all items scheduling
        // tasks are scheduled at the same top level row.
        priority: Option<Box<dyn PriorityRange>>,
    ) {
        if ranges.is_empty() {
            // Nothing to schedule. Structural schedulers may assume at least one
            // requested range, so short-circuit before constructing a job.
            return;
        }
        match &self.root_scheduler {
            RootScheduler::Array(_) => {
                self.do_schedule_ranges_array(ranges, filter, io, schedule_action, priority)
            }
            RootScheduler::Structural(_) => {
                self.do_schedule_ranges_structural(ranges, filter, io, schedule_action)
            }
        }
    }

    // This method is similar to schedule_ranges but instead of
    // sending the decoders to a channel it collects them all into a vector
    pub fn schedule_ranges_to_vec(
        &mut self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
        io: Arc<dyn EncodingsIo>,
        priority: Option<Box<dyn PriorityRange>>,
    ) -> Result<Vec<DecoderMessage>> {
        let mut decode_messages = Vec::new();
        self.do_schedule_ranges(
            ranges,
            filter,
            io,
            |msg| {
                decode_messages.push(msg);
                true
            },
            priority,
        );
        decode_messages.into_iter().collect::<Result<Vec<_>>>()
    }

    /// Schedules the load of multiple ranges of rows
    ///
    /// Ranges must be non-overlapping and in sorted order
    ///
    /// # Arguments
    ///
    /// * `ranges` - The ranges of rows to load
    /// * `sink` - A channel to send the decode tasks
    /// * `scheduler` An I/O scheduler to issue I/O requests
    #[instrument(level = "debug", skip_all)]
    pub fn schedule_ranges(
        &mut self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
        sink: mpsc::UnboundedSender<Result<DecoderMessage>>,
        scheduler: Arc<dyn EncodingsIo>,
    ) {
        self.do_schedule_ranges(
            ranges,
            filter,
            scheduler,
            |msg| {
                match sink.send(msg) {
                    Ok(_) => true,
                    Err(SendError { .. }) => {
                        // The receiver has gone away.  We can't do anything about it
                        // so just ignore the error.
                        debug!(
                        "schedule_ranges aborting early since decoder appears to have been dropped"
                    );
                        false
                    }
                }
            },
            None,
        )
    }

    /// Schedules the load of a range of rows
    ///
    /// # Arguments
    ///
    /// * `range` - The range of rows to load
    /// * `sink` - A channel to send the decode tasks
    /// * `scheduler` An I/O scheduler to issue I/O requests
    #[instrument(level = "debug", skip_all)]
    pub fn schedule_range(
        &mut self,
        range: Range<u64>,
        filter: &FilterExpression,
        sink: mpsc::UnboundedSender<Result<DecoderMessage>>,
        scheduler: Arc<dyn EncodingsIo>,
    ) {
        self.schedule_ranges(&[range], filter, sink, scheduler)
    }

    /// Schedules the load of selected rows
    ///
    /// # Arguments
    ///
    /// * `indices` - The row indices to load (these must be in ascending order!)
    /// * `sink` - A channel to send the decode tasks
    /// * `scheduler` An I/O scheduler to issue I/O requests
    pub fn schedule_take(
        &mut self,
        indices: &[u64],
        filter: &FilterExpression,
        sink: mpsc::UnboundedSender<Result<DecoderMessage>>,
        scheduler: Arc<dyn EncodingsIo>,
    ) {
        if indices.is_empty() {
            return;
        }
        trace!("Scheduling take of {} rows", indices.len());
        let ranges = match RequestedRows::indices_to_ranges(indices) {
            Ok(ranges) => ranges,
            Err(error) => {
                if let Err(SendError { .. }) = sink.send(Err(error)) {
                    debug!(
                        "schedule_take could not report invalid indices because the decoder was dropped"
                    );
                }
                return;
            }
        };
        self.schedule_ranges(&ranges, filter, sink, scheduler)
    }
}

pub struct ReadBatchTask {
    pub task: BoxFuture<'static, Result<RecordBatch>>,
    pub num_rows: u32,
}

/// The top-level column context attached to decode errors.
#[derive(Debug, Clone)]
pub(crate) struct ColumnContext {
    /// The name of the top-level column.
    pub(crate) name: String,
    /// The Lance field id of the top-level column.
    pub(crate) id: i32,
}

/// An error wrapper that adds column context to decoding errors.
///
/// Decode errors are often raised deep inside a page decoder where the field
/// name and field id are no longer available. This wrapper carries that context
/// and keeps the underlying message visible:
///
/// ```text
/// failed to decode column 'age' (id 7): LanceError(Arrow): malformed page layout
/// ```
///
/// The underlying error is also exposed through [`std::error::Error::source`].
#[derive(Debug)]
pub struct DecodeColumnError {
    /// The name of the column being decoded.
    pub field_name: String,
    /// The Lance field id of the column being decoded.
    pub field_id: i32,
    /// The underlying decode error.
    pub source: Error,
}

impl std::fmt::Display for DecodeColumnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to decode column '{}' (id {}): {}",
            self.field_name, self.field_id, self.source
        )
    }
}

impl std::error::Error for DecodeColumnError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

impl From<DecodeColumnError> for Error {
    fn from(err: DecodeColumnError) -> Self {
        Self::wrapped(Box::new(err))
    }
}

/// A display-only wrapper used to add column context to a corrupt-file error
/// without changing the outer error variant.
#[derive(Debug)]
struct ColumnContextError {
    field_name: String,
    field_id: i32,
    source: Box<dyn std::error::Error + Send + Sync + 'static>,
}

impl std::fmt::Display for ColumnContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "failed to decode column '{}' (id {}): {}",
            self.field_name, self.field_id, self.source
        )
    }
}

impl std::error::Error for ColumnContextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&*self.source)
    }
}

/// Whether this error already carries column context from an inner field.
fn has_column_context(err: &Error) -> bool {
    match err {
        Error::Wrapped { error, .. } => error.downcast_ref::<DecodeColumnError>().is_some(),
        Error::CorruptFile { source, .. } => source.downcast_ref::<ColumnContextError>().is_some(),
        _ => false,
    }
}

/// Attach column context to a decode error.
///
/// `CorruptFile` keeps its variant and gets the column context on its inner
/// source, because callers match on that variant to identify corruption.
/// Invalid-input and not-supported errors are left untouched so callers keep
/// seeing those categories.
pub(crate) fn with_column_context(field_name: &str, field_id: i32, source: Error) -> Error {
    if has_column_context(&source) {
        return source;
    }
    match source {
        Error::CorruptFile {
            path,
            source,
            location,
            backtrace,
        } => Error::CorruptFile {
            path,
            source: Box::new(ColumnContextError {
                field_name: field_name.to_string(),
                field_id,
                source,
            }),
            location,
            backtrace,
        },
        source
            if matches!(
                source.find_root(),
                Error::InvalidInput { .. } | Error::NotSupported { .. }
            ) =>
        {
            source
        }
        source => DecodeColumnError {
            field_name: field_name.to_string(),
            field_id,
            source,
        }
        .into(),
    }
}

/// Attach column context to an error raised while building a field scheduler.
fn wrap_scheduler_error(field: &Field, source: Error) -> Error {
    with_column_context(&field.name, field.id, source)
}

/// A stream that takes scheduled jobs and generates decode tasks from them.
pub struct BatchDecodeStream {
    context: DecoderContext,
    root_decoder: SimpleStructDecoder,
    rows_remaining: u64,
    rows_per_batch: u32,
    rows_scheduled: u64,
    rows_drained: u64,
    scheduler_exhausted: bool,
    emitted_batch_size_warning: Arc<Once>,
    limit_i32_offset_batch_size: bool,
    v20_admission: Option<Arc<V20AdmissionController>>,
    batch_size_bytes: Option<u64>,
    schema_bytes_per_row: f64,
    non_byte_schema_bytes_per_row: u64,
    has_variable_width: bool,
    can_sync_seed_feedback: bool,
    bytes_per_row_feedback: Arc<AtomicU64>,
}

impl Drop for BatchDecodeStream {
    fn drop(&mut self) {
        if let Some(admission) = &self.v20_admission {
            admission.clear();
        }
    }
}

impl BatchDecodeStream {
    /// Create a new instance of a batch decode stream
    ///
    /// # Arguments
    ///
    /// * `scheduled` - an incoming stream of decode tasks from a `DecodeBatchScheduler`
    /// * `schema` - the schema of the data to create
    /// * `rows_per_batch` the number of rows to create before making a batch
    /// * `num_rows` the total number of rows scheduled
    /// * `num_columns` the total number of columns in the file
    pub fn new(
        scheduled: mpsc::UnboundedReceiver<Result<DecoderMessage>>,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: SimpleStructDecoder,
    ) -> Self {
        Self::new_with_options(
            scheduled,
            rows_per_batch,
            num_rows,
            root_decoder,
            true,
            None,
            None,
        )
    }

    fn new_with_options(
        scheduled: mpsc::UnboundedReceiver<Result<DecoderMessage>>,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: SimpleStructDecoder,
        limit_i32_offset_batch_size: bool,
        v20_admission: Option<Arc<V20AdmissionController>>,
        batch_size_bytes: Option<u64>,
    ) -> Self {
        let schema_bytes_per_row = if batch_size_bytes.is_some() {
            estimate_bytes_per_row(root_decoder.data_type()).max(1.0)
        } else {
            0.0
        };
        let has_var_width =
            batch_size_bytes.is_some() && has_variable_width(root_decoder.data_type());
        let (can_sync_seed_feedback, non_byte_schema_bytes_per_row) = if batch_size_bytes.is_some()
            && let DataType::Struct(fields) = root_decoder.data_type()
        {
            let mut all_var_are_direct_bytes = true;
            let mut fixed_other_bytes = 0.0f64;
            for field in fields.iter() {
                if !matches!(field.data_type(), DataType::Utf8 | DataType::Binary) {
                    if has_variable_width(field.data_type()) {
                        all_var_are_direct_bytes = false;
                    } else {
                        fixed_other_bytes += estimate_bytes_per_row(field.data_type());
                    }
                }
            }
            (
                all_var_are_direct_bytes,
                fixed_other_bytes.ceil().max(0.0) as u64,
            )
        } else {
            (false, 0)
        };
        Self {
            context: DecoderContext::new(scheduled),
            root_decoder,
            rows_remaining: num_rows,
            rows_per_batch,
            rows_scheduled: 0,
            rows_drained: 0,
            scheduler_exhausted: false,
            emitted_batch_size_warning: Arc::new(Once::new()),
            limit_i32_offset_batch_size,
            v20_admission,
            batch_size_bytes,
            schema_bytes_per_row,
            non_byte_schema_bytes_per_row,
            has_variable_width: has_var_width,
            can_sync_seed_feedback,
            bytes_per_row_feedback: Arc::new(AtomicU64::new(0)),
        }
    }

    fn accept_decoder(&mut self, decoder: DecoderReady) -> Result<()> {
        if decoder.path.is_empty() {
            // The root decoder we can ignore
            Ok(())
        } else {
            self.root_decoder.accept_child(decoder)
        }
    }

    #[instrument(level = "debug", skip_all)]
    async fn wait_for_scheduled(&mut self, scheduled_need: u64) -> Result<u64> {
        if self.scheduler_exhausted {
            return Ok(self.rows_scheduled);
        }
        while self.rows_scheduled < scheduled_need {
            let next_message = self.context.recv().await;
            match next_message {
                Some(scan_line) => {
                    let scan_line = scan_line?;
                    self.rows_scheduled = scan_line.scheduled_so_far;
                    for message in scan_line.decoders {
                        self.accept_decoder(message.into_array())?;
                    }
                }
                None => {
                    // Schedule ended before we got all the data we expected.  This probably
                    // means some kind of pushdown filter was applied and we didn't load as
                    // much data as we thought we would.
                    self.scheduler_exhausted = true;
                    return Ok(self.rows_scheduled);
                }
            }
        }
        Ok(scheduled_need)
    }

    #[instrument(level = "debug", skip_all)]
    async fn next_batch_task(&mut self) -> Result<Option<NextDecodeTask>> {
        trace!(
            "Draining batch task (rows_remaining={} rows_drained={} rows_scheduled={})",
            self.rows_remaining, self.rows_drained, self.rows_scheduled,
        );
        if self.rows_remaining == 0 {
            if let Some(admission) = &self.v20_admission {
                admission.clear();
            }
            return Ok(None);
        }

        let row_limit = self.rows_remaining.min(self.rows_per_batch as u64);
        let mut to_take = if self.v20_admission.is_none()
            && let Some(batch_size_bytes) = self.batch_size_bytes
        {
            let feedback = self.bytes_per_row_feedback.load(Ordering::Relaxed);
            let bpr = if feedback > 0 {
                feedback as f64
            } else {
                self.schema_bytes_per_row
            };
            let rows = (batch_size_bytes as f64 / bpr) as u64;
            let rows = if feedback == 0 && self.has_variable_width {
                rows.min(INITIAL_BYTE_ESTIMATE_ROWS)
            } else {
                rows
            };
            row_limit.min(rows.max(1))
        } else {
            row_limit
        };

        let scheduled_need = (self.rows_drained + to_take).saturating_sub(self.rows_scheduled);
        trace!(
            "scheduled_need = {} because rows_drained = {} and to_take = {} and rows_scheduled = {}",
            scheduled_need, self.rows_drained, to_take, self.rows_scheduled
        );
        if scheduled_need > 0 {
            let desired_scheduled = scheduled_need + self.rows_scheduled;
            trace!(
                "Draining from scheduler (desire at least {} scheduled rows)",
                desired_scheduled
            );
            let actually_scheduled = self.wait_for_scheduled(desired_scheduled).await?;
            if actually_scheduled < desired_scheduled {
                let under_scheduled = desired_scheduled - actually_scheduled;
                to_take -= under_scheduled;
            }
        }

        if to_take == 0 {
            return Ok(None);
        }

        if let Some(admission) = &self.v20_admission {
            to_take = admission
                .admit_and_load_batch(self.rows_drained, to_take)
                .await?;
            if to_take == 0 {
                return Ok(None);
            }
        }

        // wait_for_loaded waits for *>* loaded_need (not >=) so we do a -1 here
        let loaded_need = self.rows_drained + to_take - 1;
        trace!(
            "Waiting for I/O (desire at least {} fully loaded rows)",
            loaded_need
        );
        self.root_decoder.wait_for_loaded(loaded_need).await?;

        if self.v20_admission.is_none()
            && let Some(soft_byte_budget) = self.batch_size_bytes
        {
            to_take = self
                .root_decoder
                .soft_byte_limit(to_take, soft_byte_budget)?;
            // Seed per-row feedback synchronously once every direct `Utf8`/`Binary`
            // column has a known page width and no other variable-width columns are
            // projected, adding fixed-width sibling estimates (e.g. FixedSizeList
            // vectors) so concurrent `buffered(batch_readahead)` polls neither repeat
            // 128-row probes nor undercount large fixed-width sibling columns.
            if self.can_sync_seed_feedback
                && to_take > 0
                && self.bytes_per_row_feedback.load(Ordering::Relaxed) == 0
                && let Some(known_bytes) =
                    self.root_decoder.exact_byte_array_prefix_bytes(to_take)?
                && (known_bytes > 0 || self.non_byte_schema_bytes_per_row > 0)
            {
                let bpr = known_bytes
                    .div_ceil(to_take)
                    .saturating_add(self.non_byte_schema_bytes_per_row)
                    .max(1);
                let _ = self.bytes_per_row_feedback.compare_exchange(
                    0,
                    bpr,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        }

        let byte_budget =
            if self.limit_i32_offset_batch_size && has_i32_offsets(self.root_decoder.data_type()) {
                I32_OFFSET_BYTE_BUDGET
            } else {
                u64::MAX
            };
        let limit =
            LogicalPageDecoder::max_rows_to_drain(&self.root_decoder, to_take, byte_budget)?;
        to_take = apply_drain_limit(limit, to_take, &mut self.rows_remaining);

        let next_task = self.root_decoder.drain(to_take)?;
        self.rows_drained += to_take;
        if let Some(admission) = &self.v20_admission {
            if self.rows_remaining == 0 {
                admission.clear();
            } else {
                admission.evict_drained_pages(self.rows_drained);
            }
        }
        Ok(Some(next_task))
    }

    pub fn into_stream(self) -> BoxStream<'static, ReadBatchTask> {
        let track_feedback = self.v20_admission.is_none() && self.batch_size_bytes.is_some();
        let decode_inline = self.batch_size_bytes.is_some()
            && lance_core::memory::constrained_cgroup_limit_bytes(
                lance_core::memory::cgroup_memory_limit_bytes(),
            )
            .is_some();
        let inline_decoded_batches = Arc::new(AtomicU64::new(0));
        let stream = futures::stream::unfold(self, move |mut slf| {
            let inline_decoded_batches = inline_decoded_batches.clone();
            async move {
                let next_task = match slf.next_batch_task().await {
                    Ok(Some(next_task)) => next_task,
                    Ok(None) => return None,
                    Err(err) => {
                        slf.rows_remaining = 0;
                        if let Some(admission) = &slf.v20_admission {
                            admission.clear();
                        }
                        return Some((
                            ReadBatchTask {
                                task: async move { Err(err) }.boxed(),
                                num_rows: 0,
                            },
                            slf,
                        ));
                    }
                };
                let num_rows = next_task.num_rows;
                let emitted_batch_size_warning = slf.emitted_batch_size_warning.clone();
                let bytes_per_row_feedback = slf.bytes_per_row_feedback.clone();
                let task = async move {
                    // Under constrained Linux cgroups (< 2 GiB) with byte-bounded
                    // batching, decode inline on the polling worker rather than
                    // hopping across every Tokio worker thread (which initializes
                    // per-thread glibc malloc arenas on overprovisioned hosts).
                    let (batch, _data_size) = if decode_inline {
                        let decoded = next_task.into_batch(emitted_batch_size_warning, None)?;
                        if inline_decoded_batches
                            .fetch_add(1, Ordering::Relaxed)
                            .is_multiple_of(16)
                        {
                            lance_core::memory::trim_glibc_heap();
                        }
                        decoded
                    } else {
                        // Real decode work happens inside into_batch, which can block the current
                        // thread for a long time. By spawning it as a new task, we allow Tokio's
                        // worker threads to keep making progress.
                        lance_core::utils::tokio::spawn(async move {
                            next_task.into_batch(emitted_batch_size_warning, None)
                        })
                        .await
                        .map_err(|err| Error::wrapped(err.into()))??
                    };
                    if track_feedback && batch.num_rows() > 0 {
                        // V2.0 SimpleStructDecodeTask returns data_size = 0; derive exact
                        // logical per-row feedback from the decoded Arrow RecordBatch (using
                        // `get_slice_memory_size` so sliced page buffers do not inflate bpr).
                        let batch_bytes: u64 = batch
                            .columns()
                            .iter()
                            .map(|col| {
                                col.to_data()
                                    .get_slice_memory_size()
                                    .unwrap_or_else(|_| col.get_array_memory_size())
                                    as u64
                            })
                            .sum();
                        let bpr = (batch_bytes / batch.num_rows() as u64).max(1);
                        bytes_per_row_feedback.store(bpr, Ordering::Relaxed);
                    }
                    Ok(batch)
                };
                // This should be true since batch size is u32
                debug_assert!(num_rows <= u32::MAX as u64);
                Some((
                    ReadBatchTask {
                        task: task.boxed(),
                        num_rows: num_rows as u32,
                    },
                    slf,
                ))
            }
        });
        stream.boxed()
    }
}

// Utility types to smooth out the differences between the 2.0 and 2.1 decoders so that
// we can have a single implementation of the batch decode iterator
enum RootDecoderMessage {
    LoadedPage(LoadedPageShard),
    ArrayPage(DecoderReady),
}
trait RootDecoderType {
    fn view_schema(&self) -> Option<Arc<ArrowSchema>> {
        None
    }
    fn accept_message(&mut self, message: RootDecoderMessage) -> Result<()>;
    fn drain_batch(&mut self, num_rows: u64) -> Result<NextDecodeTask>;
    fn wait(&mut self, loaded_need: u64) -> Result<()>;
    /// See [`LogicalPageDecoder::max_rows_to_drain`].
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit>;
}
impl RootDecoderType for StructuralStructDecoder {
    fn view_schema(&self) -> Option<Arc<ArrowSchema>> {
        self.view_schema
            .as_ref()
            .filter(|schema| !schema.metadata.is_empty())
            .cloned()
    }
    fn accept_message(&mut self, message: RootDecoderMessage) -> Result<()> {
        let RootDecoderMessage::LoadedPage(loaded_page) = message else {
            unreachable!()
        };
        self.accept_page(loaded_page)
    }
    fn drain_batch(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        self.drain_batch_task(num_rows)
    }
    fn wait(&mut self, _: u64) -> Result<()> {
        // Waiting happens elsewhere (not as part of the decoder)
        Ok(())
    }
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        StructuralFieldDecoder::max_rows_to_drain(self, num_rows, byte_budget)
    }
}
impl RootDecoderType for SimpleStructDecoder {
    fn accept_message(&mut self, message: RootDecoderMessage) -> Result<()> {
        let RootDecoderMessage::ArrayPage(array_page) = message else {
            unreachable!()
        };
        self.accept_child(array_page)
    }
    fn drain_batch(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
        self.drain(num_rows)
    }
    fn wait(&mut self, loaded_need: u64) -> Result<()> {
        // Drive the same `WAITER_RT` used during scheduling so any background
        // tasks spawned by 2.0 indirect schedulers (e.g. ListScheduler) make
        // progress while waiting.
        WAITER_RT.block_on(self.wait_for_loaded(loaded_need))
    }
    fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
        LogicalPageDecoder::max_rows_to_drain(self, num_rows, byte_budget)
    }
}

/// A blocking batch decoder that performs synchronous decoding
struct BatchDecodeIterator<T: RootDecoderType> {
    messages: VecDeque<Result<DecoderMessage>>,
    root_decoder: T,
    rows_remaining: u64,
    rows_per_batch: u32,
    rows_scheduled: u64,
    rows_drained: u64,
    emitted_batch_size_warning: Arc<Once>,
    schema: Arc<ArrowSchema>,
    io_keepalive: Option<Arc<dyn EncodingsIo>>,
}

impl<T: RootDecoderType> BatchDecodeIterator<T> {
    /// Create a new instance of a batch decode iterator
    pub fn new(
        messages: VecDeque<Result<DecoderMessage>>,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: T,
        schema: Arc<ArrowSchema>,
    ) -> Self {
        Self::new_with_io(
            messages,
            rows_per_batch,
            num_rows,
            root_decoder,
            schema,
            None,
        )
    }

    fn new_with_io(
        messages: VecDeque<Result<DecoderMessage>>,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: T,
        schema: Arc<ArrowSchema>,
        io_keepalive: Option<Arc<dyn EncodingsIo>>,
    ) -> Self {
        Self {
            messages,
            root_decoder,
            rows_remaining: num_rows,
            rows_per_batch,
            rows_scheduled: 0,
            rows_drained: 0,
            emitted_batch_size_warning: Arc::new(Once::new()),
            schema,
            io_keepalive,
        }
    }

    /// Wait for a single page of data to finish loading
    ///
    /// If the data is not available this will perform a *blocking* wait (put
    /// the current thread to sleep). Enters `WAITER_RT` before polling so page
    /// futures that spawn onto Tokio on first poll use the same drivable
    /// runtime as the blocking fallback.
    fn wait_for_page(&mut self, mut unloaded_page: UnloadedPageShard) -> Result<LoadedPageShard> {
        let ready = {
            let _enter = WAITER_RT.enter();
            unloaded_page.0.as_mut().now_or_never()
        };
        match ready {
            // Fast path when the page is already ready without parking on the runtime.
            Some(loaded_page) => loaded_page,
            // Slow path: drive the same runtime so tasks spawned during scheduling or
            // first poll make progress.
            None => WAITER_RT.block_on(unloaded_page.0),
        }
    }

    /// Waits for I/O until `scheduled_need` rows have been scheduled
    ///
    /// Note that `scheduled_need` is cumulative.  E.g. this method
    /// should be called with 5, 10, 15 and not 5, 5, 5
    #[instrument(level = "debug", skip_all)]
    fn wait_for_io(&mut self, scheduled_need: u64) -> Result<u64> {
        while self.rows_scheduled < scheduled_need && !self.messages.is_empty() {
            let message = self.messages.pop_front().unwrap()?;
            self.rows_scheduled = message.scheduled_so_far;
            for decoder_message in message.decoders {
                match decoder_message {
                    MessageType::UnloadedPage(unloaded_page) => {
                        let loaded_page = self.wait_for_page(unloaded_page)?;
                        self.root_decoder
                            .accept_message(RootDecoderMessage::LoadedPage(loaded_page))?;
                    }
                    MessageType::DecoderReady(decoder_ready) => {
                        // The root decoder we can ignore
                        if !decoder_ready.path.is_empty() {
                            self.root_decoder
                                .accept_message(RootDecoderMessage::ArrayPage(decoder_ready))?;
                        }
                    }
                }
            }
        }
        Ok(self.rows_scheduled)
    }

    #[instrument(level = "debug", skip_all)]
    fn next_batch_task(&mut self) -> Result<Option<RecordBatch>> {
        trace!(
            "Draining batch task (rows_remaining={} rows_drained={} rows_scheduled={})",
            self.rows_remaining, self.rows_drained, self.rows_scheduled,
        );
        if self.rows_remaining == 0 {
            return Ok(None);
        }

        let mut to_take = self.rows_remaining.min(self.rows_per_batch as u64);

        let scheduled_need = (self.rows_drained + to_take).saturating_sub(self.rows_scheduled);
        trace!(
            "scheduled_need = {} because rows_drained = {} and to_take = {} and rows_scheduled = {}",
            scheduled_need, self.rows_drained, to_take, self.rows_scheduled
        );
        if scheduled_need > 0 {
            let desired_scheduled = scheduled_need + self.rows_scheduled;
            trace!(
                "Draining from scheduler (desire at least {} scheduled rows)",
                desired_scheduled
            );
            let actually_scheduled = self.wait_for_io(desired_scheduled)?;
            if actually_scheduled < desired_scheduled {
                let under_scheduled = desired_scheduled - actually_scheduled;
                to_take -= under_scheduled;
            }
        }

        if to_take == 0 {
            return Ok(None);
        }

        // Rows can be scheduled long before their data is loaded: a 2.0 list
        // schedules all of its rows at once but loads item pages on demand. So
        // wait on every batch, not only when more rows had to be scheduled.
        // `wait` waits for *more than* `loaded_need` rows, hence the -1.
        let loaded_need = self.rows_drained + to_take - 1;
        self.root_decoder.wait(loaded_need)?;

        let limit = self
            .root_decoder
            .max_rows_to_drain(to_take, I32_OFFSET_BYTE_BUDGET)?;
        to_take = apply_drain_limit(limit, to_take, &mut self.rows_remaining);

        let reservation = reserve_batch(self.io_keepalive.as_deref())?;
        let next_task = self.root_decoder.drain_batch(to_take)?;

        self.rows_drained += to_take;

        let (batch, _data_size) = next_task.into_batch(
            self.emitted_batch_size_warning.clone(),
            self.root_decoder.view_schema(),
        )?;

        Ok(Some(reservation.finish(batch)?))
    }
}

impl<T: RootDecoderType> Iterator for BatchDecodeIterator<T> {
    type Item = ArrowResult<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let next = self.next_batch_task().transpose();
        if let Some(Err(_)) = &next {
            // Fuse after an error instead of re-attempting every remaining batch
            self.rows_remaining = 0;
        }
        next.map(|r| r.map_err(ArrowError::from))
    }
}

impl<T: RootDecoderType> RecordBatchReader for BatchDecodeIterator<T> {
    fn schema(&self) -> Arc<ArrowSchema> {
        self.schema.clone()
    }
}

/// Estimate the number of bytes per row for a given Arrow data type.
///
/// For fixed-width types this is exact. For variable-width types (strings,
/// binary, lists) a rough default is used. The estimate is used as a
/// starting point when `batch_size_bytes` is set; a post-decode feedback
/// loop corrects it after the first batch.
///
/// This estimate ignores validity bitmaps at the moment.  We can't infer
/// their presence simply from the data_type and their impact is probably
/// fairly negligible.
/// Returns a schema-based estimate of the decoded bytes per row for `data_type`.
///
/// Fixed-width types are exact. Variable-width types (strings, lists, etc.) use
/// heuristic constants. This estimate is used both in batch-size planning and as
/// a fallback for V1 files that lack structural decoders.
pub fn estimate_bytes_per_row(data_type: &DataType) -> f64 {
    if let Some(w) = data_type.byte_width_opt() {
        return w as f64;
    }
    match data_type {
        DataType::Boolean => 1.0 / 8.0,
        DataType::Utf8 | DataType::Binary | DataType::LargeUtf8 | DataType::LargeBinary => 64.0,
        DataType::Struct(fields) => fields
            .iter()
            .map(|f| estimate_bytes_per_row(f.data_type()))
            .sum(),
        DataType::List(child) | DataType::LargeList(child) => {
            5.0 * estimate_bytes_per_row(child.data_type())
        }
        DataType::FixedSizeList(child, dim) => {
            *dim as f64 * estimate_bytes_per_row(child.data_type())
        }
        DataType::Dictionary(_, value_type) => estimate_bytes_per_row(value_type),
        DataType::Map(entries, _) => 5.0 * estimate_bytes_per_row(entries.data_type()),
        _ => 64.0,
    }
}

fn has_variable_width(data_type: &DataType) -> bool {
    match data_type {
        DataType::Struct(fields) => fields
            .iter()
            .any(|field| has_variable_width(field.data_type())),
        DataType::FixedSizeList(field, _) => has_variable_width(field.data_type()),
        DataType::Boolean | DataType::Null => false,
        _ => data_type.byte_width_opt().is_none(),
    }
}

// Bound speculative batches until actual sizes replace the schema's rough
// estimate for strings and other variable-width values. Several batches may
// be scheduled before the first decode completes.
const INITIAL_BYTE_ESTIMATE_ROWS: u64 = 128;

// Header-driven pages issue follow-up I/O only when polled. Overlap those
// requests within the current batch without starting later batches eagerly.
const PAGE_LOAD_CONCURRENCY: usize = 16;

/// A stream that takes scheduled jobs and generates decode tasks from them.
pub struct StructuralBatchDecodeStream {
    context: DecoderContext,
    root_decoder: StructuralStructDecoder,
    rows_remaining: u64,
    rows_per_batch: u32,
    rows_scheduled: u64,
    rows_drained: u64,
    scheduler_exhausted: bool,
    emitted_batch_size_warning: Arc<Once>,
    // Decode scheduling policy selected at planning time.
    //
    // Performance tradeoff:
    // - true: spawn `into_batch` onto Tokio, which improves scan throughput by allowing
    //   more decode parallelism.
    // - false: run `into_batch` inline, which avoids Tokio scheduling overhead and is
    //   typically better for point lookups / small takes.
    spawn_batch_decode_tasks: bool,
    /// If set, target this many bytes per batch while retaining `rows_per_batch`
    /// as an independent upper bound.
    batch_size_bytes: Option<u64>,
    /// Enforcement strategy for `batch_size_bytes`.
    batch_size_bytes_mode: BatchSizeBytesMode,
    /// Schema-based estimate of bytes per row, computed once at construction.
    /// Only meaningful when `batch_size_bytes` is `Some`.
    schema_bytes_per_row: f64,
    /// Fixed-width schemas already have a usable initial size estimate.
    has_variable_width: bool,
    /// Post-decode feedback: actual bytes-per-row measured from the most
    /// recently decoded batch.  Zero means no feedback yet (use schema estimate).
    bytes_per_row_feedback: Arc<AtomicU64>,
    /// Driven by either the consumer or the next pull from a task-first reader.
    pending_probe: Option<Shared<BoxFuture<'static, ()>>>,
    /// Optional I/O handle kept alive until this decode stream finishes or drops.
    io_keepalive: Option<Arc<dyn EncodingsIo>>,
}

struct ReservedDecodeTask {
    task: NextDecodeTask,
    reservation: BatchDecodeReservation,
}

impl StructuralBatchDecodeStream {
    /// Create a new instance of a batch decode stream
    ///
    /// # Arguments
    ///
    /// * `scheduled` - an incoming stream of decode tasks from a `DecodeBatchScheduler`
    /// * `schema` - the schema of the data to create
    /// * `rows_per_batch` the number of rows to create before making a batch
    /// * `num_rows` the total number of rows scheduled
    /// * `num_columns` the total number of columns in the file
    pub fn new(
        scheduled: mpsc::UnboundedReceiver<Result<DecoderMessage>>,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: StructuralStructDecoder,
        spawn_batch_decode_tasks: bool,
        batch_size_bytes: Option<u64>,
    ) -> Self {
        Self::with_context(
            DecoderContext::new(scheduled),
            rows_per_batch,
            num_rows,
            root_decoder,
            spawn_batch_decode_tasks,
            batch_size_bytes,
            BatchSizeBytesMode::Strict,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_context(
        context: DecoderContext,
        rows_per_batch: u32,
        num_rows: u64,
        root_decoder: StructuralStructDecoder,
        spawn_batch_decode_tasks: bool,
        batch_size_bytes: Option<u64>,
        batch_size_bytes_mode: BatchSizeBytesMode,
        io_keepalive: Option<Arc<dyn EncodingsIo>>,
    ) -> Self {
        let schema_bytes_per_row = if batch_size_bytes.is_some() {
            estimate_bytes_per_row(root_decoder.data_type()).max(1.0)
        } else {
            0.0
        };
        let has_variable_width =
            batch_size_bytes.is_some() && has_variable_width(root_decoder.data_type());
        Self {
            context,
            root_decoder,
            rows_remaining: num_rows,
            rows_per_batch,
            rows_scheduled: 0,
            rows_drained: 0,
            scheduler_exhausted: false,
            emitted_batch_size_warning: Arc::new(Once::new()),
            spawn_batch_decode_tasks,
            batch_size_bytes,
            batch_size_bytes_mode,
            schema_bytes_per_row,
            has_variable_width,
            bytes_per_row_feedback: Arc::new(AtomicU64::new(0)),
            pending_probe: None,
            io_keepalive,
        }
    }

    fn enforces_strict_batch_size_bytes(&self) -> bool {
        self.batch_size_bytes.is_some() && self.batch_size_bytes_mode == BatchSizeBytesMode::Strict
    }

    #[instrument(level = "debug", skip_all)]
    async fn wait_for_scheduled(&mut self, scheduled_need: u64) -> Result<u64> {
        if self.scheduler_exhausted {
            return Ok(self.rows_scheduled);
        }
        let mut pages = Vec::new();
        let mut scheduling_error = None;
        let stop_on_byte_target = (self.has_variable_width
            && self.enforces_strict_batch_size_bytes())
        .then_some(self.batch_size_bytes)
        .flatten();
        while self.rows_scheduled < scheduled_need {
            let next_message = self.context.recv().await;
            match next_message {
                Some(Ok(scan_line)) => {
                    self.rows_scheduled = scan_line.scheduled_so_far;
                    pages.extend(
                        scan_line
                            .decoders
                            .into_iter()
                            .map(MessageType::into_structural),
                    );
                    if let Some(byte_target) = stop_on_byte_target
                        && self.rows_scheduled > self.rows_drained
                    {
                        // Accept the pages for this scan line before polling further
                        // scan lines so wide variable-width transitions stop loading
                        // extra pages once the byte budget is already satisfied.
                        for page in pages.drain(..) {
                            self.root_decoder.accept_page(page.0.await?)?;
                        }
                        let avail = self.rows_scheduled - self.rows_drained;
                        match self.root_decoder.decoded_bytes(avail) {
                            Ok(bytes) if bytes >= byte_target => break,
                            Err(Error::NotSupported { .. }) => break,
                            Ok(_) => {}
                            Err(err) => return Err(err),
                        }
                    }
                }
                Some(Err(error)) => {
                    scheduling_error = Some(error);
                    break;
                }
                None => {
                    // Schedule ended before we got all the data we expected.  This probably
                    // means some kind of pushdown filter was applied and we didn't load as
                    // much data as we thought we would.
                    self.scheduler_exhausted = true;
                    break;
                }
            }
        }
        if pages.len() == 1 {
            let page = pages.pop().unwrap().0.await?;
            self.root_decoder.accept_page(page)?;
        } else {
            // Drain immediately ready page futures synchronously in strict order
            // before falling back to `buffered` for any pending async I/O.
            let mut iter = pages.into_iter();
            while let Some(mut page) = iter.next() {
                match page.0.as_mut().now_or_never() {
                    Some(loaded) => self.root_decoder.accept_page(loaded?)?,
                    None => {
                        let mut loaded = stream::iter(std::iter::once(page).chain(iter))
                            .map(|page| page.0)
                            .buffered(PAGE_LOAD_CONCURRENCY);
                        while let Some(page) = loaded.next().await {
                            self.root_decoder.accept_page(page?)?;
                        }
                        break;
                    }
                }
            }
        }
        // Preserve the earlier page-load error if scheduling also failed later.
        if let Some(error) = scheduling_error {
            return Err(error);
        }
        Ok(scheduled_need.min(self.rows_scheduled))
    }

    /// A page already loaded for the first speculative batch can hold the rest of
    /// a small fragment. Reuse it only when the decoder can size the UTF-8 data.
    fn initial_utf8_batch_rows(&self, original_rows: u64, byte_target: u64) -> u64 {
        if !matches!(
            self.root_decoder.data_type(),
            DataType::Struct(fields) if fields.len() == 1 && fields[0].data_type() == &DataType::Utf8
        ) {
            return original_rows;
        }
        let available_rows = (self.rows_scheduled - self.rows_drained)
            .min(self.rows_remaining)
            .min(self.rows_per_batch as u64);
        if available_rows <= original_rows {
            return original_rows;
        }
        let Ok(sizes) = self.root_decoder.plan_decoded_bytes(available_rows) else {
            return original_rows;
        };
        CANDIDATE_BATCH_SIZES
            .into_iter()
            .zip(sizes)
            .rev()
            .find_map(|(candidate, bytes)| {
                let rows = u64::from(candidate).min(available_rows);
                // Require a payload estimate. Leave room for offset and validity buffers
                // and for the allocation used to combine decoded page slices.
                let fits = bytes > rows.div_ceil(8)
                    && bytes <= I32_OFFSET_BYTE_BUDGET
                    && bytes.saturating_mul(2).saturating_add(5 * (rows + 1)) <= byte_target;
                (rows > original_rows && fits).then_some(rows)
            })
            .unwrap_or(original_rows)
    }

    #[instrument(level = "debug", skip_all)]
    async fn next_batch_task(&mut self) -> Result<Option<ReservedDecodeTask>> {
        trace!(
            "Draining batch task (rows_remaining={} rows_drained={} rows_scheduled={})",
            self.rows_remaining, self.rows_drained, self.rows_scheduled,
        );
        if self.rows_remaining == 0 {
            return Ok(None);
        }

        let row_limit = self.rows_remaining.min(self.rows_per_batch as u64);
        let mut to_take = if let Some(batch_size_bytes) = self.batch_size_bytes {
            let feedback = self.bytes_per_row_feedback.load(Ordering::Relaxed);
            let bpr = if feedback > 0 {
                feedback as f64
            } else {
                self.schema_bytes_per_row
            };
            let rows = (batch_size_bytes as f64 / bpr) as u64;
            let rows = if feedback == 0 && self.has_variable_width {
                rows.min(INITIAL_BYTE_ESTIMATE_ROWS)
            } else {
                rows
            };
            row_limit.min(rows.max(1))
        } else {
            row_limit
        };
        let queued_rows = self.rows_scheduled.saturating_sub(self.rows_drained);
        if self.has_variable_width
            && self.enforces_strict_batch_size_bytes()
            && queued_rows > 0
            && queued_rows < to_take
            && let Some(byte_target) = self.batch_size_bytes
        {
            match self.root_decoder.decoded_bytes(queued_rows) {
                Ok(bytes) if bytes >= byte_target => {
                    // Already-queued rows satisfy `byte_target`; drain them without
                    // pulling additional pages from the scheduler.
                    to_take = queued_rows;
                }
                Err(Error::NotSupported { .. }) => {
                    // Already-queued rows have unknown decoded size; drain one queued
                    // row without polling another page until the queue empties.
                    to_take = 1;
                }
                Ok(_) => {}
                Err(err) => return Err(err),
            }
        }
        let scheduled_need = (self.rows_drained + to_take).saturating_sub(self.rows_scheduled);
        trace!(
            "scheduled_need = {} because rows_drained = {} and to_take = {} and rows_scheduled = {}",
            scheduled_need, self.rows_drained, to_take, self.rows_scheduled
        );
        if scheduled_need > 0 {
            let desired_scheduled = scheduled_need + self.rows_scheduled;
            trace!(
                "Draining from scheduler (desire at least {} scheduled rows)",
                desired_scheduled
            );
            let actually_scheduled = self.wait_for_scheduled(desired_scheduled).await?;
            if actually_scheduled < desired_scheduled {
                let under_scheduled = desired_scheduled - actually_scheduled;
                to_take -= under_scheduled;
            }
        }

        if to_take == 0 {
            return Ok(None);
        }

        if self.has_variable_width
            && self.bytes_per_row_feedback.load(Ordering::Relaxed) == 0
            && let Some(byte_target) = self.batch_size_bytes
        {
            to_take = self.initial_utf8_batch_rows(to_take, byte_target);
        }
        if self.enforces_strict_batch_size_bytes()
            && let Some(byte_target) = self.batch_size_bytes
            && to_take > 1
        {
            match self.root_decoder.decoded_bytes(to_take) {
                Ok(bytes) if bytes <= byte_target => {}
                Ok(_) => {
                    // Narrow-to-wide transition or clustered widths: binary-search the
                    // largest prefix that fits `byte_target` before allocating output
                    // arrays (always keeping at least 1 row for forward progress).
                    let first_row_bytes = self.root_decoder.decoded_bytes(1).unwrap_or(u64::MAX);
                    if first_row_bytes > byte_target {
                        to_take = 1;
                    } else {
                        let mut lo = 1u64;
                        let mut hi = to_take;
                        while lo + 1 < hi {
                            let mid = lo + (hi - lo) / 2;
                            match self.root_decoder.decoded_bytes(mid) {
                                Ok(mid_bytes) if mid_bytes <= byte_target => lo = mid,
                                Ok(_) => hi = mid,
                                Err(Error::NotSupported { .. }) => {
                                    lo = 1;
                                    break;
                                }
                                Err(err) => return Err(err),
                            }
                        }
                        to_take = lo;
                    }
                }
                Err(Error::NotSupported { .. }) if self.has_variable_width => {
                    // Unknown-width variable chunk (or decoder without pre-decode byte bounds):
                    // fall back conservatively to a single row on every batch (including after
                    // feedback arrives) so narrow-to-wide transitions stay bounded.
                    to_take = 1;
                }
                Err(Error::NotSupported { .. }) => {}
                Err(err) => return Err(err),
            }
        }
        let limit = StructuralFieldDecoder::max_rows_to_drain(
            &self.root_decoder,
            to_take,
            I32_OFFSET_BYTE_BUDGET,
        )?;
        to_take = apply_drain_limit(limit, to_take, &mut self.rows_remaining);
        let reservation = reserve_batch(self.io_keepalive.as_deref())?;
        let task = self.root_decoder.drain_batch_task(to_take)?;
        self.rows_drained += to_take;
        Ok(Some(ReservedDecodeTask { task, reservation }))
    }

    pub fn into_stream(self) -> BoxStream<'static, ReadBatchTask> {
        self.into_stream_with_probe(false)
    }

    fn into_stream_with_probe(self, probe_width: bool) -> BoxStream<'static, ReadBatchTask> {
        let stream = futures::stream::unfold(self, move |mut slf| async move {
            if let Some(probe) = slf.pending_probe.take() {
                probe.await;
            }
            let ReservedDecodeTask {
                task: next_task,
                reservation,
            } = match slf.next_batch_task().await {
                Ok(Some(next_task)) => next_task,
                Ok(None) => return None,
                Err(err) => {
                    slf.rows_remaining = 0;
                    return Some((
                        ReadBatchTask {
                            task: async move { Err(err) }.boxed(),
                            num_rows: 0,
                        },
                        slf,
                    ));
                }
            };
            let num_rows = next_task.num_rows;
            let emitted_batch_size_warning = slf.emitted_batch_size_warning.clone();
            let bytes_per_row_feedback = slf.bytes_per_row_feedback.clone();
            // Capture the per-stream policy once so every emitted batch task follows the
            // same throughput-vs-overhead choice made by the scheduler.
            let spawn_batch_decode_tasks = slf.spawn_batch_decode_tasks;
            let has_variable_width = slf.has_variable_width;
            let view_schema = slf.root_decoder.view_schema();
            let task = async move {
                let (batch, data_size) = run_batch_decode(
                    move || next_task.into_batch(emitted_batch_size_warning, view_schema),
                    reservation,
                    spawn_batch_decode_tasks,
                )
                .await?;
                // Dictionary blocks can expand when materialized as Arrow
                // strings. Budget the buffers handed to the consumer instead
                // of the smaller intermediate representation.
                let data_size = if has_variable_width {
                    batch
                        .columns()
                        .iter()
                        .map(|column| column.get_buffer_memory_size() as u64)
                        .sum()
                } else {
                    data_size
                };
                let num_rows = batch.num_rows() as u64;
                if let Some(bpr) = data_size.checked_div(num_rows) {
                    let prev = bytes_per_row_feedback.load(Ordering::Relaxed);
                    let next = if prev == 0 || bpr >= prev {
                        // First batch or actual size is larger than estimate:
                        // adopt immediately to avoid OOM.
                        bpr
                    } else {
                        // Actual size is smaller: degrade gradually toward
                        // the true value to avoid over-correcting on a
                        // single anomalous batch.
                        (prev + bpr) / 2
                    };
                    bytes_per_row_feedback.store(next.max(1), Ordering::Relaxed);
                }
                Ok(batch)
            };
            // Readahead can queue an entire window of small probes before one runs.
            let task = if probe_width
                && has_variable_width
                && slf.rows_remaining > 0
                && num_rows <= INITIAL_BYTE_ESTIMATE_ROWS
                && num_rows < u64::from(slf.rows_per_batch)
                && slf.bytes_per_row_feedback.load(Ordering::Relaxed) == 0
            {
                // The remote handle cancels on drop, including before its first poll.
                // Sharing the driver lets a reader collect tasks before polling them.
                // Completion, error, panic and cancellation all release the next pull.
                let (probe, result) = task.remote_handle();
                let probe = probe.boxed().shared();
                slf.pending_probe = Some(probe.clone());
                async move {
                    probe.await;
                    result.await
                }
                .boxed()
            } else {
                task.boxed()
            };
            // This should be true since batch size is u32
            debug_assert!(num_rows <= u32::MAX as u64);
            Some((
                ReadBatchTask {
                    task,
                    num_rows: num_rows as u32,
                },
                slf,
            ))
        });
        stream.boxed()
    }

    fn into_direct_batch_stream(self) -> BoxStream<'static, Result<RecordBatch>> {
        stream::unfold(self, move |mut slf| async move {
            let ReservedDecodeTask {
                task: next_task,
                reservation,
            } = match slf.next_batch_task().await {
                Ok(Some(next_task)) => next_task,
                Ok(None) => return None,
                Err(err) => {
                    slf.rows_remaining = 0;
                    return Some((Err(err), slf));
                }
            };
            let emitted_batch_size_warning = slf.emitted_batch_size_warning.clone();
            let view_schema = slf.root_decoder.view_schema();
            let result = next_task
                .into_batch(emitted_batch_size_warning, view_schema)
                .and_then(|(batch, data_size)| {
                    if slf.batch_size_bytes.is_some() {
                        let data_size = if slf.has_variable_width {
                            batch
                                .columns()
                                .iter()
                                .map(|column| column.get_buffer_memory_size() as u64)
                                .sum()
                        } else {
                            data_size
                        };
                        let num_rows = batch.num_rows() as u64;
                        if let Some(bpr) = data_size.checked_div(num_rows) {
                            let prev = slf.bytes_per_row_feedback.load(Ordering::Relaxed);
                            let next = if prev == 0 || bpr >= prev {
                                bpr
                            } else {
                                (prev + bpr) / 2
                            };
                            slf.bytes_per_row_feedback
                                .store(next.max(1), Ordering::Relaxed);
                        }
                    }
                    reservation.finish(batch)
                });
            Some((result, slf))
        })
        .fuse()
        .boxed()
    }
}

#[derive(Debug)]
pub enum RequestedRows {
    Ranges(Vec<Range<u64>>),
    Indices(Vec<u64>),
}

impl RequestedRows {
    pub fn num_rows(&self) -> u64 {
        match self {
            Self::Ranges(ranges) => ranges.iter().map(|r| r.end - r.start).sum(),
            Self::Indices(indices) => indices.len() as u64,
        }
    }

    pub fn trim_empty_ranges(mut self) -> Self {
        if let Self::Ranges(ranges) = &mut self {
            ranges.retain(|r| !r.is_empty());
        }
        self
    }

    fn into_ranges(self) -> Result<Vec<Range<u64>>> {
        match self {
            Self::Ranges(ranges) => Ok(ranges),
            Self::Indices(indices) => Self::indices_to_ranges(&indices),
        }
    }

    // coalesce continuous indices if possible (the input indices must be sorted)
    fn indices_to_ranges(indices: &[u64]) -> Result<Vec<Range<u64>>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }

        let mut ranges = Vec::with_capacity(indices.len());
        let mut start = indices[0];

        for (index, pair) in indices.windows(2).enumerate() {
            if pair[0] >= pair[1] {
                return Err(Error::invalid_input(format!(
                    "Requested row indices are not strictly increasing at index {index}: {} then {}",
                    pair[0], pair[1]
                )));
            }
            let end = pair[0]
                .checked_add(1)
                .ok_or_else(|| Error::invalid_input("Requested row index cannot equal u64::MAX"))?;
            if pair[1] != end {
                ranges.push(start..end);
                start = pair[1];
            }
        }

        let end = indices
            .last()
            .copied()
            .and_then(|index| index.checked_add(1))
            .ok_or_else(|| Error::invalid_input("Requested row index cannot equal u64::MAX"))?;
        ranges.push(start..end);
        Ok(ranges)
    }
}

/// Which properties of a list a consumer needs, without its element payloads.
///
/// Structural reads return empty placeholder values. They may only feed expressions
/// that use the requested list property; they must never be exposed as stored values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ListReadMode {
    /// Preserve the exact outer list length and validity.
    Length,
    /// Preserve outer validity and emptiness; nonempty lengths may become one.
    NonEmpty,
}

/// Controls how structural decoders enforce `batch_size_bytes`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BatchSizeBytesMode {
    /// Enforce `batch_size_bytes` before decoding each batch via `decoded_bytes`
    /// planning, stopping page admission once the budget is reached,
    /// binary-searching oversized prefixes, and falling back to single-row
    /// batches when a variable-width column lacks pre-decode byte bounds.
    ///
    /// Used by default for explicit caller budgets (such as
    /// `Scanner::batch_size_bytes`, `FileReaderOptions::batch_size_bytes`, and
    /// `update_columns`).
    #[default]
    Strict,
    /// Size batches using post-decode `bytes_per_row_feedback` (with a bounded
    /// initial probe batch) without running synchronous pre-decode
    /// `decoded_bytes` scans on every batch or scan line.
    ///
    /// Used for automatic scanner byte targets so ordinary scans preserve
    /// parallel page loading and avoid main-thread byte-planning stalls or
    /// conservative single-row fallback on wide tables.
    Feedback,
}

/// Configuration for decoder behavior
#[derive(Debug, Clone)]
pub struct DecoderConfig {
    /// List field IDs whose consumers need only structural properties.
    ///
    /// This is a query-planning contract, not a hint: callers must not consume
    /// the placeholder element values. Unsupported encodings retain normal reads.
    pub list_structure: Arc<std::collections::BTreeMap<i32, ListReadMode>>,
    /// Whether to cache repetition indices for better performance.
    ///
    /// This defaults to the `LANCE_READ_CACHE_REPETITION_INDEX` environment variable
    /// when present and is enabled by default. Set the env var to a non-truthy
    /// value (for example `0` or `false`) to disable it. The env var is read
    /// once per process.
    pub cache_repetition_index: bool,
    /// Whether to validate decoded data
    pub validate_on_decode: bool,
    /// Override the strategy used to dispatch the scheduling work in
    /// [`schedule_and_decode`].
    ///
    /// `schedule_and_decode` always awaits the scheduler's `initialize` (which
    /// performs metadata I/O) before returning.  This flag controls what
    /// happens with the subsequent (synchronous) work of pushing decoder
    /// messages into the channel that feeds the decode stream.
    ///
    /// * `None` - default behavior: the scheduling work runs inline (as part
    ///   of the `schedule_and_decode` await) when the request is small
    ///   (controlled by the `LANCE_INLINE_SCHEDULING_THRESHOLD` env var) and
    ///   is dispatched onto a spawned task otherwise.
    /// * `Some(true)` - always run scheduling inline.  The await of
    ///   `schedule_and_decode` does not return until every decoder message
    ///   has been queued.
    /// * `Some(false)` - always spawn a task for scheduling so that it can
    ///   overlap with consumption of the decode stream.
    pub inline_scheduling: Option<bool>,
    /// Enforcement strategy when `batch_size_bytes` is set on structural reads.
    pub batch_size_bytes_mode: BatchSizeBytesMode,
}

impl Default for DecoderConfig {
    fn default() -> Self {
        Self {
            list_structure: Default::default(),
            cache_repetition_index: default_cache_repetition_index(),
            validate_on_decode: false,
            inline_scheduling: None,
            batch_size_bytes_mode: BatchSizeBytesMode::Strict,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchedulerDecoderConfig {
    pub decoder_plugins: Arc<DecoderPlugins>,
    pub batch_size: u32,
    pub io: Arc<dyn EncodingsIo>,
    pub cache: Arc<LanceCache>,
    /// Decoder configuration
    pub decoder_config: DecoderConfig,
    /// If set, target this many bytes per batch while retaining `batch_size` as
    /// an independent row-count upper bound.
    ///
    /// Only supported for v2.1+ (structural) files. For v2.0 files this
    /// option is ignored and a warning is logged.
    pub batch_size_bytes: Option<u64>,
}

fn check_scheduler_on_drop(
    stream: BoxStream<'static, ReadBatchTask>,
    scheduler_handle: lance_core::utils::tokio::JoinHandle<()>,
) -> BoxStream<'static, ReadBatchTask> {
    // This is a bit weird but we create an "empty stream" that unwraps the scheduler handle (which
    // will panic if the scheduler panicked).  This let's us check if the scheduler panicked
    // when the stream finishes.
    let abort_handle = scheduler_handle.abort_handle();
    let mut scheduler_handle = Some(scheduler_handle);
    let check_scheduler = stream::unfold((), move |_| {
        let handle = scheduler_handle.take();
        async move {
            if let Some(handle) = handle {
                handle.await.unwrap();
            }
            None
        }
    });
    stream
        .chain(check_scheduler)
        .on_drop(move || {
            // Abort the scheduler task on early drop. The scheduler task holds
            // a reference to the I/O scheduler (via config.io) which keeps the
            // ScanScheduler alive. If the scheduler task is stuck waiting for
            // initialization I/O (which is blocked on backpressure that will
            // never drain because no one is consuming the stream), we need to
            // abort it so it releases its I/O reference and allows the
            // ScanScheduler to drop and cancel pending I/O.
            abort_handle.abort();
        })
        .boxed()
}

#[allow(clippy::too_many_arguments)]
pub fn create_decode_stream(
    schema: &Schema,
    num_rows: u64,
    batch_size: u32,
    is_structural: bool,
    should_validate: bool,
    spawn_structural_batch_decode_tasks: bool,
    rx: mpsc::UnboundedReceiver<Result<DecoderMessage>>,
    batch_size_bytes: Option<u64>,
) -> Result<BoxStream<'static, ReadBatchTask>> {
    create_decode_stream_with_options(
        schema,
        num_rows,
        batch_size,
        is_structural,
        should_validate,
        spawn_structural_batch_decode_tasks,
        rx,
        batch_size_bytes,
        true,
        false,
        None,
    )
}

fn root_column_contexts(schema: &Schema) -> Vec<ColumnContext> {
    schema
        .fields
        .iter()
        .map(|field| ColumnContext {
            name: field.name.clone(),
            id: field.id,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn create_decode_stream_with_options(
    schema: &Schema,
    num_rows: u64,
    batch_size: u32,
    is_structural: bool,
    should_validate: bool,
    spawn_structural_batch_decode_tasks: bool,
    rx: mpsc::UnboundedReceiver<Result<DecoderMessage>>,
    batch_size_bytes: Option<u64>,
    limit_i32_offset_batch_size: bool,
    probe_width: bool,
    v20_admission: Option<Arc<V20AdmissionController>>,
) -> Result<BoxStream<'static, ReadBatchTask>> {
    if is_structural {
        let arrow_schema = ArrowSchema::from(schema);
        let structural_decoder = StructuralStructDecoder::new(
            arrow_schema.fields,
            should_validate,
            /*is_root=*/ true,
            /*nullable=*/ false,
        )?
        .with_column_contexts(root_column_contexts(schema));
        Ok(StructuralBatchDecodeStream::with_context(
            DecoderContext::new(rx),
            batch_size,
            num_rows,
            structural_decoder,
            spawn_structural_batch_decode_tasks,
            batch_size_bytes,
            BatchSizeBytesMode::Strict,
            None,
        )
        .into_stream_with_probe(probe_width))
    } else {
        let arrow_schema = ArrowSchema::from(schema);
        let root_fields = arrow_schema.fields;

        let simple_struct_decoder = SimpleStructDecoder::new(root_fields, num_rows)
            .with_column_contexts(root_column_contexts(schema));
        Ok(BatchDecodeStream::new_with_options(
            rx,
            batch_size,
            num_rows,
            simple_struct_decoder,
            limit_i32_offset_batch_size,
            v20_admission,
            batch_size_bytes,
        )
        .into_stream())
    }
}

/// Creates a iterator that decodes a set of messages in a blocking fashion
///
/// See [`schedule_and_decode_blocking`] for more information.
pub fn create_decode_iterator(
    schema: &Schema,
    num_rows: u64,
    batch_size: u32,
    should_validate: bool,
    is_structural: bool,
    messages: VecDeque<Result<DecoderMessage>>,
) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
    let arrow_schema = Arc::new(ArrowSchema::from(schema));
    let root_fields = arrow_schema.fields.clone();
    if is_structural {
        let simple_struct_decoder = StructuralStructDecoder::new(
            root_fields,
            should_validate,
            /*is_root=*/ true,
            /*nullable=*/ false,
        )?
        .with_column_contexts(root_column_contexts(schema));
        Ok(Box::new(BatchDecodeIterator::new(
            messages,
            batch_size,
            num_rows,
            simple_struct_decoder,
            arrow_schema,
        )))
    } else {
        let root_decoder = SimpleStructDecoder::new(root_fields, num_rows)
            .with_column_contexts(root_column_contexts(schema));
        Ok(Box::new(BatchDecodeIterator::new(
            messages,
            batch_size,
            num_rows,
            root_decoder,
            arrow_schema,
        )))
    }
}

fn schedule_structural_ranges(
    root_scheduler: &dyn StructuralFieldScheduler,
    ranges: &[Range<u64>],
    filter: &FilterExpression,
    io: Arc<dyn EncodingsIo>,
    cache: Arc<LanceCache>,
    mut schedule_action: impl FnMut(Result<DecoderMessage>) -> bool,
) {
    let io = io.with_cloud_burst_coalescing().unwrap_or(io);
    let mut context = SchedulerContext::new(io, cache);
    let maybe_root_job = root_scheduler.schedule_ranges(ranges, filter);
    if let Err(schedule_ranges_err) = maybe_root_job {
        schedule_action(Err(schedule_ranges_err));
        return;
    }
    let mut root_job = maybe_root_job.unwrap();
    let mut num_rows_scheduled = 0;
    loop {
        let maybe_next_scan_lines = root_job.schedule_next(&mut context);
        if let Err(err) = maybe_next_scan_lines {
            schedule_action(Err(err));
            return;
        }
        let next_scan_lines = maybe_next_scan_lines.unwrap();
        context.flush_io();
        if next_scan_lines.is_empty() {
            return;
        }
        for next_scan_line in next_scan_lines {
            trace!(
                "Scheduled scan line of {} rows and {} decoders",
                next_scan_line.rows_scheduled,
                next_scan_line.decoders.len()
            );
            num_rows_scheduled += next_scan_line.rows_scheduled;
            if !schedule_action(Ok(DecoderMessage {
                scheduled_so_far: num_rows_scheduled,
                decoders: next_scan_line.decoders,
            })) {
                // Decoder has disconnected
                return;
            }
        }
    }
}

/// A scattered take can decode many more input rows than it returns. Aim
/// for one normal scan's worth of input per task, but require enough disjoint
/// ranges to amortize dispatch and limit repeated work at chunk boundaries.
fn scattered_take_batch_size(ranges: &[Range<u64>], num_rows: u64, batch_size: u32) -> u32 {
    const INPUT_ROWS_PER_TASK: u64 = 16 * 1024;
    const MIN_RANGES_PER_TASK: usize = 1024;
    if num_rows <= u64::from(batch_size)
        || batch_size == 0
        || ranges.len() < 2 * MIN_RANGES_PER_TASK
    {
        return batch_size;
    }
    let span = ranges[ranges.len() - 1].end - ranges[0].start;
    let tasks = span
        .div_ceil(INPUT_ROWS_PER_TASK)
        .min((ranges.len() / MIN_RANGES_PER_TASK) as u64);
    if tasks <= num_rows.div_ceil(u64::from(batch_size)) {
        return batch_size;
    }
    num_rows.div_ceil(tasks) as u32
}

fn should_spawn_structural_batch_decode_tasks(
    is_range_request: bool,
    num_rows: u64,
    batch_size: u32,
    batch_size_bytes: Option<u64>,
) -> bool {
    // Inline decoding serializes the work even when the caller buffers several
    // tasks. Keep point lookups inline but let multi-batch takes overlap like scans.
    structural_batch_decode_spawn_mode().unwrap_or(
        num_rows > u64::from(batch_size) || (is_range_request && batch_size_bytes.is_some()),
    )
}

/// Pre-built structural field scheduler tree and pre-converted Arrow schema
/// metadata that can be reused across reads of the same projection.
///
/// Per-page metadata (chunk indices, dictionaries, repetition indices) is
/// lazily initialized once per touched page and shared safely across
/// concurrent reads via [`StructuralPageSchedulerPool`], backed by the pool's
/// [`LanceCache`] so idle page memory stays bounded.
#[derive(Debug, Clone)]
pub struct ReusableStructuralScheduler {
    root_scheduler: Arc<dyn ReusableFieldScheduler>,
    cache: Arc<LanceCache>,
    arrow_schema: Arc<ArrowSchema>,
    view_schema: Option<Arc<ArrowSchema>>,
    column_contexts: Arc<[ColumnContext]>,
    validate_on_decode: bool,
    inline_scheduling: Option<bool>,
    batch_size_bytes_mode: BatchSizeBytesMode,
}

impl ReusableStructuralScheduler {
    /// Builds a reusable structural scheduler for the given projection schema,
    /// bound to the provided file-scoped [`PageSchedulerPool`] and its cache.
    pub fn try_new(
        schema: &Schema,
        column_indices: &[u32],
        column_infos: &[Arc<ColumnInfo>],
        decoder_config: &DecoderConfig,
        page_pool: &PageSchedulerPool,
    ) -> Result<Self> {
        let arrow_schema = Arc::new(ArrowSchema::from(schema));
        let column_contexts: Arc<[ColumnContext]> = root_column_contexts(schema).into();
        let mut root_metadata = std::collections::HashMap::with_capacity(1);
        root_metadata.insert("__lance_decoder_root".to_string(), "true".to_string());
        let root_field = Field {
            name: "root".to_string(),
            id: -1,
            parent_id: -1,
            logical_type: lance_core::datatypes::LogicalType::from("struct"),
            metadata: root_metadata,
            encoding: None,
            nullable: false,
            children: schema.fields.clone(),
            dictionary: None,
            unenforced_primary_key_position: None,
            unenforced_clustering_key_position: None,
        };
        let mut column_iter = ColumnInfoIter::new(column_infos.to_vec(), column_indices);
        let strategy = CoreFieldDecoderStrategy::from_decoder_config(decoder_config);
        let root_scheduler = strategy.create_structural_field_scheduler_pooled(
            &root_field,
            &mut column_iter,
            page_pool,
        )?;
        Ok(Self {
            root_scheduler: Arc::from(root_scheduler),
            cache: page_pool.cache().clone(),
            view_schema: None,
            arrow_schema,
            column_contexts,
            validate_on_decode: decoder_config.validate_on_decode,
            inline_scheduling: decoder_config.inline_scheduling,
            batch_size_bytes_mode: decoder_config.batch_size_bytes_mode,
        })
    }

    pub fn arrow_schema(&self) -> &Arc<ArrowSchema> {
        self.view_schema.as_ref().unwrap_or(&self.arrow_schema)
    }

    /// Share the scheduler's physical pages while returning top-level byte
    /// columns as views. For example, LargeUtf8 becomes Utf8View in both
    /// [Self::arrow_schema] and the batches produced by [Self::schedule_and_decode].
    /// Batches retain schema metadata across asynchronous, direct and blocking reads.
    /// Dictionary-encoded pages expand to values per page. Direct reuse of
    /// dictionary buffers is not guaranteed.
    pub fn with_byte_views(&self) -> Self {
        Self {
            view_schema: Some(byte_views::schema(&self.arrow_schema)),
            ..self.clone()
        }
    }

    fn build_root_decoder(&self) -> Result<StructuralStructDecoder> {
        Ok(StructuralStructDecoder::new_with_output(
            self.arrow_schema.fields().clone(),
            self.view_schema.clone(),
            self.validate_on_decode,
            /*is_root=*/ true,
            /*nullable=*/ false,
        )?
        .with_shared_column_contexts(self.column_contexts.clone()))
    }

    async fn ensure_initialized(
        &self,
        requested_ranges: &[Range<u64>],
        filter: &FilterExpression,
        io: &Arc<dyn EncodingsIo>,
    ) -> Result<PinnedPages> {
        let mut pinned = PinnedPages::new();
        if self
            .root_scheduler
            .try_pin_initialized(Some(requested_ranges), &mut pinned)
        {
            return Ok(pinned);
        }
        let context = SchedulerContext::new(io.clone(), self.cache.clone());
        self.root_scheduler
            .initialize_and_pin(Some(requested_ranges), filter, &context)
            .await
    }

    /// Schedules and returns a stream of [`ReadBatchTask`]s using the reusable
    /// structural scheduler tree.
    pub async fn schedule_and_decode(
        &self,
        requested_rows: RequestedRows,
        filter: FilterExpression,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
        io: Arc<dyn EncodingsIo>,
    ) -> Result<BoxStream<'static, ReadBatchTask>> {
        if requested_rows.num_rows() == 0 {
            return Ok(stream::empty().boxed());
        }
        let requested_rows = requested_rows.trim_empty_ranges();
        let num_rows = requested_rows.num_rows();
        let is_range_request = matches!(&requested_rows, RequestedRows::Ranges(_));
        let probe_width = is_range_request && filter.is_noop();
        let spawn_batch_decode_tasks = should_spawn_structural_batch_decode_tasks(
            is_range_request,
            num_rows,
            batch_size,
            batch_size_bytes,
        );

        let requested_ranges = requested_rows.into_ranges()?;
        let batch_size = if !is_range_request && spawn_batch_decode_tasks {
            scattered_take_batch_size(&requested_ranges, num_rows, batch_size)
        } else {
            batch_size
        };
        let pinned = self
            .ensure_initialized(&requested_ranges, &filter, &io)
            .await?;

        let inline_scheduling = self
            .inline_scheduling
            .unwrap_or_else(|| num_rows <= inline_scheduling_threshold());
        let structural_decoder = self.build_root_decoder()?;

        if inline_scheduling {
            let mut messages = VecDeque::new();
            schedule_structural_ranges(
                self.root_scheduler.as_ref(),
                &requested_ranges,
                &filter,
                io.clone(),
                self.cache.clone(),
                |msg| {
                    messages.push_back(msg);
                    true
                },
            );
            drop(pinned);
            Ok(StructuralBatchDecodeStream::with_context(
                DecoderContext::from_inline(messages),
                batch_size,
                num_rows,
                structural_decoder,
                spawn_batch_decode_tasks,
                batch_size_bytes,
                self.batch_size_bytes_mode,
                Some(io),
            )
            .into_stream_with_probe(probe_width))
        } else {
            let (tx, rx) = mpsc::unbounded_channel();
            let decode_stream = StructuralBatchDecodeStream::with_context(
                DecoderContext::new(rx),
                batch_size,
                num_rows,
                structural_decoder,
                spawn_batch_decode_tasks,
                batch_size_bytes,
                self.batch_size_bytes_mode,
                Some(io.clone()),
            )
            .into_stream_with_probe(probe_width);
            let root_scheduler = self.root_scheduler.clone();
            let cache = self.cache.clone();
            let scheduling = async move {
                let _pinned = pinned;
                schedule_structural_ranges(
                    root_scheduler.as_ref(),
                    &requested_ranges,
                    &filter,
                    io,
                    cache,
                    |msg| tx.send(msg).is_ok(),
                );
            };
            let scheduler_handle = lance_core::utils::tokio::spawn(scheduling);
            Ok(check_scheduler_on_drop(decode_stream, scheduler_handle))
        }
    }

    /// Returns whether `requested_rows` with `batch_size` and `batch_size_bytes`
    /// can use [`Self::schedule_and_decode_direct`] without losing multi-batch
    /// decode parallelism.
    pub fn can_decode_direct(
        &self,
        requested_rows: &RequestedRows,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
    ) -> bool {
        let num_rows = requested_rows.num_rows();
        if num_rows == 0 {
            return true;
        }
        let is_range_request = matches!(requested_rows, RequestedRows::Ranges(_));
        let spawn_batch_decode_tasks = should_spawn_structural_batch_decode_tasks(
            is_range_request,
            num_rows,
            batch_size,
            batch_size_bytes,
        );
        let inline_scheduling = self
            .inline_scheduling
            .unwrap_or_else(|| num_rows <= inline_scheduling_threshold());
        !spawn_batch_decode_tasks
            && inline_scheduling
            && num_rows <= u64::from(batch_size)
            && batch_size_bytes.is_none()
    }

    /// Schedules and returns a direct [`RecordBatch`] stream without the
    /// intermediate `ReadBatchTask` + `buffered` combinator layers. Callers
    /// should check [`Self::can_decode_direct`] first. Once the stream returns
    /// `None`, further polls also return `None`.
    pub async fn schedule_and_decode_direct(
        &self,
        requested_rows: RequestedRows,
        filter: FilterExpression,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
        io: Arc<dyn EncodingsIo>,
    ) -> Result<BoxStream<'static, Result<RecordBatch>>> {
        if requested_rows.num_rows() == 0 {
            return Ok(stream::empty().boxed());
        }
        let requested_rows = requested_rows.trim_empty_ranges();
        let num_rows = requested_rows.num_rows();

        let requested_ranges = requested_rows.into_ranges()?;
        let pinned = self
            .ensure_initialized(&requested_ranges, &filter, &io)
            .await?;

        let structural_decoder = self.build_root_decoder()?;
        let mut messages = VecDeque::new();
        schedule_structural_ranges(
            self.root_scheduler.as_ref(),
            &requested_ranges,
            &filter,
            io.clone(),
            self.cache.clone(),
            |msg| {
                messages.push_back(msg);
                true
            },
        );
        drop(pinned);
        Ok(StructuralBatchDecodeStream::with_context(
            DecoderContext::from_inline(messages),
            batch_size,
            num_rows,
            structural_decoder,
            false,
            batch_size_bytes,
            self.batch_size_bytes_mode,
            Some(io),
        )
        .into_direct_batch_stream())
    }

    /// Blocking counterpart of [`Self::schedule_and_decode`], avoiding Tokio
    /// runtime parking when pages are already initialized and I/O completes
    /// synchronously.
    pub fn schedule_and_decode_blocking(
        &self,
        requested_rows: RequestedRows,
        filter: FilterExpression,
        batch_size: u32,
        io: Arc<dyn EncodingsIo>,
    ) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
        if requested_rows.num_rows() == 0 {
            return Ok(Box::new(RecordBatchIterator::new(
                vec![],
                self.arrow_schema().clone(),
            )));
        }
        let requested_rows = requested_rows.trim_empty_ranges();
        let num_rows = requested_rows.num_rows();
        let requested_ranges = requested_rows.into_ranges()?;

        let mut pinned = PinnedPages::new();
        if !self
            .root_scheduler
            .try_pin_initialized(Some(&requested_ranges), &mut pinned)
        {
            let context = SchedulerContext::new(io.clone(), self.cache.clone());
            pinned = WAITER_RT.block_on(self.root_scheduler.initialize_and_pin(
                Some(&requested_ranges),
                &filter,
                &context,
            ))?;
        }

        let mut messages = VecDeque::new();
        {
            let _enter = WAITER_RT.enter();
            schedule_structural_ranges(
                self.root_scheduler.as_ref(),
                &requested_ranges,
                &filter,
                io.clone(),
                self.cache.clone(),
                |msg| {
                    messages.push_back(msg);
                    true
                },
            );
        }
        drop(pinned);

        let structural_decoder = self.build_root_decoder()?;
        Ok(Box::new(BatchDecodeIterator::new_with_io(
            messages,
            batch_size,
            num_rows,
            structural_decoder,
            self.arrow_schema().clone(),
            Some(io),
        )))
    }
}

async fn create_scheduler_decoder(
    column_infos: Vec<Arc<ColumnInfo>>,
    requested_rows: RequestedRows,
    filter: FilterExpression,
    column_indices: Vec<u32>,
    target_schema: Arc<Schema>,
    config: SchedulerDecoderConfig,
    v20_codec_pool_budget: Option<u64>,
) -> Result<BoxStream<'static, ReadBatchTask>> {
    let num_rows = requested_rows.num_rows();
    let is_range_request = matches!(&requested_rows, RequestedRows::Ranges(_));

    let is_structural = column_infos[0].is_structural();
    let admitted_io = config.io.decode_reservation().map(|_| config.io.clone());
    if admitted_io.is_some() && !is_structural {
        return Err(Error::not_supported(
            "pre-admitted decoding requires structural encoding",
        ));
    }
    let spawn_structural_batch_decode_tasks = should_spawn_structural_batch_decode_tasks(
        is_range_request,
        num_rows,
        config.batch_size,
        config.batch_size_bytes,
    );

    // The scheduler's `initialize` may perform I/O to load column metadata
    // unless that metadata is already in the cache.  This metadata loading
    // happens as part of this call and should be parallelized if reading
    // multiple files.  We pass the rows we are about to schedule so that the
    // structural path only initializes the pages those rows touch.
    let requested_ranges = requested_rows.into_ranges()?;
    let batch_size = if is_structural && !is_range_request && spawn_structural_batch_decode_tasks {
        scattered_take_batch_size(&requested_ranges, num_rows, config.batch_size)
    } else {
        config.batch_size
    };
    let v20_admission = if !is_structural {
        config.batch_size_bytes.map(|target| {
            V20AdmissionController::new(V20BudgetConfig::from_batch_and_pool(
                target,
                v20_codec_pool_budget,
            ))
        })
    } else {
        None
    };
    let mut decode_scheduler = DecodeBatchScheduler::try_new_with_ranges_and_v20_admission(
        target_schema.as_ref(),
        &column_indices,
        &column_infos,
        &vec![],
        num_rows,
        config.decoder_plugins,
        config.io.clone(),
        config.cache,
        Some(&requested_ranges),
        &filter,
        &config.decoder_config,
        v20_admission.clone(),
    )
    .await?;

    // For small requests the scheduling cost is dwarfed by the overhead of
    // spawning a task, so we run scheduling inline (still as part of this
    // await) before returning.  The threshold is configurable via
    // `LANCE_INLINE_SCHEDULING_THRESHOLD`, and callers can force either
    // strategy via `DecoderConfig::inline_scheduling`.
    let inline_scheduling = config
        .decoder_config
        .inline_scheduling
        .unwrap_or_else(|| num_rows <= inline_scheduling_threshold());

    if inline_scheduling && is_structural {
        let mut messages = VecDeque::new();
        decode_scheduler.do_schedule_ranges(
            &requested_ranges,
            &filter,
            config.io,
            |msg| {
                messages.push_back(msg);
                true
            },
            None,
        );
        let arrow_schema = ArrowSchema::from(target_schema.as_ref());
        let structural_decoder = StructuralStructDecoder::new(
            arrow_schema.fields,
            config.decoder_config.validate_on_decode,
            /*is_root=*/ true,
            /*nullable=*/ false,
        )?
        .with_column_contexts(root_column_contexts(&target_schema));
        return Ok(StructuralBatchDecodeStream::with_context(
            DecoderContext::from_inline(messages),
            batch_size,
            num_rows,
            structural_decoder,
            spawn_structural_batch_decode_tasks,
            config.batch_size_bytes,
            config.decoder_config.batch_size_bytes_mode,
            admitted_io,
        )
        .into_stream_with_probe(is_range_request && filter.is_noop()));
    }

    let (tx, rx) = mpsc::unbounded_channel();

    let probe_width = is_range_request && filter.is_noop();
    let decode_stream = if is_structural {
        let arrow_schema = ArrowSchema::from(target_schema.as_ref());
        let structural_decoder = StructuralStructDecoder::new(
            arrow_schema.fields,
            config.decoder_config.validate_on_decode,
            /*is_root=*/ true,
            /*nullable=*/ false,
        )?
        .with_column_contexts(root_column_contexts(&target_schema));
        StructuralBatchDecodeStream::with_context(
            DecoderContext::new(rx),
            batch_size,
            num_rows,
            structural_decoder,
            spawn_structural_batch_decode_tasks,
            config.batch_size_bytes,
            config.decoder_config.batch_size_bytes_mode,
            admitted_io,
        )
        .into_stream_with_probe(probe_width)
    } else {
        create_decode_stream_with_options(
            &target_schema,
            num_rows,
            batch_size,
            false,
            config.decoder_config.validate_on_decode,
            spawn_structural_batch_decode_tasks,
            rx,
            config.batch_size_bytes,
            true,
            probe_width,
            v20_admission,
        )?
    };

    if inline_scheduling {
        decode_scheduler.schedule_ranges(&requested_ranges, &filter, tx, config.io);
        Ok(decode_stream)
    } else {
        // Spawn the (still synchronous) scheduling work so that decoder
        // messages can stream into the channel while the consumer is
        // already pulling from the decode stream.
        let scheduling = async move {
            decode_scheduler.schedule_ranges(&requested_ranges, &filter, tx, config.io)
        };
        let scheduler_handle = lance_core::utils::tokio::spawn(scheduling);
        Ok(check_scheduler_on_drop(decode_stream, scheduler_handle))
    }
}

/// Initializes the scheduler, schedules the requested rows, and returns a
/// stream of decode tasks for the resulting batches.
///
/// This is a convenience function that creates both the scheduler and the
/// decoder, which can be a little tricky to get right.
///
/// # Why is this async?
///
/// Constructing the scheduler runs `initialize` which will perform I/O
/// unless the data required is already in the file metadata cache.
///
/// When `DecoderConfig::inline_scheduling` resolves to `true`, the
/// subsequent (synchronous) scheduling work also runs before this function
/// returns, leaving a fully primed decode stream.
pub async fn schedule_and_decode(
    column_infos: Vec<Arc<ColumnInfo>>,
    requested_rows: RequestedRows,
    filter: FilterExpression,
    column_indices: Vec<u32>,
    target_schema: Arc<Schema>,
    config: SchedulerDecoderConfig,
) -> Result<BoxStream<'static, ReadBatchTask>> {
    schedule_and_decode_with_v20_pool_budget(
        column_infos,
        requested_rows,
        filter,
        column_indices,
        target_schema,
        config,
        None,
    )
    .await
}

/// Internal variant of [`schedule_and_decode`] that allows callers with an explicit
/// operation memory pool (e.g. `update_columns`) to cap V2.0 codec decompression memory
/// independently of `SchedulerDecoderConfig::batch_size_bytes`.
#[doc(hidden)]
pub async fn schedule_and_decode_with_v20_pool_budget(
    column_infos: Vec<Arc<ColumnInfo>>,
    requested_rows: RequestedRows,
    filter: FilterExpression,
    column_indices: Vec<u32>,
    target_schema: Arc<Schema>,
    config: SchedulerDecoderConfig,
    v20_codec_pool_budget: Option<u64>,
) -> Result<BoxStream<'static, ReadBatchTask>> {
    if requested_rows.num_rows() == 0 {
        return Ok(stream::empty().boxed());
    }

    // If the user requested any ranges that are empty, ignore them.  They are pointless and
    // trying to read them has caused bugs in the past.
    let requested_rows = requested_rows.trim_empty_ranges();

    let io = config.io.clone();

    let stream = create_scheduler_decoder(
        column_infos,
        requested_rows,
        filter,
        column_indices,
        target_schema,
        config,
        v20_codec_pool_budget,
    )
    .await?;

    // Keep the io alive until the stream is dropped or finishes.  Otherwise the
    // I/O drops as soon as the scheduling is finished and the I/O loop terminates.
    Ok(stream.finally(move || drop(io)).boxed())
}

pub static WAITER_RT: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
});

/// Schedules and decodes the requested data in a blocking fashion
///
/// This function is a blocking version of [`schedule_and_decode`]. It schedules the requested data
/// and decodes it in the current thread.
///
/// This can be useful when the disk is fast (or the data is in memory) and the amount
/// of data is relatively small.  For example, when doing a take against NVMe or in-memory data.
///
/// This should NOT be used for full scans.  Even if the data is in memory this function will
/// not parallelize the decode and will be slower than the async version.  Full scans typically
/// make relatively few IOPs and so the asynchronous overhead is much smaller.
///
/// This method will first completely run the scheduling process.  Then it will run the
/// decode process.
pub fn schedule_and_decode_blocking(
    column_infos: Vec<Arc<ColumnInfo>>,
    requested_rows: RequestedRows,
    filter: FilterExpression,
    column_indices: Vec<u32>,
    target_schema: Arc<Schema>,
    config: SchedulerDecoderConfig,
) -> Result<Box<dyn RecordBatchReader + Send + 'static>> {
    if requested_rows.num_rows() == 0 {
        let arrow_schema = Arc::new(ArrowSchema::from(target_schema.as_ref()));
        return Ok(Box::new(RecordBatchIterator::new(vec![], arrow_schema)));
    }

    let requested_rows = requested_rows.trim_empty_ranges();
    let num_rows = requested_rows.num_rows();
    let is_structural = column_infos[0].is_structural();

    // Initialize the scheduler.  This is still "asynchronous" but we run it with a current-thread
    // runtime.  Pass the rows we are about to schedule so the structural path
    // only initializes the pages those rows touch.
    let requested_ranges = requested_rows.into_ranges()?;
    let mut decode_scheduler = WAITER_RT.block_on(DecodeBatchScheduler::try_new_with_ranges(
        target_schema.as_ref(),
        &column_indices,
        &column_infos,
        &vec![],
        num_rows,
        config.decoder_plugins,
        config.io.clone(),
        config.cache,
        Some(&requested_ranges),
        &filter,
        &config.decoder_config,
    ))?;

    // Schedule the requested rows directly into a VecDeque without a channel.
    // Enter `WAITER_RT` so custom `EncodingsIo` implementations that spawn onto
    // the current Tokio runtime do not panic when invoked from a plain thread.
    let mut messages = VecDeque::new();
    {
        let _rt_guard = WAITER_RT.enter();
        decode_scheduler.do_schedule_ranges(
            &requested_ranges,
            &filter,
            config.io,
            |msg| {
                messages.push_back(msg);
                true
            },
            None,
        );
    }

    // Create a decoder to decode the messages
    let decode_iterator = create_decode_iterator(
        &target_schema,
        num_rows,
        config.batch_size,
        config.decoder_config.validate_on_decode,
        is_structural,
        messages,
    )?;

    Ok(decode_iterator)
}

/// A decoder for single-column encodings of primitive data (this includes fixed size
/// lists of primitive data)
///
/// Physical decoders are able to decode into existing buffers for zero-copy operation.
///
/// Instances should be stateless and `Send` / `Sync`.  This is because multiple decode
/// tasks could reference the same page.  For example, imagine a page covers rows 0-2000
/// and the decoder stream has a batch size of 1024.  The decoder will be needed by both
/// the decode task for batch 0 and the decode task for batch 1.
///
/// See [`crate::decoder`] for more information
pub trait PrimitivePageDecoder: Send + Sync {
    /// Number of stored dictionary values, if this decoder preserves dictionary encoding.
    fn dictionary_len(&self) -> Option<u64> {
        None
    }

    /// Decode data into buffers
    ///
    /// This may be a simple zero-copy from a disk buffer or could involve complex decoding
    /// such as decompressing from some compressed representation.
    ///
    /// Capacity is stored as a tuple of (num_bytes: u64, is_needed: bool).  The `is_needed`
    /// portion only needs to be updated if the encoding has some concept of an "optional"
    /// buffer.
    ///
    /// Encodings can have any number of input or output buffers.  For example, a dictionary
    /// decoding will convert two buffers (indices + dictionary) into a single buffer
    ///
    /// Binary decodings have two output buffers (one for values, one for offsets)
    ///
    /// Other decodings could even expand the # of output buffers.  For example, we could decode
    /// fixed size strings into variable length strings going from one input buffer to multiple output
    /// buffers.
    ///
    /// Each Arrow data type typically has a fixed structure of buffers and the encoding chain will
    /// generally end at one of these structures.  However, intermediate structures may exist which
    /// do not correspond to any Arrow type at all.  For example, a bitpacking encoding will deal
    /// with buffers that have bits-per-value that is not a multiple of 8.
    ///
    /// The `primitive_array_from_buffers` method has an expected buffer layout for each arrow
    /// type (order matters) and encodings that aim to decode into arrow types should respect
    /// this layout.
    /// # Arguments
    ///
    /// * `rows_to_skip` - how many rows to skip (within the page) before decoding
    /// * `num_rows` - how many rows to decode
    /// * `all_null` - A mutable bool, set to true if a decoder determines all values are null
    fn decode(&self, rows_to_skip: u64, num_rows: u64) -> Result<DataBlock>;

    /// Returns the variable-width **value** bytes (the bytes an offsets buffer
    /// indexes into) that decoding `num_rows` rows starting at `rows_to_skip`
    /// will produce, or `None` when the encoding cannot report sizes without
    /// decoding.  An upper bound is acceptable; callers use this to keep i32
    /// offset values within capacity, so over-estimating only splits batches
    /// earlier while under-estimating would let them overflow.
    fn variable_width_bytes(&self, _rows_to_skip: u64, _num_rows: u64) -> Result<Option<u64>> {
        Ok(None)
    }
}

/// A scheduler for single-column encodings of primitive data
///
/// The scheduler is responsible for calculating what I/O is needed for the requested rows
///
/// Instances should be stateless and `Send` and `Sync`.  This is because instances can
/// be shared in follow-up I/O tasks.
///
/// See [`crate::decoder`] for more information
pub trait PageScheduler: Send + Sync + std::fmt::Debug {
    /// Schedules a batch of I/O to load the data needed for the requested ranges
    ///
    /// Returns a future that will yield a decoder once the data has been loaded
    ///
    /// # Arguments
    ///
    /// * `range` - the range of row offsets (relative to start of page) requested
    ///   these must be ordered and must not overlap
    /// * `scheduler` - a scheduler to submit the I/O request to
    /// * `top_level_row` - the row offset of the top level field currently being
    ///   scheduled.  This can be used to assign priority to I/O requests
    fn schedule_ranges(
        &self,
        ranges: &[Range<u64>],
        scheduler: &Arc<dyn EncodingsIo>,
        top_level_row: u64,
    ) -> BoxFuture<'static, Result<Box<dyn PrimitivePageDecoder>>>;
}

/// A trait to control the priority of I/O
pub trait PriorityRange: std::fmt::Debug + Send + Sync {
    fn advance(&mut self, num_rows: u64);
    fn current_priority(&self) -> u64;
    fn box_clone(&self) -> Box<dyn PriorityRange>;
}

/// A simple priority scheme for top-level fields with no parent
/// repetition
#[derive(Debug)]
pub struct SimplePriorityRange {
    priority: u64,
}

impl SimplePriorityRange {
    fn new(priority: u64) -> Self {
        Self { priority }
    }
}

impl PriorityRange for SimplePriorityRange {
    fn advance(&mut self, num_rows: u64) {
        self.priority += num_rows;
    }

    fn current_priority(&self) -> u64 {
        self.priority
    }

    fn box_clone(&self) -> Box<dyn PriorityRange> {
        Box::new(Self {
            priority: self.priority,
        })
    }
}

/// Determining the priority of a list request is tricky.  We want
/// the priority to be the top-level row.  So if we have a
/// `list<list<int>>` and each outer list has 10 rows and each inner
/// list has 5 rows then the priority of the 100th item is 1 because
/// it is the 5th item in the 10th item of the *second* row.
///
/// This structure allows us to keep track of this complicated priority
/// relationship.
///
/// There's a fair amount of bookkeeping involved here.
///
/// A better approach (using repetition levels) is coming in the future.
pub struct ListPriorityRange {
    base: Box<dyn PriorityRange>,
    offsets: Arc<[u64]>,
    cur_index_into_offsets: usize,
    cur_position: u64,
}

impl ListPriorityRange {
    pub(crate) fn new(base: Box<dyn PriorityRange>, offsets: Arc<[u64]>) -> Self {
        Self {
            base,
            offsets,
            cur_index_into_offsets: 0,
            cur_position: 0,
        }
    }
}

impl std::fmt::Debug for ListPriorityRange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ListPriorityRange")
            .field("base", &self.base)
            .field("offsets.len()", &self.offsets.len())
            .field("cur_index_into_offsets", &self.cur_index_into_offsets)
            .field("cur_position", &self.cur_position)
            .finish()
    }
}

impl PriorityRange for ListPriorityRange {
    fn advance(&mut self, num_rows: u64) {
        // We've scheduled X items.  Now walk through the offsets to
        // determine how many rows we've scheduled.
        self.cur_position += num_rows;
        let mut idx_into_offsets = self.cur_index_into_offsets;
        while idx_into_offsets + 1 < self.offsets.len()
            && self.offsets[idx_into_offsets + 1] <= self.cur_position
        {
            idx_into_offsets += 1;
        }
        let base_rows_advanced = idx_into_offsets - self.cur_index_into_offsets;
        self.cur_index_into_offsets = idx_into_offsets;
        self.base.advance(base_rows_advanced as u64);
    }

    fn current_priority(&self) -> u64 {
        self.base.current_priority()
    }

    fn box_clone(&self) -> Box<dyn PriorityRange> {
        Box::new(Self {
            base: self.base.box_clone(),
            offsets: self.offsets.clone(),
            cur_index_into_offsets: self.cur_index_into_offsets,
            cur_position: self.cur_position,
        })
    }
}

/// Contains the context for a scheduler
/// The writer accumulates about this many bytes of values per column before it
/// cuts pages (`EncodingOptions::cache_bytes_per_column`), and the rep/def
/// budget of a mini-block chunk then splits that block into many small pages
/// for nested columns. Batching reads back up to this size restores one
/// I/O request per accumulated block.
pub(crate) const IO_REQUEST_BATCH_BYTES: u64 = 8 * 1024 * 1024;

type SharedRead = Shared<BoxFuture<'static, std::result::Result<Arc<Vec<Bytes>>, CloneableError>>>;

/// What a pending read receives once its batch is submitted, with its charge
/// if the window sent the read ahead of the decoder.
enum SubmittedRead {
    /// The read completed synchronously via `EncodingsIo::submit_request_or_sync`.
    /// The optional backpressure guard stays alive until the consumer polls or
    /// drops the read.
    Ready(
        Result<Vec<Bytes>>,
        Option<Charge>,
        Option<Arc<dyn Send + Sync>>,
    ),
    /// The read was alone in its batch and owns the request.
    Alone(BoxFuture<'static, Result<Vec<Bytes>>>, Option<Charge>),
    /// The batched request and the position of each of the read's ranges in it.
    Shared(SharedRead, Vec<usize>, Option<Charge>),
}

struct PendingRead {
    ranges: Vec<Range<u64>>,
    priority: u64,
    tx: oneshot::Sender<SubmittedRead>,
    /// The read's share of its run's [`LateWindow`], set once the window sends it
    /// ahead of the decoder. `None` while queued and for reads sent any other way.
    charge: Option<Charge>,
    /// Queued by a scheduling step of a nested batch (a list page's items).
    is_nested_step: bool,
}

/// Collects the reads submitted while one scheduling step runs and sends them
/// to the I/O layer as a single request.
///
/// The I/O scheduler only coalesces the ranges of one request, so the reads a
/// step issues for different pages, or for different columns, cost one request
/// each even when they sit next to each other in the file. A take of a few rows
/// reads a few bytes per column, and a file's small pages are packed together,
/// so batching them turns dozens of requests into a handful.
///
/// A batch is submitted by [`Self::flush`] when the step ends, as soon as the
/// queued reads reach [`IO_REQUEST_BATCH_BYTES`] (a page that shards its own
/// reads to bound buffering keeps every shard in a bounded read), or when a
/// caller awaits one of its reads, so a read queued outside a step (indirect
/// I/O issued from a load future) never waits for a flush that does not come.
/// That last flush waits for one yield first: sibling futures polled in the
/// same pass (a struct's columns initializing their pages, a scan line's list
/// columns fetching their items) all queue their reads before the first of
/// them resumes and submits the lot.
///
/// The decoder awaits 2.0 indirect reads (string bytes, list items) only when
/// it reaches the page, so the tasks that queue them hold a [`LateReadGuard`].
/// The guards taken during one scheduling step form a group. After the run
/// calls [`Self::finish_scheduling`], one yield after a group's last guard
/// drops, the batch sends the queued reads as one request, shared by the groups
/// that close meanwhile, if they fit in the run's [`LateWindow`]. Reads that do
/// not fit stay queued until consumed reads make room, a request batch of them
/// is queued, or the decoder awaits them.
///
/// A list page's task schedules its items through a nested batch and awaits
/// their offsets at once. After the run finishes, awaiting such a nested step
/// read sends the other nested step reads, and the late reads a full-size
/// window holds back stay queued.
pub(crate) struct RequestBatch {
    shared: Arc<BatchShared>,
}

struct BatchShared {
    inner: Arc<dyn EncodingsIo>,
    /// For the batch of a 2.0 list page's items, the batch of the list's run (also
    /// `inner`), which merges the reads of this batch's steps with those of the
    /// other list pages. `None` for a top-level batch.
    outer: Option<Arc<Self>>,
    state: Mutex<BatchState>,
    /// Owned by a top-level batch (no `outer`) and shared by every batch nested
    /// under it.
    window: OnceLock<Arc<LateWindow>>,
}

#[derive(Default)]
struct BatchState {
    reads: Vec<PendingRead>,
    /// Running sum of bytes across `reads` so `queue()` checks the batch budget
    /// in O(1) instead of rescanning every previously queued read.
    queued_bytes: u64,
    /// The group that a guard taken now joins.
    next_group: u64,
    is_scheduling_finished: bool,
    /// Set while a late flush waits for its yield.
    is_late_flush_queued: bool,
    /// How many guards of each group are still held.
    open_producers: Vec<(u64, usize)>,
}

impl BatchState {
    fn take_reads(&mut self) -> Vec<PendingRead> {
        self.queued_bytes = 0;
        std::mem::take(&mut self.reads)
    }

    fn replace_reads(&mut self, reads: Vec<PendingRead>) {
        self.queued_bytes = RequestBatch::queued_bytes(&reads);
        self.reads = reads;
    }
}

impl std::fmt::Debug for RequestBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestBatch").finish_non_exhaustive()
    }
}

impl RequestBatch {
    pub(crate) fn new(inner: Arc<dyn EncodingsIo>) -> Self {
        Self::with_outer(inner, None)
    }

    /// A batch that queues its late reads in `outer`, the batch of the run
    /// that scheduled this one, and shares its window.
    pub(crate) fn nested_in(outer: Arc<Self>) -> Self {
        let outer_shared = outer.shared.clone();
        Self::with_outer(outer, Some(outer_shared))
    }

    fn with_outer(inner: Arc<dyn EncodingsIo>, outer: Option<Arc<BatchShared>>) -> Self {
        Self {
            shared: Arc::new(BatchShared {
                inner,
                outer,
                state: Mutex::default(),
                window: OnceLock::new(),
            }),
        }
    }

    fn queued_bytes(pending: &[PendingRead]) -> u64 {
        pending
            .iter()
            .flat_map(|read| &read.ranges)
            .fold(0u64, |total, range| {
                total.saturating_add(range.end.saturating_sub(range.start))
            })
    }

    /// Bytes requested by the reads collected so far.
    pub(crate) fn pending_bytes(&self) -> u64 {
        self.shared.state.lock().unwrap().queued_bytes
    }

    /// Ends a scheduling step and submits the collected reads as one request.
    pub(crate) fn flush(&self) {
        let reads = {
            let mut state = self.shared.state.lock().unwrap();
            state.next_group += 1;
            state.take_reads()
        };
        Self::submit_batch(&self.shared.step_io(), reads);
    }

    /// Marks the end of the scheduling run and submits the reads already queued.
    pub(crate) fn finish_scheduling(&self) {
        let reads = {
            let mut state = self.shared.state.lock().unwrap();
            state.is_scheduling_finished = true;
            state.next_group += 1;
            state.take_reads()
        };
        Self::submit_batch(&self.shared.step_io(), reads);
    }

    /// Submits `pending` as one request, sorted by file offset, and hands each
    /// read its own slice of the result.
    fn submit_batch(inner: &Arc<dyn EncodingsIo>, mut pending: Vec<PendingRead>) {
        // A read whose future was dropped has nobody to hand its bytes to.
        pending.retain(|read| !read.tx.is_canceled());
        if pending.is_empty() {
            return;
        }
        // The I/O layer rejects unsorted ranges, so a lone unsorted read takes
        // the sort and scatter below like any batch.
        if pending.len() == 1
            && pending[0]
                .ranges
                .is_sorted_by_key(|range| (range.start, range.end))
        {
            let read = pending.into_iter().next().unwrap();
            match inner.submit_request_or_sync(read.ranges, read.priority) {
                SubmittedIoRequest::Ready(sync_result, guard) => {
                    let _ = read
                        .tx
                        .send(SubmittedRead::Ready(sync_result, read.charge, guard));
                }
                SubmittedIoRequest::Pending(fut) => {
                    let _ = read.tx.send(SubmittedRead::Alone(fut, read.charge));
                }
            }
            return;
        }
        // The lowest row number any of the batched reads delivers data for.
        let priority = pending.iter().map(|read| read.priority).min().unwrap();
        let mut ordered = pending
            .iter()
            .enumerate()
            .flat_map(|(read_idx, read)| {
                read.ranges
                    .iter()
                    .enumerate()
                    .map(move |(range_idx, range)| (range.clone(), read_idx, range_idx))
            })
            .collect::<Vec<_>>();
        ordered.sort_by_key(|(range, _, _)| (range.start, range.end));
        let ranges = ordered
            .iter()
            .map(|(range, _, _)| range.clone())
            .collect::<Vec<_>>();
        // For every read, where each of its ranges landed in the sorted request.
        let mut positions = pending
            .iter()
            .map(|read| vec![0; read.ranges.len()])
            .collect::<Vec<_>>();
        for (position, (_, read_idx, range_idx)) in ordered.iter().enumerate() {
            positions[*read_idx][*range_idx] = position;
        }
        match inner.submit_request_or_sync(ranges, priority) {
            SubmittedIoRequest::Ready(Ok(bytes), guard) => {
                for (read, read_positions) in pending.into_iter().zip(positions) {
                    let slice = read_positions
                        .into_iter()
                        .map(|position| bytes[position].clone())
                        .collect();
                    let _ =
                        read.tx
                            .send(SubmittedRead::Ready(Ok(slice), read.charge, guard.clone()));
                }
            }
            SubmittedIoRequest::Ready(Err(err), _guard) => {
                let err = CloneableError::new(err);
                for read in pending {
                    let _ = read.tx.send(SubmittedRead::Ready(
                        Err(err.clone().into_inner()),
                        read.charge,
                        None,
                    ));
                }
            }
            SubmittedIoRequest::Pending(fut) => {
                let batched: SharedRead = fut
                    .map(|result| result.map(Arc::new).map_err(CloneableError::new))
                    .boxed()
                    .shared();
                for (read, read_positions) in pending.into_iter().zip(positions) {
                    // The receiver is gone only when the read's future was dropped.
                    let _ = read.tx.send(SubmittedRead::Shared(
                        batched.clone(),
                        read_positions,
                        read.charge,
                    ));
                }
            }
        }
    }

    fn queue(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
        is_nested_step: bool,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        if let Some(invalid) = ranges.iter().find(|range| range.start > range.end) {
            return futures::future::ready(Err(Error::invalid_input(format!(
                "Invalid read range {}..{}: start is after end",
                invalid.start, invalid.end
            ))))
            .boxed();
        }
        let mut state = self.shared.state.lock().unwrap();
        let is_scheduling_finished = state.is_scheduling_finished;
        // Keep every batch within the budget: a page that shards its reads
        // must not have all its shards collapse into one unbounded read.
        let bytes = ranges.iter().fold(0u64, |total, range| {
            total.saturating_add(range.end.saturating_sub(range.start))
        });
        if !state.reads.is_empty()
            && state.queued_bytes.saturating_add(bytes) > IO_REQUEST_BATCH_BYTES
        {
            // Until the run finishes, the queued reads belong to its current
            // step, so they go where the step's flush sends them.
            let io = if is_scheduling_finished {
                self.shared.inner.clone()
            } else {
                self.shared.step_io()
            };
            let flushed = state.take_reads();
            Self::submit_batch(&io, flushed);
        }
        let (tx, mut rx) = oneshot::channel();
        state.queued_bytes = state.queued_bytes.saturating_add(bytes);
        state.reads.push(PendingRead {
            ranges,
            priority,
            tx,
            charge: None,
            is_nested_step,
        });
        drop(state);
        let shared = self.shared.clone();
        async move {
            let submitted = match rx.try_recv() {
                // The step that queued this read already flushed it.
                Ok(Some(submitted)) => submitted,
                _ => {
                    // Awaiting a read is the end of whatever step queued it.
                    // Yield once so the siblings polled in the same pass get
                    // to queue too, then submit them all.
                    tokio::task::yield_now().await;
                    shared.submit_queued(is_nested_step);
                    rx.await.map_err(|_| {
                        Error::internal("a batched read was dropped before the batch was submitted")
                    })?
                }
            };
            match submitted {
                SubmittedRead::Ready(result, _charge, _guard) => result,
                SubmittedRead::Alone(request, _charge) => request.await,
                SubmittedRead::Shared(batched, positions, _charge) => {
                    let bytes = batched.await.map_err(|err| err.into_inner())?;
                    Ok(positions
                        .into_iter()
                        .map(|position| bytes[position].clone())
                        .collect())
                }
            }
        }
        .boxed()
    }
}

impl EncodingsIo for RequestBatch {
    fn has_payload_read_budget(&self) -> bool {
        self.shared.inner.has_payload_read_budget()
    }

    fn supports_whole_page_reads(&self) -> bool {
        self.shared.inner.supports_whole_page_reads()
    }

    fn max_iop_size(&self) -> Option<u64> {
        self.shared.inner.max_iop_size()
    }

    fn decode_reservation(&self) -> Option<Arc<dyn Send + Sync>> {
        self.shared.inner.decode_reservation()
    }

    fn with_decode_budget(&self, bytes: u64) -> Result<Option<Arc<dyn EncodingsIo>>> {
        self.shared.inner.with_decode_budget(bytes)
    }

    fn reserve_payload_workspace(&self, bytes: u64) -> Result<Option<DecodeReservation>> {
        self.shared.inner.reserve_payload_workspace(bytes)
    }

    fn reserve_decode_batch(&self, inputs: usize) -> Result<BatchDecodeReservation> {
        self.shared.inner.reserve_decode_batch(inputs)
    }

    fn scoped_io_stats(&self) -> Option<Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>> {
        self.shared.inner.scoped_io_stats()
    }

    fn submit_request(
        &self,
        ranges: Vec<Range<u64>>,
        priority: u64,
    ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
        self.queue(ranges, priority, false)
    }

    fn with_bypass_backpressure(&self) -> Option<Arc<dyn EncodingsIo>> {
        self.shared.inner.with_bypass_backpressure()
    }

    fn with_io_stats(
        &self,
        stats: Arc<dyn lance_core::utils::io_stats::IoStatsRecorder>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        self.shared.inner.with_io_stats(stats)
    }

    fn with_coalesce_gap(&self, gap: u64) -> Option<Arc<dyn EncodingsIo>> {
        self.shared.inner.with_coalesce_gap(gap)
    }

    fn with_request_planner(
        &self,
        planner: Arc<lance_core::utils::request_planner::RequestPlanner>,
    ) -> Option<Arc<dyn EncodingsIo>> {
        self.shared.inner.with_request_planner(planner)
    }

    fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn EncodingsIo>> {
        self.shared.inner.with_cloud_burst_coalescing()
    }

    fn io_buffer_size(&self) -> Option<u64> {
        self.shared.inner.io_buffer_size()
    }

    fn max_single_prefetch_size(&self) -> Option<u64> {
        self.shared.inner.max_single_prefetch_size()
    }

    fn coalesce_gap(&self) -> u64 {
        self.shared.inner.coalesce_gap()
    }
}

pub struct SchedulerContext {
    recv: Option<mpsc::UnboundedReceiver<DecoderMessage>>,
    io: Arc<dyn EncodingsIo>,
    /// `io`, as the batch that collects one scheduling step's reads.
    batch: Arc<RequestBatch>,
    cache: Arc<LanceCache>,
    name: String,
    path: Vec<u32>,
    path_names: Vec<String>,
    fsl_dimensions: Vec<u64>,
    v20_admission: Option<Arc<V20AdmissionController>>,
}

pub struct ScopedSchedulerContext<'a> {
    pub context: &'a mut SchedulerContext,
}

impl<'a> ScopedSchedulerContext<'a> {
    pub fn pop(self) -> &'a mut SchedulerContext {
        self.context.pop();
        self.context
    }
}

impl SchedulerContext {
    pub fn new(io: Arc<dyn EncodingsIo>, cache: Arc<LanceCache>) -> Self {
        Self::from_batch(RequestBatch::new(io), cache)
    }

    fn from_batch(batch: RequestBatch, cache: Arc<LanceCache>) -> Self {
        let batch = Arc::new(batch);
        Self {
            io: batch.clone(),
            batch,
            cache,
            recv: None,
            name: "".to_string(),
            path: Vec::new(),
            path_names: Vec::new(),
            fsl_dimensions: Vec::new(),
            v20_admission: None,
        }
    }

    pub(crate) fn v20_admission(&self) -> Option<Arc<V20AdmissionController>> {
        self.v20_admission.clone()
    }

    pub(crate) fn take_v20_admission(&mut self) -> Option<Arc<V20AdmissionController>> {
        self.v20_admission.take()
    }

    pub(crate) fn restore_v20_admission(&mut self, admission: Option<Arc<V20AdmissionController>>) {
        self.v20_admission = admission;
    }

    pub(crate) fn raw_io(&self) -> Arc<dyn EncodingsIo> {
        self.batch.shared.inner.clone()
    }

    pub fn io(&self) -> &Arc<dyn EncodingsIo> {
        &self.io
    }

    /// Use a separate request for speculative I/O so it cannot merge with
    /// required reads or propagate its failures to other columns.
    pub(crate) fn unbatched_io(&self) -> &dyn EncodingsIo {
        self.batch.shared.inner.as_ref()
    }

    /// Submits the reads the schedulers queued since the last step as one request.
    pub fn flush_io(&self) {
        self.batch.flush();
    }

    /// A guard for a task that will queue a late read on [`Self::io`].
    pub(crate) fn late_read_guard(&self) -> LateReadGuard {
        self.batch.late_read_guard()
    }

    pub fn cache(&self) -> &Arc<LanceCache> {
        &self.cache
    }

    pub fn push(&'_ mut self, name: &str, index: u32) -> ScopedSchedulerContext<'_> {
        self.path.push(index);
        self.path_names.push(name.to_string());
        ScopedSchedulerContext { context: self }
    }

    pub fn pop(&mut self) {
        self.path.pop();
        self.path_names.pop();
    }

    /// Lightweight path index push/pop for internal schedulers that do not need
    /// stringified debug path names.
    pub(crate) fn push_index(&mut self, index: u32) {
        self.path.push(index);
    }

    pub(crate) fn pop_index(&mut self) {
        self.path.pop();
    }

    pub(crate) fn push_fsl_dimension(&mut self, dimension: u64) {
        self.fsl_dimensions.push(dimension);
    }

    pub(crate) fn pop_fsl_dimension(&mut self) {
        self.fsl_dimensions.pop();
    }

    pub(crate) fn fsl_depth(&self) -> usize {
        self.fsl_dimensions.len()
    }

    /// Product of enclosing structural fixed-size-list dimensions, or `None`
    /// if a dimension is zero or the product overflows `u64`.
    pub(crate) fn row_group_size(&self) -> Option<u64> {
        self.fsl_dimensions.iter().try_fold(1u64, |acc, &dim| {
            (dim > 0).then(|| acc.checked_mul(dim)).flatten()
        })
    }

    pub fn path_name(&self) -> String {
        let path = self.path_names.join("/");
        if self.recv.is_some() {
            format!("TEMP({}){}", self.name, path)
        } else {
            format!("ROOT{}", path)
        }
    }

    pub fn current_path(&self) -> VecDeque<u32> {
        VecDeque::from_iter(self.path.iter().copied())
    }

    #[deprecated(since = "0.29.1", note = "This is for v2.0 array-encoding paths")]
    pub fn locate_decoder(&mut self, decoder: Box<dyn LogicalPageDecoder>) -> DecoderReady {
        trace!(
            "Scheduling decoder of type {:?} for {:?}",
            decoder.data_type(),
            self.path,
        );
        DecoderReady {
            decoder,
            path: self.current_path(),
        }
    }
}

pub struct UnloadedPageShard(pub BoxFuture<'static, Result<LoadedPageShard>>);

impl std::fmt::Debug for UnloadedPageShard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnloadedPage").finish()
    }
}

#[derive(Debug)]
pub struct ScheduledScanLine {
    pub rows_scheduled: u64,
    pub decoders: Vec<MessageType>,
}

pub trait StructuralSchedulingJob: std::fmt::Debug {
    /// Schedule the next batch of data
    ///
    /// Normally this equates to scheduling the next page of data into one task.  Very large pages
    /// might be split into multiple scan lines.  Each scan line has one or more rows.
    ///
    /// If a scheduler ends early it may return an empty vector.
    fn schedule_next(&mut self, context: &mut SchedulerContext) -> Result<Vec<ScheduledScanLine>>;
}

/// A filter expression to apply to the data
///
/// The core decoders do not currently take advantage of filtering in
/// any way.  In order to maintain the abstraction we represent filters
/// as an arbitrary byte sequence.
///
/// We recommend that encodings use Substrait for filters.
pub struct FilterExpression(pub Bytes);

impl FilterExpression {
    /// Create a filter expression that does not filter any data
    ///
    /// This is currently represented by an empty byte array.  Encoders
    /// that are "filter aware" should make sure they handle this case.
    pub fn no_filter() -> Self {
        Self(Bytes::new())
    }

    /// Returns true if the filter is the same as the [`Self::no_filter`] filter
    pub fn is_noop(&self) -> bool {
        self.0.is_empty()
    }
}

pub trait StructuralFieldScheduler: Send + std::fmt::Debug {
    /// Loads the per-page metadata this column needs before scheduling.
    ///
    /// When `requested_ranges` is present, only pages overlapping those
    /// top-level row ranges are initialized. `None` initializes the complete
    /// field.
    fn initialize<'a>(
        &'a mut self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>>;

    fn schedule_ranges<'a>(
        &'a self,
        ranges: &[Range<u64>],
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>>;

    /// Initialize a child with ranges already validated by its parent.
    #[doc(hidden)]
    fn initialize_selection<'a>(
        &'a mut self,
        selection: &StructuralSelection<'a, '_>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<()>> {
        self.initialize(Some(selection.ranges), filter, context)
    }

    /// Schedule sibling fields in the same row coordinates. Schedulers that
    /// transform coordinates keep using their own range mapping.
    #[doc(hidden)]
    fn schedule_selection<'a>(
        &'a self,
        selection: &mut StructuralSelection<'_, 'a>,
        filter: &FilterExpression,
    ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
        self.schedule_ranges(selection.ranges, filter)
    }
}

/// Active strong references keeping pooled page schedulers alive during a
/// single scheduling pass even when the backing [`LanceCache`] has zero
/// capacity or evicts entries concurrently.
pub(crate) type PinnedPages = Vec<Arc<dyn Any + Send + Sync>>;

/// Crate-internal extension for structural field schedulers that can be shared
/// across concurrent reads inside [`ReusableStructuralScheduler`].
pub(crate) trait ReusableFieldScheduler: StructuralFieldScheduler + Sync {
    /// Attempts to pin every already-initialized page overlapping
    /// `requested_ranges` without awaiting. Returns `true` when all touched
    /// pages were already live.
    fn try_pin_initialized(
        &self,
        requested_ranges: Option<&[Range<u64>]>,
        pinned: &mut PinnedPages,
    ) -> bool;

    /// Initializes any pages overlapping `requested_ranges` that are not live
    /// and returns strong pins for all touched pages.
    fn initialize_and_pin<'a>(
        &'a self,
        requested_ranges: Option<&'a [Range<u64>]>,
        filter: &'a FilterExpression,
        context: &'a SchedulerContext,
    ) -> BoxFuture<'a, Result<PinnedPages>>;
}

/// A trait for tasks that decode data into an Arrow array
pub trait DecodeArrayTask: Send {
    /// Decodes the data into an Arrow array and its data size in bytes
    fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)>;
}

impl DecodeArrayTask for Box<dyn StructuralDecodeArrayTask> {
    fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
        let decoded_array = StructuralDecodeArrayTask::decode(*self)?;
        decoded_array.repdef.ensure_exhausted()?;
        Ok((decoded_array.array, decoded_array.data_size))
    }
}

/// A task to decode data into an Arrow record batch
///
/// It has a child `task` which decodes a struct array with no nulls.
/// This is then converted into a record batch.
pub struct NextDecodeTask {
    /// The decode task itself
    pub task: Box<dyn DecodeArrayTask>,
    /// The number of rows that will be created
    pub num_rows: u64,
}

impl NextDecodeTask {
    // Run the task and produce a record batch
    //
    // If the batch is very large this function will log a warning message
    // suggesting the user try a smaller batch size.
    #[instrument(name = "task_to_batch", level = "debug", skip_all)]
    fn into_batch(
        self,
        emitted_batch_size_warning: Arc<Once>,
        view_schema: Option<Arc<ArrowSchema>>,
    ) -> Result<(RecordBatch, u64)> {
        let (struct_arr, data_size) = self.task.decode()?;
        let batch = RecordBatch::from(struct_arr.as_struct());
        // A StructArray preserves field metadata but has no schema metadata.
        // Only byte view reads opt into restoring the scheduler's schema.
        let batch = match view_schema {
            Some(schema) => batch.with_schema(schema)?,
            None => batch,
        };
        if data_size > BATCH_SIZE_BYTES_WARNING {
            emitted_batch_size_warning.call_once(|| {
                let size_mb = data_size / 1024 / 1024;
                debug!("Lance read in a single batch that contained more than {}MiB of data.  You may want to consider reducing the batch size.", size_mb);
            });
        }
        Ok((batch, data_size))
    }
}

// An envelope to wrap both 2.0 style messages and 2.1 style messages so we can
// share some code paths between the two.  Decoders can safely unwrap into whatever
// style they expect since a file will be either all-2.0 or all-2.1
#[derive(Debug)]
pub enum MessageType {
    // The older v2.0 scheduler/decoder used a scheme where the message was the
    // decoder itself.  The messages were not sent in priority order and the decoder
    // had to wait for I/O, figuring out the correct priority.  This was a lot of
    // complexity.
    DecoderReady(DecoderReady),
    // Starting in 2.1 we use a simpler scheme where the scheduling happens in priority
    // order and the message is an unloaded decoder.  These can be awaited, in order, and
    // the decoder does not have to worry about waiting for I/O.
    UnloadedPage(UnloadedPageShard),
}

impl MessageType {
    pub fn into_array(self) -> DecoderReady {
        match self {
            Self::DecoderReady(decoder) => decoder,
            Self::UnloadedPage(_) => {
                panic!("Expected DecoderReady but got UnloadedPage")
            }
        }
    }

    pub fn into_structural(self) -> UnloadedPageShard {
        match self {
            Self::UnloadedPage(unloaded) => unloaded,
            Self::DecoderReady(_) => {
                panic!("Expected UnloadedPage but got DecoderReady")
            }
        }
    }
}

pub struct DecoderMessage {
    pub scheduled_so_far: u64,
    pub decoders: Vec<MessageType>,
}

enum DecoderMessageSource {
    Channel(mpsc::UnboundedReceiver<Result<DecoderMessage>>),
    Inline(VecDeque<Result<DecoderMessage>>),
}

pub struct DecoderContext {
    source: DecoderMessageSource,
}

impl DecoderContext {
    pub fn new(source: mpsc::UnboundedReceiver<Result<DecoderMessage>>) -> Self {
        Self {
            source: DecoderMessageSource::Channel(source),
        }
    }

    fn from_inline(messages: VecDeque<Result<DecoderMessage>>) -> Self {
        Self {
            source: DecoderMessageSource::Inline(messages),
        }
    }

    async fn recv(&mut self) -> Option<Result<DecoderMessage>> {
        match &mut self.source {
            DecoderMessageSource::Channel(rx) => rx.recv().await,
            DecoderMessageSource::Inline(queue) => queue.pop_front(),
        }
    }
}

#[derive(Debug)]
pub struct DecodedPage {
    pub data: DataBlock,
    pub repdef: RepDefUnraveler,
}

/// Output requirements for appending a variable-width page to shared buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VariablePageDecodePlan {
    /// Number of physical output values, including null slots.
    pub num_values: u64,
    /// Exact size of the output values buffer in bytes.
    pub decompressed_bytes: u64,
    /// Offset width in bits, either 32 or 64.
    pub bits_per_offset: u8,
}

pub trait DecodePageTask: Send + std::fmt::Debug {
    /// Decodes the data into an Arrow array
    fn decode(self: Box<Self>) -> Result<DecodedPage>;

    /// Returns the exact output counts required to decode this page directly into
    /// shared variable-width buffers via [`Self::decode_variable_into`].
    ///
    /// Returns `None` when direct decoding is unsupported or when exact counts are
    /// unavailable without decompressing.
    ///
    /// Implementations returning `Some` must also implement
    /// [`Self::decode_variable_into`], append exactly `decompressed_bytes` bytes to
    /// `out_data`, and append exactly `num_values` end offsets to `out_offsets`.
    fn variable_decode_plan(&self) -> Option<VariablePageDecodePlan> {
        None
    }

    /// Appends this page's decoded values to `out_data` and their end offsets,
    /// measured from the start of `out_data`, to `out_offsets`, returning its
    /// repetition and definition levels for restoring validity and nested structure.
    ///
    /// Callers must only invoke this after [`Self::variable_decode_plan`] returns
    /// `Some`, passing an `out_offsets` variant matching `plan.bits_per_offset`
    /// that already contains the initial starting offset.
    ///
    /// # Errors
    ///
    /// Returns `Error::NotSupported` when direct variable-width decoding is
    /// unsupported, or a corruption/decompression error if the page payload is
    /// invalid.
    fn decode_variable_into(
        self: Box<Self>,
        _out_data: &mut Vec<u8>,
        _out_offsets: &mut VariableWidthOffsets,
    ) -> Result<RepDefUnraveler> {
        Err(Error::not_supported(
            "Direct variable-width decoding is not supported for this page".to_string(),
        ))
    }
}

/// A conservative decoded-size bound for rows containing repeated values.
///
/// Unlike a leaf value count, `max_items` also counts empty/null list markers.
/// It bounds the array length at every enclosing List/Struct layer in the same
/// row domain. For example, `[[], [1, 2]]` needs two outer offsets plus the final
/// offset even though the first list contains no leaf values.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RepeatedSizeEstimate {
    /// Decoded data and structural buffers accounted for by this decoder.
    pub bytes: u64,
    /// Upper bound on item counts, including enclosing list and Struct layers.
    pub max_items: u64,
}

/// A decoded-size bound for retained Arrow dictionary output.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DictionarySizeEstimate {
    /// Decoded keys, shared value buffers and layout-specific allocation padding.
    /// Field decoders account for logical key validity separately.
    pub bytes: u64,
    /// Bound on retained values, used for validity when dictionaries are joined.
    pub dictionary_items: u64,
}

/// A decoded-size bound for retained dictionaries inside repeated fields.
///
/// For example, selecting an empty list retains no dictionary values, but still
/// requires list offsets. Keep the dictionary cardinality separate from the
/// item bound used by enclosing List/Struct fields.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RepeatedDictionarySizeEstimate {
    /// Decoded buffers and the item bound for enclosing structural layers.
    pub repeated: RepeatedSizeEstimate,
    /// Bound on retained values, used for validity when dictionaries are joined.
    pub dictionary_items: u64,
}

pub trait StructuralPageDecoder: std::fmt::Debug + Send {
    /// Bounds placeholder buffers and enclosing item counts for a structural-only
    /// projection. `None` identifies an ordinary value decoder. The bound uses
    /// loaded structure without accessing payloads or advancing the cursor.
    fn decoded_projection_size(&self, _num_rows: u64) -> Result<Option<RepeatedSizeEstimate>> {
        Ok(None)
    }

    /// Bounds restored leaf and enclosing structural slots when the selected
    /// rows materialize only null values. Bytes account for structural allocation
    /// padding; field decoders add schema-based null buffers. `None` means this
    /// page cannot prove that its selection has no materialized values; it is
    /// not an empty bound.
    ///
    /// For example, an all-null dictionary page still restores its key buffer,
    /// whereas selecting empty lists needs offsets but no keys. Field decoders
    /// combine this bound with their output schema to size those buffers.
    /// Like byte estimates, this does not perform I/O or advance any cursor.
    fn all_null_size(&self, _num_rows: u64) -> Result<Option<RepeatedSizeEstimate>> {
        Ok(None)
    }

    /// Number of stored dictionary values, if this decoder preserves dictionary encoding.
    fn dictionary_len(&self) -> Option<u64> {
        None
    }

    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>>;
    fn num_rows(&self) -> u64;
    /// Returns an exact count or conservative upper bound on the decoded byte count
    /// for the next `num_rows` rows from this decoder's current position, without
    /// consuming any rows.
    fn decoded_bytes(&self, _num_rows: u64) -> Result<u64> {
        Err(Error::not_supported(
            "decoded_bytes is not implemented for this page decoder".to_string(),
        ))
    }

    /// Bounds retained dictionary keys and shared values for the next `num_rows`
    /// without consuming them. Field decoders add key validity and any validity
    /// introduced by joining dictionaries from different pages.
    ///
    /// Selecting one key may retain every dictionary value, including unused
    /// entries. This estimate is independent of [`Self::dictionary_len`]'s use
    /// in limiting recovery batches for narrow dictionary keys.
    fn decoded_dictionary_bytes(&self, num_rows: u64) -> Result<DictionarySizeEstimate> {
        if num_rows == 0 {
            return Ok(DictionarySizeEstimate::default());
        }
        let dictionary_items = self.dictionary_len().ok_or_else(|| {
            Error::not_supported("Cannot bound materialized buffers without a retained dictionary")
        })?;
        Ok(DictionarySizeEstimate {
            bytes: self.decoded_bytes(num_rows)?,
            dictionary_items,
        })
    }

    /// Returns a decoded payload bound when a physical dictionary is expanded
    /// into plain values, without consuming rows. Includes variable-width offsets;
    /// field decoders account for validity separately. Non-dictionary pages use
    /// their ordinary decoded-byte estimate.
    ///
    /// For example, a dictionary containing `"a"` and `"abcd"` can bound three
    /// expanded UTF-8 values by `3 * 4` value bytes plus `4 * 4` offset bytes,
    /// regardless of which keys the next three rows contain.
    fn decoded_expanded_bytes(&self, num_rows: u64) -> Result<u64> {
        if self.dictionary_len().is_some() {
            return Err(Error::not_supported(
                "Expanded dictionary byte size is unavailable for this page decoder",
            ));
        }
        self.decoded_bytes(num_rows)
    }

    /// Bounds the next `num_rows` parent rows without consuming them.
    ///
    /// Includes decoded values and variable-width offsets. Field decoders add
    /// validity and enclosing List/Struct buffers using `max_items`. Whole
    /// boundary chunks may be counted; for example, selecting one list can
    /// retain the chunk containing its unselected neighbors.
    /// `bits_per_value` supplies the fixed-width output size from the schema,
    /// including one bit for Boolean; variable-width fields pass `None`.
    /// A fixed-size-list field passes zero and bounds its materialized buffers
    /// separately using `max_items`, including child validity and null slots.
    /// Sparse pages can delegate this zero-width request to a row-preserving
    /// fixed-width value plane after mapping parent rows to stored slots. Its
    /// bound accounts for stored allocations, while the sparse page retains the
    /// parent mapping and counts materialized scalar or composite buffers.
    fn decoded_repeated_bytes(
        &self,
        _num_rows: u64,
        _bits_per_value: Option<u64>,
    ) -> Result<RepeatedSizeEstimate> {
        Err(Error::not_supported(
            "Repeated byte planning is unavailable for this page decoder",
        ))
    }

    /// Bounds retained dictionary keys and shared values for the next parent
    /// rows without consuming them. Unlike expanded repeated estimates, keys
    /// refer to one dictionary per page, even when a list repeats a large value.
    /// Field decoders add key validity and cross-page concatenation buffers.
    /// The item bound includes null slots and enclosing List/Struct layers.
    fn decoded_repeated_dictionary_bytes(&self, _num_rows: u64) -> Result<RepeatedSizeEstimate> {
        Err(Error::not_supported(
            "Retained dictionary repeated byte planning is unavailable for this page decoder",
        ))
    }

    /// Bounds retained dictionary output for the next parent rows, including
    /// cardinality for cross-page concatenation, without consuming any rows.
    ///
    /// Unlike [`Self::dictionary_len`], this metadata does not enable dictionary
    /// recovery batch limits. The default preserves existing repeated estimates;
    /// layouts whose parent and key row domains differ can override it.
    fn decoded_repeated_dictionary_size(
        &self,
        num_rows: u64,
    ) -> Result<RepeatedDictionarySizeEstimate> {
        if num_rows == 0 {
            return Ok(RepeatedDictionarySizeEstimate::default());
        }
        let dictionary_items = self.dictionary_len().ok_or_else(|| {
            Error::not_supported("Cannot bound repeated buffers without a retained dictionary")
        })?;
        Ok(RepeatedDictionarySizeEstimate {
            repeated: self.decoded_repeated_dictionary_bytes(num_rows)?,
            dictionary_items,
        })
    }
}

#[derive(Debug)]
pub struct LoadedPageShard {
    // The decoder that is ready to be decoded
    pub decoder: Box<dyn StructuralPageDecoder>,
    // The path to the decoder, the first value is the column index
    // following values, if present, are nested child indices
    //
    // For example, a path of [1, 1, 0] would mean to grab the second
    // column, then the second child, and then the first child.
    //
    // It could represent x in the following schema:
    //
    // score: float64
    // points: struct
    //   color: string
    //   location: struct
    //     x: float64
    //
    // Currently, only struct decoders have "children" although other
    // decoders may at some point as well.  List children are only
    // handled through indirect I/O at the moment and so they don't
    // need to be represented (yet)
    pub path: VecDeque<u32>,
}

pub struct DecodedArray {
    pub array: ArrayRef,
    pub repdef: CompositeRepDefUnraveler,
    /// The number of bytes of data in this array (excluding Arrow overhead).
    pub data_size: u64,
}

pub trait StructuralDecodeArrayTask: std::fmt::Debug + Send {
    fn decode(self: Box<Self>) -> Result<DecodedArray>;
}

pub trait StructuralFieldDecoder: std::fmt::Debug + Send {
    /// See [`LogicalPageDecoder::max_rows_to_drain`].
    fn max_rows_to_drain(&self, num_rows: u64, _byte_budget: u64) -> Result<DrainLimit> {
        Ok(DrainLimit {
            rows: num_rows,
            bytes: 0,
            dictionary_rows: None,
        })
    }

    /// Add a newly scheduled child decoder
    ///
    /// The default implementation does not expect children and returns
    /// an error.
    fn accept_page(&mut self, _child: LoadedPageShard) -> Result<()>;
    /// Creates a task to decode `num_rows` of data into an array
    fn drain(&mut self, num_rows: u64) -> Result<Box<dyn StructuralDecodeArrayTask>>;
    /// The data type of the decoded data
    fn data_type(&self) -> &DataType;
    /// Returns the exact decoded byte count for each of [`CANDIDATE_BATCH_SIZES`]
    /// row counts, clamped to `rows_remaining`.
    ///
    /// Implementations should do their best to estimate the exact size required for
    /// the uncompressed data.  In cases where this is not possible they should return
    /// a worst-case estimate.
    ///
    /// Uses [`Self::decoded_bytes`] so nested decoders can request counts outside
    /// the candidate set, such as three child rows for one fixed-size list.
    fn plan_decoded_bytes(&self, rows_remaining: u64) -> Result<[u64; 8]> {
        let mut estimates = [0; 8];
        for (bytes, candidate) in estimates.iter_mut().zip(CANDIDATE_BATCH_SIZES) {
            *bytes = self.decoded_bytes(u64::from(candidate).min(rows_remaining))?;
        }
        Ok(estimates)
    }

    /// Returns an exact size or conservative bound for the next `num_rows`
    /// rows, including validity, without consuming rows. Counts are not limited
    /// to [`CANDIDATE_BATCH_SIZES`]; for example, a fixed-size list of dimension
    /// three requests twelve child rows when planning four parent rows.
    /// Schema-based fixed-width estimates cover logical buffer sizes; slices
    /// can retain larger backing allocations.
    fn decoded_bytes(&self, _num_rows: u64) -> Result<u64> {
        Err(Error::not_supported(
            "decoded_bytes is not implemented for this field decoder".to_string(),
        ))
    }

    /// Bounds a prefix of `num_rows` parent rows within a repeated field.
    ///
    /// For example, a List child must size its values using the loaded
    /// repetition metadata, rather than treating one parent row as one value.
    /// The returned count also bounds enclosing List/Struct lengths, so those
    /// decoders can include their own offsets and validity without decoding.
    fn decoded_repeated_bytes(&self, _num_rows: u64) -> Result<RepeatedSizeEstimate> {
        Err(Error::not_supported(
            "Repeated byte planning is unavailable for this field decoder",
        ))
    }
}

#[derive(Debug, Default)]
pub struct DecoderPlugins {}

/// The top-level column layout used by an in-memory encoded batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodedBatchLayout {
    /// Array pages include structural columns.
    Array,
    /// Structural pages include only leaf columns.
    Structural,
}

/// Decodes a batch of data from an in-memory structure created by [`crate::encoder::encode_batch`]
pub async fn decode_batch(
    batch: &EncodedBatch,
    filter: &FilterExpression,
    decoder_plugins: Arc<DecoderPlugins>,
    should_validate: bool,
    layout: EncodedBatchLayout,
    cache: Option<Arc<LanceCache>>,
) -> Result<RecordBatch> {
    // The io is synchronous so it shouldn't be possible for any async stuff to still be in progress
    // Still, if we just use now_or_never we hit misfires because some futures (channels) need to be
    // polled twice.
    if batch.num_rows == 0 {
        // A zero-row batch has no pages to schedule. Match the non-empty path,
        // which rebuilds the batch schema from fields and does not carry
        // schema-level metadata into the decoded batch.
        let arrow_schema = ArrowSchema::from(batch.schema.as_ref());
        return Ok(RecordBatch::new_empty(Arc::new(ArrowSchema::new(
            arrow_schema.fields().clone(),
        ))));
    }

    let io_scheduler = Arc::new(BufferScheduler::new(batch.data.clone())) as Arc<dyn EncodingsIo>;
    let cache = if let Some(cache) = cache {
        cache
    } else {
        Arc::new(lance_core::cache::LanceCache::with_capacity(
            128 * 1024 * 1024,
        ))
    };
    let mut decode_scheduler = DecodeBatchScheduler::try_new(
        batch.schema.as_ref(),
        &batch.top_level_columns,
        &batch.page_table,
        &vec![],
        batch.num_rows,
        decoder_plugins,
        io_scheduler.clone(),
        cache,
        filter,
        &DecoderConfig::default(),
    )
    .await?;
    let (tx, rx) = unbounded_channel();
    decode_scheduler.schedule_range(0..batch.num_rows, filter, tx, io_scheduler);
    let is_structural = layout == EncodedBatchLayout::Structural;
    let mode = std::env::var(ENV_LANCE_STRUCTURAL_BATCH_DECODE_SPAWN_MODE);
    let spawn_structural_batch_decode_tasks = !matches!(mode.ok().as_deref(), Some("never"));
    // `EncodedBatch` is created from one RecordBatch, so every i32-offset array is
    // already known to fit in one Arrow array. Preserve the single-batch contract here.
    let mut decode_stream = create_decode_stream_with_options(
        &batch.schema,
        batch.num_rows,
        batch.num_rows as u32,
        is_structural,
        should_validate,
        spawn_structural_batch_decode_tasks,
        rx,
        None,
        false,
        false,
        None,
    )?;
    decode_stream.next().await.unwrap().task.await
}

#[cfg(test)]
// test coalesce indices to ranges
mod tests {
    use super::*;
    use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers, encode_batch};
    use crate::encodings::logical::primitive::{PageCacheView, PageDataCacheKey};
    use crate::format::metadata::page_layout::Layout;
    use crate::repdef::DefinitionInterpretation;
    use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};
    use arrow_array::{LargeBinaryArray, StringArray, UInt32Array, types::UInt32Type};
    use futures::TryStreamExt;
    use lance_core::cache::QuickCacheBackend;
    use std::{collections::VecDeque, sync::atomic::AtomicUsize, time::Duration};
    use tokio::sync::Barrier;

    #[tokio::test]
    async fn test_decode_batch_returns_empty_for_zero_rows() {
        let arrow_schema =
            ArrowSchema::new(vec![ArrowField::new("value", DataType::UInt32, false)]);
        let schema = Arc::new(Schema::try_from(&arrow_schema).unwrap());
        let batch = EncodedBatch {
            data: Bytes::new(),
            page_table: Vec::new(),
            schema,
            top_level_columns: Vec::new(),
            num_rows: 0,
        };
        let decoded = decode_batch(
            &batch,
            &FilterExpression::no_filter(),
            Arc::new(DecoderPlugins {}),
            false,
            EncodedBatchLayout::Structural,
            None,
        )
        .await
        .unwrap();
        assert_eq!(decoded.num_rows(), 0);
        assert_eq!(decoded.num_columns(), 1);
        assert_eq!(decoded.schema().as_ref(), &arrow_schema);
    }

    #[tokio::test]
    async fn test_decode_scheduler_rejects_zero_rows() {
        let arrow_schema =
            ArrowSchema::new(vec![ArrowField::new("value", DataType::UInt32, false)]);
        let schema = Schema::try_from(&arrow_schema).unwrap();
        let column_infos: Vec<Arc<ColumnInfo>> = Vec::new();
        let file_buffers: Vec<(u64, u64)> = Vec::new();
        let io = Arc::new(BufferScheduler::new(Bytes::new())) as Arc<dyn EncodingsIo>;
        let Err(error) = DecodeBatchScheduler::try_new(
            &schema,
            &[],
            &column_infos,
            &file_buffers,
            0,
            Arc::new(DecoderPlugins {}),
            io,
            Arc::new(LanceCache::no_cache()),
            &FilterExpression::no_filter(),
            &DecoderConfig::default(),
        )
        .await
        else {
            panic!("expected an invalid-input error for zero rows");
        };
        assert!(matches!(error, Error::InvalidInput { .. }), "{error:?}");
    }

    #[tokio::test]
    async fn test_schedule_empty_ranges_is_a_noop() {
        #[derive(Debug)]
        struct NoopScheduler;

        #[derive(Debug)]
        struct NoopJob;

        impl StructuralSchedulingJob for NoopJob {
            fn schedule_next(
                &mut self,
                _context: &mut SchedulerContext,
            ) -> Result<Vec<ScheduledScanLine>> {
                Ok(Vec::new())
            }
        }

        impl StructuralFieldScheduler for NoopScheduler {
            fn initialize<'a>(
                &'a mut self,
                _requested_ranges: Option<&'a [Range<u64>]>,
                _filter: &'a FilterExpression,
                _context: &'a SchedulerContext,
            ) -> BoxFuture<'a, Result<()>> {
                std::future::ready(Ok(())).boxed()
            }

            fn schedule_ranges<'a>(
                &'a self,
                _ranges: &[Range<u64>],
                _filter: &FilterExpression,
            ) -> Result<Box<dyn StructuralSchedulingJob + 'a>> {
                Ok(Box::new(NoopJob))
            }
        }

        let mut scheduler = DecodeBatchScheduler {
            root_scheduler: RootScheduler::Structural(Box::new(NoopScheduler)),
            root_fields: Fields::empty(),
            cache: Arc::new(LanceCache::no_cache()),
            outer_batch: None,
            v20_admission: None,
        };
        let io = Arc::new(BufferScheduler::new(Bytes::new())) as Arc<dyn EncodingsIo>;
        let messages = scheduler
            .schedule_ranges_to_vec(&[], &FilterExpression::no_filter(), io, None)
            .unwrap();
        assert!(messages.is_empty());
    }

    #[derive(Debug)]
    struct LiteralPage(u32);

    #[derive(Debug)]
    struct LiteralPageTask(u32);

    impl StructuralPageDecoder for LiteralPage {
        fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
            assert_eq!(num_rows, 1);
            Ok(Box::new(LiteralPageTask(self.0)))
        }
        fn num_rows(&self) -> u64 {
            1
        }
    }

    impl DecodePageTask for LiteralPageTask {
        fn decode(self: Box<Self>) -> Result<DecodedPage> {
            Ok(DecodedPage {
                data: DataBlock::from_decoded_array(Arc::new(UInt32Array::from(vec![self.0]))),
                repdef: RepDefUnraveler::new(
                    None,
                    None,
                    Arc::new([DefinitionInterpretation::AllValidItem]),
                    1,
                ),
            })
        }
    }

    struct StaticArrayDecodeTask(ArrayRef);

    impl DecodeArrayTask for StaticArrayDecodeTask {
        fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
            Ok((self.0, 0))
        }
    }

    #[derive(Debug)]
    struct StaticStructuralPageDecoder {
        num_rows: u64,
        dictionary_len: Option<u64>,
        task: StaticStructuralDecodeTask,
    }

    #[derive(Clone, Copy, Debug)]
    enum StaticStructuralDecodeTask {
        Error,
        Empty,
        Panic,
    }

    impl DecodePageTask for StaticStructuralDecodeTask {
        fn decode(self: Box<Self>) -> Result<DecodedPage> {
            match *self {
                Self::Error => Err(Error::internal("injected decode error")),
                Self::Panic => panic!("injected decode panic"),
                Self::Empty => Ok(DecodedPage {
                    data: DataBlock::from_decoded_array(arrow_array::new_empty_array(
                        &DataType::LargeUtf8,
                    )),
                    repdef: RepDefUnraveler::new(
                        None,
                        None,
                        Arc::new([DefinitionInterpretation::AllValidItem]),
                        0,
                    ),
                }),
            }
        }
    }

    impl StructuralPageDecoder for StaticStructuralPageDecoder {
        fn dictionary_len(&self) -> Option<u64> {
            self.dictionary_len
        }

        fn drain(&mut self, _num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
            Ok(Box::new(self.task))
        }

        fn num_rows(&self) -> u64 {
            self.num_rows
        }

        fn decoded_bytes(&self, num_rows: u64) -> Result<u64> {
            Ok(num_rows.saturating_mul(16))
        }
    }

    #[derive(Debug)]
    struct StaticArrayPageDecoder {
        array: ArrayRef,
        rows_drained: u64,
        /// Pretend each row decodes to this many bytes instead of its real size,
        /// so budget exhaustion can be tested without gigabyte allocations.
        fake_bytes_per_row: Option<u64>,
        /// Independent row constraint used to emulate dictionary key capacity.
        row_limit: Option<u64>,
    }

    impl StaticArrayPageDecoder {
        fn new(values: &[&str]) -> Self {
            Self {
                array: Arc::new(StringArray::from(values.to_vec())),
                rows_drained: 0,
                fake_bytes_per_row: None,
                row_limit: None,
            }
        }

        fn with_fake_bytes_per_row(values: &[&str], fake_bytes_per_row: u64) -> Self {
            Self {
                fake_bytes_per_row: Some(fake_bytes_per_row),
                ..Self::new(values)
            }
        }

        fn with_row_limit(values: &[&str], row_limit: u64) -> Self {
            Self {
                row_limit: Some(row_limit),
                ..Self::new(values)
            }
        }

        fn row_bytes(&self, row: usize) -> u64 {
            self.fake_bytes_per_row.unwrap_or_else(|| {
                self.array
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
                    .value(row)
                    .len() as u64
            })
        }
    }

    impl LogicalPageDecoder for StaticArrayPageDecoder {
        fn wait_for_loaded(&mut self, _loaded_need: u64) -> BoxFuture<'_, Result<()>> {
            std::future::ready(Ok(())).boxed()
        }

        fn rows_loaded(&self) -> u64 {
            self.array.len() as u64
        }

        fn num_rows(&self) -> u64 {
            self.array.len() as u64
        }

        fn rows_drained(&self) -> u64 {
            self.rows_drained
        }

        fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
            let array = self
                .array
                .slice(self.rows_drained as usize, num_rows as usize);
            self.rows_drained += num_rows;
            Ok(NextDecodeTask {
                task: Box::new(StaticArrayDecodeTask(array)),
                num_rows,
            })
        }

        fn max_rows_to_drain(&self, num_rows: u64, byte_budget: u64) -> Result<DrainLimit> {
            let start = self.rows_drained as usize;
            let mut rows = 0u64;
            let mut bytes = 0u64;
            let row_limit = self.row_limit.unwrap_or(num_rows);
            for row in start..start + num_rows.min(row_limit) as usize {
                let row_bytes = self.row_bytes(row);
                if bytes + row_bytes > byte_budget {
                    break;
                }
                bytes += row_bytes;
                rows += 1;
            }
            Ok(DrainLimit {
                rows,
                bytes,
                dictionary_rows: self.row_limit,
            })
        }

        fn data_type(&self) -> &DataType {
            self.array.data_type()
        }
    }

    async fn array_stream_batch_sizes(
        pages: Vec<StaticArrayPageDecoder>,
        batch_size: u32,
    ) -> Vec<usize> {
        let num_rows = pages.iter().map(|page| page.num_rows()).sum::<u64>();
        let fields = Fields::from(vec![ArrowField::new("value", DataType::Utf8, false)]);
        let root_decoder = SimpleStructDecoder::new(fields, num_rows);
        let (tx, rx) = unbounded_channel();
        let pages = pages
            .into_iter()
            .map(|page| {
                MessageType::DecoderReady(DecoderReady {
                    decoder: Box::new(page),
                    path: VecDeque::from([0]),
                })
            })
            .collect();
        tx.send(Ok(DecoderMessage {
            scheduled_so_far: num_rows,
            decoders: pages,
        }))
        .unwrap();
        drop(tx);

        let mut stream =
            BatchDecodeStream::new(rx, batch_size, num_rows, root_decoder).into_stream();
        let mut batch_sizes = Vec::new();
        while let Some(task) = stream.next().await {
            batch_sizes.push(task.task.await.unwrap().num_rows());
        }
        batch_sizes
    }

    fn array_iterator_batch_sizes(
        pages: Vec<StaticArrayPageDecoder>,
        batch_size: u32,
    ) -> Vec<usize> {
        let num_rows = pages.iter().map(|page| page.num_rows()).sum::<u64>();
        let fields = Fields::from(vec![ArrowField::new("value", DataType::Utf8, false)]);
        let schema = Arc::new(ArrowSchema::new(fields.clone()));
        let root_decoder = SimpleStructDecoder::new(fields, num_rows);
        let decoders = pages
            .into_iter()
            .map(|page| {
                MessageType::DecoderReady(DecoderReady {
                    decoder: Box::new(page),
                    path: VecDeque::from([0]),
                })
            })
            .collect();
        let messages = VecDeque::from([Ok(DecoderMessage {
            scheduled_so_far: num_rows,
            decoders,
        })]);
        BatchDecodeIterator::new(messages, batch_size, num_rows, root_decoder, schema)
            .map(|batch| batch.unwrap().num_rows())
            .collect()
    }

    #[tokio::test]
    async fn test_array_stream_spans_i32_offset_pages_within_budget() {
        // Small variable-width pages must NOT split the batch at page boundaries.
        let batch_sizes = array_stream_batch_sizes(
            vec![
                StaticArrayPageDecoder::new(&["a", "b"]),
                StaticArrayPageDecoder::new(&["c", "d"]),
            ],
            4,
        )
        .await;
        assert_eq!(batch_sizes, vec![4]);
    }

    #[tokio::test]
    async fn test_array_stream_splits_when_i32_offset_budget_exhausted() {
        // Three single-row pages pretending to hold 800MiB each: two fit the
        // i32 offset budget (~2GiB), the third starts a new batch.
        const FAKE_ROW_BYTES: u64 = 800 * 1024 * 1024;
        let batch_sizes = array_stream_batch_sizes(
            vec![
                StaticArrayPageDecoder::with_fake_bytes_per_row(&["a"], FAKE_ROW_BYTES),
                StaticArrayPageDecoder::with_fake_bytes_per_row(&["b"], FAKE_ROW_BYTES),
                StaticArrayPageDecoder::with_fake_bytes_per_row(&["c"], FAKE_ROW_BYTES),
            ],
            4,
        )
        .await;
        assert_eq!(batch_sizes, vec![2, 1]);
    }

    #[tokio::test]
    async fn test_array_stream_emits_over_budget_rows_alone() {
        // Rows whose (possibly over-estimated) size exceeds the whole budget are
        // emitted as single-row batches rather than failing the scan.
        const FAKE_ROW_BYTES: u64 = 3 * 1024 * 1024 * 1024;
        let batch_sizes = array_stream_batch_sizes(
            vec![
                StaticArrayPageDecoder::with_fake_bytes_per_row(&["a"], FAKE_ROW_BYTES),
                StaticArrayPageDecoder::with_fake_bytes_per_row(&["b"], FAKE_ROW_BYTES),
            ],
            4,
        )
        .await;
        assert_eq!(batch_sizes, vec![1, 1]);
    }

    #[tokio::test]
    async fn test_array_stream_applies_independent_row_limits() {
        let batch_sizes = array_stream_batch_sizes(
            vec![
                StaticArrayPageDecoder::with_row_limit(&["a"], 2),
                StaticArrayPageDecoder::with_row_limit(&["b"], 2),
                StaticArrayPageDecoder::with_row_limit(&["c"], 2),
            ],
            3,
        )
        .await;
        assert_eq!(batch_sizes, vec![2, 1]);
    }

    #[test]
    fn test_blocking_iterator_applies_independent_row_limits() {
        let batch_sizes = array_iterator_batch_sizes(
            vec![
                StaticArrayPageDecoder::with_row_limit(&["a"], 2),
                StaticArrayPageDecoder::with_row_limit(&["b"], 2),
                StaticArrayPageDecoder::with_row_limit(&["c"], 2),
            ],
            3,
        );
        assert_eq!(batch_sizes, vec![2, 1]);
    }

    #[test]
    fn requested_row_indices_convert_to_checked_ranges() {
        let requested_rows = RequestedRows::Indices(vec![1, 2, 5, 8, 9]);
        let ranges = requested_rows.into_ranges().unwrap();
        assert_eq!(ranges, [1..3, 5..6, 8..10]);

        let error = RequestedRows::Indices(vec![2, 2])
            .into_ranges()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("not strictly increasing"));

        let error = RequestedRows::Indices(vec![u64::MAX])
            .into_ranges()
            .unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }));
        assert!(error.to_string().contains("u64::MAX"));
    }

    #[derive(Debug)]
    struct FailingPageDecoder {
        page_data_type: DataType,
        total_rows: u64,
        load_error_message: &'static str,
    }

    impl FailingPageDecoder {
        fn new(
            page_data_type: DataType,
            total_rows: u64,
            load_error_message: &'static str,
        ) -> Self {
            Self {
                page_data_type,
                total_rows,
                load_error_message,
            }
        }
    }

    impl LogicalPageDecoder for FailingPageDecoder {
        fn wait_for_loaded(&'_ mut self, _rows_needed: u64) -> BoxFuture<'_, Result<()>> {
            let load_error_message = self.load_error_message;
            async move { Err(Error::io(load_error_message)) }.boxed()
        }

        fn rows_loaded(&self) -> u64 {
            0
        }

        fn num_rows(&self) -> u64 {
            self.total_rows
        }

        fn rows_drained(&self) -> u64 {
            0
        }

        fn drain(&mut self, requested_rows: u64) -> Result<NextDecodeTask> {
            Err(Error::internal(format!(
                "failing page decoder should not be drained after load error \
                 (requested_rows={})",
                requested_rows
            )))
        }

        fn data_type(&self) -> &DataType {
            &self.page_data_type
        }
    }

    struct InvalidInputDecodeTask;

    impl DecodeArrayTask for InvalidInputDecodeTask {
        fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
            Err(Error::invalid_input_source("malformed sparse page".into()))
        }
    }

    struct FailingDecodeTask {
        source: Error,
    }

    impl DecodeArrayTask for FailingDecodeTask {
        fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
            Err(self.source)
        }
    }

    #[test]
    fn with_column_context_leaves_invalid_input_untouched() {
        let err = with_column_context("age", 7, Error::invalid_input("bad value"));
        assert!(matches!(err, Error::InvalidInput { .. }));
    }

    #[test]
    fn with_column_context_leaves_not_supported_untouched() {
        let err = with_column_context("age", 7, Error::not_supported("unsupported page"));
        assert!(matches!(err, Error::NotSupported { .. }));
    }

    #[test]
    fn with_column_context_preserves_first_leaf_context() {
        let inner = with_column_context("zip", 9, Error::internal("bad page"));
        let outer = with_column_context("address", 2, inner);

        assert!(
            outer
                .to_string()
                .contains("failed to decode column 'zip' (id 9)"),
            "unexpected error: {outer}"
        );
        assert!(
            !outer
                .to_string()
                .contains("failed to decode column 'address' (id 2)"),
            "outer context must not replace the first leaf: {outer}"
        );
        let context = std::error::Error::source(&outer)
            .expect("wrapped error should expose the first-leaf context");
        assert!(
            std::error::Error::source(context)
                .expect("first-leaf context should expose the decode error")
                .to_string()
                .contains("bad page")
        );
    }

    #[test]
    fn with_column_context_preserves_corrupt_file_variant() {
        let err = with_column_context(
            "age",
            7,
            Error::corrupt_file_named("some_file", "bad bytes"),
        );
        assert!(matches!(err, Error::CorruptFile { .. }));
        assert!(
            err.to_string()
                .contains("failed to decode column 'age' (id 7)"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn next_decode_task_preserves_invalid_input_errors() {
        let err = NextDecodeTask {
            task: Box::new(InvalidInputDecodeTask),
            num_rows: 0,
        }
        .into_batch(Arc::new(Once::new()), None)
        .unwrap_err();
        assert!(matches!(err, Error::InvalidInput { .. }));
    }

    #[test]
    fn decode_column_error_reports_column_id_and_source_message() {
        let err = DecodeColumnError {
            field_name: "age".to_string(),
            field_id: 7,
            source: Error::arrow("malformed page layout"),
        };
        let display = err.to_string();
        assert!(
            display.starts_with(
                "failed to decode column 'age' (id 7): LanceError(Arrow): malformed page layout"
            ),
            "unexpected display: {display}"
        );

        let lance_err: Error = err.into();
        assert!(
            lance_err
                .to_string()
                .contains("failed to decode column 'age' (id 7)"),
            "unexpected error: {lance_err}"
        );
        let wrapper = std::error::Error::source(&lance_err)
            .expect("wrapped error should expose the column context");
        assert!(
            std::error::Error::source(wrapper)
                .expect("column context should expose the decode error")
                .to_string()
                .contains("malformed page layout")
        );
    }

    #[derive(Debug)]
    struct FailingDecodePageDecoder {
        data_type: DataType,
        num_rows: u64,
        source: Option<Error>,
    }

    impl LogicalPageDecoder for FailingDecodePageDecoder {
        fn wait_for_loaded(&mut self, _loaded_need: u64) -> BoxFuture<'_, Result<()>> {
            std::future::ready(Ok(())).boxed()
        }

        fn rows_loaded(&self) -> u64 {
            self.num_rows
        }

        fn num_rows(&self) -> u64 {
            self.num_rows
        }

        fn rows_drained(&self) -> u64 {
            0
        }

        fn drain(&mut self, num_rows: u64) -> Result<NextDecodeTask> {
            let source = self
                .source
                .take()
                .expect("failing decode page should only be drained once");
            Ok(NextDecodeTask {
                task: Box::new(FailingDecodeTask { source }),
                num_rows,
            })
        }

        fn data_type(&self) -> &DataType {
            &self.data_type
        }
    }

    async fn decode_task_error(root: SimpleStructDecoder, source: Error) -> Error {
        let (tx, rx) = unbounded_channel();
        tx.send(Ok(DecoderMessage {
            scheduled_so_far: 1,
            decoders: vec![MessageType::DecoderReady(DecoderReady {
                decoder: Box::new(FailingDecodePageDecoder {
                    data_type: DataType::Int32,
                    num_rows: 1,
                    source: Some(source),
                }),
                path: VecDeque::from([0]),
            })],
        }))
        .unwrap();
        drop(tx);

        let mut stream = BatchDecodeStream::new(rx, 1, 1, root).into_stream();
        stream
            .next()
            .await
            .expect("stream should emit a decode task")
            .task
            .await
            .expect_err("decode task should fail")
    }

    fn age_column_root() -> SimpleStructDecoder {
        SimpleStructDecoder::new(
            Fields::from(vec![ArrowField::new("age", DataType::Int32, false)]),
            1,
        )
        .with_column_contexts(vec![ColumnContext {
            name: "age".to_string(),
            id: 7,
        }])
    }

    #[tokio::test]
    async fn decode_task_corrupt_file_error_preserves_variant_and_column_context() {
        let err = decode_task_error(
            age_column_root(),
            Error::corrupt_file_named("miniblock", "malformed sparse page"),
        )
        .await;

        assert!(
            matches!(err, Error::CorruptFile { .. }),
            "corrupt-file variant must be preserved, got: {err}"
        );
        assert!(
            err.to_string().contains(
                "Encountered corrupt file miniblock: failed to decode column 'age' (id 7): \
                 malformed sparse page"
            ),
            "unexpected error: {err}"
        );
        let context = std::error::Error::source(&err)
            .expect("corrupt-file error should expose the column context");
        let inner = std::error::Error::source(context)
            .expect("column context should expose the decode error");
        assert!(
            inner.to_string().contains("malformed sparse page"),
            "unexpected source: {inner}"
        );
    }

    #[tokio::test]
    async fn decode_task_internal_error_is_wrapped_with_column_context() {
        let err =
            decode_task_error(age_column_root(), Error::internal("unexpected page layout")).await;

        assert!(
            matches!(err, Error::Wrapped { .. }),
            "internal decode failures must be wrapped, got: {err}"
        );
        assert!(
            err.to_string()
                .contains("failed to decode column 'age' (id 7)"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("unexpected page layout"),
            "underlying cause must stay visible: {err}"
        );
        let context = std::error::Error::source(&err)
            .expect("wrapped error should expose the column context");
        let inner = std::error::Error::source(context)
            .expect("column context should expose the decode error");
        assert!(
            inner.to_string().contains("unexpected page layout"),
            "unexpected source: {inner}"
        );
    }

    #[test]
    fn test_read_zero_dimension_fsl_errors_instead_of_panicking() {
        // Simulates reading a column whose stored schema declares a
        // zero-dimension FixedSizeList, as old writers (before #5102) could
        // persist. The read plan is built by the field-scheduler factories,
        // which run the dimension guard before touching any column data, so
        // an empty column iterator is sufficient to reach the guard. The read
        // must surface a clean error rather than a divide-by-zero panic.
        use arrow_schema::Field as ArrowField;

        let zero_dim = DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Float32, true)),
            0,
        );
        let field = Field::try_from(&ArrowField::new("vec", zero_dim, true)).unwrap();
        let strategy = CoreFieldDecoderStrategy::default();

        let mut structural_columns = ColumnInfoIter::new(vec![], &[]);
        let err = strategy
            .create_structural_field_scheduler(&field, &mut structural_columns)
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );

        let mut array_columns = ColumnInfoIter::new(vec![], &[]);
        let err = strategy
            .create_array_field_scheduler(
                &field,
                &mut array_columns,
                FileBuffers {
                    positions_and_sizes: &[],
                },
                None,
            )
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("dimension must be a positive integer"),
            "unexpected error: {}",
            err
        );
    }

    #[test]
    fn test_list_page_with_non_list_encoding_returns_error() {
        let item = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let list = DataType::List(item);
        let field = Field::try_from(&ArrowField::new("values", list, true)).unwrap();
        let values_encoding = pb::ColumnEncoding {
            column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
        };
        let offsets_column = Arc::new(ColumnInfo::new(
            0,
            Arc::new([PageInfo {
                num_rows: 1,
                priority: 0,
                encoding: PageEncoding::Legacy(pb::ArrayEncoding {
                    array_encoding: Some(pb::array_encoding::ArrayEncoding::Flat(
                        pb::Flat::default(),
                    )),
                }),
                buffer_offsets_and_sizes: Arc::new([]),
            }]),
            vec![],
            values_encoding.clone(),
        ));
        let items_column = Arc::new(ColumnInfo::new(1, Arc::new([]), vec![], values_encoding));
        let column_indices = [0, 1];
        let mut columns = ColumnInfoIter::new(vec![offsets_column, items_column], &column_indices);

        let err = CoreFieldDecoderStrategy::default()
            .create_array_field_scheduler(
                &field,
                &mut columns,
                FileBuffers {
                    positions_and_sizes: &[],
                },
                None,
            )
            .unwrap_err();

        assert!(matches!(err, Error::InvalidInput { .. }));
        assert!(
            err.to_string()
                .contains("expected list encoding for field 'values' in column 0, page 0 but got"),
            "unexpected error: {err}"
        );
    }

    #[tokio::test]
    async fn test_array_stream_stops_on_load_error() {
        use arrow_schema::Field as ArrowField;

        let rows_per_batch = 1;
        let total_rows = 2;
        let scheduled_rows = 1;
        let page_rows = 1;
        let batch_readahead = 2;
        let load_error_message = "simulated page load failure";
        let fields = Fields::from(vec![ArrowField::new("vector", DataType::Float32, true)]);
        let root_decoder = SimpleStructDecoder::new(fields, total_rows);
        let (tx, rx) = unbounded_channel();

        tx.send(Ok(DecoderMessage {
            scheduled_so_far: scheduled_rows,
            decoders: vec![MessageType::DecoderReady(DecoderReady {
                decoder: Box::new(FailingPageDecoder::new(
                    DataType::Float32,
                    page_rows,
                    load_error_message,
                )),
                path: VecDeque::from([0]),
            })],
        }))
        .unwrap();
        drop(tx);

        let stream =
            BatchDecodeStream::new(rx, rows_per_batch, total_rows, root_decoder).into_stream();
        let mut batches = stream.map(|task| task.task).buffered(batch_readahead);

        let err = batches
            .next()
            .await
            .expect("stream should emit the array page-load error")
            .unwrap_err();
        assert!(
            err.to_string().contains(load_error_message),
            "unexpected error: {}",
            err
        );
        assert!(
            batches.next().await.is_none(),
            "stream should stop after the array page-load error"
        );
    }

    #[rstest::rstest]
    #[case::load_only(1, false)]
    #[case::load_before_scheduler(2, true)]
    #[tokio::test]
    async fn test_structural_stream_stops_on_load_error(
        #[case] rows_per_batch: u32,
        #[case] later_error: bool,
    ) {
        let total_rows = 2;
        let scheduled_rows = 1;
        let batch_readahead = 2;
        let load_error_message = "simulated page load failure";
        let fields = Fields::from(vec![ArrowField::new("vector", DataType::Float32, true)]);
        let root_decoder = StructuralStructDecoder::new(
            fields, false, /*is_root=*/ true, /*nullable=*/ false,
        )
        .unwrap();
        let (tx, rx) = unbounded_channel();
        let failed_page = async move { Err(Error::io(load_error_message)) }.boxed();

        tx.send(Ok(DecoderMessage {
            scheduled_so_far: scheduled_rows,
            decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(failed_page))],
        }))
        .unwrap();
        if later_error {
            tx.send(Err(Error::io("later scheduling failure"))).unwrap();
        }
        drop(tx);

        let stream = StructuralBatchDecodeStream::new(
            rx,
            rows_per_batch,
            total_rows,
            root_decoder,
            /*spawn_batch_decode_tasks=*/ true,
            None,
        )
        .into_stream();
        let mut batches = stream.map(|task| task.task).buffered(batch_readahead);

        let err = batches
            .next()
            .await
            .expect("stream should emit the page-load error")
            .unwrap_err();
        assert!(
            err.to_string().contains(load_error_message),
            "unexpected error: {}",
            err
        );
        assert!(
            batches.next().await.is_none(),
            "stream should stop after the page-load error"
        );
    }

    #[tokio::test]
    async fn test_structural_stream_overlaps_pages_within_batch() {
        let count = PAGE_LOAD_CONCURRENCY;
        let fields = Fields::from(vec![ArrowField::new("value", DataType::UInt32, false)]);
        let root = StructuralStructDecoder::new(fields, true, true, false).unwrap();
        let (tx, rx) = unbounded_channel();
        let barrier = Arc::new(Barrier::new(count));
        let started = Arc::new(AtomicUsize::new(0));
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        for value in 0..count * 2 {
            let (barrier, started, active, peak) = (
                barrier.clone(),
                started.clone(),
                active.clone(),
                peak.clone(),
            );
            let page = async move {
                started.fetch_add(1, Ordering::Relaxed);
                let current = active.fetch_add(1, Ordering::Relaxed) + 1;
                peak.fetch_max(current, Ordering::Relaxed);
                barrier.wait().await;
                active.fetch_sub(1, Ordering::Relaxed);
                Ok(LoadedPageShard {
                    decoder: Box::new(LiteralPage(value as u32)),
                    path: VecDeque::from([0]),
                })
            }
            .boxed();
            tx.send(Ok(DecoderMessage {
                scheduled_so_far: value as u64 + 1,
                decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(page))],
            }))
            .unwrap();
        }
        drop(tx);
        let mut stream = StructuralBatchDecodeStream::new(
            rx,
            count as u32,
            (count * 2) as u64,
            root,
            false,
            None,
        );
        tokio::time::timeout(Duration::from_secs(1), async {
            for batch_index in 0..2 {
                let task = stream.next_batch_task().await.unwrap().unwrap().task;
                let (batch, _) = task.into_batch(Arc::new(Once::new()), None).unwrap();
                assert_eq!(
                    batch
                        .column(0)
                        .as_primitive::<UInt32Type>()
                        .values()
                        .as_ref(),
                    &(batch_index * count..(batch_index + 1) * count)
                        .map(|v| v as u32)
                        .collect::<Vec<_>>()
                );
                assert_eq!(started.load(Ordering::Relaxed), (batch_index + 1) * count);
            }
        })
        .await
        .expect("page loads must overlap to release the barrier");
        assert_eq!(peak.load(Ordering::Relaxed), count);
    }

    #[tokio::test]
    async fn test_structural_stream_translates_nested_dictionary_limit_through_fsl() {
        let dictionary_type =
            DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
        let item_fields = Fields::from(vec![ArrowField::new("value", dictionary_type, true)]);
        let fsl_type = DataType::FixedSizeList(
            Arc::new(ArrowField::new("item", DataType::Struct(item_fields), true)),
            8,
        );
        let fields = Fields::from(vec![ArrowField::new("vectors", fsl_type, true)]);
        let root_decoder = StructuralStructDecoder::new(
            fields, false, /*is_root=*/ true, /*nullable=*/ false,
        )
        .unwrap();
        let (tx, rx) = unbounded_channel();
        let loaded_page = async move {
            Ok(LoadedPageShard {
                decoder: Box::new(StaticStructuralPageDecoder {
                    num_rows: 300 * 8,
                    dictionary_len: Some(129),
                    task: StaticStructuralDecodeTask::Error,
                }),
                path: VecDeque::from([0, 0]),
            })
        }
        .boxed();
        tx.send(Ok(DecoderMessage {
            scheduled_so_far: 300,
            decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(loaded_page))],
        }))
        .unwrap();
        drop(tx);

        let mut stream = StructuralBatchDecodeStream::new(
            rx,
            300,
            300,
            root_decoder,
            /*spawn_batch_decode_tasks=*/ false,
            None,
        );
        let task = stream.next_batch_task().await.unwrap().unwrap().task;

        assert_eq!(task.num_rows, 16);
        assert_eq!(stream.rows_remaining, 284);
    }

    #[test]
    fn test_coalesce_indices_to_ranges_with_single_index() {
        let indices = vec![1];
        let ranges = RequestedRows::indices_to_ranges(&indices).unwrap();
        assert_eq!(ranges, vec![1..2]);
    }

    #[test]
    fn test_coalesce_indices_to_ranges() {
        let indices = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
        let ranges = RequestedRows::indices_to_ranges(&indices).unwrap();
        assert_eq!(ranges, vec![1..10]);
    }

    #[test]
    fn test_coalesce_indices_to_ranges_with_gaps() {
        let indices = vec![1, 2, 3, 5, 6, 7, 9];
        let ranges = RequestedRows::indices_to_ranges(&indices).unwrap();
        assert_eq!(ranges, vec![1..4, 5..8, 9..10]);
    }

    #[test]
    fn test_estimate_bytes_per_row() {
        assert_eq!(estimate_bytes_per_row(&DataType::Int32), 4.0);
        assert_eq!(estimate_bytes_per_row(&DataType::Int64), 8.0);
        assert_eq!(estimate_bytes_per_row(&DataType::Float32), 4.0);
        assert_eq!(estimate_bytes_per_row(&DataType::Boolean), 1.0 / 8.0);
        assert_eq!(estimate_bytes_per_row(&DataType::Utf8), 64.0);
        assert_eq!(estimate_bytes_per_row(&DataType::Binary), 64.0);
        // Struct of 4 x Int32 = 16 bytes
        let struct_type = DataType::Struct(Fields::from(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
            ArrowField::new("c", DataType::Int32, false),
            ArrowField::new("d", DataType::Int32, false),
        ]));
        assert_eq!(estimate_bytes_per_row(&struct_type), 16.0);
    }

    async fn encode_structural_batch(batch: &RecordBatch) -> EncodedBatch {
        let version = TestEncoding::StructuralU16;
        let options = EncodingOptions::default();
        let strategy = test_encoding_strategy(version);
        let schema = Schema::try_from(batch.schema().as_ref()).unwrap();
        encode_batch(batch, Arc::new(schema), strategy.as_ref(), &options)
            .await
            .unwrap()
    }

    async fn schedule_test_batch(
        encoded: &EncodedBatch,
    ) -> mpsc::UnboundedReceiver<Result<DecoderMessage>> {
        let io_scheduler =
            Arc::new(BufferScheduler::new(encoded.data.clone())) as Arc<dyn EncodingsIo>;
        let cache = Arc::new(lance_core::cache::LanceCache::with_capacity(
            128 * 1024 * 1024,
        ));
        let decoder_plugins = Arc::new(DecoderPlugins::default());

        let mut decode_scheduler = DecodeBatchScheduler::try_new(
            encoded.schema.as_ref(),
            &encoded.top_level_columns,
            &encoded.page_table,
            &vec![],
            encoded.num_rows,
            decoder_plugins,
            io_scheduler.clone(),
            cache,
            &FilterExpression::no_filter(),
            &DecoderConfig::default(),
        )
        .await
        .unwrap();

        let (tx, rx) = unbounded_channel();
        decode_scheduler.schedule_range(
            0..encoded.num_rows,
            &FilterExpression::no_filter(),
            tx,
            io_scheduler,
        );
        rx
    }

    #[tokio::test]
    async fn byte_view_scheduler_preserves_schema_metadata() {
        let input = RecordBatch::try_from_iter([(
            "text",
            Arc::new(StringArray::from(vec!["a long string value"])) as ArrayRef,
        )])
        .unwrap();
        let mut encoded = encode_structural_batch(&input).await;
        Arc::make_mut(&mut encoded.schema)
            .metadata
            .insert("source".into(), "custom".into());
        let pool = PageSchedulerPool::new(Arc::new(LanceCache::no_cache()));
        let scheduler = ReusableStructuralScheduler::try_new(
            &encoded.schema,
            &encoded.top_level_columns,
            &encoded.page_table,
            &DecoderConfig::default(),
            &pool,
        )
        .unwrap()
        .with_byte_views();
        let expected = scheduler.arrow_schema().clone();
        assert_eq!(expected.metadata["source"], "custom");
        assert_eq!(expected.field(0).data_type(), &DataType::Utf8View);
        let io: Arc<dyn EncodingsIo> = Arc::new(BufferScheduler::new(encoded.data));
        let rows = || RequestedRows::Indices(vec![0]);
        let filter = FilterExpression::no_filter;
        let mut tasks = scheduler
            .schedule_and_decode(rows(), filter(), 1, None, io.clone())
            .await
            .unwrap();
        let scheduled = tasks.next().await.unwrap().task.await.unwrap();
        let mut direct = scheduler
            .schedule_and_decode_direct(rows(), filter(), 1, None, io.clone())
            .await
            .unwrap();
        let direct = direct.try_next().await.unwrap().unwrap();
        let blocking = std::thread::spawn(move || {
            let mut reader = scheduler
                .schedule_and_decode_blocking(rows(), filter(), 1, io)
                .unwrap();
            assert_eq!(reader.schema(), *scheduler.arrow_schema());
            reader.next().unwrap().unwrap()
        })
        .join()
        .unwrap();
        for batch in [scheduled, direct, blocking] {
            assert_eq!(batch.schema(), expected);
            assert_eq!(
                batch["text"].as_string_view().value(0),
                "a long string value"
            );
        }
    }

    #[tokio::test]
    async fn byte_view_feedback_counts_retained_buffers() {
        let input = RecordBatch::try_from_iter([(
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..128).map(|i| format!("long string number {i}")),
            )) as ArrayRef,
        )])
        .unwrap();
        let encoded = encode_structural_batch(&input).await;
        let rx = schedule_test_batch(&encoded).await;
        let root = StructuralStructDecoder::new_with_output(
            input.schema().fields.clone(),
            Some(byte_views::schema(&input.schema())),
            true,
            true,
            false,
        )
        .unwrap();
        let stream =
            StructuralBatchDecodeStream::new(rx, 32, encoded.num_rows, root, true, Some(4096));
        let feedback = stream.bytes_per_row_feedback.clone();
        let mut tasks = stream.into_stream();
        let mut rows = 0;
        let mut expected = 0;
        while let Some(task) = tasks.next().await {
            let batch = task.task.await.unwrap();
            let views = batch["text"].as_string_view();
            assert!(!views.data_buffers().is_empty());
            let retained = views.views().inner().capacity()
                + views
                    .data_buffers()
                    .iter()
                    .map(|buf| buf.capacity())
                    .sum::<usize>();
            let bpr = (retained / batch.num_rows()) as u64;
            expected = if bpr >= expected {
                bpr
            } else {
                (expected + bpr) / 2
            };
            assert_eq!(feedback.load(Ordering::Relaxed), expected);
            rows += batch.num_rows();
        }
        assert_eq!(rows, input.num_rows());
    }

    async fn byte_limited_decode_tasks(
        batch: &RecordBatch,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
    ) -> BoxStream<'static, ReadBatchTask> {
        let encoded = encode_structural_batch(batch).await;
        let rx = schedule_test_batch(&encoded).await;
        create_decode_stream(
            &encoded.schema,
            encoded.num_rows,
            batch_size,
            /*is_structural=*/ true,
            /*should_validate=*/ true,
            /*spawn_structural_batch_decode_tasks=*/ true,
            rx,
            batch_size_bytes,
        )
        .unwrap()
    }

    async fn decode_batches_with_byte_limit(
        batch: &RecordBatch,
        batch_size: u32,
        batch_size_bytes: Option<u64>,
        readahead: usize,
    ) -> Vec<RecordBatch> {
        byte_limited_decode_tasks(batch, batch_size, batch_size_bytes)
            .await
            .map(|task| task.task)
            .buffered(readahead)
            .try_collect()
            .await
            .unwrap()
    }

    #[rstest::rstest]
    #[case::small_batches(1600)]
    #[case::large_batches(6400)]
    #[tokio::test]
    async fn test_byte_sized_batches_fixed_width(#[case] target_bytes: u64) {
        use arrow_array::Int32Array;

        // 1000 rows x 4 Int32 columns = 16 bytes/row
        let num_rows: i32 = 1000;
        let arrays: Vec<Arc<dyn arrow_array::Array>> = (0..4)
            .map(|col| {
                Arc::new(Int32Array::from_iter_values(
                    (0..num_rows).map(move |row| row * 10 + col),
                )) as _
            })
            .collect();

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
            ArrowField::new("c", DataType::Int32, false),
            ArrowField::new("d", DataType::Int32, false),
        ]));
        let input_batch = RecordBatch::try_new(schema, arrays).unwrap();

        // Exact-width schemas can use the full byte target from the first batch.
        let batches =
            decode_batches_with_byte_limit(&input_batch, 1024, Some(target_bytes), 1).await;

        let rows_per_batch = target_bytes as usize / 16;
        assert_eq!(batches.len(), (num_rows as usize).div_ceil(rows_per_batch));
        for (i, batch) in batches.iter().enumerate() {
            assert_eq!(
                batch.num_rows(),
                rows_per_batch.min(num_rows as usize - i * rows_per_batch),
                "batch {i}"
            );
        }

        // Verify roundtrip: concatenate and compare
        let all_batches: Vec<&RecordBatch> = batches.iter().collect();
        let concatenated =
            arrow_select::concat::concat_batches(&batches[0].schema(), all_batches.iter().copied())
                .unwrap();
        assert_eq!(concatenated.num_rows(), num_rows as usize);
        for col in 0..4 {
            assert_eq!(
                concatenated.column(col).as_ref(),
                input_batch.column(col).as_ref(),
                "column {col} roundtrip mismatch"
            );
        }
    }

    #[tokio::test]
    async fn test_byte_sized_batches_none_unchanged() {
        use arrow_array::Int32Array;

        // Without batch_size_bytes, rows_per_batch controls batching
        let num_rows: i32 = 1000;
        let arrays: Vec<Arc<dyn arrow_array::Array>> = (0..2)
            .map(|col| {
                Arc::new(Int32Array::from_iter_values(
                    (0..num_rows).map(move |row| row * 10 + col),
                )) as _
            })
            .collect();

        let schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("x", DataType::Int32, false),
            ArrowField::new("y", DataType::Int32, false),
        ]));
        let input_batch = RecordBatch::try_new(schema, arrays).unwrap();

        // batch_size=250, batch_size_bytes=None => 4 batches of 250 rows
        let batches = decode_batches_with_byte_limit(&input_batch, 250, None, 1).await;
        assert_eq!(batches.len(), 4);
        for (i, batch) in batches.iter().enumerate() {
            assert_eq!(
                batch.num_rows(),
                250,
                "batch {i} should have 250 rows, got {}",
                batch.num_rows()
            );
        }
    }

    #[tokio::test]
    async fn test_byte_sized_batches_respect_row_limit() {
        use arrow_array::Int32Array;

        let num_rows: i32 = 1000;
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "x",
            DataType::Int32,
            false,
        )]));
        let input_batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int32Array::from_iter_values(0..num_rows))],
        )
        .unwrap();

        // The byte limit can hold every row, so the 100-row limit must win.
        let batches = decode_batches_with_byte_limit(&input_batch, 100, Some(10_000), 1).await;
        assert_eq!(batches.len(), 10);
        assert!(batches.iter().all(|batch| batch.num_rows() == 100));
    }

    #[tokio::test]
    async fn test_byte_sized_batches_reuses_loaded_narrow_utf8_page() {
        let values = arrow_array::StringArray::from_iter_values(
            (0..397).map(|row| format!("company-{row:035}")),
        );
        let input =
            RecordBatch::try_from_iter([("company_id", Arc::new(values) as ArrayRef)]).unwrap();
        let target_bytes = 64 * 1024;
        let batches = decode_batches_with_byte_limit(&input, 8192, Some(target_bytes), 4).await;

        assert_eq!(batches.len(), 1);
        assert!(batches[0].column(0).get_buffer_memory_size() <= target_bytes as usize);
        assert_eq!(batches[0], input);
    }

    #[rstest::rstest]
    #[case::empty(StaticStructuralDecodeTask::Empty)]
    #[case::error(StaticStructuralDecodeTask::Error)]
    #[case::panic(StaticStructuralDecodeTask::Panic)]
    #[tokio::test]
    async fn probe_without_feedback_releases_next_task(#[case] task: StaticStructuralDecodeTask) {
        let fields = Fields::from(vec![ArrowField::new("text", DataType::LargeUtf8, false)]);
        let root = StructuralStructDecoder::new(fields, false, true, false).unwrap();
        let (tx, rx) = unbounded_channel();
        let page = LoadedPageShard {
            decoder: Box::new(StaticStructuralPageDecoder {
                num_rows: 512,
                dictionary_len: None,
                task,
            }),
            path: VecDeque::from([0]),
        };
        tx.send(Ok(DecoderMessage {
            scheduled_so_far: 512,
            decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(
                async move { Ok(page) }.boxed(),
            ))],
        }))
        .unwrap();
        drop(tx);
        let mut tasks =
            StructuralBatchDecodeStream::new(rx, 8192, 512, root, false, Some(16 << 20))
                .into_stream_with_probe(true);
        let first = tasks.next().await.unwrap();
        let second = tokio::time::timeout(Duration::from_secs(1), tasks.next())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.num_rows, 128);
        let result = std::panic::AssertUnwindSafe(first.task)
            .catch_unwind()
            .await;
        match task {
            StaticStructuralDecodeTask::Empty => assert_eq!(result.unwrap().unwrap().num_rows(), 0),
            StaticStructuralDecodeTask::Error => assert!(matches!(
                result.unwrap(), Err(Error::Internal { message, .. }) if message == "injected decode error"
            )),
            StaticStructuralDecodeTask::Panic => assert_eq!(
                result.unwrap_err().downcast_ref::<&str>(),
                Some(&"injected decode panic")
            ),
        }
    }

    #[tokio::test]
    async fn test_structural_unknown_width_and_fullzip_list_bounded_admission() {
        use arrow_array::Array as _;
        // 1) A genuinely unknown-width variable page (`decoded_bytes` -> NotSupported)
        // MUST fall back conservatively to 1 row both before AND after narrow decoder
        // feedback arrives (protecting narrow-to-wide transitions).
        #[derive(Debug)]
        struct UnknownWidthDecodeTask {
            num_rows: u64,
        }

        impl DecodePageTask for UnknownWidthDecodeTask {
            fn decode(self: Box<Self>) -> Result<DecodedPage> {
                let mut data = Vec::with_capacity(self.num_rows as usize);
                let mut offsets = Vec::with_capacity(self.num_rows as usize + 1);
                offsets.push(0_u64);
                for _ in 0..self.num_rows {
                    data.push(b'x');
                    offsets.push(data.len() as u64);
                }
                Ok(DecodedPage {
                    data: DataBlock::VariableWidth(crate::data::VariableWidthBlock {
                        data: crate::buffer::LanceBuffer::from(data),
                        offsets: crate::buffer::LanceBuffer::reinterpret_vec(offsets),
                        bits_per_offset: 64,
                        num_values: self.num_rows,
                        block_info: crate::data::BlockInfo::new(),
                    }),
                    repdef: crate::repdef::RepDefUnraveler::new(
                        None,
                        None,
                        Arc::new([crate::repdef::DefinitionInterpretation::AllValidItem]),
                        self.num_rows,
                    ),
                })
            }
        }

        #[derive(Debug)]
        struct UnknownWidthPageDecoder(u64);

        impl StructuralPageDecoder for UnknownWidthPageDecoder {
            fn drain(&mut self, num_rows: u64) -> Result<Box<dyn DecodePageTask>> {
                Ok(Box::new(UnknownWidthDecodeTask { num_rows }))
            }

            fn num_rows(&self) -> u64 {
                self.0
            }
        }

        let fields = Fields::from(vec![ArrowField::new("text", DataType::LargeUtf8, false)]);
        let root = StructuralStructDecoder::new(fields, false, true, false).unwrap();
        let (tx, rx) = unbounded_channel();
        // Multi-page unknown-width stream: 4 rows on page 0 followed by 5 pages of 2 rows
        // each. Even after narrow feedback arrives from row 0 (making feedback-derived
        // `to_take` far larger than the remaining queued rows), the stream MUST NOT load
        // page N+1 while any rows remain queued in page N.
        let pages_loaded = Arc::new(AtomicUsize::new(0));
        let page_row_counts = [4_u64, 2, 2, 2, 2, 2];
        let mut scheduled_so_far = 0_u64;
        for page_rows in page_row_counts {
            scheduled_so_far += page_rows;
            let pages_loaded = pages_loaded.clone();
            tx.send(Ok(DecoderMessage {
                scheduled_so_far,
                decoders: vec![MessageType::UnloadedPage(UnloadedPageShard(
                    async move {
                        pages_loaded.fetch_add(1, Ordering::SeqCst);
                        Ok(LoadedPageShard {
                            decoder: Box::new(UnknownWidthPageDecoder(page_rows)),
                            path: VecDeque::from([0]),
                        })
                    }
                    .boxed(),
                ))],
            }))
            .unwrap();
        }
        drop(tx);
        let mut tasks = StructuralBatchDecodeStream::new(
            rx,
            8192,
            scheduled_so_far,
            root,
            false,
            Some(16 << 20),
        )
        .into_stream_with_probe(true);
        let mut total_emitted = 0_u64;
        for (page_idx, &page_rows) in page_row_counts.iter().enumerate() {
            let expected_loaded = page_idx + 1;
            for row_in_page in 0..page_rows {
                let task = tasks.next().await.unwrap();
                assert_eq!(
                    task.num_rows, 1,
                    "unknown-width page {page_idx} row {row_in_page} must admit 1 row"
                );
                assert_eq!(
                    pages_loaded.load(Ordering::SeqCst),
                    expected_loaded,
                    "page {page_idx} row {row_in_page} must not load page {} while earlier rows remain queued",
                    expected_loaded
                );
                // Await each decoded batch so narrow `bytes_per_row_feedback` is populated.
                let batch = task.task.await.unwrap();
                assert_eq!(batch.num_rows(), 1);
                total_emitted += 1;
            }
        }
        assert!(tasks.next().await.is_none());
        assert_eq!(total_emitted, scheduled_so_far);
        assert_eq!(pages_loaded.load(Ordering::SeqCst), page_row_counts.len());

        // 2) FullZip `List<LargeBinary>` (wide repeated values, forced full-zip layout)
        // MUST bound each decoded batch via `VariableFullZipDecoder::decoded_repeated_bytes`
        // rather than materializing 128 wide rows in batch 1.
        let num_rows = 128usize;
        let val_len = 64 * 1024usize;
        let mut list_builder =
            arrow_array::builder::ListBuilder::new(arrow_array::builder::LargeBinaryBuilder::new());
        for i in 0..num_rows {
            let mut payload = vec![(i & 0xFF) as u8; val_len];
            payload[0..8].copy_from_slice(&(i as u64).to_le_bytes());
            list_builder.values().append_value(&payload);
            list_builder.append(true);
        }
        let list_arr = Arc::new(list_builder.finish()) as ArrayRef;
        let input = RecordBatch::try_from_iter([("blobs", list_arr)]).unwrap();
        let encoded = encode_structural_batch(&input).await;
        let mut stream = schedule_and_decode(
            encoded.page_table,
            RequestedRows::Ranges(std::iter::once(0..encoded.num_rows).collect()),
            FilterExpression::no_filter(),
            encoded.top_level_columns,
            encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 8192,
                io: Arc::new(BufferScheduler::new(encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(256 * 1024),
            },
        )
        .await
        .unwrap();

        let mut total_rows = 0usize;
        let mut batch_count = 0usize;
        while let Some(task) = stream.next().await {
            assert!(
                task.num_rows <= 4,
                "FullZip List<LargeBinary> batch admitted {} rows (> 256 KiB budget for 64 KiB rows)",
                task.num_rows
            );
            let batch = task.task.await.unwrap();
            let lists = batch
                .column(0)
                .as_any()
                .downcast_ref::<arrow_array::ListArray>()
                .unwrap();
            for r in 0..lists.len() {
                let item = lists.value(r);
                let bins = item
                    .as_any()
                    .downcast_ref::<arrow_array::LargeBinaryArray>()
                    .unwrap();
                assert_eq!(bins.len(), 1);
                let v = bins.value(0);
                assert_eq!(v.len(), val_len);
                assert_eq!(
                    u64::from_le_bytes(v[0..8].try_into().unwrap()),
                    (total_rows + r) as u64
                );
            }
            total_rows += batch.num_rows();
            batch_count += 1;
        }
        assert_eq!(total_rows, num_rows);
        assert!(
            batch_count >= 32,
            "expected >= 32 bounded batches, got {batch_count}"
        );
    }

    #[tokio::test]
    async fn test_fixed_fullzip_lists_recover_normal_batching_and_bound_narrow_to_wide() {
        use arrow_array::builder::{
            FixedSizeBinaryBuilder, FixedSizeListBuilder, Float32Builder, ListBuilder,
        };

        // 1) V2.2 FullZip `List<FixedSizeBinary(512)>` (~4 MiB over 8,192 rows) with a 16 MiB
        // byte target MUST preserve normal batching rather than emitting 8,192 1-row batches.
        let mut fsb_lists = ListBuilder::new(FixedSizeBinaryBuilder::new(512));
        for row in 0_u64..8192 {
            let mut value = [0_u8; 512];
            value[..8].copy_from_slice(&row.to_le_bytes());
            fsb_lists.values().append_value(value).unwrap();
            fsb_lists.append(true);
        }
        let fsb_input =
            RecordBatch::try_from_iter([("lists", Arc::new(fsb_lists.finish()) as ArrayRef)])
                .unwrap();
        let fsb_encoded = encode_structural_batch(&fsb_input).await;
        let fsb_tasks = schedule_and_decode(
            fsb_encoded.page_table,
            RequestedRows::Ranges(vec![0..fsb_encoded.num_rows]),
            FilterExpression::no_filter(),
            fsb_encoded.top_level_columns,
            fsb_encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 8192,
                io: Arc::new(BufferScheduler::new(fsb_encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(16 << 20),
            },
        )
        .await
        .unwrap();
        let fsb_batches: Vec<RecordBatch> = fsb_tasks
            .map(|task| task.task)
            .buffered(4)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&fsb_input.schema(), &fsb_batches).unwrap(),
            fsb_input
        );
        let max_fsb_rows = fsb_batches.iter().map(RecordBatch::num_rows).max().unwrap();
        assert!(
            max_fsb_rows > 128 && fsb_batches.len() <= 2,
            "List<FixedSizeBinary(512)> degraded to {} batches (max {} rows)",
            fsb_batches.len(),
            max_fsb_rows
        );

        // 2) V2.2 FullZip `List<FixedSizeList<Float32, 128>>` (~4 MiB over 8,192 rows) MUST also
        // batch normally under a 16 MiB target.
        let mut fsl_lists = ListBuilder::new(FixedSizeListBuilder::new(Float32Builder::new(), 128));
        for row in 0_u32..8192 {
            let vals = fsl_lists.values().values();
            for j in 0_u32..128 {
                vals.append_value((row.wrapping_add(j)) as f32);
            }
            fsl_lists.values().append(true);
            fsl_lists.append(true);
        }
        let fsl_input =
            RecordBatch::try_from_iter([("vecs", Arc::new(fsl_lists.finish()) as ArrayRef)])
                .unwrap();
        let fsl_encoded = encode_structural_batch(&fsl_input).await;
        let fsl_tasks = schedule_and_decode(
            fsl_encoded.page_table,
            RequestedRows::Ranges(vec![0..fsl_encoded.num_rows]),
            FilterExpression::no_filter(),
            fsl_encoded.top_level_columns,
            fsl_encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 8192,
                io: Arc::new(BufferScheduler::new(fsl_encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(16 << 20),
            },
        )
        .await
        .unwrap();
        let fsl_batches: Vec<RecordBatch> = fsl_tasks
            .map(|task| task.task)
            .buffered(4)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&fsl_input.schema(), &fsl_batches).unwrap(),
            fsl_input
        );
        let max_fsl_rows = fsl_batches.iter().map(RecordBatch::num_rows).max().unwrap();
        assert!(
            max_fsl_rows > 128 && fsl_batches.len() <= 2,
            "List<FixedSizeList<Float32, 128>> degraded to {} batches (max {} rows)",
            fsl_batches.len(),
            max_fsl_rows
        );

        // 3) Narrow-to-wide `List<FixedSizeList<Float32, 128>>` (row 0 = 1 vector = 512 B;
        // rows 1..33 = 32 vectors = 16 KiB each) MUST stay bounded by `batch_size_bytes` even
        // after row 0 populates narrow feedback.
        let mut ntw_lists = ListBuilder::new(FixedSizeListBuilder::new(Float32Builder::new(), 128));
        for row in 0_u32..33 {
            let count = if row == 0 { 1 } else { 32 };
            for k in 0..count {
                let vals = ntw_lists.values().values();
                for j in 0_u32..128 {
                    vals.append_value((row * 1000 + k * 128 + j) as f32);
                }
                ntw_lists.values().append(true);
            }
            ntw_lists.append(true);
        }
        let ntw_input =
            RecordBatch::try_from_iter([("vecs", Arc::new(ntw_lists.finish()) as ArrayRef)])
                .unwrap();
        let ntw_encoded = encode_structural_batch(&ntw_input).await;
        let mut ntw_stream = schedule_and_decode(
            ntw_encoded.page_table,
            RequestedRows::Ranges(vec![0..ntw_encoded.num_rows]),
            FilterExpression::no_filter(),
            ntw_encoded.top_level_columns,
            ntw_encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 1024,
                io: Arc::new(BufferScheduler::new(ntw_encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(64 * 1024),
            },
        )
        .await
        .unwrap();
        let mut ntw_batches = Vec::new();
        while let Some(task) = ntw_stream.next().await {
            assert!(
                task.num_rows <= 4,
                "narrow-to-wide List<FixedSizeList> admitted {} rows under 64 KiB budget",
                task.num_rows
            );
            ntw_batches.push(task.task.await.unwrap());
        }
        assert_eq!(
            arrow_select::concat::concat_batches(&ntw_input.schema(), &ntw_batches).unwrap(),
            ntw_input
        );
        assert!(ntw_batches.len() >= 10);

        // 4) Nested `List<List<FixedSizeBinary(512)>>` with null items and empty inner lists.
        let mut nested = ListBuilder::new(ListBuilder::new(FixedSizeBinaryBuilder::new(512)));
        for row in 0_u64..32 {
            // 16 empty inner lists + 1 inner list with [Some(512B), None]
            for _ in 0..16 {
                nested.values().append(true);
            }
            let mut value = [0_u8; 512];
            value[..8].copy_from_slice(&row.to_le_bytes());
            nested.values().values().append_value(value).unwrap();
            nested.values().values().append_null();
            nested.values().append(true);
            nested.append(true);
        }
        let nested_input =
            RecordBatch::try_from_iter([("nested", Arc::new(nested.finish()) as ArrayRef)])
                .unwrap();
        let nested_encoded = encode_structural_batch(&nested_input).await;
        let nested_tasks = schedule_and_decode(
            nested_encoded.page_table,
            RequestedRows::Ranges(vec![0..nested_encoded.num_rows]),
            FilterExpression::no_filter(),
            nested_encoded.top_level_columns,
            nested_encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 1024,
                io: Arc::new(BufferScheduler::new(nested_encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(32 * 1024),
            },
        )
        .await
        .unwrap();
        let nested_batches: Vec<RecordBatch> = nested_tasks
            .map(|t| t.task)
            .buffered(4)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&nested_input.schema(), &nested_batches).unwrap(),
            nested_input
        );
        assert!(nested_batches.len() >= 2);
    }

    #[tokio::test]
    async fn test_feedback_mode_avoids_single_row_collapse_on_wide_lists() {
        use arrow_array::builder::{Int64Builder, ListBuilder};

        // 64 List<Int64> columns x 256 rows (~200 KiB decoded total) fits comfortably
        // inside a 512 KiB budget, even though whole-chunk repeated_bytes bounds summed
        // across all 64 columns exceed 512 KiB for a single row.
        let num_cols = 64;
        let num_rows = 256;
        let columns: Vec<(String, ArrayRef)> = (0..num_cols)
            .map(|col| {
                let mut builder = ListBuilder::new(Int64Builder::new());
                for row in 0..num_rows {
                    builder.values().append_value((col * 1000 + row) as i64);
                    builder.append(true);
                }
                (format!("c{col}"), Arc::new(builder.finish()) as ArrayRef)
            })
            .collect();
        let input = RecordBatch::try_from_iter(columns).unwrap();
        let encoded = encode_structural_batch(&input).await;

        let feedback_tasks = schedule_and_decode(
            encoded.page_table,
            RequestedRows::Ranges(vec![0..encoded.num_rows]),
            FilterExpression::no_filter(),
            encoded.top_level_columns,
            encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 8192,
                io: Arc::new(BufferScheduler::new(encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig {
                    batch_size_bytes_mode: BatchSizeBytesMode::Feedback,
                    ..Default::default()
                },
                batch_size_bytes: Some(512 * 1024),
            },
        )
        .await
        .unwrap();
        let feedback_batches: Vec<RecordBatch> = feedback_tasks
            .map(|t| t.task)
            .buffered(4)
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            arrow_select::concat::concat_batches(&input.schema(), &feedback_batches).unwrap(),
            input
        );
        // Probe batch (128 rows) + remaining 128 rows = 2 batches, never 256 1-row batches.
        assert!(
            feedback_batches.len() <= 2,
            "Feedback mode collapsed 256 rows into {} batches",
            feedback_batches.len()
        );
    }

    #[rstest::rstest]
    #[case::buffered(false)]
    #[case::drop_unpolled_probe(true)]
    #[tokio::test]
    async fn narrow_mixed_batch_probe(
        #[case] drop_probe: bool,
        #[values(false, true)] collect_tasks_first: bool,
    ) {
        let rows = 50_000;
        let input = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(UInt32Array::from_iter_values(0..rows)) as ArrayRef,
            ),
            (
                "text",
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|_| "a narrow string"),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        let encoded = encode_structural_batch(&input).await;
        let mut tasks = schedule_and_decode(
            encoded.page_table,
            RequestedRows::Ranges(std::iter::once(0..encoded.num_rows).collect()),
            FilterExpression::no_filter(),
            encoded.top_level_columns,
            encoded.schema,
            SchedulerDecoderConfig {
                decoder_plugins: Arc::default(),
                batch_size: 8192,
                io: Arc::new(BufferScheduler::new(encoded.data)),
                cache: Arc::new(LanceCache::with_capacity(1 << 20)),
                decoder_config: DecoderConfig::default(),
                batch_size_bytes: Some(16 << 20),
            },
        )
        .await
        .unwrap();
        if drop_probe {
            let first = tasks.next().await.unwrap();
            assert_eq!(first.num_rows, 128);
            drop(first);
        }
        let batches = tokio::time::timeout(Duration::from_secs(5), async {
            // A task-first caller can retain the first handle while it drains the stream.
            let tasks = if collect_tasks_first {
                stream::iter(tasks.collect::<Vec<_>>().await).boxed()
            } else {
                tasks
            };
            tasks
                .map(|task| task.task)
                .buffered(62)
                .try_collect::<Vec<_>>()
                .await
        })
        .await
        .unwrap()
        .unwrap();
        let counts: Vec<_> = batches.iter().map(RecordBatch::num_rows).collect();
        assert_eq!(counts.len(), 8, "{counts:?}");
        assert_eq!(counts[0], 128, "{counts:?}");
        assert!(
            counts[1..counts.len() - 1].iter().all(|&rows| rows == 8192),
            "{counts:?}"
        );
        let start = if drop_probe { 128 } else { 0 };
        assert_eq!(
            arrow_select::concat::concat_batches(&input.schema(), &batches).unwrap(),
            input.slice(start, rows as usize - start)
        );
    }

    #[rstest::rstest]
    #[case::long_values(false, 64 * 1024, vec![128; 4])]
    #[case::all_null(true, 64 * 1024, vec![512])]
    // 256 rows exceed this budget, so planning selects 64 until the last
    // candidate is capped to the remaining 128 rows, which fit.
    #[case::all_null_small_budget(true, 2 * 1024, vec![64, 64, 64, 64, 64, 64, 128])]
    #[tokio::test]
    async fn test_byte_sized_batches_utf8_before_feedback(
        #[case] is_all_null: bool,
        #[case] target_bytes: u64,
        #[case] expected_batch_rows: Vec<u32>,
    ) {
        let values = if is_all_null {
            StringArray::new_null(512)
        } else {
            let long_value = "x".repeat(400);
            StringArray::from_iter_values((0..512).map(|_| long_value.as_str()))
        };
        let input = RecordBatch::try_from_iter([("text", Arc::new(values) as ArrayRef)]).unwrap();
        let tasks = byte_limited_decode_tasks(&input, 8192, Some(target_bytes))
            .await
            .collect::<Vec<_>>()
            .await;
        // Drain all tasks before polling any decode future, so no feedback is visible.
        assert_eq!(
            tasks.iter().map(|task| task.num_rows).collect::<Vec<_>>(),
            expected_batch_rows
        );
        let batches = futures::future::try_join_all(tasks.into_iter().map(|task| task.task))
            .await
            .unwrap();
        assert!(
            batches
                .iter()
                .all(|batch| batch.column(0).get_buffer_memory_size() <= target_bytes as usize)
        );
        let output = arrow_select::concat::concat_batches(&input.schema(), &batches).unwrap();
        assert_eq!(output, input);
    }

    #[tokio::test]
    async fn test_byte_sized_batches_feedback_convergence() {
        use arrow_array::StringArray;

        // Each row has a 100-byte string. Schema estimate = 64 bytes (default
        // for Utf8), so the first batch will overshoot. The feedback loop
        // should correct subsequent batches toward the target.
        let num_rows = 500;
        let value: String = "x".repeat(100);
        let arrays: Vec<Arc<dyn arrow_array::Array>> = vec![Arc::new(StringArray::from(
            (0..num_rows).map(|_| value.as_str()).collect::<Vec<_>>(),
        ))];
        let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "s",
            DataType::Utf8,
            false,
        )]));
        let input_batch = RecordBatch::try_new(schema, arrays).unwrap();

        // Target 5000 bytes/batch. At 100 bytes/row the ideal is 50 rows/batch.
        // Schema estimate is 64 bytes/row → first batch ~78 rows (overshoot).
        // After feedback kicks in, batches should converge to ~50 rows.
        let target_bytes: u64 = 5000;
        let batches = decode_batches_with_byte_limit(
            &input_batch,
            /*batch_size=*/ 1024,
            Some(target_bytes),
            1,
        )
        .await;

        // Verify all data round-trips correctly
        let all_batches: Vec<&RecordBatch> = batches.iter().collect();
        let concatenated =
            arrow_select::concat::concat_batches(&batches[0].schema(), all_batches.iter().copied())
                .unwrap();
        assert_eq!(concatenated.num_rows(), num_rows as usize);
        assert_eq!(
            concatenated.column(0).as_ref(),
            input_batch.column(0).as_ref()
        );

        // After the first batch, subsequent batches should be closer to the
        // target. The ideal is 50 rows/batch.
        assert!(
            batches.len() >= 2,
            "need at least 2 batches to test convergence"
        );
        // The first batch uses the schema estimate (64 bytes/row) →
        // ~78 rows. After feedback the rows should settle near 50.
        if batches.len() >= 3 {
            let second_batch_rows = batches[1].num_rows();
            let third_batch_rows = batches[2].num_rows();
            // Both should be within 20% of the ideal (50 rows)
            assert!(
                (40..=60).contains(&second_batch_rows),
                "second batch should be near 50 rows, got {second_batch_rows}"
            );
            assert!(
                (40..=60).contains(&third_batch_rows),
                "third batch should be near 50 rows, got {third_batch_rows}"
            );
        }
    }

    #[rstest::rstest]
    #[case::utf8(DataType::Utf8)]
    #[case::large_utf8(DataType::LargeUtf8)]
    #[tokio::test]
    async fn test_byte_sized_batches_initial_feedback(
        #[case] data_type: DataType,
        #[values(0, 32, 2048)] value_bytes: usize,
        #[values(1, 4)] readahead: usize,
        #[values(false, true)] nested: bool,
    ) {
        let value = "x".repeat(value_bytes);
        let values = arrow_array::StringArray::from_iter((0..512).map(|row| {
            if value_bytes == 0 {
                None
            } else {
                match row % 8 {
                    0 => None,
                    1 => Some(""),
                    _ => Some(value.as_str()),
                }
            }
        }));
        let values = arrow_cast::cast(&values, &data_type).unwrap();
        let values = if nested {
            Arc::new(arrow_array::StructArray::from(vec![(
                Arc::new(ArrowField::new("text", data_type.clone(), true)),
                values,
            )])) as ArrayRef
        } else {
            values
        };
        let input = RecordBatch::try_from_iter([("text", values)]).unwrap();
        let target_bytes = 256 * 1024;
        let batches =
            decode_batches_with_byte_limit(&input, 512, Some(target_bytes), readahead).await;

        // Long values must not produce a whole large batch based on the initial
        // 64-byte string estimate, including tasks queued before feedback arrives.
        assert!(
            batches
                .iter()
                .all(|batch| batch.get_array_memory_size() <= 2 * target_bytes as usize)
        );
        let concatenated = arrow_select::concat::concat_batches(&input.schema(), &batches).unwrap();
        assert_eq!(concatenated, input);

        if value_bytes == 32 && readahead == 1 {
            if data_type == DataType::Utf8 && !nested {
                // The loaded dictionary bound fits all short values immediately.
                assert_eq!(batches.len(), 1);
                assert_eq!(batches[0].num_rows(), input.num_rows());
            } else {
                // A smaller initial batch must not become a permanent row limit.
                assert!(batches.len() >= 2);
                assert!(batches[1].num_rows() > batches[0].num_rows());
            }
        }
    }

    #[tokio::test]
    async fn submit_request_rejects_inverted_range() {
        use crate::testing::SimulatedScheduler;

        let batch = super::RequestBatch::new(std::sync::Arc::new(SimulatedScheduler::new(
            bytes::Bytes::new(),
        )));
        // Build the range at runtime: clippy rejects an inverted literal, but the
        // point of the test is that malformed metadata can produce one.
        let start = 10u64;
        let end = 5u64;
        let error = batch
            .submit_request(vec![start..end], 0)
            .await
            .expect_err("an inverted read range must fail");
        assert!(
            matches!(error, lance_core::Error::InvalidInput { .. }),
            "expected InvalidInput, got: {error:?}"
        );
        assert!(
            error.to_string().contains("start is after end"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn page_encoding_keeps_inline_size_bounded() {
        // PageEncoding sits inline inside PageInfo, EncodedPage, and async
        // read/write futures across all file versions. Keep large layout
        // payloads boxed so adding fields to format metadata does not bloat
        // stack frames (for example on 1 MiB JVM threads driving lance-jni).
        let page_encoding_size = std::mem::size_of::<super::PageEncoding>();
        let legacy_size = std::mem::size_of::<crate::format::pb::ArrayEncoding>();
        let structural_size = std::mem::size_of::<crate::format::metadata::PageLayout>();
        let planar_size = std::mem::size_of::<crate::format::pb23::PlanarLayout>();
        assert!(
            page_encoding_size
                <= legacy_size + std::mem::align_of::<crate::format::pb::ArrayEncoding>(),
            "PageEncoding inline size ({page_encoding_size} B) should stay bounded by Legacy ({legacy_size} B), not Structural ({structural_size} B) or Planar ({planar_size} B)",
        );
        assert!(page_encoding_size < structural_size);
        assert!(page_encoding_size < planar_size);
        let structural = super::PageEncoding::from(crate::format::metadata::PageLayout::default());
        assert!(structural.deep_size_of() >= structural_size);
        let planar = super::PageEncoding::from(crate::format::pb23::PlanarLayout::default());
        assert!(planar.deep_size_of() >= planar_size);
    }

    #[tokio::test]
    async fn request_batch_sync_fast_path_single_multi_and_error() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct SyncTestIo {
            data: bytes::Bytes,
            sync_calls: AtomicUsize,
            async_calls: AtomicUsize,
            fail: bool,
        }

        impl crate::EncodingsIo for SyncTestIo {
            fn submit_request(
                &self,
                _ranges: Vec<std::ops::Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, lance_core::Result<Vec<bytes::Bytes>>> {
                self.async_calls.fetch_add(1, Ordering::Relaxed);
                futures::future::ready(Err(lance_core::Error::internal(
                    "async path should not be called when sync succeeds",
                )))
                .boxed()
            }

            fn submit_request_or_sync(
                &self,
                ranges: Vec<std::ops::Range<u64>>,
                _priority: u64,
            ) -> crate::SubmittedIoRequest {
                self.sync_calls.fetch_add(1, Ordering::Relaxed);
                if self.fail {
                    return crate::SubmittedIoRequest::Ready(
                        Err(lance_core::Error::io("injected sync I/O error")),
                        None,
                    );
                }
                crate::SubmittedIoRequest::Ready(
                    Ok(ranges
                        .into_iter()
                        .map(|r| self.data.slice(r.start as usize..r.end as usize))
                        .collect()),
                    None,
                )
            }
        }

        let payload = bytes::Bytes::from_static(b"0123456789abcdef");
        let io = std::sync::Arc::new(SyncTestIo {
            data: payload,
            sync_calls: AtomicUsize::new(0),
            async_calls: AtomicUsize::new(0),
            fail: false,
        });
        let batch = super::RequestBatch::new(io.clone());

        // Single sorted read completes synchronously and is immediately ready.
        let mut f1 = batch.submit_request(vec![2..6], 0);
        batch.flush();
        let res1 = f1
            .as_mut()
            .now_or_never()
            .expect("single sync read must complete immediately")
            .unwrap();
        assert_eq!(res1, vec![bytes::Bytes::from_static(b"2345")]);

        // Multi-read coalesced batch sorts, reads synchronously, and scatters back.
        let mut fa = batch.submit_request(vec![10..14, 0..2], 5);
        let mut fb = batch.submit_request(vec![4..8], 1);
        batch.flush();
        let resa = fa
            .as_mut()
            .now_or_never()
            .expect("coalesced sync read must complete immediately")
            .unwrap();
        let resb = fb
            .as_mut()
            .now_or_never()
            .expect("coalesced sync read must complete immediately")
            .unwrap();
        assert_eq!(
            resa,
            vec![
                bytes::Bytes::from_static(b"abcd"),
                bytes::Bytes::from_static(b"01"),
            ]
        );
        assert_eq!(resb, vec![bytes::Bytes::from_static(b"4567")]);
        assert_eq!(io.sync_calls.load(Ordering::Relaxed), 2);
        assert_eq!(io.async_calls.load(Ordering::Relaxed), 0);

        // Synchronous errors propagate to every read in a coalesced batch.
        let failing_io = std::sync::Arc::new(SyncTestIo {
            data: bytes::Bytes::new(),
            sync_calls: AtomicUsize::new(0),
            async_calls: AtomicUsize::new(0),
            fail: true,
        });
        let fail_batch = super::RequestBatch::new(failing_io);
        let mut fe1 = fail_batch.submit_request(vec![0..4], 0);
        let mut fe2 = fail_batch.submit_request(vec![4..8], 1);
        fail_batch.flush();
        assert!(fe1.as_mut().now_or_never().unwrap().is_err());
        assert!(fe2.as_mut().now_or_never().unwrap().is_err());
    }

    #[test]
    fn test_non_sync_structural_field_scheduler_compiles() {
        use std::cell::Cell;

        #[derive(Debug)]
        struct NonSyncScheduler {
            _counter: Cell<u32>,
        }

        impl super::StructuralFieldScheduler for NonSyncScheduler {
            fn initialize<'a>(
                &'a mut self,
                _requested_ranges: Option<&'a [std::ops::Range<u64>]>,
                _filter: &'a super::FilterExpression,
                _context: &'a super::SchedulerContext,
            ) -> BoxFuture<'a, lance_core::Result<()>> {
                futures::future::ready(Ok(())).boxed()
            }

            fn schedule_ranges<'a>(
                &'a self,
                _ranges: &[std::ops::Range<u64>],
                _filter: &super::FilterExpression,
            ) -> lance_core::Result<Box<dyn super::StructuralSchedulingJob + 'a>> {
                Err(lance_core::Error::not_supported("test stub"))
            }
        }

        let _boxed: Box<dyn super::StructuralFieldScheduler> = Box::new(NonSyncScheduler {
            _counter: Cell::new(0),
        });
    }

    #[test]
    fn test_blocking_iterator_polls_page_future_calling_tokio_spawn_on_plain_thread() {
        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Fields, Schema as ArrowSchema};

        use super::{
            DecodePageTask, DecodedPage, DecoderMessage, LoadedPageShard, MessageType,
            StructuralPageDecoder, UnloadedPageShard,
        };
        use crate::data::{BlockInfo, DataBlock, FixedWidthDataBlock};
        use crate::repdef::RepDefUnraveler;

        #[derive(Debug)]
        struct SingleRowPageDecoder;

        impl StructuralPageDecoder for SingleRowPageDecoder {
            fn drain(&mut self, num_rows: u64) -> lance_core::Result<Box<dyn DecodePageTask>> {
                assert_eq!(num_rows, 1);
                #[derive(Debug)]
                struct Task;
                impl DecodePageTask for Task {
                    fn decode(self: Box<Self>) -> lance_core::Result<DecodedPage> {
                        let data = DataBlock::FixedWidth(FixedWidthDataBlock {
                            data: crate::buffer::LanceBuffer::reinterpret_vec(vec![42i32]),
                            bits_per_value: 32,
                            num_values: 1,
                            block_info: BlockInfo::new(),
                        });
                        Ok(DecodedPage {
                            data,
                            repdef: RepDefUnraveler::new(None, None, vec![].into(), 1),
                        })
                    }
                }
                Ok(Box::new(Task))
            }

            fn num_rows(&self) -> u64 {
                1
            }
        }

        // Plain #[test] thread (outside any Tokio runtime): the page future
        // calls tokio::spawn on its very first poll.
        assert!(tokio::runtime::Handle::try_current().is_err());
        let unloaded = UnloadedPageShard(
            async move {
                let handle = tokio::spawn(async move {
                    LoadedPageShard {
                        decoder: Box::new(SingleRowPageDecoder),
                        path: VecDeque::from([0]),
                    }
                });
                Ok(handle.await.unwrap())
            }
            .boxed(),
        );
        let messages = VecDeque::from([Ok(DecoderMessage {
            scheduled_so_far: 1,
            decoders: vec![MessageType::UnloadedPage(unloaded)],
        })]);
        let fields = Fields::from(vec![ArrowField::new("id", DataType::Int32, false)]);
        let arrow_schema = Arc::new(ArrowSchema::new(fields.clone()));
        let root_decoder = super::StructuralStructDecoder::new(fields, false, true, false).unwrap();
        let mut iter = super::BatchDecodeIterator::new(messages, 16, 1, root_decoder, arrow_schema);
        let batch = iter.next().unwrap().unwrap();
        assert_eq!(
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            42
        );
    }

    #[test]
    fn scattered_takes_split_only_multi_batch_decode_work() {
        let indices = (0..524_288).step_by(10).collect::<Vec<_>>();
        let ranges = RequestedRows::indices_to_ranges(&indices).unwrap();
        let rows = indices.len() as u64;
        let size = super::scattered_take_batch_size(&ranges, rows, 16_384);
        assert_eq!(rows.div_ceil(u64::from(size)), 32);
        assert_eq!(super::scattered_take_batch_size(&ranges, rows, 512), 512);
        assert_eq!(
            super::scattered_take_batch_size(&ranges, rows, 65_536),
            65_536
        );
        assert_eq!(
            super::scattered_take_batch_size(&[0..rows], rows, 16_384),
            16_384
        );
    }

    #[test]
    fn test_should_spawn_and_can_decode_direct_respect_batch_size_bytes() {
        assert!(!super::should_spawn_structural_batch_decode_tasks(
            true, 16, 16, None
        ));
        assert!(super::should_spawn_structural_batch_decode_tasks(
            true,
            16,
            16,
            Some(128)
        ));
        assert!(super::should_spawn_structural_batch_decode_tasks(
            true, 17, 16, None
        ));
        assert!(!super::should_spawn_structural_batch_decode_tasks(
            false, 16, 16, None
        ));
        assert!(super::should_spawn_structural_batch_decode_tasks(
            false, 17, 16, None
        ));
    }

    #[tokio::test]
    async fn test_page_scheduler_pool_eviction_and_cache_repetition_index_isolation() {
        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        let arrow_schema = ArrowSchema::new(vec![ArrowField::new("x", DataType::Int32, false)]);
        let lance_schema = LanceSchema::try_from(&arrow_schema).unwrap();

        // Encode 12 separate pages so each page has its own MiniBlock chunk index metadata.
        let encoding_strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let encoding_options = EncodingOptions {
            cache_bytes_per_column: 512,
            max_page_bytes: 512,
            keep_original_array: false,
            buffer_alignment: 64,
        };
        let mut column_idx = ColumnIndexSequence::default();
        let mut encoder = create_test_field_encoder(
            encoding_strategy.as_ref(),
            &lance_schema.fields[0],
            &mut column_idx,
            &encoding_options,
        )
        .unwrap();
        let mut ext_bufs = OutOfLineBuffers::new(0, 64);
        let mut file_bytes = Vec::new();
        let mut page_infos = Vec::new();
        let mut total_rows = 0u64;
        for p in 0..12u32 {
            let start_val = (p * 256) as i32;
            let arr = Arc::new(Int32Array::from_iter_values(start_val..start_val + 256));
            encoder.prepare_for_flush();
            let tasks = encoder
                .maybe_encode(
                    arr,
                    &mut ext_bufs,
                    crate::repdef::RepDefBuilder::default(),
                    total_rows,
                    256,
                )
                .unwrap();
            for task in tasks {
                let page = task.await.unwrap();
                let mut offsets_and_sizes = Vec::new();
                for buf in page.data {
                    let pos = file_bytes.len() as u64;
                    let len = buf.len() as u64;
                    file_bytes.extend_from_slice(&buf);
                    offsets_and_sizes.push((pos, len));
                }
                page_infos.push(super::PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(offsets_and_sizes),
                });
                total_rows += page.num_rows;
            }
        }
        assert!(page_infos.len() >= 12);
        let column_infos = vec![Arc::new(super::ColumnInfo {
            index: 0,
            page_infos: Arc::from(page_infos),
            buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
            encoding: crate::format::pb::ColumnEncoding {
                column_encoding: Some(crate::format::pb::column_encoding::ColumnEncoding::Values(
                    (),
                )),
            },
        })];
        let io: Arc<dyn crate::EncodingsIo> =
            Arc::new(crate::BufferScheduler::new(bytes::Bytes::from(file_bytes)));

        // 1) LanceCache::no_cache() must drop all pooled pages once each read finishes.
        let no_cache_pool = super::PageSchedulerPool::new(Arc::new(LanceCache::no_cache()));
        let sched = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &super::DecoderConfig::default(),
            &no_cache_pool,
        )
        .unwrap();
        let stream = sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap();
        let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
        assert_eq!(batches[0].num_rows(), 1);
        assert_eq!(
            no_cache_pool.live_page_count(),
            0,
            "no_cache() must not retain strong references to initialized pages"
        );

        // 2) Small bounded LanceCache evicts old pages when traversing many pages.
        let small_cache = Arc::new(LanceCache::with_capacity(512));
        let bounded_pool = super::PageSchedulerPool::new(small_cache.clone());
        let bounded_sched = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &super::DecoderConfig::default(),
            &bounded_pool,
        )
        .unwrap();
        for p in 0..12u64 {
            let row = p * 256;
            let stream = bounded_sched
                .schedule_and_decode_direct(
                    super::RequestedRows::Ranges(vec![row..row + 1]),
                    super::FilterExpression::no_filter(),
                    16,
                    None,
                    io.clone(),
                )
                .await
                .unwrap();
            let batches: Vec<RecordBatch> = stream.try_collect().await.unwrap();
            assert_eq!(batches[0].num_rows(), 1);
        }
        // Trigger moka pending eviction maintenance and assert the bounded
        // cache evicted old entries within its byte capacity.
        let cache_bytes = small_cache.size_bytes().await;
        let cache_entries = small_cache.size().await;
        assert!(
            cache_entries < 12 && cache_bytes <= 512,
            "small bounded cache must evict old pages (cache_entries={cache_entries}, cache_bytes={cache_bytes})",
        );
        // Dropping the last ReusableStructuralScheduler referencing a column
        // must release its Weak<SharedColumnPages> entry from the pool.
        assert_eq!(bounded_pool.live_column_count(), 1);
        drop(bounded_sched);
        assert_eq!(bounded_pool.live_column_count(), 0);

        // 3) Pool keys separate opposite `cache_repetition_index` configurations
        // regardless of initialization order.
        let shared_pool =
            super::PageSchedulerPool::new(Arc::new(LanceCache::with_capacity(1024 * 1024)));
        let cfg_false = super::DecoderConfig {
            cache_repetition_index: false,
            ..Default::default()
        };
        let cfg_true = super::DecoderConfig {
            cache_repetition_index: true,
            ..Default::default()
        };
        let s_false = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &cfg_false,
            &shared_pool,
        )
        .unwrap();
        let s_true = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &cfg_true,
            &shared_pool,
        )
        .unwrap();
        let _b1: Vec<RecordBatch> = s_false
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(shared_pool.live_page_count(), 1);
        let _b2: Vec<RecordBatch> = s_true
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        // Distinct pool slots for cache_repetition_index = false vs true -> 2 live pages.
        assert_eq!(shared_pool.live_page_count(), 2);
    }

    #[tokio::test]
    async fn test_page_scheduler_pool_isolates_shared_unprefixed_cache_across_files() {
        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        async fn encode_constant_file(
            val: i32,
        ) -> (
            LanceSchema,
            Vec<Arc<super::ColumnInfo>>,
            Arc<dyn crate::EncodingsIo>,
        ) {
            let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "x",
                DataType::Int32,
                false,
            )]));
            let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
            let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
            let opts = EncodingOptions {
                cache_bytes_per_column: 0,
                max_page_bytes: 1024,
                keep_original_array: false,
                buffer_alignment: 64,
            };
            let mut col_idx = ColumnIndexSequence::default();
            let mut enc = create_test_field_encoder(
                strategy.as_ref(),
                &lance_schema.fields[0],
                &mut col_idx,
                &opts,
            )
            .unwrap();
            let mut ext = OutOfLineBuffers::new(0, 64);
            let arr = Arc::new(Int32Array::from(vec![val; 64]));
            enc.prepare_for_flush();
            let tasks = enc
                .maybe_encode(
                    arr,
                    &mut ext,
                    crate::repdef::RepDefBuilder::default(),
                    0,
                    64,
                )
                .unwrap();
            let mut file_bytes = Vec::new();
            let mut page_infos = Vec::new();
            for task in tasks {
                let page = task.await.unwrap();
                let mut offsets = Vec::new();
                for buf in page.data {
                    let pos = file_bytes.len() as u64;
                    let len = buf.len() as u64;
                    file_bytes.extend_from_slice(&buf);
                    offsets.push((pos, len));
                }
                page_infos.push(super::PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(offsets),
                });
            }
            let column_infos = vec![Arc::new(super::ColumnInfo {
                index: 0,
                page_infos: Arc::from(page_infos),
                buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
                encoding: crate::format::pb::ColumnEncoding {
                    column_encoding: Some(
                        crate::format::pb::column_encoding::ColumnEncoding::Values(()),
                    ),
                },
            })];
            let io: Arc<dyn crate::EncodingsIo> =
                Arc::new(crate::BufferScheduler::new(bytes::Bytes::from(file_bytes)));
            (lance_schema, column_infos, io)
        }

        let (schema_a, cols_a, io_a) = encode_constant_file(7).await;
        let (schema_b, cols_b, io_b) = encode_constant_file(9).await;

        // Both files share one un-prefixed LanceCache via distinct PageSchedulerPools.
        let shared_cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
        let pool_a = super::PageSchedulerPool::new(shared_cache.clone());
        let pool_b = super::PageSchedulerPool::new(shared_cache);

        let sched_a = super::ReusableStructuralScheduler::try_new(
            &schema_a,
            &[0],
            &cols_a,
            &super::DecoderConfig::default(),
            &pool_a,
        )
        .unwrap();
        let sched_b = super::ReusableStructuralScheduler::try_new(
            &schema_b,
            &[0],
            &cols_b,
            &super::DecoderConfig::default(),
            &pool_b,
        )
        .unwrap();

        let batches_a: Vec<RecordBatch> = sched_a
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io_a,
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let batches_b: Vec<RecordBatch> = sched_b
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io_b,
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();

        assert_eq!(
            batches_a[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            7
        );
        assert_eq!(
            batches_b[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            9
        );
    }

    #[tokio::test]
    async fn test_page_scheduler_pool_no_cache_cycle_on_list_structure() {
        use arrow_array::{Int32Array, ListArray};
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::cache::{CacheKey, DeepSizeOf, LanceCache};
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        #[derive(Debug)]
        struct SentinelVal;
        impl DeepSizeOf for SentinelVal {
            fn deep_size_of_children(&self, _ctx: &mut lance_core::cache::Context) -> usize {
                0
            }
        }
        struct SentinelKey;
        impl CacheKey for SentinelKey {
            type ValueType = SentinelVal;
            fn key(&self) -> std::borrow::Cow<'_, str> {
                "cycle_sentinel".into()
            }
            fn type_name() -> &'static str {
                "CycleSentinel"
            }
        }

        let item_field = Arc::new(ArrowField::new("item", DataType::Int32, true));
        let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
            "nums",
            DataType::List(item_field.clone()),
            true,
        )]));
        let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let opts = EncodingOptions {
            cache_bytes_per_column: 0,
            max_page_bytes: 1024,
            keep_original_array: false,
            buffer_alignment: 64,
        };
        let mut col_idx = ColumnIndexSequence::default();
        let mut enc = create_test_field_encoder(
            strategy.as_ref(),
            &lance_schema.fields[0],
            &mut col_idx,
            &opts,
        )
        .unwrap();
        let mut ext = OutOfLineBuffers::new(0, 64);
        let list_arr = Arc::new(
            ListArray::try_new(
                item_field,
                OffsetBuffer::new(vec![0i32, 2, 5, 5, 8].into()),
                Arc::new(Int32Array::from_iter_values(0..8)),
                None,
            )
            .unwrap(),
        );
        enc.prepare_for_flush();
        let tasks = enc
            .maybe_encode(
                list_arr,
                &mut ext,
                crate::repdef::RepDefBuilder::default(),
                0,
                4,
            )
            .unwrap();
        let mut file_bytes = Vec::new();
        let mut page_infos = Vec::new();
        for task in tasks {
            let page = task.await.unwrap();
            let mut offsets = Vec::new();
            for buf in page.data {
                let pos = file_bytes.len() as u64;
                let len = buf.len() as u64;
                file_bytes.extend_from_slice(&buf);
                offsets.push((pos, len));
            }
            page_infos.push(super::PageInfo {
                num_rows: page.num_rows,
                priority: page.row_number,
                encoding: page.description,
                buffer_offsets_and_sizes: Arc::from(offsets),
            });
        }
        let column_infos = vec![Arc::new(super::ColumnInfo {
            index: 0,
            page_infos: Arc::from(page_infos),
            buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
            encoding: crate::format::pb::ColumnEncoding {
                column_encoding: Some(crate::format::pb::column_encoding::ColumnEncoding::Values(
                    (),
                )),
            },
        })];
        let io: Arc<dyn crate::EncodingsIo> =
            Arc::new(crate::BufferScheduler::new(bytes::Bytes::from(file_bytes)));

        let weak_sentinel;
        {
            let cache = Arc::new(LanceCache::with_capacity(1024 * 1024));
            let sentinel = Arc::new(SentinelVal);
            weak_sentinel = Arc::downgrade(&sentinel);
            cache.insert_with_key(&SentinelKey, sentinel).await;
            let _ = cache.size().await;
            let pool = super::PageSchedulerPool::new(cache);
            let cfg_len = super::DecoderConfig {
                list_structure: Arc::new(std::collections::BTreeMap::from([(
                    lance_schema.fields[0].id,
                    super::ListReadMode::Length,
                )])),
                ..Default::default()
            };
            let cfg_non_empty = super::DecoderConfig {
                list_structure: Arc::new(std::collections::BTreeMap::from([(
                    lance_schema.fields[0].id,
                    super::ListReadMode::NonEmpty,
                )])),
                ..Default::default()
            };
            let sched_len = super::ReusableStructuralScheduler::try_new(
                &lance_schema,
                &[0],
                &column_infos,
                &cfg_len,
                &pool,
            )
            .unwrap();
            let sched_non_empty = super::ReusableStructuralScheduler::try_new(
                &lance_schema,
                &[0],
                &column_infos,
                &cfg_non_empty,
                &pool,
            )
            .unwrap();
            for sched in [&sched_len, &sched_non_empty, &sched_len, &sched_non_empty] {
                let batches: Vec<RecordBatch> = sched
                    .schedule_and_decode_direct(
                        super::RequestedRows::Ranges(vec![0..4]),
                        super::FilterExpression::no_filter(),
                        16,
                        None,
                        io.clone(),
                    )
                    .await
                    .unwrap()
                    .try_collect()
                    .await
                    .unwrap();
                assert_eq!(batches[0].num_rows(), 4);
            }
            assert_eq!(
                pool.page_init_count(),
                2,
                "alternating Length and NonEmpty reads must not evict each other's pooled page schedulers"
            );
            assert!(pool.live_page_count() >= 2);
        }
        assert!(
            weak_sentinel.upgrade().is_none(),
            "caching a list_structure page scheduler must not create a strong Arc<LanceCache> cycle"
        );
    }

    #[tokio::test]
    async fn test_cross_projection_reuses_page_schedulers_without_rebuilding() {
        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use futures::TryStreamExt;
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        let arrow_schema = Arc::new(ArrowSchema::new(vec![
            ArrowField::new("a", DataType::Int32, false),
            ArrowField::new("b", DataType::Int32, false),
        ]));
        let full_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
        let proj_a = full_schema.project(&["a"]).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let opts = EncodingOptions {
            cache_bytes_per_column: 0,
            max_page_bytes: 1024,
            keep_original_array: false,
            buffer_alignment: 64,
        };
        let mut col_idx = ColumnIndexSequence::default();
        let mut file_bytes = Vec::new();
        let mut column_infos = Vec::new();
        for col in 0..2u32 {
            let mut enc = create_test_field_encoder(
                strategy.as_ref(),
                &full_schema.fields[col as usize],
                &mut col_idx,
                &opts,
            )
            .unwrap();
            let mut ext = OutOfLineBuffers::new(0, 64);
            let arr = Arc::new(Int32Array::from_iter_values(
                (0..128).map(|i| i + col as i32 * 1000),
            ));
            enc.prepare_for_flush();
            let tasks = enc
                .maybe_encode(
                    arr,
                    &mut ext,
                    crate::repdef::RepDefBuilder::default(),
                    0,
                    128,
                )
                .unwrap();
            let mut page_infos = Vec::new();
            for task in tasks {
                let page = task.await.unwrap();
                let mut offsets = Vec::new();
                for buf in page.data {
                    let pos = file_bytes.len() as u64;
                    let len = buf.len() as u64;
                    file_bytes.extend_from_slice(&buf);
                    offsets.push((pos, len));
                }
                page_infos.push(super::PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(offsets),
                });
            }
            column_infos.push(Arc::new(super::ColumnInfo {
                index: col,
                page_infos: Arc::from(page_infos),
                buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
                encoding: crate::format::pb::ColumnEncoding {
                    column_encoding: Some(
                        crate::format::pb::column_encoding::ColumnEncoding::Values(()),
                    ),
                },
            }));
        }
        let io: Arc<dyn crate::EncodingsIo> =
            Arc::new(crate::BufferScheduler::new(bytes::Bytes::from(file_bytes)));
        let pool = super::PageSchedulerPool::new(Arc::new(LanceCache::with_capacity(1024 * 1024)));

        let sched_full = super::ReusableStructuralScheduler::try_new(
            &full_schema,
            &[0, 1],
            &column_infos,
            &super::DecoderConfig::default(),
            &pool,
        )
        .unwrap();
        let _full_batches: Vec<RecordBatch> = sched_full
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        let inits_after_full = pool.page_init_count();
        assert_eq!(inits_after_full, 2);

        // A second projection sharing column "a" must reuse the existing
        // initialized page scheduler without building any new page schedulers.
        let sched_a = super::ReusableStructuralScheduler::try_new(
            &proj_a,
            &[0],
            &column_infos,
            &super::DecoderConfig::default(),
            &pool,
        )
        .unwrap();
        let batches_a: Vec<RecordBatch> = sched_a
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![5..6]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io,
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_eq!(
            batches_a[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .value(0),
            5
        );
        assert_eq!(
            pool.page_init_count(),
            inits_after_full,
            "overlapping projection should reuse initialized page schedulers without rebuilding"
        );
    }

    #[rstest::rstest]
    #[case::constant_large_binary(true, false)]
    #[case::fullzip_cached_rep_index(false, true)]
    #[tokio::test]
    async fn test_page_scheduler_pool_single_counts_cached_page_data_and_releases_on_eviction(
        #[case] is_constant_binary: bool,
        #[case] cache_rep_index: bool,
    ) {
        #[derive(Debug)]
        struct CountingBufferIo {
            inner: crate::BufferScheduler,
            requests: AtomicUsize,
            ranges: AtomicUsize,
        }

        impl CountingBufferIo {
            fn new(bytes: Bytes) -> Self {
                Self {
                    inner: crate::BufferScheduler::new(bytes),
                    requests: AtomicUsize::new(0),
                    ranges: AtomicUsize::new(0),
                }
            }

            fn reset(&self) {
                self.requests.store(0, std::sync::atomic::Ordering::SeqCst);
                self.ranges.store(0, std::sync::atomic::Ordering::SeqCst);
            }

            fn request_count(&self) -> usize {
                self.requests.load(std::sync::atomic::Ordering::SeqCst)
            }

            fn range_count(&self) -> usize {
                self.ranges.load(std::sync::atomic::Ordering::SeqCst)
            }
        }

        impl crate::EncodingsIo for CountingBufferIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                self.requests
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                self.ranges
                    .fetch_add(ranges.len(), std::sync::atomic::Ordering::SeqCst);
                self.inner.submit_request(ranges, priority)
            }
        }

        const PAYLOAD_BYTES: usize = 256 * 1024;
        let constant_payload = vec![0x5A_u8; PAYLOAD_BYTES];

        let (arrow_schema, batch, expected_row0, expected_min_data_bytes, max_single_counted_bytes) =
            if is_constant_binary {
                let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "bin",
                    DataType::LargeBinary,
                    false,
                )]));
                let arr = LargeBinaryArray::from_iter_values(std::iter::once(
                    constant_payload.as_slice(),
                ));
                let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(arr)]).unwrap();
                // 256 KiB payload: single-counted (~256 KiB + small scheduler/key overhead)
                // must stay well below the old 2x double-counted weight (> 512 KiB).
                (
                    schema,
                    batch,
                    constant_payload.clone(),
                    PAYLOAD_BYTES,
                    PAYLOAD_BYTES + 32 * 1024,
                )
            } else {
                // Variable-width values with many rows -> FullZip rep-index buffer
                // (4 bytes * (rows + 1) ~= 64 KiB) cached under PageDataCacheKey.
                let schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                    "bin",
                    DataType::LargeBinary,
                    false,
                )]));
                let rows = 16 * 1024usize;
                let values: Vec<Vec<u8>> = (0..rows)
                    .map(|i| {
                        let mut v = vec![(i % 251) as u8; 512];
                        v[0] = (i & 0xFF) as u8;
                        v
                    })
                    .collect();
                let expected_row0 = values[0].clone();
                let arr = LargeBinaryArray::from_iter_values(values.iter().map(|v| v.as_slice()));
                let batch = RecordBatch::try_new(schema.clone(), vec![Arc::new(arr)]).unwrap();
                let rep_bytes = (rows + 1) * 4;
                (
                    schema,
                    batch,
                    expected_row0,
                    rep_bytes,
                    rep_bytes * 2 - 8 * 1024,
                )
            };

        let lance_schema = Schema::try_from(arrow_schema.as_ref()).unwrap();
        let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
        let opts = EncodingOptions {
            cache_bytes_per_column: 32 * 1024 * 1024,
            max_page_bytes: 32 * 1024 * 1024,
            keep_original_array: true,
            buffer_alignment: 64,
        };
        let mut column_index = ColumnIndexSequence::default();
        let mut encoder = create_test_field_encoder(
            strategy.as_ref(),
            &lance_schema.fields[0],
            &mut column_index,
            &opts,
        )
        .unwrap();
        let mut file_bytes = Vec::new();
        let mut out_of_line = OutOfLineBuffers::new(0, 64);
        encoder.prepare_for_flush();
        let mut tasks = encoder
            .maybe_encode(
                batch.column(0).clone(),
                &mut out_of_line,
                crate::repdef::RepDefBuilder::default(),
                0,
                batch.num_rows() as u64,
            )
            .unwrap();
        tasks.extend(encoder.flush(&mut out_of_line).unwrap());
        let mut page_infos = Vec::new();
        for task in tasks {
            let encoded = task.await.unwrap();
            let mut offsets = Vec::new();
            for buf in encoded.data {
                let pos = file_bytes.len() as u64;
                let len = buf.len() as u64;
                file_bytes.extend_from_slice(&buf);
                offsets.push((pos, len));
            }
            page_infos.push(super::PageInfo {
                num_rows: encoded.num_rows,
                priority: encoded.row_number,
                encoding: encoded.description,
                buffer_offsets_and_sizes: Arc::from(offsets),
            });
        }
        assert_eq!(page_infos.len(), 1);
        if is_constant_binary {
            assert!(
                matches!(
                    page_infos[0].encoding.as_structural().layout,
                    Some(Layout::ConstantLayout(_))
                ),
                "expected ConstantLayout for constant binary case, got {:?}",
                page_infos[0].encoding
            );
        } else {
            assert!(
                matches!(
                    page_infos[0].encoding.as_structural().layout,
                    Some(Layout::FullZipLayout(_))
                ),
                "expected FullZipLayout for cached rep-index case, got {:?}",
                page_infos[0].encoding
            );
        }
        let column_infos = vec![Arc::new(super::ColumnInfo {
            index: 0,
            page_infos: Arc::from(page_infos),
            buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
            encoding: crate::format::pb::ColumnEncoding {
                column_encoding: Some(crate::format::pb::column_encoding::ColumnEncoding::Values(
                    (),
                )),
            },
        })];
        let counting_io = Arc::new(CountingBufferIo::new(Bytes::from(file_bytes)));
        let io: Arc<dyn crate::EncodingsIo> = counting_io.clone();

        let decoder_config = super::DecoderConfig {
            cache_repetition_index: cache_rep_index,
            ..Default::default()
        };

        let assert_row0 = |batches: &[RecordBatch]| {
            assert_eq!(batches.len(), 1);
            assert_eq!(batches[0].num_rows(), 1);
            assert_eq!(
                batches[0]
                    .column(0)
                    .as_any()
                    .downcast_ref::<LargeBinaryArray>()
                    .unwrap()
                    .value(0),
                expected_row0.as_slice()
            );
        };

        // 1) Bounded QuickCache (matching Session.metadata_cache): CachedPageData
        //    must be weighted once (not 2x).
        let cache = Arc::new(LanceCache::with_backend(Arc::new(
            QuickCacheBackend::with_capacity(4 * 1024 * 1024),
        )));
        let pool = super::PageSchedulerPool::new_with_file_scoped_cache(cache.clone());
        let sched = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &decoder_config,
            &pool,
        )
        .unwrap();
        let batches: Vec<RecordBatch> = sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_row0(&batches);
        assert_eq!(pool.live_page_count(), 1);

        let weighted_bytes = cache.size_bytes().await;
        assert!(
            weighted_bytes >= expected_min_data_bytes,
            "expected cached page data >= {expected_min_data_bytes} B, got {weighted_bytes} B"
        );
        assert!(
            weighted_bytes <= max_single_counted_bytes,
            "CachedPageData must be counted once, not 2x (got {weighted_bytes} B, max {max_single_counted_bytes} B)"
        );

        // 2) Warm repeat read reuses the initialized page scheduler without
        //    re-initializing and uses cached page state (0 I/O for Constant,
        //    only the value slice—no rep-index read—for FullZip).
        let inits_before_warm = pool.page_init_count();
        counting_io.reset();
        let warm_batches: Vec<RecordBatch> = sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_row0(&warm_batches);
        assert_eq!(pool.page_init_count(), inits_before_warm);
        if is_constant_binary {
            assert_eq!(counting_io.request_count(), 0);
        } else {
            assert_eq!(
                (counting_io.request_count(), counting_io.range_count()),
                (1, 1),
                "warm FullZip read must fetch only the value range using cached rep-index"
            );
        }

        // 2b) A reopened pool sharing the same file cache rebuilds only the
        //     lightweight scheduler shell and hits PageDataCacheKey with zero
        //     metadata I/O while keeping total cache weight single-counted.
        counting_io.reset();
        let reopened_pool = super::PageSchedulerPool::new_with_file_scoped_cache(cache.clone());
        let reopened_sched = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &decoder_config,
            &reopened_pool,
        )
        .unwrap();
        let reopened_batches: Vec<RecordBatch> = reopened_sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_row0(&reopened_batches);
        if is_constant_binary {
            assert_eq!(counting_io.request_count(), 0);
        } else {
            assert_eq!(
                (counting_io.request_count(), counting_io.range_count()),
                (1, 1),
                "reopened pool must reuse PageDataCacheKey rep-index without extra metadata I/O"
            );
        }
        assert!(
            cache.size_bytes().await <= max_single_counted_bytes,
            "reopened pool replacement must keep cache weight single-counted"
        );

        // 3) Evicting ONLY PageDataCacheKey while PooledPageSchedulerCacheKey
        //    remains resident must release the heavy CachedPageData immediately
        //    (zero strong-reference leak), and the next read must transparently reload.
        let page_data_key = PageDataCacheKey {
            column_index: 0,
            page_index: 0,
            view: PageCacheView::Native,
            target_data_type_tag: Arc::from(format!("{:?}", DataType::LargeBinary)),
        };
        cache.invalidate_with_key(&page_data_key).await;
        assert_eq!(
            cache.size().await,
            1,
            "PooledPageSchedulerCacheKey must still remain in cache after PageDataCacheKey eviction"
        );
        assert!(
            cache.size_bytes().await < 8 * 1024,
            "remaining PooledPageSchedulerCacheKey must hold only lightweight shell weight, got {} B",
            cache.size_bytes().await
        );
        assert_eq!(
            reopened_pool.live_page_count(),
            0,
            "evicting PageDataCacheKey must drop the page's weak CachedPageData immediately"
        );
        let inits_before_reload = reopened_pool.page_init_count();
        let reloaded_batches: Vec<RecordBatch> = reopened_sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io.clone(),
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_row0(&reloaded_batches);
        assert_eq!(reopened_pool.page_init_count(), inits_before_reload + 1);

        // 4) Disabled cache (no_cache) succeeds via PinnedPages and retains nothing afterward.
        let no_cache_pool = super::PageSchedulerPool::new(Arc::new(LanceCache::no_cache()));
        let no_cache_sched = super::ReusableStructuralScheduler::try_new(
            &lance_schema,
            &[0],
            &column_infos,
            &decoder_config,
            &no_cache_pool,
        )
        .unwrap();
        let uncached_batches: Vec<RecordBatch> = no_cache_sched
            .schedule_and_decode_direct(
                super::RequestedRows::Ranges(vec![0..1]),
                super::FilterExpression::no_filter(),
                16,
                None,
                io,
            )
            .await
            .unwrap()
            .try_collect()
            .await
            .unwrap();
        assert_row0(&uncached_batches);
        assert_eq!(no_cache_pool.live_page_count(), 0);
    }

    #[test]
    fn test_module_schedule_and_decode_blocking_enters_runtime_on_plain_thread() {
        use arrow_array::Int32Array;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (lance_schema, column_infos, file_bytes) = rt.block_on(async {
            let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "x",
                DataType::Int32,
                false,
            )]));
            let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
            let strategy = test_encoding_strategy(TestEncoding::StructuralU32);
            let opts = EncodingOptions {
                cache_bytes_per_column: 0,
                max_page_bytes: 1024,
                keep_original_array: false,
                buffer_alignment: 64,
            };
            let mut col_idx = ColumnIndexSequence::default();
            let mut enc = create_test_field_encoder(
                strategy.as_ref(),
                &lance_schema.fields[0],
                &mut col_idx,
                &opts,
            )
            .unwrap();
            let mut ext = OutOfLineBuffers::new(0, 64);
            let arr = Arc::new(Int32Array::from_iter_values(10..74));
            enc.prepare_for_flush();
            let tasks = enc
                .maybe_encode(
                    arr,
                    &mut ext,
                    crate::repdef::RepDefBuilder::default(),
                    0,
                    64,
                )
                .unwrap();
            let mut file_bytes = Vec::new();
            let mut page_infos = Vec::new();
            for task in tasks {
                let page = task.await.unwrap();
                let mut offsets = Vec::new();
                for buf in page.data {
                    let pos = file_bytes.len() as u64;
                    let len = buf.len() as u64;
                    file_bytes.extend_from_slice(&buf);
                    offsets.push((pos, len));
                }
                page_infos.push(super::PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(offsets),
                });
            }
            let column_infos = vec![Arc::new(super::ColumnInfo {
                index: 0,
                page_infos: Arc::from(page_infos),
                buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
                encoding: crate::format::pb::ColumnEncoding {
                    column_encoding: Some(
                        crate::format::pb::column_encoding::ColumnEncoding::Values(()),
                    ),
                },
            })];
            (lance_schema, column_infos, bytes::Bytes::from(file_bytes))
        });

        #[derive(Debug)]
        struct SpawningSyncIo {
            data: bytes::Bytes,
        }

        impl crate::EncodingsIo for SpawningSyncIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<bytes::Bytes>>> {
                let data = self.data.clone();
                let handle = tokio::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    Ok(ranges
                        .into_iter()
                        .map(|r| data.slice(r.start as usize..r.end as usize))
                        .collect())
                });
                async move { handle.await.unwrap() }.boxed()
            }

            fn submit_request_or_sync(
                &self,
                ranges: Vec<Range<u64>>,
                priority: u64,
            ) -> crate::SubmittedIoRequest {
                crate::SubmittedIoRequest::Pending(self.submit_request(ranges, priority))
            }
        }

        // Run on a plain OS thread with no ambient Tokio runtime.
        std::thread::spawn(move || {
            let io: Arc<dyn crate::EncodingsIo> = Arc::new(SpawningSyncIo { data: file_bytes });
            let config = super::SchedulerDecoderConfig {
                batch_size: 16,
                cache: Arc::new(LanceCache::no_cache()),
                decoder_plugins: Arc::new(super::DecoderPlugins::default()),
                io,
                decoder_config: super::DecoderConfig::default(),
                batch_size_bytes: None,
            };
            let batches: Vec<RecordBatch> = super::schedule_and_decode_blocking(
                column_infos,
                super::RequestedRows::Ranges(vec![3..5]),
                super::FilterExpression::no_filter(),
                vec![0],
                Arc::new(lance_schema),
                config,
            )
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
            let vals = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            assert_eq!(vals.values(), &[13, 14]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_v2_0_list_schedule_and_decode_blocking_on_plain_thread() {
        use arrow_array::{Int32Array, ListArray};
        use arrow_buffer::OffsetBuffer;
        use arrow_schema::{DataType, Field as ArrowField, Schema as ArrowSchema};
        use lance_core::cache::LanceCache;
        use lance_core::datatypes::Schema as LanceSchema;

        use crate::encoder::{ColumnIndexSequence, EncodingOptions, OutOfLineBuffers};
        use crate::testing::{TestEncoding, create_test_field_encoder, test_encoding_strategy};

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let (lance_schema, column_infos, file_bytes) = rt.block_on(async {
            let item_field = Arc::new(ArrowField::new("item", DataType::Int32, true));
            let arrow_schema = Arc::new(ArrowSchema::new(vec![ArrowField::new(
                "nums",
                DataType::List(item_field.clone()),
                true,
            )]));
            let lance_schema = LanceSchema::try_from(arrow_schema.as_ref()).unwrap();
            let strategy = test_encoding_strategy(TestEncoding::Array);
            let opts = EncodingOptions {
                cache_bytes_per_column: 0,
                max_page_bytes: 1024,
                keep_original_array: false,
                buffer_alignment: 64,
            };
            let mut col_idx = ColumnIndexSequence::default();
            let mut enc = create_test_field_encoder(
                strategy.as_ref(),
                &lance_schema.fields[0],
                &mut col_idx,
                &opts,
            )
            .unwrap();
            let mut ext = OutOfLineBuffers::new(0, 64);
            let list_arr = Arc::new(
                ListArray::try_new(
                    item_field,
                    OffsetBuffer::new(vec![0i32, 2, 5, 5, 8].into()),
                    Arc::new(Int32Array::from_iter_values(10..18)),
                    None,
                )
                .unwrap(),
            );
            enc.prepare_for_flush();
            let tasks = enc
                .maybe_encode(
                    list_arr,
                    &mut ext,
                    crate::repdef::RepDefBuilder::default(),
                    0,
                    4,
                )
                .unwrap();
            let mut file_bytes = Vec::new();
            let mut pages_by_col: Vec<Vec<super::PageInfo>> = vec![Vec::new(), Vec::new()];
            for task in tasks {
                let page = task.await.unwrap();
                let mut offsets = Vec::new();
                for buf in page.data {
                    let pos = file_bytes.len() as u64;
                    let len = buf.len() as u64;
                    file_bytes.extend_from_slice(&buf);
                    offsets.push((pos, len));
                }
                pages_by_col[page.column_idx as usize].push(super::PageInfo {
                    num_rows: page.num_rows,
                    priority: page.row_number,
                    encoding: page.description,
                    buffer_offsets_and_sizes: Arc::from(offsets),
                });
            }
            let column_infos: Vec<Arc<super::ColumnInfo>> = pages_by_col
                .into_iter()
                .enumerate()
                .map(|(index, page_infos)| {
                    Arc::new(super::ColumnInfo {
                        index: index as u32,
                        page_infos: Arc::from(page_infos),
                        buffer_offsets_and_sizes: Arc::from(Vec::<(u64, u64)>::new()),
                        encoding: crate::format::pb::ColumnEncoding {
                            column_encoding: Some(
                                crate::format::pb::column_encoding::ColumnEncoding::Values(()),
                            ),
                        },
                    })
                })
                .collect();
            (lance_schema, column_infos, bytes::Bytes::from(file_bytes))
        });

        // Blocking read of a 2.0 list column on a plain OS thread must drive
        // indirect list tasks on WAITER_RT without hanging.
        std::thread::spawn(move || {
            let io: Arc<dyn crate::EncodingsIo> = Arc::new(crate::BufferScheduler::new(file_bytes));
            let config = super::SchedulerDecoderConfig {
                batch_size: 16,
                cache: Arc::new(LanceCache::no_cache()),
                decoder_plugins: Arc::new(super::DecoderPlugins::default()),
                io,
                decoder_config: super::DecoderConfig::default(),
                batch_size_bytes: None,
            };
            let batches: Vec<RecordBatch> = super::schedule_and_decode_blocking(
                column_infos,
                super::RequestedRows::Ranges(vec![0..4]),
                super::FilterExpression::no_filter(),
                vec![0, 1],
                Arc::new(lance_schema),
                config,
            )
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
            assert_eq!(batches[0].num_rows(), 4);
            let list = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<ListArray>()
                .unwrap();
            assert_eq!(list.value_length(0), 2);
            assert_eq!(list.value_length(1), 3);
            assert_eq!(list.value_length(2), 0);
            assert_eq!(list.value_length(3), 3);
        })
        .join()
        .unwrap();
    }

    #[tokio::test]
    async fn test_structural_schedule_opts_in_burst_coalescing_only_for_data_reads() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct TrackingBurstIo {
            burst_enabled: bool,
            saw_baseline_read: Arc<AtomicBool>,
            saw_burst_read: Arc<AtomicBool>,
        }

        impl crate::EncodingsIo for TrackingBurstIo {
            fn submit_request(
                &self,
                ranges: Vec<Range<u64>>,
                _priority: u64,
            ) -> BoxFuture<'static, Result<Vec<Bytes>>> {
                if self.burst_enabled {
                    self.saw_burst_read.store(true, Ordering::SeqCst);
                } else {
                    self.saw_baseline_read.store(true, Ordering::SeqCst);
                }
                let out = ranges
                    .into_iter()
                    .map(|r| Bytes::from(vec![0u8; (r.end - r.start) as usize]))
                    .collect();
                std::future::ready(Ok(out)).boxed()
            }

            fn with_cloud_burst_coalescing(&self) -> Option<Arc<dyn crate::EncodingsIo>> {
                Some(Arc::new(Self {
                    burst_enabled: true,
                    saw_baseline_read: self.saw_baseline_read.clone(),
                    saw_burst_read: self.saw_burst_read.clone(),
                }))
            }
        }

        #[derive(Debug)]
        struct RecordingFieldScheduler;

        struct RecordingJob<'a> {
            _marker: std::marker::PhantomData<&'a ()>,
            pending: Option<BoxFuture<'static, Result<Vec<Bytes>>>>,
        }

        impl std::fmt::Debug for RecordingJob<'_> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct("RecordingJob").finish()
            }
        }

        impl super::StructuralSchedulingJob for RecordingJob<'_> {
            fn schedule_next(
                &mut self,
                context: &mut super::SchedulerContext,
            ) -> Result<Vec<super::ScheduledScanLine>> {
                if self.pending.is_some() {
                    return Ok(Vec::new());
                }
                self.pending = Some(context.io().submit_request(vec![0..16], 0));
                Ok(Vec::new())
            }
        }

        impl super::StructuralFieldScheduler for RecordingFieldScheduler {
            fn initialize<'a>(
                &'a mut self,
                _requested_ranges: Option<&'a [Range<u64>]>,
                _filter: &'a super::FilterExpression,
                context: &'a super::SchedulerContext,
            ) -> BoxFuture<'a, Result<()>> {
                async move {
                    let fut = context.io().submit_request(vec![0..16], 0);
                    context.flush_io();
                    let _ = fut.await?;
                    Ok(())
                }
                .boxed()
            }

            fn schedule_ranges<'a>(
                &'a self,
                _ranges: &[Range<u64>],
                _filter: &super::FilterExpression,
            ) -> Result<Box<dyn super::StructuralSchedulingJob + 'a>> {
                Ok(Box::new(RecordingJob {
                    _marker: std::marker::PhantomData,
                    pending: None,
                }))
            }
        }

        let saw_baseline_read = Arc::new(AtomicBool::new(false));
        let saw_burst_read = Arc::new(AtomicBool::new(false));
        let io: Arc<dyn crate::EncodingsIo> = Arc::new(TrackingBurstIo {
            burst_enabled: false,
            saw_baseline_read: saw_baseline_read.clone(),
            saw_burst_read: saw_burst_read.clone(),
        });
        let cache = Arc::new(LanceCache::no_cache());

        // Initialization path uses plain baseline I/O (never enables burst coalescing).
        let mut scheduler = RecordingFieldScheduler;
        let init_ctx = super::SchedulerContext::new(io.clone(), cache.clone());
        scheduler
            .initialize(None, &super::FilterExpression::no_filter(), &init_ctx)
            .await
            .unwrap();
        assert!(saw_baseline_read.load(Ordering::SeqCst));
        assert!(!saw_burst_read.load(Ordering::SeqCst));

        // Data scheduling via schedule_structural_ranges opts in to burst coalescing.
        super::schedule_structural_ranges(
            &scheduler,
            &[0..1],
            &super::FilterExpression::no_filter(),
            io,
            cache,
            |_| true,
        );
        assert!(saw_burst_read.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_v20_batch_decode_stream_soft_byte_target_and_mixed_unknown_pages() {
        use arrow_array::{Array, LargeStringArray, StringArray};
        use std::sync::atomic::{AtomicU64, Ordering};

        #[derive(Debug)]
        struct AnyArrayPage {
            array: ArrayRef,
            rows_drained: u64,
        }
        impl super::LogicalPageDecoder for AnyArrayPage {
            fn wait_for_loaded(&mut self, _loaded_need: u64) -> BoxFuture<'_, Result<()>> {
                futures::future::ready(Ok(())).boxed()
            }
            fn rows_loaded(&self) -> u64 {
                self.array.len() as u64
            }
            fn num_rows(&self) -> u64 {
                self.array.len() as u64
            }
            fn rows_drained(&self) -> u64 {
                self.rows_drained
            }
            fn drain(&mut self, num_rows: u64) -> Result<super::NextDecodeTask> {
                let slice = self
                    .array
                    .slice(self.rows_drained as usize, num_rows as usize);
                self.rows_drained += num_rows;
                Ok(super::NextDecodeTask {
                    task: Box::new(StaticArrayDecodeTask(slice)),
                    num_rows,
                })
            }
            fn data_type(&self) -> &DataType {
                self.array.data_type()
            }
        }

        // Unknown-width page decoder simulating an encoding whose `variable_width_bytes`
        // returns None (so `max_rows_to_drain` returns `bytes == byte_budget` when
        // `byte_budget >= I32_OFFSET_BYTE_BUDGET` and `0` otherwise).
        #[derive(Debug)]
        struct UnknownWidthStringPage {
            array: Arc<StringArray>,
            rows_drained: u64,
            max_wait_need: Arc<AtomicU64>,
        }

        impl super::LogicalPageDecoder for UnknownWidthStringPage {
            fn wait_for_loaded(&mut self, loaded_need: u64) -> BoxFuture<'_, Result<()>> {
                self.max_wait_need.fetch_max(loaded_need, Ordering::SeqCst);
                futures::future::ready(Ok(())).boxed()
            }
            fn rows_loaded(&self) -> u64 {
                self.array.len() as u64
            }
            fn num_rows(&self) -> u64 {
                self.array.len() as u64
            }
            fn rows_drained(&self) -> u64 {
                self.rows_drained
            }
            fn drain(&mut self, num_rows: u64) -> Result<super::NextDecodeTask> {
                let slice = self
                    .array
                    .slice(self.rows_drained as usize, num_rows as usize);
                self.rows_drained += num_rows;
                Ok(super::NextDecodeTask {
                    task: Box::new(StaticArrayDecodeTask(Arc::new(slice))),
                    num_rows,
                })
            }
            fn max_rows_to_drain(
                &self,
                num_rows: u64,
                byte_budget: u64,
            ) -> Result<super::DrainLimit> {
                if byte_budget >= super::I32_OFFSET_BYTE_BUDGET {
                    Ok(super::DrainLimit {
                        rows: num_rows,
                        bytes: byte_budget,
                        dictionary_rows: None,
                    })
                } else {
                    Ok(super::DrainLimit {
                        rows: 0,
                        bytes: 0,
                        dictionary_rows: None,
                    })
                }
            }
            fn data_type(&self) -> &DataType {
                &DataType::Utf8
            }
        }

        #[derive(Debug)]
        struct KnownWidthStringPage {
            array: Arc<StringArray>,
            rows_drained: u64,
        }

        impl super::LogicalPageDecoder for KnownWidthStringPage {
            fn wait_for_loaded(&mut self, _loaded_need: u64) -> BoxFuture<'_, Result<()>> {
                futures::future::ready(Ok(())).boxed()
            }
            fn rows_loaded(&self) -> u64 {
                self.array.len() as u64
            }
            fn num_rows(&self) -> u64 {
                self.array.len() as u64
            }
            fn rows_drained(&self) -> u64 {
                self.rows_drained
            }
            fn drain(&mut self, num_rows: u64) -> Result<super::NextDecodeTask> {
                let slice = self
                    .array
                    .slice(self.rows_drained as usize, num_rows as usize);
                self.rows_drained += num_rows;
                Ok(super::NextDecodeTask {
                    task: Box::new(StaticArrayDecodeTask(Arc::new(slice))),
                    num_rows,
                })
            }
            fn max_rows_to_drain(
                &self,
                num_rows: u64,
                byte_budget: u64,
            ) -> Result<super::DrainLimit> {
                let offsets = self.array.value_offsets();
                let start = offsets[self.rows_drained as usize] as u64;
                let end = offsets[(self.rows_drained + num_rows) as usize] as u64;
                let bytes = end - start;
                if bytes <= byte_budget {
                    Ok(super::DrainLimit {
                        rows: num_rows,
                        bytes,
                        dictionary_rows: None,
                    })
                } else {
                    let mut fits = 0u64;
                    for r in 1..=num_rows {
                        let b = offsets[(self.rows_drained + r) as usize] as u64 - start;
                        if b <= byte_budget {
                            fits = r;
                        } else {
                            break;
                        }
                    }
                    let fit_bytes = offsets[(self.rows_drained + fits) as usize] as u64 - start;
                    Ok(super::DrainLimit {
                        rows: fits,
                        bytes: fit_bytes,
                        dictionary_rows: None,
                    })
                }
            }
            fn data_type(&self) -> &DataType {
                &DataType::Utf8
            }
        }

        #[derive(Debug)]
        struct StaticArrayDecodeTask(ArrayRef);
        impl super::DecodeArrayTask for StaticArrayDecodeTask {
            fn decode(self: Box<Self>) -> Result<(ArrayRef, u64)> {
                Ok((self.0, 0))
            }
        }

        // 1) Mixed known (2 × 1.5 MiB on page 0) + unknown (1 row on page 1) under 2 MiB target:
        // known_byte_array_prefix_bytes must be strictly monotonic [1.5M, 3.0M, 3.0M], selecting 1 row!
        let fields = Fields::from(vec![ArrowField::new("s", DataType::Utf8, false)]);
        let mut root = SimpleStructDecoder::new(fields.clone(), 3);
        let big = "a".repeat(1536 * 1024);
        let page0 = KnownWidthStringPage {
            array: Arc::new(StringArray::from(vec![big.as_str(), big.as_str()])),
            rows_drained: 0,
        };
        let page1 = UnknownWidthStringPage {
            array: Arc::new(StringArray::from(vec!["tail"])),
            rows_drained: 0,
            max_wait_need: Arc::new(AtomicU64::new(0)),
        };
        root.accept_child(super::DecoderReady {
            decoder: Box::new(page0),
            path: VecDeque::from([0]),
        })
        .unwrap();
        root.accept_child(super::DecoderReady {
            decoder: Box::new(page1),
            path: VecDeque::from([0]),
        })
        .unwrap();
        assert_eq!(root.known_byte_array_prefix_bytes(1).unwrap(), 1536 * 1024);
        assert_eq!(root.known_byte_array_prefix_bytes(2).unwrap(), 3072 * 1024);
        assert_eq!(
            root.known_byte_array_prefix_bytes(3).unwrap(),
            3072 * 1024,
            "unknown page must not erase earlier known bytes"
        );
        assert_eq!(
            root.soft_byte_limit(3, 2 * 1024 * 1024).unwrap(),
            1,
            "binary search must drain 1 known 1.5 MiB row under 2 MiB target"
        );

        // 2) Wide unknown-size data: Arrow-batch feedback keeps batch 2's pre-load request
        // bounded (never reverts to 16384 rows, and never collapses to 1 row).
        let total_rows = 2000u64;
        let wide_val = "x".repeat(4096);
        let wide_arr = Arc::new(StringArray::from(vec![
            wide_val.as_str();
            total_rows as usize
        ]));
        let max_wait = Arc::new(AtomicU64::new(0));
        let (tx, rx) = unbounded_channel();
        tx.send(Ok(super::DecoderMessage {
            scheduled_so_far: total_rows,
            decoders: vec![super::MessageType::DecoderReady(super::DecoderReady {
                decoder: Box::new(UnknownWidthStringPage {
                    array: wide_arr,
                    rows_drained: 0,
                    max_wait_need: max_wait.clone(),
                }),
                path: VecDeque::from([0]),
            })],
        }))
        .unwrap();
        drop(tx);

        let root = SimpleStructDecoder::new(fields.clone(), total_rows);
        let mut stream = super::BatchDecodeStream::new_with_options(
            rx,
            16384,
            total_rows,
            root,
            true,
            None,
            Some(2 * 1024 * 1024),
        )
        .into_stream();
        let b1 = stream.next().await.unwrap().task.await.unwrap();
        assert_eq!(
            b1.num_rows(),
            128,
            "initial variable-width probe caps at 128 rows"
        );
        let b2 = stream.next().await.unwrap().task.await.unwrap();
        // ~2 MiB / 4096 B ~= 508..512 rows — bounded (<< 16384) and no 1-row collapse!
        assert!(
            b2.num_rows() >= 256 && b2.num_rows() <= 600,
            "batch 2 should use Arrow-batch feedback (~512 rows), got {}",
            b2.num_rows()
        );
        assert!(
            max_wait.load(Ordering::SeqCst) < 1000,
            "pre-load wait must stay bounded, got {}",
            max_wait.load(Ordering::SeqCst)
        );

        // 3) Cross-page Utf8, oversized singleton, LargeUtf8, multi-column Struct, and None mode.
        // Multi-column struct sums across children (2 columns × 1 MiB/row -> 2 MiB target = 1 row).
        let two_fields = Fields::from(vec![
            ArrowField::new("a", DataType::Utf8, false),
            ArrowField::new("b", DataType::Utf8, false),
        ]);
        let mut two_root = SimpleStructDecoder::new(two_fields, 4);
        let one_mib = "m".repeat(1024 * 1024);
        for col_idx in 0..2u32 {
            two_root
                .accept_child(super::DecoderReady {
                    decoder: Box::new(KnownWidthStringPage {
                        array: Arc::new(StringArray::from(vec![one_mib.as_str(); 4])),
                        rows_drained: 0,
                    }),
                    path: VecDeque::from([col_idx]),
                })
                .unwrap();
        }
        assert_eq!(two_root.soft_byte_limit(4, 2 * 1024 * 1024).unwrap(), 1);
        // Oversized singleton (3 MiB > 1 MiB target) still returns 1 row.
        assert_eq!(two_root.soft_byte_limit(4, 512 * 1024).unwrap(), 1);

        // LargeUtf8 bounded by Arrow-batch feedback, and `batch_size_bytes = None` preserves row batching.
        let large_fields = Fields::from(vec![ArrowField::new("ls", DataType::LargeUtf8, false)]);
        let large_arr = Arc::new(LargeStringArray::from(vec![wide_val.as_str(); 1000])) as ArrayRef;
        for (byte_target, expected_b1, expected_b2_max) in [
            (Some(2 * 1024 * 1024), 128usize, 600usize),
            (None, 400usize, 400usize),
        ] {
            let (tx, rx) = unbounded_channel();
            tx.send(Ok(super::DecoderMessage {
                scheduled_so_far: 1000,
                decoders: vec![super::MessageType::DecoderReady(super::DecoderReady {
                    decoder: Box::new(AnyArrayPage {
                        array: large_arr.clone(),
                        rows_drained: 0,
                    }),
                    path: VecDeque::from([0]),
                })],
            }))
            .unwrap();
            drop(tx);
            let root = SimpleStructDecoder::new(large_fields.clone(), 1000);
            let mut stream = super::BatchDecodeStream::new_with_options(
                rx,
                400,
                1000,
                root,
                true,
                None,
                byte_target,
            )
            .into_stream();
            let b1 = stream.next().await.unwrap().task.await.unwrap();
            let b2 = stream.next().await.unwrap().task.await.unwrap();
            assert_eq!(b1.num_rows(), expected_b1);
            assert!(b2.num_rows() <= expected_b2_max && b2.num_rows() > 1);
        }

        // 4) Buffered readahead with tiny Utf8 + large FixedSizeList<Float32, 4096> (16 KiB/row):
        // requesting task 2 BEFORE awaiting task 1 must still account for the 16 KiB/row vector
        // column and keep task 2 bounded to <= 128 rows (<= 2 MiB), never 16,384 rows (256 MiB).
        {
            use arrow_array::{FixedSizeListArray, Float32Array};
            let vec_dim = 4096i32;
            let num_rows = 512u64;
            let vec_field = Arc::new(ArrowField::new("item", DataType::Float32, false));
            let mixed_fields = Fields::from(vec![
                ArrowField::new("tag", DataType::Utf8, false),
                ArrowField::new(
                    "emb",
                    DataType::FixedSizeList(vec_field.clone(), vec_dim),
                    false,
                ),
            ]);
            let tiny_tags = Arc::new(StringArray::from(vec!["a"; num_rows as usize]));
            let flat_floats = Arc::new(Float32Array::from(vec![
                0.0f32;
                num_rows as usize
                    * vec_dim as usize
            ]));
            let emb_arr: ArrayRef = Arc::new(
                FixedSizeListArray::try_new(vec_field, vec_dim, flat_floats, None).unwrap(),
            );
            let (tx, rx) = unbounded_channel();
            tx.send(Ok(super::DecoderMessage {
                scheduled_so_far: num_rows,
                decoders: vec![
                    super::MessageType::DecoderReady(super::DecoderReady {
                        decoder: Box::new(KnownWidthStringPage {
                            array: tiny_tags,
                            rows_drained: 0,
                        }),
                        path: VecDeque::from([0]),
                    }),
                    super::MessageType::DecoderReady(super::DecoderReady {
                        decoder: Box::new(AnyArrayPage {
                            array: emb_arr,
                            rows_drained: 0,
                        }),
                        path: VecDeque::from([1]),
                    }),
                ],
            }))
            .unwrap();
            drop(tx);

            let root = SimpleStructDecoder::new(mixed_fields, num_rows);
            let mut stream = super::BatchDecodeStream::new_with_options(
                rx,
                16384,
                num_rows,
                root,
                true,
                None,
                Some(2 * 1024 * 1024),
            )
            .into_stream();
            // Request BOTH tasks before awaiting task 1 (simulating `buffered(batch_readahead)`).
            let t1 = stream.next().await.unwrap();
            let t2 = stream.next().await.unwrap();
            assert!(
                t1.num_rows <= 128 && t2.num_rows <= 128,
                "buffered task 2 must account for FixedSizeList<Float32, 4096> (~16 KiB/row) under 2 MiB target, got t1={} t2={}",
                t1.num_rows,
                t2.num_rows
            );
            let b1 = t1.task.await.unwrap();
            let b2 = t2.task.await.unwrap();
            assert_eq!(b1.num_rows(), t1.num_rows as usize);
            assert_eq!(b2.num_rows(), t2.num_rows as usize);
        }
    }

    #[test]
    fn struct_page_without_legacy_array_encoding_is_rejected() {
        let info = ColumnInfo {
            index: 3,
            page_infos: Arc::from([PageInfo {
                num_rows: 1,
                priority: 0,
                encoding: PageEncoding::Legacy(pb::ArrayEncoding {
                    array_encoding: None,
                }),
                buffer_offsets_and_sizes: Arc::new([]),
            }]),
            buffer_offsets_and_sizes: Arc::new([]),
            encoding: pb::ColumnEncoding {
                column_encoding: Some(pb::column_encoding::ColumnEncoding::Values(())),
            },
        };

        let error = CoreFieldDecoderStrategy::check_simple_struct(&info, "s").unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("missing a legacy array encoding"),
            "{error}"
        );

        // Without the inner oneof there is no packed struct either, but no panic.
        assert!(!CoreFieldDecoderStrategy::check_packed_struct(&info).unwrap());
    }

    #[test]
    fn blob_column_without_inner_encoding_is_rejected() {
        let mut info = root_column(1);
        info.encoding = pb::ColumnEncoding {
            column_encoding: None,
        };
        let error = CoreFieldDecoderStrategy::unwrap_blob(&info).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("missing a ColumnEncoding"),
            "{error}"
        );

        info.encoding = pb::ColumnEncoding {
            column_encoding: Some(pb::column_encoding::ColumnEncoding::Blob(Box::new(
                pb::Blob { inner: None },
            ))),
        };
        let error = CoreFieldDecoderStrategy::unwrap_blob(&info).unwrap_err();
        assert!(matches!(error, Error::InvalidInput { .. }), "{error}");
        assert!(
            error.to_string().contains("missing its inner encoding"),
            "{error}"
        );
    }
}
