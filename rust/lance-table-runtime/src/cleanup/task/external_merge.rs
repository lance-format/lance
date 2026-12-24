// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Join descriptor evidence and object listings by physical key. A listing supplies
//! the size, an expired descriptor verifies a young object, and retention wins
//! regardless of the order in which manifests and listings arrive.

use super::{CleanupFile, CleanupFileKind};
use chrono::{DateTime, Utc};
use futures::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use lance_core::{Error, Result};
use lance_io::storage::Path;
use lance_table::cleanup::file_verdict::Verdict;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, hash_map::DefaultHasher};
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, Write};
use std::path::PathBuf;
use tempfile::TempDir;

/// Per-dataset limits for the managed payload join.
///
/// ```
/// use lance_table_runtime::cleanup::PayloadMergeConfig;
/// let limits = PayloadMergeConfig { max_open_fds: 8, ..Default::default() };
/// ```
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct PayloadMergeConfig {
    /// Buffered key bytes before sorting a run (default 256 MiB).
    pub memory_budget_bytes: usize,
    /// Input and output files combined. At least three for a two-way merge.
    pub max_open_fds: usize,
    /// Cumulative bytes written across all passes (default 8 GiB).
    pub max_spill_bytes: u64,
    /// Number of hash partitions (default 64).
    pub partition_count: usize,
}

impl Default for PayloadMergeConfig {
    fn default() -> Self {
        Self {
            memory_budget_bytes: 256 << 20,
            max_open_fds: 64,
            max_spill_bytes: 8 << 30,
            partition_count: 64,
        }
    }
}

impl PayloadMergeConfig {
    pub(super) fn validate(self) -> Result<()> {
        if self.max_open_fds < 3 || self.partition_count == 0 || self.memory_budget_bytes == 0 {
            return Err(Error::invalid_input(format!(
                "payload merge needs positive memory and partitions and at least three file descriptors: {self:?}"
            )));
        }
        Ok(())
    }
}

pub(super) const LIVE: u8 = 1;
pub(super) const VERIFIED: u8 = 2;
pub(super) const LISTED: u8 = 4;
pub(super) const OLD: u8 = 8;
/// MemWAL protection keeps the object even if an expired manifest verifies it.
pub(super) const GUARDED: u8 = 16;
pub(super) const ALL_FLAGS: u8 = LIVE | VERIFIED | LISTED | OLD | GUARDED;

#[derive(Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(super) struct Entry {
    pub key: String,
    pub path: Path,
    pub flags: u8,
    pub size: u64,
}

impl Entry {
    pub(super) fn listed_flags(unverified: bool, maybe_in_progress: bool, guarded: bool) -> u8 {
        LISTED
            | if unverified { 0 } else { VERIFIED }
            | if maybe_in_progress { 0 } else { OLD }
            | if guarded { GUARDED } else { 0 }
    }

    fn combine(&mut self, other: &Self) {
        if other.flags & LISTED != 0 {
            self.path = other.path.clone();
        }
        self.flags |= other.flags;
        self.size = self.size.max(other.size);
    }

    pub(super) fn candidate(self) -> Option<CleanupFile> {
        if self.flags & LISTED == 0 || self.flags & GUARDED != 0 {
            return None;
        }
        let Verdict::Delete { unverified } = Verdict::decide(
            self.flags & LIVE != 0,
            self.flags & VERIFIED != 0,
            self.flags & OLD == 0,
        ) else {
            return None;
        };
        Some(CleanupFile {
            path: self.path,
            size_bytes: self.size,
            kind: CleanupFileKind::Data,
            unverified,
        })
    }

    fn read(reader: &mut BufReader<File>) -> Result<Option<Self>> {
        if reader.fill_buf()?.is_empty() {
            return Ok(None);
        }
        let mut header = [0; 17];
        reader.read_exact(&mut header)?;
        let len = u32::from_le_bytes(header[..4].try_into().unwrap());
        let key_len = u32::from_le_bytes(header[13..].try_into().unwrap());
        let path = Path::parse(read_string(reader, len)?)?;
        let key = read_string(reader, key_len)?;
        Ok(Some(Self {
            path,
            key,
            flags: header[4],
            size: u64::from_le_bytes(header[5..13].try_into().unwrap()),
        }))
    }
}

const MAX_PATH_BYTES: usize = 1024 * 1024;
fn read_string(reader: &mut impl Read, len: u32) -> Result<String> {
    if len as usize > MAX_PATH_BYTES {
        return Err(Error::internal(format!("invalid spill path length {len}")));
    }
    let mut bytes = vec![0; len as usize];
    reader.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|e| Error::internal(e.to_string()))
}

#[derive(Debug)]
struct Scratch(Option<TempDir>);
impl Scratch {
    fn path(&self) -> &std::path::Path {
        self.0.as_ref().unwrap().path()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let dir = self.0.take();
            runtime.spawn_blocking(move || drop(dir));
        }
    }
}

#[derive(Debug, Default)]
pub struct MergeStats {
    pub spill_bytes_written: u64,
    pub peak_open_fds: usize,
    pub partitions_spilled: usize,
}

// Staged descriptors are replayed in listing order. Close the append handle between
// flushes so compaction can use the full descriptor limit, even with a fan-in of two.
#[derive(Clone, Debug, Default)]
pub(super) struct DescriptorQueue {
    buffer: std::sync::Arc<Vec<(CleanupFile, Option<DateTime<Utc>>)>>,
    bytes: usize,
    disk: Option<std::sync::Arc<Scratch>>,
    records: usize,
    replay_budget: usize,
    #[cfg(test)]
    fds: std::sync::Arc<OpenFiles>,
}

const DESCRIPTOR_FLAG_UNVERIFIED: u8 = 0x01;
const DESCRIPTOR_FLAG_HAS_MODIFIED: u8 = 0x02;

impl DescriptorQueue {
    pub(super) async fn push(&mut self, file: CleanupFile, merge: &mut PayloadMerge) -> Result<()> {
        self.push_entry(file, None, merge).await
    }

    pub(super) async fn push_with_modified(
        &mut self,
        file: CleanupFile,
        last_modified: DateTime<Utc>,
        merge: &mut PayloadMerge,
    ) -> Result<()> {
        self.push_entry(file, Some(last_modified), merge).await
    }

    async fn push_entry(
        &mut self,
        file: CleanupFile,
        last_modified: Option<DateTime<Utc>>,
        merge: &mut PayloadMerge,
    ) -> Result<()> {
        self.bytes += size_of::<(CleanupFile, Option<DateTime<Utc>>)>() + file.path.as_ref().len();
        std::sync::Arc::make_mut(&mut self.buffer).push((file, last_modified));
        if self.bytes <= merge.config.memory_budget_bytes {
            return Ok(());
        }
        let batch = std::sync::Arc::unwrap_or_clone(std::mem::take(&mut self.buffer));
        self.records += batch.len();
        self.bytes = 0;
        for (file, modified) in &batch {
            let len = file.path.as_ref().len();
            if len > MAX_PATH_BYTES {
                return Err(Error::invalid_input("descriptor path exceeds 1 MiB"));
            }
            let ts_bytes = if modified.is_some() { 12 } else { 0 };
            merge.charge(13 + ts_bytes + len as u64)?;
        }
        self.replay_budget = merge.config.memory_budget_bytes;
        #[cfg(test)]
        let fds = {
            self.fds = merge.fds.clone();
            self.fds.clone()
        };
        let disk = self.disk.take();
        self.disk = Some(
            tokio::task::spawn_blocking(move || {
                let disk = match disk {
                    Some(path) => path,
                    None => std::sync::Arc::new(Scratch(Some(tempfile::tempdir()?))),
                };
                #[cfg(test)]
                let _writer = fds.open();
                let mut writer = BufWriter::new(
                    File::options()
                        .create(true)
                        .append(true)
                        .open(disk.path().join("descriptors"))?,
                );
                for (file, modified) in batch {
                    let path = file.path.as_ref().as_bytes();
                    let mut flags = 0u8;
                    if file.unverified {
                        flags |= DESCRIPTOR_FLAG_UNVERIFIED;
                    }
                    if modified.is_some() {
                        flags |= DESCRIPTOR_FLAG_HAS_MODIFIED;
                    }
                    writer.write_all(&(path.len() as u32).to_le_bytes())?;
                    writer.write_all(&[flags])?;
                    writer.write_all(&file.size_bytes.to_le_bytes())?;
                    if let Some(ts) = modified {
                        writer.write_all(&ts.timestamp().to_le_bytes())?;
                        writer.write_all(&ts.timestamp_subsec_nanos().to_le_bytes())?;
                    }
                    writer.write_all(path)?;
                }
                writer.flush()?;
                Ok::<_, Error>(disk)
            })
            .await??,
        );
        Ok(())
    }

    pub(super) fn stream(self) -> BoxStream<'static, Result<CleanupFile>> {
        self.stream_with_modified().map_ok(|(file, _)| file).boxed()
    }

    pub(super) fn stream_with_modified(
        self,
    ) -> BoxStream<'static, Result<(CleanupFile, Option<DateTime<Utc>>)>> {
        let disk = stream::try_unfold(
            (self.disk, 0u64, self.records),
            move |(disk, offset, remaining)| {
                #[cfg(test)]
                let fds = self.fds.clone();
                async move {
                    if remaining == 0 {
                        return Ok(None);
                    }
                    tokio::task::spawn_blocking(move || {
                        // No descriptor may remain open while the consumer compacts runs.
                        #[cfg(test)]
                        let _reader = fds.open();
                        let mut reader = BufReader::new(File::open(
                            disk.as_ref().unwrap().path().join("descriptors"),
                        )?);
                        reader.seek(std::io::SeekFrom::Start(offset))?;
                        let mut files = Vec::new();
                        let mut bytes = 0;
                        for _ in 0..remaining.min(1024) {
                            let mut header = [0; 13];
                            reader.read_exact(&mut header)?;
                            let len = u32::from_le_bytes(header[..4].try_into().unwrap());
                            let flags = header[4];
                            let modified = if flags & DESCRIPTOR_FLAG_HAS_MODIFIED != 0 {
                                let mut ts = [0; 12];
                                reader.read_exact(&mut ts)?;
                                let secs = i64::from_le_bytes(ts[..8].try_into().unwrap());
                                let nanos = u32::from_le_bytes(ts[8..].try_into().unwrap());
                                Some(DateTime::from_timestamp(secs, nanos).ok_or_else(|| {
                                    Error::internal("invalid spilled descriptor timestamp")
                                })?)
                            } else {
                                None
                            };
                            files.push(Ok((
                                CleanupFile {
                                    path: Path::parse(read_string(&mut reader, len)?)?,
                                    kind: CleanupFileKind::Data,
                                    unverified: flags & DESCRIPTOR_FLAG_UNVERIFIED != 0,
                                    size_bytes: u64::from_le_bytes(header[5..].try_into().unwrap()),
                                },
                                modified,
                            )));
                            bytes +=
                                size_of::<(CleanupFile, Option<DateTime<Utc>>)>() + len as usize;
                            if bytes >= self.replay_budget {
                                break;
                            }
                        }
                        let count = files.len();
                        Ok::<_, Error>(Some((
                            stream::iter(files),
                            (disk, reader.stream_position()?, remaining - count),
                        )))
                    })
                    .await?
                }
            },
        );
        disk.try_flatten()
            .chain(stream::iter(
                (0..self.buffer.len()).map(move |i| Ok(self.buffer[i].clone())),
            ))
            .boxed()
    }
}

#[derive(Debug, Default)]
pub struct PayloadMerge {
    pub(super) expired: DescriptorQueue,
    pub config: PayloadMergeConfig,
    pub(super) unresolved_local_reference: bool,
    buffer: Vec<(usize, Entry)>,
    buffered: usize,
    scratch: Option<Scratch>,
    runs: std::collections::BTreeMap<usize, Vec<Vec<PathBuf>>>,
    next_run: usize,
    stats: MergeStats,
    replay_bytes: u64,
    #[cfg(test)]
    fds: std::sync::Arc<OpenFiles>,
}

impl PayloadMerge {
    pub(super) async fn stage_expired(&mut self, file: CleanupFile) -> Result<()> {
        let mut queue = std::mem::take(&mut self.expired);
        queue.push(file, self).await?;
        self.expired = queue;
        Ok(())
    }

    pub async fn reference(&mut self, key: String, retained: bool) -> Result<()> {
        self.push(Entry {
            key,
            path: Path::default(),
            flags: if retained { LIVE } else { VERIFIED },
            size: 0,
        })
        .await
    }

    // Producer retention and local alias checks are resolved by the listing
    // classifier before admission. A veto therefore needs no per-key record.
    pub async fn list(
        &mut self,
        key: String,
        file: CleanupFile,
        maybe_in_progress: bool,
        guarded: bool,
    ) -> Result<()> {
        let flags = Entry::listed_flags(file.unverified, maybe_in_progress, guarded);
        self.push(Entry {
            key,
            path: file.path,
            flags,
            size: file.size_bytes,
        })
        .await
    }

    async fn push(&mut self, entry: Entry) -> Result<()> {
        self.push_grouped(entry, None).await
    }

    // Prefix-related records must be sorted in the same spill partition.
    pub(super) async fn push_grouped(&mut self, entry: Entry, group: Option<&str>) -> Result<()> {
        let bytes = size_of::<(usize, Entry)>() + entry.path.as_ref().len() + entry.key.len();
        if self.buffered + bytes > self.config.memory_budget_bytes && !self.buffer.is_empty() {
            let mut runs = std::mem::take(self);
            *self = tokio::task::spawn_blocking(move || {
                runs.spill().map_err(|error| Error::Cleanup {
                    message: format!("payload spill failed: {error}"),
                })?;
                Ok::<_, Error>(runs)
            })
            .await??;
        }
        let mut hash = DefaultHasher::new();
        group.unwrap_or(&entry.key).hash(&mut hash);
        self.buffer
            .push((hash.finish() as usize % self.config.partition_count, entry));
        self.buffered += bytes;
        Ok(())
    }

    #[cfg(any(test, feature = "test-util"))]
    pub fn reference_count(&self, retained: bool) -> usize {
        assert!(self.scratch.is_none());
        let mut keys = std::collections::HashMap::new();
        for (_, entry) in &self.buffer {
            *keys.entry(&entry.key).or_insert(0) |= entry.flags;
        }
        keys.values()
            .filter(|&&flags| (flags & LIVE != 0) == retained)
            .count()
    }

    fn sort(&mut self) {
        self.buffer.sort_unstable();
        self.buffer.dedup_by(|(_, next), (_, prev)| {
            if next.key != prev.key {
                return false;
            }
            prev.combine(next);
            true
        });
    }

    fn spill(&mut self) -> Result<()> {
        self.sort();
        if self.scratch.is_none() {
            self.scratch = Some(Scratch(Some(tempfile::tempdir()?)));
        }
        let buffer = std::mem::take(&mut self.buffer);
        for group in buffer.chunk_by(|a, b| a.0 == b.0) {
            let path = self.write_run(group.iter().map(|(_, entry)| Ok(entry)))?;
            // Carry a full level into the next one. Each entry is rewritten at most once per level.
            let mut run = path;
            for level in 0.. {
                let levels = self.runs.entry(group[0].0).or_default();
                if levels.len() == level {
                    levels.push(Vec::new());
                }
                levels[level].push(run);
                if levels[level].len() < self.config.max_open_fds - 1 {
                    break;
                }
                let inputs = std::mem::take(&mut levels[level]);
                run = self.compact(&inputs)?;
            }
        }
        self.buffered = 0;
        Ok(())
    }

    fn compact(&mut self, paths: &[PathBuf]) -> Result<PathBuf> {
        let inputs = Merge::open(
            paths,
            #[cfg(test)]
            &self.fds,
        )?;
        self.stats.peak_open_fds = self.stats.peak_open_fds.max(paths.len() + 1);
        let output = self.write_run(inputs)?;
        for path in paths {
            std::fs::remove_file(path)?;
        }
        Ok(output)
    }

    pub(super) fn spill_bytes(&self) -> u64 {
        self.stats.spill_bytes_written
    }

    pub(super) fn charge_replay(&mut self, bytes: u64) -> Result<()> {
        self.charge(bytes)?;
        self.replay_bytes += bytes;
        Ok(())
    }

    fn charge(&mut self, bytes: u64) -> Result<()> {
        if bytes > self.config.max_spill_bytes - self.stats.spill_bytes_written {
            return Err(Error::Cleanup {
                message: format!(
                    "payload merge exceeds max_spill_bytes={} after {} bytes",
                    self.config.max_spill_bytes, self.stats.spill_bytes_written
                ),
            });
        }
        self.stats.spill_bytes_written += bytes;
        Ok(())
    }

    fn write_run<E: std::borrow::Borrow<Entry>>(
        &mut self,
        entries: impl Iterator<Item = Result<E>>,
    ) -> Result<PathBuf> {
        let path = self
            .scratch
            .as_ref()
            .unwrap()
            .path()
            .join(self.next_run.to_string());
        self.next_run += 1;
        let file = File::create(&path)?;
        #[cfg(test)]
        let _writer = self.fds.open();
        let mut out = BufWriter::new(file);
        self.stats.peak_open_fds = self.stats.peak_open_fds.max(1);
        self.charge(8)?;
        out.write_all(&0u64.to_le_bytes())?;
        let start = self.stats.spill_bytes_written;
        for entry in entries {
            let entry = entry?;
            let entry = entry.borrow();
            let bytes = entry.path.as_ref().as_bytes();
            if bytes.len().max(entry.key.len()) > MAX_PATH_BYTES {
                return Err(Error::invalid_input("spill path exceeds 1 MiB"));
            }
            let len = bytes.len() as u32;
            self.charge(17 + u64::from(len) + entry.key.len() as u64)?;
            out.write_all(&len.to_le_bytes())?;
            out.write_all(&[entry.flags])?;
            out.write_all(&entry.size.to_le_bytes())?;
            out.write_all(&(entry.key.len() as u32).to_le_bytes())?;
            out.write_all(bytes)?;
            out.write_all(entry.key.as_bytes())?;
        }
        out.rewind()?;
        out.write_all(&(self.stats.spill_bytes_written - start).to_le_bytes())?;
        out.flush()?;
        Ok(path)
    }

    #[cfg(any(test, feature = "test-util"))]
    pub async fn corrupt_spill(&mut self) -> Result<()> {
        self.reference("live".into(), true).await?;
        self.spill()?;
        let path = &self.runs.values().next().unwrap()[0][0];
        File::options().write(true).open(path)?.set_len(8)?;
        Ok(())
    }

    /// Read disk runs on the blocking pool with backpressure from deletion.
    pub async fn candidates(self) -> Result<(MergeStats, BoxStream<'static, Result<CleanupFile>>)> {
        self.merged(Entry::candidate).await
    }

    pub(super) async fn entries(self) -> Result<(MergeStats, BoxStream<'static, Result<Entry>>)> {
        self.merged(Some).await
    }

    async fn merged<T: Send + 'static>(
        self,
        select: fn(Entry) -> Option<T>,
    ) -> Result<(MergeStats, BoxStream<'static, Result<T>>)> {
        let replay_bytes = self.replay_bytes;
        let (stats, entries) = tokio::task::spawn_blocking(move || self.finish()).await??;
        let files = entries.filter_map(move |entry| entry.map(select).transpose());
        super::telemetry::record_spill(
            stats.spill_bytes_written - replay_bytes,
            stats.partitions_spilled,
        );
        if stats.partitions_spilled == 0 {
            return Ok((stats, stream::iter(files).boxed()));
        }
        let batches = stream::try_unfold(files, |mut files| async move {
            tokio::task::spawn_blocking(move || {
                let batch = files.by_ref().take(1024).collect::<Result<Vec<_>>>()?;
                Ok::<_, Error>(
                    (!batch.is_empty()).then(|| (stream::iter(batch.into_iter().map(Ok)), files)),
                )
            })
            .await?
        });
        Ok((stats, batches.try_flatten().boxed()))
    }

    /// Complete every pass that can spend disk budget before yielding a key.
    fn finish(mut self) -> Result<(MergeStats, impl Iterator<Item = Result<Entry>> + Send)> {
        if self.scratch.is_none() {
            self.sort();
        } else {
            self.spill()?;
        }
        let mut partitions = Vec::new();
        self.stats.partitions_spilled = self.runs.len();
        for (_, levels) in std::mem::take(&mut self.runs) {
            let mut paths: Vec<_> = levels.into_iter().flatten().collect();
            while paths.len() > self.config.max_open_fds {
                let mut next = Vec::new();
                for group in paths.chunks(self.config.max_open_fds - 1) {
                    if group.len() == 1 {
                        next.push(group[0].clone());
                        continue;
                    }
                    next.push(self.compact(group)?);
                }
                paths = next;
            }
            self.stats.peak_open_fds = self.stats.peak_open_fds.max(paths.len());
            // Validate every partition before any branch can delete. Drop each
            // reader set before opening the next to respect the merge FD limit.
            Merge::open(
                &paths,
                #[cfg(test)]
                &self.fds,
            )?;
            partitions.push(paths);
        }
        let memory = self.buffer.into_iter().map(|(_, entry)| Ok(entry));
        let disk = partitions.into_iter().flat_map(move |paths| {
            let _keep_alive = &self.scratch;
            Merge::open(
                &paths,
                #[cfg(test)]
                &self.fds,
            )
            .map_or_else(
                |e| either::Either::Left(std::iter::once(Err(e))),
                either::Either::Right,
            )
        });
        Ok((self.stats, memory.chain(disk)))
    }
}

#[cfg(test)]
#[derive(Debug, Default)]
struct OpenFiles {
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}
#[cfg(test)]
struct OpenFile(std::sync::Arc<OpenFiles>);
#[cfg(test)]
impl OpenFiles {
    fn open(self: &std::sync::Arc<Self>) -> OpenFile {
        use std::sync::atomic::Ordering::SeqCst;
        self.peak
            .fetch_max(self.live.fetch_add(1, SeqCst) + 1, SeqCst);
        OpenFile(self.clone())
    }
}
#[cfg(test)]
impl Drop for OpenFile {
    fn drop(&mut self) {
        self.0
            .live
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}
struct RunReader {
    reader: BufReader<File>,
    #[cfg(test)]
    _open: OpenFile,
}
struct Merge {
    readers: Vec<RunReader>,
    heap: BinaryHeap<Reverse<(Entry, usize)>>,
}

impl Merge {
    fn open(paths: &[PathBuf], #[cfg(test)] fds: &std::sync::Arc<OpenFiles>) -> Result<Self> {
        let mut merge = Self {
            readers: Vec::with_capacity(paths.len()),
            heap: BinaryHeap::new(),
        };
        for (i, path) in paths.iter().enumerate() {
            let file = File::open(path)?;
            #[cfg(test)]
            let _open = fds.open();
            let size = file.metadata()?.len();
            let mut reader = BufReader::new(file);
            let mut header = [0; 8];
            reader.read_exact(&mut header)?;
            if size - 8 != u64::from_le_bytes(header) {
                return Err(Error::internal("invalid payload run length"));
            }
            merge.readers.push(RunReader {
                reader,
                #[cfg(test)]
                _open,
            });
            merge.advance(i)?;
        }
        Ok(merge)
    }

    fn advance(&mut self, i: usize) -> Result<()> {
        if let Some(entry) = Entry::read(&mut self.readers[i].reader)? {
            self.heap.push(Reverse((entry, i)));
        }
        Ok(())
    }
}

impl Iterator for Merge {
    type Item = Result<Entry>;
    fn next(&mut self) -> Option<Self::Item> {
        let Reverse((mut entry, i)) = self.heap.pop()?;
        Some((|| {
            self.advance(i)?;
            while self
                .heap
                .peek()
                .is_some_and(|Reverse((next, _))| next.key == entry.key)
            {
                let Reverse((next, i)) = self.heap.pop().unwrap();
                entry.combine(&next);
                self.advance(i)?;
            }
            Ok(entry)
        })())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "metrics")]
    use crate::cleanup::task::telemetry;
    use lance_table::cleanup::file_verdict::{ListedFile, ReferencedFiles};
    use std::collections::HashSet;

    async fn wait_for_cleanup(path: PathBuf) {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while path.exists() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
    fn listed(path: Path, size_bytes: u64) -> CleanupFile {
        CleanupFile {
            path,
            size_bytes,
            unverified: true,
            kind: CleanupFileKind::Data,
        }
    }

    #[tokio::test]
    async fn replay_and_compaction_share_limits() -> Result<()> {
        use std::sync::atomic::Ordering::SeqCst;
        let mut merge = PayloadMerge {
            config: PayloadMergeConfig {
                memory_budget_bytes: 1,
                max_open_fds: 3,
                partition_count: 1,
                max_spill_bytes: 4096,
            },
            ..Default::default()
        };
        let mut queue = DescriptorQueue::default();
        for i in 0..8 {
            queue
                .push(listed(Path::from(format!("{i}.blob")), 1), &mut merge)
                .await?;
        }
        let queue_bytes = merge.spill_bytes();
        assert_eq!(queue_bytes, 8 * (13 + 6));
        let mut replay = queue.stream();
        while let Some(file) = replay.try_next().await? {
            assert_eq!(merge.fds.live.load(SeqCst), 0);
            merge
                .list(file.path.to_string(), file, false, false)
                .await?;
        }
        assert_eq!(merge.fds.peak.load(SeqCst), 3);
        assert!(merge.spill_bytes() > queue_bytes);
        merge.config.max_spill_bytes = merge.spill_bytes();
        let Err(error) = merge.candidates().await else {
            panic!("expected cumulative spill limit")
        };
        assert!(error.to_string().contains("max_spill_bytes"));
        Ok(())
    }

    #[tokio::test]
    async fn cancelled_descriptor_replay_releases_scratch() {
        let mut merge = PayloadMerge::default();
        merge.config.memory_budget_bytes = 1;
        let mut queue = DescriptorQueue::default();
        queue
            .push(listed(Path::from("a.lance"), 1), &mut merge)
            .await
            .unwrap();
        let scratch = queue.disk.as_ref().unwrap().path().to_owned();
        let mut files = queue.stream();
        assert_eq!(
            files.try_next().await.unwrap().unwrap().path,
            Path::from("a.lance")
        );
        assert!(scratch.exists());
        drop(files);
        wait_for_cleanup(scratch).await;
    }

    #[tokio::test]
    async fn spilled_descriptors_preserve_mixed_timestamps() -> Result<()> {
        let mut merge = PayloadMerge {
            config: PayloadMergeConfig {
                memory_budget_bytes: 1,
                max_open_fds: 3,
                partition_count: 1,
                max_spill_bytes: 4096,
            },
            ..Default::default()
        };
        let t1 = DateTime::from_timestamp(1_700_000_100, 123_456_789).unwrap();
        let t2 = DateTime::from_timestamp(1_700_086_400, 987_654_321).unwrap();
        let inputs = vec![
            (
                CleanupFile {
                    path: Path::from("_blobs/a.blob"),
                    size_bytes: 111,
                    unverified: true,
                    kind: CleanupFileKind::Data,
                },
                Some(t1),
            ),
            (
                CleanupFile {
                    path: Path::from("data/b.lance"),
                    size_bytes: 222,
                    unverified: false,
                    kind: CleanupFileKind::Data,
                },
                None,
            ),
            (
                CleanupFile {
                    path: Path::from("_blobs/c.blob"),
                    size_bytes: 333,
                    unverified: false,
                    kind: CleanupFileKind::Data,
                },
                Some(t2),
            ),
            (
                CleanupFile {
                    path: Path::from("data/d.lance"),
                    size_bytes: 444,
                    unverified: true,
                    kind: CleanupFileKind::Data,
                },
                None,
            ),
        ];

        let mut queue = DescriptorQueue::default();
        let mut expected_bytes = 0u64;
        for (file, modified) in &inputs {
            expected_bytes +=
                13 + if modified.is_some() { 12 } else { 0 } + file.path.as_ref().len() as u64;
            match modified {
                Some(ts) => {
                    queue
                        .push_with_modified(file.clone(), *ts, &mut merge)
                        .await?
                }
                None => queue.push(file.clone(), &mut merge).await?,
            }
        }
        assert!(queue.disk.is_some(), "descriptor queue must spill to disk");
        assert_eq!(merge.spill_bytes(), expected_bytes);

        let replayed: Vec<_> = queue.stream_with_modified().try_collect().await?;
        assert_eq!(replayed.len(), inputs.len());
        for ((actual_file, actual_ts), (expected_file, expected_ts)) in
            replayed.into_iter().zip(inputs)
        {
            assert_eq!(actual_file.path, expected_file.path);
            assert_eq!(actual_file.size_bytes, expected_file.size_bytes);
            assert_eq!(actual_file.unverified, expected_file.unverified);
            assert_eq!(actual_ts, expected_ts);
        }
        Ok(())
    }

    #[rstest::rstest]
    #[case(0, 1, 3)]
    #[case(1, 0, 3)]
    #[case(1, 1, 2)]
    fn invalid_config(
        #[case] memory_budget_bytes: usize,
        #[case] partition_count: usize,
        #[case] max_open_fds: usize,
    ) {
        assert!(
            PayloadMergeConfig {
                memory_budget_bytes,
                partition_count,
                max_open_fds,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn corrupt_run(#[values(true, false)] truncate: bool) -> Result<()> {
        let mut merge = PayloadMerge::default();
        merge.reference("live".into(), true).await?;
        merge.spill()?;
        let path = &merge.runs.values().next().unwrap()[0][0];
        let mut file = File::options().write(true).open(path)?;
        if truncate {
            file.set_len(8)?;
        } else {
            file.seek(std::io::SeekFrom::Start(8))?;
            file.write_all(&u32::MAX.to_le_bytes())?;
        }
        drop(file);
        let Err(error) = merge.finish() else {
            panic!("accepted corrupt run")
        };
        assert!(error.to_string().contains(if truncate {
            "run length"
        } else {
            "path length"
        }));
        Ok(())
    }

    #[rstest::rstest]
    #[tokio::test]
    async fn partitioned_difference_matches_set(#[values(3, 4)] limit: usize) -> Result<()> {
        let mut merge = PayloadMerge {
            config: PayloadMergeConfig {
                memory_budget_bytes: 8192,
                max_open_fds: limit,
                partition_count: 8,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut producers = ReferencedFiles::default();
        producers
            .data_paths
            .insert(Path::from("data/live.lance"), 0);
        let mut expected = HashSet::new();
        for i in 0..4_000u64 {
            let prefix = match i % 4 {
                0 => "data/live",
                1 => "data/dead",
                _ => "_blobs/a",
            };
            let path = Path::from(format!("{prefix}/{i}.blob"));
            if !producers.contains(&ListedFile::classify(&path).unwrap().reference) {
                merge
                    .list(path.to_string(), listed(path.clone(), i), false, false)
                    .await?;
                if i % 5 == 0 {
                    merge
                        .list(path.to_string(), listed(path.clone(), i), false, false)
                        .await?;
                }
            }
            if i % 3 == 0 {
                merge.reference(path.to_string(), true).await?;
            }
            if i % 3 != 0 && i % 4 != 0 {
                expected.insert((path, i));
            }
        }
        let scratch = merge.scratch.as_ref().unwrap().path().to_owned();
        let fds = merge.fds.clone();
        assert!(
            merge
                .runs
                .values()
                .flatten()
                .all(|level| level.len() < limit - 1)
        );
        #[cfg(feature = "metrics")]
        let recorder = metrics_util::debugging::DebuggingRecorder::new();
        #[cfg(feature = "metrics")]
        let _guard = metrics::set_default_local_recorder(&recorder);
        let (stats, mut files) = merge.candidates().await?;
        #[cfg(feature = "metrics")]
        {
            use metrics_util::debugging::DebugValue;
            let spill_bytes: u64 = recorder
                .snapshotter()
                .snapshot()
                .into_vec()
                .into_iter()
                .filter(|(key, ..)| key.key().name() == telemetry::METRIC_SPILL_BYTES)
                .map(|(_, _, _, value)| match value {
                    DebugValue::Counter(n) => n,
                    value => panic!("expected a counter: {value:?}"),
                })
                .sum();
            assert_eq!(spill_bytes, stats.spill_bytes_written);
        }
        assert!(stats.spill_bytes_written > 0);
        assert_eq!(stats.partitions_spilled, 8);
        assert_eq!(stats.peak_open_fds, limit);
        while let Some(file) = files.try_next().await? {
            assert!(expected.remove(&(file.path, file.size_bytes)));
        }
        use std::sync::atomic::Ordering::SeqCst;
        drop(files);
        assert_eq!(fds.live.load(SeqCst), 0);
        assert_eq!(fds.peak.load(SeqCst), limit);
        assert!(expected.is_empty());
        wait_for_cleanup(scratch).await;
        Ok(())
    }

    #[tokio::test]
    async fn intermediate_pass_exhausts_budget_before_emission() -> Result<()> {
        let mut merge = PayloadMerge {
            config: PayloadMergeConfig {
                memory_budget_bytes: 1,
                max_open_fds: 3,
                partition_count: 1,
                // Two one-byte keys plus their headers, with no room to merge.
                max_spill_bytes: 2 * 27,
            },
            ..Default::default()
        };
        for name in ["a", "b"] {
            merge
                .list(name.into(), listed(Path::from(name), 1), false, false)
                .await?;
        }
        let scratch = merge.scratch.as_ref().unwrap().path().to_owned();
        let Err(error) = merge.finish() else {
            panic!("over-budget merge returned candidates")
        };
        assert!(
            error
                .to_string()
                .contains("max_spill_bytes=54 after 54 bytes")
        );
        wait_for_cleanup(scratch).await;
        Ok(())
    }

    #[tokio::test]
    async fn small_join_verifies_young_objects_without_spill() -> Result<()> {
        let mut merge = PayloadMerge::default();
        merge.config.max_spill_bytes = 0;
        for name in ["live", "expired", "upload"] {
            let path = Path::from(format!("_blobs/{name}.blob"));
            merge
                .list(path.to_string(), listed(path.clone(), 42), true, false)
                .await?;
            if name != "upload" {
                merge.reference(path.to_string(), false).await?;
            }
            if name == "live" {
                merge.reference(path.to_string(), true).await?;
            }
        }
        let (stats, mut files) = merge.candidates().await?;
        assert_eq!((stats.spill_bytes_written, stats.peak_open_fds), (0, 0));
        let file = files.try_next().await?.unwrap();
        assert_eq!(file.path, Path::from("_blobs/expired.blob"));
        assert!(!file.unverified);
        assert!(files.try_next().await?.is_none());
        Ok(())
    }
}
