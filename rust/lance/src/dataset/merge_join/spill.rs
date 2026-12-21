// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::io::Write;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::disk_manager::{DiskManager, DiskManagerBuilder};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::spill_file::{SpillFile, SpillWriter, TempFileFactory};
use futures::stream::{self, Stream, StreamExt};
use lance_core::memory::{
    cgroup_memory_limit_bytes, constrained_cgroup_limit_bytes, evict_clean_file_page_cache,
    release_file_page_cache, trim_glibc_heap,
};
use lance_table::format::Fragment;

use crate::dataset::Dataset;
use crate::dataset::fragment::FileFragment;

#[cfg(test)]
type EvictHook = Arc<dyn Fn(&Path, bool) + Send + Sync>;

/// Returns true when the process is running under a constrained cgroup (`< 2 GiB`)
/// or a small explicit memory pool (`< 256 MiB`), where dirty OS page cache must be
/// flushed synchronously (`fdatasync` + `POSIX_FADV_DONTNEED`) to prevent memcg OOM-kills.
///
/// Under ample memory (`>= 2 GiB` and pool `>= 256 MiB`), skips blocking `sync_data`
/// writeback stalls while still dropping clean pages and trimming glibc arenas.
pub(in crate::dataset) fn should_sync_dirty_page_cache(pool_size: Option<usize>) -> bool {
    constrained_cgroup_limit_bytes(cgroup_memory_limit_bytes()).is_some()
        || pool_size.is_some_and(|p| p < 256 * 1024 * 1024)
}

/// Best-effort writeback and OS page-cache eviction for a completed Stage-2 spill chunk.
///
/// Inside tight Linux cgroup v2 containers (`memory.max` with `memory.swap.max=0`), sequential
/// multi-hundred-MiB spill writes can accumulate dirty page cache faster than kernel background
/// writeback and trigger a memcg OOM-kill even while anonymous RSS is tiny. Flushing and advising
/// `POSIX_FADV_DONTNEED` per rolled chunk bounds dirty page cache and evicts clean spill pages.
pub(in crate::dataset) fn release_spill_file_page_cache(
    file: &Arc<dyn SpillFile>,
    sync_dirty: bool,
) {
    if let Some(path) = file.path() {
        if sync_dirty {
            release_file_page_cache(path);
        } else {
            evict_clean_file_page_cache(path, 0);
        }
    }
    trim_glibc_heap();
}

pub(in crate::dataset) async fn release_spill_file_page_cache_async(
    file: Arc<dyn SpillFile>,
    sync_dirty: bool,
) {
    if !cfg!(target_os = "linux") || !sync_dirty {
        return;
    }
    let _ =
        tokio::task::spawn_blocking(move || release_spill_file_page_cache(&file, sync_dirty)).await;
}

/// Best-effort writeback & page-cache eviction for newly written local `.lance` data files
/// after a wide fragment merge (`>= 32 MiB`) so consecutive wide fragments do not accumulate
/// hundreds of MiB of dirty page cache inside a tight Linux cgroup v2 container.
pub(in crate::dataset) async fn release_new_fragment_data_files_page_cache(
    dataset: &Dataset,
    original_fragment: &FileFragment,
    updated_fragment: &Fragment,
    bytes_written: usize,
    sync_dirty: bool,
) {
    if !cfg!(target_os = "linux") || bytes_written < 32 * 1024 * 1024 {
        return;
    }
    if !sync_dirty {
        trim_glibc_heap();
        return;
    }
    let existing_paths: std::collections::HashSet<&str> = original_fragment
        .metadata()
        .files
        .iter()
        .map(|f| f.path.as_str())
        .collect();
    let mut local_paths: Vec<PathBuf> = Vec::new();
    for file in &updated_fragment.files {
        if !existing_paths.contains(file.path.as_str())
            && let Ok(store) = dataset.object_store(file.base_id).await
            && store.has_direct_local_paths()
        {
            let base_dir = match file.base_id {
                Some(_) => continue,
                None => dataset.data_dir(),
            };
            let obj_path = base_dir.join(file.path.as_str());
            if let Ok(Some(local)) = store.canonicalize_local_path(&obj_path).await {
                local_paths.push(local);
            }
        }
    }
    if !local_paths.is_empty() {
        let _ = tokio::task::spawn_blocking(move || {
            for path in local_paths {
                release_file_page_cache(&path);
            }
            trim_glibc_heap();
        })
        .await;
    }
}

/// Best-effort return of freed glibc arena pages after releasing large wide chunks.
///
/// On multi-core GNU/Linux hosts, `tokio::task::spawn_blocking` and encoder worker threads
/// allocate multi-MiB chunks in distinct glibc arenas and raise glibc's dynamic mmap threshold,
/// retaining hundreds of MiB of freed buffers across wide-column writes unless trimmed.
#[inline]
pub(in crate::dataset) fn maybe_trim_allocator_after_wide_chunk(
    bytes_released: usize,
    budget: usize,
) {
    if (constrained_cgroup_limit_bytes(cgroup_memory_limit_bytes()).is_some()
        || budget < 64 * 1024 * 1024)
        && bytes_released >= (budget / 2).max(4 * 1024 * 1024)
    {
        trim_glibc_heap();
    }
}

/// Build a Stage-6 [`RuntimeEnv`] that shares the operation's `MemoryPool` and global
/// `DiskManager` temp-directory quota while evicting OS page cache strictly at each Stage-6
/// spill file's own write and read boundaries (`O(1)` per chunk written/read, never scanning
/// the spill directory or touching Stage-2 RHS payload files).
pub(in crate::dataset) fn build_stage6_runtime_env(
    base_runtime: &Arc<RuntimeEnv>,
    flush_interval_bytes: usize,
    sync_dirty: bool,
) -> DataFusionResult<Arc<RuntimeEnv>> {
    if !sync_dirty || !base_runtime.disk_manager.tmp_files_enabled() {
        return Ok(Arc::clone(base_runtime));
    }
    let factory = Arc::new(EvictingTempFileFactory::new(
        Arc::clone(&base_runtime.disk_manager),
        flush_interval_bytes.max(16 * 1024 * 1024),
        sync_dirty,
    ));
    let stage6_disk_manager = DiskManagerBuilder::default()
        .with_temp_file_factory(factory)
        .with_max_temp_directory_size(base_runtime.disk_manager.max_temp_directory_size())
        .with_max_spill_merge_fan_in(base_runtime.disk_manager.max_spill_merge_fan_in())
        .build()?;
    let mut stage6_runtime = (**base_runtime).clone();
    stage6_runtime.disk_manager = Arc::new(stage6_disk_manager);
    Ok(Arc::new(stage6_runtime))
}

/// [`TempFileFactory`] wrapper that delegates temp-file allocation and quota accounting to the
/// shared [`DiskManager`] while advising Linux page-cache eviction strictly on each individual
/// spill file as bytes are written or read.
struct EvictingTempFileFactory {
    inner: Arc<DiskManager>,
    flush_interval_bytes: usize,
    sync_dirty: bool,
    #[cfg(test)]
    on_evict: Option<EvictHook>,
}

impl EvictingTempFileFactory {
    fn new(inner: Arc<DiskManager>, flush_interval_bytes: usize, sync_dirty: bool) -> Self {
        Self {
            inner,
            flush_interval_bytes: flush_interval_bytes.max(1),
            sync_dirty,
            #[cfg(test)]
            on_evict: None,
        }
    }

    #[cfg(test)]
    fn with_evict_hook(mut self, hook: EvictHook) -> Self {
        self.on_evict = Some(hook);
        self
    }
}

impl TempFileFactory for EvictingTempFileFactory {
    fn create_temp_file(&self, description: &str) -> DataFusionResult<Arc<dyn SpillFile>> {
        let inner = self.inner.create_tmp_file(description)?;
        Ok(Arc::new(EvictingSpillFile {
            inner,
            flush_interval_bytes: self.flush_interval_bytes,
            sync_dirty: self.sync_dirty,
            #[cfg(test)]
            on_evict: self.on_evict.clone(),
        }))
    }
}

struct EvictingSpillFile {
    inner: Arc<dyn SpillFile>,
    flush_interval_bytes: usize,
    sync_dirty: bool,
    #[cfg(test)]
    on_evict: Option<EvictHook>,
}

impl SpillFile for EvictingSpillFile {
    fn path(&self) -> Option<&Path> {
        self.inner.path()
    }

    fn size(&self) -> Option<u64> {
        self.inner.size()
    }

    fn read_stream(
        &self,
    ) -> DataFusionResult<Pin<Box<dyn Stream<Item = DataFusionResult<Bytes>> + Send>>> {
        let inner_stream = self.inner.read_stream()?;
        let path = self.inner.path().map(Path::to_path_buf);
        #[cfg(not(test))]
        if !cfg!(target_os = "linux") || path.is_none() {
            return Ok(inner_stream);
        }
        #[cfg(test)]
        if path.is_none() || (!cfg!(target_os = "linux") && self.on_evict.is_none()) {
            return Ok(inner_stream);
        }

        struct ReadEvictState {
            inner: Pin<Box<dyn Stream<Item = DataFusionResult<Bytes>> + Send>>,
            path: PathBuf,
            flush_interval_bytes: usize,
            bytes_read_total: u64,
            bytes_since_evict: usize,
            #[cfg(test)]
            on_evict: Option<EvictHook>,
        }

        let state = ReadEvictState {
            inner: inner_stream,
            path: path.expect("checked Some above"),
            flush_interval_bytes: self.flush_interval_bytes,
            bytes_read_total: 0,
            bytes_since_evict: 0,
            #[cfg(test)]
            on_evict: self.on_evict.clone(),
        };

        let output = stream::try_unfold(state, |mut state| async move {
            let Some(chunk) = state.inner.next().await else {
                return Ok(None);
            };
            let chunk = chunk?;
            state.bytes_read_total = state.bytes_read_total.saturating_add(chunk.len() as u64);
            state.bytes_since_evict = state.bytes_since_evict.saturating_add(chunk.len());
            if state.bytes_since_evict >= state.flush_interval_bytes {
                state.bytes_since_evict = 0;
                let path = state.path.clone();
                let evict_len = state.bytes_read_total;
                #[cfg(test)]
                if let Some(hook) = state.on_evict.as_ref() {
                    hook(&path, false);
                }
                if cfg!(target_os = "linux") {
                    let _ = tokio::task::spawn_blocking(move || {
                        evict_clean_file_page_cache(&path, evict_len);
                    })
                    .await;
                }
            }
            Ok(Some((chunk, state)))
        });
        Ok(Box::pin(output))
    }

    fn open_writer(&self) -> DataFusionResult<Box<dyn SpillWriter>> {
        let inner = self.inner.open_writer()?;
        Ok(Box::new(EvictingSpillWriter {
            inner,
            path: self.inner.path().map(Path::to_path_buf),
            flush_interval_bytes: self.flush_interval_bytes,
            sync_dirty: self.sync_dirty,
            bytes_since_evict: 0,
            #[cfg(test)]
            on_evict: self.on_evict.clone(),
        }))
    }
}

struct EvictingSpillWriter {
    inner: Box<dyn SpillWriter>,
    path: Option<PathBuf>,
    flush_interval_bytes: usize,
    sync_dirty: bool,
    bytes_since_evict: usize,
    #[cfg(test)]
    on_evict: Option<EvictHook>,
}

impl EvictingSpillWriter {
    fn evict_written(&mut self) {
        self.bytes_since_evict = 0;
        let Some(path) = self.path.as_deref() else {
            return;
        };
        #[cfg(test)]
        if let Some(hook) = self.on_evict.as_ref() {
            hook(path, true);
        }
        if cfg!(target_os = "linux") {
            if self.sync_dirty {
                release_file_page_cache(path);
            } else {
                evict_clean_file_page_cache(path, 0);
            }
            trim_glibc_heap();
        }
    }
}

impl Write for EvictingSpillWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let remaining = self
            .flush_interval_bytes
            .saturating_sub(self.bytes_since_evict)
            .max(1);
        let to_write = &buf[..buf.len().min(remaining)];
        let written = self.inner.write(to_write)?;
        self.bytes_since_evict = self.bytes_since_evict.saturating_add(written);
        if self.bytes_since_evict >= self.flush_interval_bytes {
            self.inner.flush()?;
            self.evict_written();
        }
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl SpillWriter for EvictingSpillWriter {
    fn finish(&mut self) -> DataFusionResult<()> {
        self.inner.finish()?;
        if self.bytes_since_evict > 0 {
            self.evict_written();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Mutex;

    #[tokio::test]
    async fn test_evicting_temp_file_factory_is_proportional_and_skips_untouched_files() {
        let base_dm = Arc::new(
            DiskManagerBuilder::default()
                .with_max_temp_directory_size(128 * 1024 * 1024)
                .build()
                .unwrap(),
        );
        // Simulate N untouched Stage-2 RHS payload spill files sitting in the same DiskManager.
        let untouched_count = 64usize;
        let mut untouched_files = Vec::with_capacity(untouched_count);
        let mut untouched_paths = HashSet::new();
        for _ in 0..untouched_count {
            let file = base_dm.create_tmp_file("stage2 untouched payload").unwrap();
            untouched_paths.insert(file.path().unwrap().to_path_buf());
            untouched_files.push(file);
        }

        let events: Arc<Mutex<Vec<(PathBuf, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let events_hook = Arc::clone(&events);
        let factory = Arc::new(
            EvictingTempFileFactory::new(Arc::clone(&base_dm), 4096, true).with_evict_hook(
                Arc::new(move |path, is_write| {
                    events_hook
                        .lock()
                        .unwrap()
                        .push((path.to_path_buf(), is_write));
                }),
            ),
        );
        let stage6_dm = Arc::new(
            DiskManagerBuilder::default()
                .with_temp_file_factory(factory)
                .with_max_temp_directory_size(base_dm.max_temp_directory_size())
                .build()
                .unwrap(),
        );

        let active_runs = 16usize;
        let payload = vec![0xABu8; 6000]; // 1 threshold hit at >= 4096 + 1 finish hit = 2 write evicts
        let mut active_paths = HashSet::new();
        for _ in 0..active_runs {
            let spill = stage6_dm.create_tmp_file("stage6 active run").unwrap();
            let path = spill.path().unwrap().to_path_buf();
            active_paths.insert(path.clone());
            let mut writer = spill.open_writer().unwrap();
            writer.write_all(&payload[..4096]).unwrap();
            writer.write_all(&payload[4096..]).unwrap();
            writer.finish().unwrap();

            let mut reader = spill.read_stream().unwrap();
            let mut total_read = 0usize;
            while let Some(chunk) = reader.next().await {
                total_read += chunk.unwrap().len();
            }
            assert_eq!(total_read, payload.len());
        }

        let recorded = events.lock().unwrap();
        let write_evicts = recorded.iter().filter(|(_, is_write)| *is_write).count();
        let read_evicts = recorded.iter().filter(|(_, is_write)| !*is_write).count();
        assert_eq!(
            write_evicts,
            active_runs * 2,
            "expected strictly O(active_runs) write evictions, not O(N^2)"
        );
        assert_eq!(
            read_evicts, active_runs,
            "expected strictly O(active_runs) read evictions"
        );
        for (path, _) in recorded.iter() {
            assert!(
                !untouched_paths.contains(path),
                "untouched Stage-2 spill file {path:?} must never be visited by Stage-6 eviction"
            );
            assert!(
                active_paths.contains(path),
                "unexpected evicted path {path:?}"
            );
        }
        drop(untouched_files);
    }

    #[test]
    fn test_evicting_spill_writer_chunks_oversized_single_write_buffer() {
        let base_dm = Arc::new(
            DiskManagerBuilder::default()
                .with_max_temp_directory_size(128 * 1024 * 1024)
                .build()
                .unwrap(),
        );
        let write_evicts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let hook_counter = Arc::clone(&write_evicts);
        let factory = Arc::new(
            EvictingTempFileFactory::new(Arc::clone(&base_dm), 4096, true).with_evict_hook(
                Arc::new(move |_, is_write| {
                    if is_write {
                        hook_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }),
            ),
        );
        let stage6_dm = Arc::new(
            DiskManagerBuilder::default()
                .with_temp_file_factory(factory)
                .with_max_temp_directory_size(base_dm.max_temp_directory_size())
                .build()
                .unwrap(),
        );
        let spill = stage6_dm.create_tmp_file("oversized single write").unwrap();
        let mut writer = spill.open_writer().unwrap();
        // Single 14 KiB buffer with 4 KiB interval -> 3 full-interval evictions + 1 tail on finish = 4.
        let oversized = vec![0x5Au8; 14 * 1024];
        writer.write_all(&oversized).unwrap();
        assert_eq!(write_evicts.load(std::sync::atomic::Ordering::SeqCst), 3);
        writer.finish().unwrap();
        assert_eq!(write_evicts.load(std::sync::atomic::Ordering::SeqCst), 4);
    }

    #[test]
    fn test_build_stage6_runtime_env_preserves_disabled_disk_manager() {
        let base = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_disk_manager_builder(
                DiskManagerBuilder::default()
                    .with_mode(datafusion::execution::disk_manager::DiskManagerMode::Disabled),
            )
            .build_arc()
            .unwrap();
        let stage6 = build_stage6_runtime_env(&base, 16 * 1024 * 1024, true).unwrap();
        assert!(!stage6.disk_manager.tmp_files_enabled());
    }
}
