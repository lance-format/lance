// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Backing files for the two-file IVF shuffle. The data and offsets use the
//! same Lance codec whether the caller supplies paths or a session spill store.

use std::sync::Arc;

use lance_core::{Result, cache::LanceCache};
use lance_encoding::decoder::DecoderPlugins;
use lance_file::reader::{FileReader, FileReaderOptions};
use lance_io::storage::Path;
use lance_io::{
    scheduler::ScanScheduler,
    spill::{Spill, SpillStore},
    storage::Storage,
    traits::Writer,
    utils::CachedFileSize,
};

pub(super) struct ShuffleFiles {
    pub data: ShuffleFile,
    pub offsets: ShuffleFile,
}

impl From<Path> for ShuffleFiles {
    fn from(dir: Path) -> Self {
        Self {
            data: ShuffleFile::new(dir.clone().join("shuffle_data.lance")),
            offsets: ShuffleFile::new(dir.join("shuffle_offsets.lance")),
        }
    }
}

pub(super) struct ShuffleFile {
    // Keep the logical name for diagnostics even when the store owns the bytes.
    pub path: Path,
    spill: Option<Box<dyn Spill>>,
}

impl ShuffleFile {
    pub(super) fn new(path: Path) -> Self {
        Self { path, spill: None }
    }

    pub async fn create(
        &mut self,
        store: &Storage,
        spill_store: Option<&dyn SpillStore>,
    ) -> Result<Box<dyn Writer>> {
        if let Some(spill_store) = spill_store {
            let (writer, spill) = spill_store.new_spill().await?;
            self.spill = Some(spill);
            Ok(writer)
        } else {
            store.create(&self.path).await.map_err(Into::into)
        }
    }

    pub async fn open(&self, scheduler: &Arc<ScanScheduler>) -> Result<FileReader> {
        let file = match &self.spill {
            // The reader retains the backing storage after the spill handle drops.
            Some(spill) => scheduler.open_reader(Arc::from(spill.reader().await?)),
            None => {
                scheduler
                    .open_file(&self.path, &CachedFileSize::unknown())
                    .await?
            }
        };
        FileReader::try_open(
            file,
            None,
            Arc::<DecoderPlugins>::default(),
            &LanceCache::no_cache(),
            FileReaderOptions::default(),
        )
        .await
    }
}
