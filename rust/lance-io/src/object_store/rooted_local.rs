// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::fs::{File, Metadata};
use std::io;
use std::ops::Range;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use bytes::Bytes;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{
    GetOptions, GetRange, GetResult, GetResultPayload, ListResult, ObjectMeta, Result,
};

use crate::object_writer::get_etag;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
use unix as platform;
#[cfg(windows)]
mod windows;
#[cfg(windows)]
use windows as platform;

#[derive(Debug)]
pub struct RootedLocal {
    prefix: Path,
    directory: PathBuf,
    parent: Option<Arc<Self>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    File,
    Directory,
    Other,
    #[cfg(unix)]
    Unknown,
}

impl RootedLocal {
    pub(super) fn new(prefix: Path, directory: PathBuf, parent: Option<Arc<Self>>) -> Self {
        Self {
            prefix,
            directory,
            parent,
        }
    }

    fn relative_path<'a>(&self, path: &'a Path) -> io::Result<&'a FsPath> {
        let Some(parts) = path.prefix_match(&self.prefix) else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path is outside the table root",
            ));
        };
        // Object paths are already segment-validated. Windows also treats
        // backslashes and stream specifiers as separators in the native API.
        #[cfg(windows)]
        if parts
            .into_iter()
            .any(|part| part.as_ref().contains(['\\', ':']))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid local object path",
            ));
        }
        #[cfg(not(windows))]
        drop(parts);

        let relative = if self.prefix.is_root() {
            path.as_ref()
        } else {
            path.as_ref()
                .get(self.prefix.as_ref().len() + 1..)
                .unwrap_or_default()
        };
        Ok(FsPath::new(if relative.is_empty() {
            "."
        } else {
            relative
        }))
    }

    fn open(&self, path: &Path, directory: bool, direct: bool) -> io::Result<File> {
        let relative = self.relative_path(path)?;
        // Resolve the authorized root afresh. A table directory can be replaced
        // at the same URI. Each open still uses a directory descriptor for the
        // rest of the lookup, and open readers retain their own file descriptors.
        let root = match &self.parent {
            Some(parent) => parent.open(&self.prefix, true, false)?,
            None => platform::open_root(&self.directory)?,
        };
        platform::open_relative(&root, relative, directory, direct)
    }

    pub(crate) fn open_file(&self, path: &Path, direct: bool) -> io::Result<File> {
        let file = self.open(path, false, direct)?;
        if !file.metadata()?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "object is not a regular file",
            ));
        }
        Ok(file)
    }

    pub(super) async fn get_opts(
        self: &Arc<Self>,
        path: &Path,
        options: GetOptions,
    ) -> Result<GetResult> {
        let root = self.clone();
        let path = path.clone();
        blocking(move || {
            let file = root
                .open_file(&path, false)
                .map_err(|error| local_error(&path, error))?;
            let metadata = file.metadata().map_err(|error| local_error(&path, error))?;
            let meta = object_meta(path.clone(), &metadata);
            options.check_preconditions(&meta)?;
            let range = match options.range {
                Some(range) => checked_range(&path, range, meta.size)?,
                None => 0..meta.size,
            };
            let native_path = root.directory.join(
                root.relative_path(&path)
                    .map_err(|error| local_error(&path, error))?,
            );
            Ok(GetResult {
                payload: GetResultPayload::File(file, native_path),
                range,
                meta,
                attributes: Default::default(),
                extensions: Default::default(),
            })
        })
        .await
    }

    pub(super) async fn get_ranges(
        self: &Arc<Self>,
        path: &Path,
        ranges: &[Range<u64>],
    ) -> Result<Vec<Bytes>> {
        let root = self.clone();
        let path = path.clone();
        let ranges = ranges.to_vec();
        blocking(move || {
            let file = root
                .open_file(&path, false)
                .map_err(|error| local_error(&path, error))?;
            #[cfg(windows)]
            let file = Arc::new(file);
            ranges
                .into_iter()
                .map(|range| {
                    // The native object_store 0.14.2 batched read rejects short
                    // reads on Unix and Windows. Scalar GETs clip the requested
                    // range to the file size in get_opts before reading.
                    let mut bytes = vec![0; crate::traits::buffer_length(&range)?];
                    #[cfg(unix)]
                    let result = file.read_exact_at(&mut bytes, range.start);
                    #[cfg(windows)]
                    let result = crate::local::read_exact_at(file.clone(), &mut bytes, range.start);
                    result.map_err(|error| local_error(&path, error))?;
                    Ok(bytes.into())
                })
                .collect()
        })
        .await
    }

    pub(super) fn list(self: &Arc<Self>, path: &Path) -> BoxStream<'static, Result<ObjectMeta>> {
        stream::try_unfold(
            (self.clone(), vec![path.clone()]),
            |(root, mut pending)| async move {
                let Some(dir) = pending.pop() else {
                    return Ok::<_, object_store::Error>(None);
                };
                let result = root.list_dir(&dir).await?;
                pending.extend(result.common_prefixes);
                let objects = stream::iter(result.objects.into_iter().map(Ok));
                Ok(Some((objects, (root, pending))))
            },
        )
        .try_flatten()
        .boxed()
    }

    pub(super) async fn list_dir(self: &Arc<Self>, path: &Path) -> Result<ListResult> {
        let root = self.clone();
        let path = path.clone();
        blocking(move || {
            let mut result = ListResult {
                common_prefixes: Vec::new(),
                objects: Vec::new(),
                extensions: Default::default(),
            };
            let directory = match root.open(&path, true, false) {
                Ok(directory) => directory,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(result),
                Err(error) => return Err(local_error(&path, error)),
            };
            let entries =
                platform::entries(&directory).map_err(|error| local_error(&path, error))?;
            for (name, kind) in entries {
                let Some(name) = name.to_str() else { continue };
                if matches!(name, "." | "..") || kind == EntryKind::Other {
                    continue;
                }
                let child = Path::parse(format!("{path}/{name}"))?;
                if kind == EntryKind::Directory {
                    result.common_prefixes.push(child);
                    continue;
                }
                if is_staged_upload(name) {
                    continue;
                }
                // Read metadata from a safe open. A directory entry may have
                // been replaced since enumeration, and some filesystems omit d_type.
                let file =
                    match platform::open_relative(&directory, FsPath::new(name), false, false) {
                        Ok(file) => file,
                        Err(error) if platform::entry_was_replaced(&error) => continue,
                        Err(error) => return Err(local_error(&child, error)),
                    };
                let metadata = file
                    .metadata()
                    .map_err(|error| local_error(&child, error))?;
                if metadata.is_dir() {
                    result.common_prefixes.push(child);
                } else if metadata.is_file() {
                    result.objects.push(object_meta(child, &metadata));
                }
            }
            Ok(result)
        })
        .await
    }

    pub(super) async fn file_names(self: &Arc<Self>, path: &Path) -> Result<Vec<String>> {
        let root = self.clone();
        let path = path.clone();
        blocking(move || {
            let directory = match root.open(&path, true, false) {
                Ok(directory) => directory,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(error) => return Err(local_error(&path, error)),
            };
            Ok(platform::entries(&directory)
                .map_err(|error| local_error(&path, error))?
                .into_iter()
                .filter(|(_, kind)| *kind != EntryKind::Directory && *kind != EntryKind::Other)
                .filter_map(|(name, _)| name.into_string().ok())
                .filter(|name| !is_staged_upload(name))
                .collect())
        })
        .await
    }
}

fn is_staged_upload(name: &str) -> bool {
    name.split_once('#').is_some_and(|(_, suffix)| {
        !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit())
    })
}

fn object_meta(location: Path, metadata: &Metadata) -> ObjectMeta {
    ObjectMeta {
        location,
        last_modified: metadata
            .modified()
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
            .into(),
        size: metadata.len(),
        e_tag: Some(get_etag(metadata)),
        version: None,
    }
}

fn checked_range(path: &Path, range: GetRange, size: u64) -> Result<Range<u64>> {
    range
        .as_range(size)
        .map_err(|error| local_error(path, io::Error::new(io::ErrorKind::InvalidInput, error)))
}

fn local_error(path: &Path, error: io::Error) -> object_store::Error {
    if error.kind() == io::ErrorKind::NotFound {
        object_store::Error::NotFound {
            path: path.to_string(),
            source: error.into(),
        }
    } else if error.kind() == io::ErrorKind::PermissionDenied {
        object_store::Error::PermissionDenied {
            path: path.to_string(),
            source: error.into(),
        }
    } else {
        object_store::Error::Generic {
            store: "RootedLocal",
            source: format!("{path}: {error}").into(),
        }
    }
}

async fn blocking<T: Send + 'static>(
    operation: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(operation)
        .await
        .map_err(|source| object_store::Error::JoinError { source })?
}
