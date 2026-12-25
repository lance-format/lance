// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Temporary files and directories addressed by storage paths.

use std::ops::Deref;

use lance_core::utils::tempfile::TempDir;

use crate::storage::Path;

/// Access a temporary directory using the same path conventions as local storage.
pub trait TempDirExt {
    /// Return the directory's storage path, normalizing Windows separators.
    fn obj_path(&self) -> Path;
}

impl TempDirExt for TempDir {
    fn obj_path(&self) -> Path {
        Path::parse(self.path_str()).unwrap()
    }
}

/// A temporary directory that is exposed as an object store path
///
/// This is a wrapper around [`TempDir`] that exposes the path as an object store path.
/// It is useful when you need to create a temporary directory that is only
/// used as an object store path.
pub struct TempObjDir {
    _tempdir: TempDir,
    path: Path,
}

impl Deref for TempObjDir {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl AsRef<Path> for TempObjDir {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Default for TempObjDir {
    fn default() -> Self {
        let tempdir = TempDir::default();
        let path = tempdir.obj_path();
        Self {
            _tempdir: tempdir,
            path,
        }
    }
}

/// A unique path to a temporary file, exposed as an object store path
///
/// Unlike [`lance_core::utils::tempfile::TempFile`], this does not create an empty file. We create a
/// temporary directory and then construct a path inside it, following the
/// same pattern as [`lance_core::utils::tempfile::TempStdPath`]. This avoids holding an open file handle,
/// which on Windows would prevent atomic renames to the same path.
pub struct TempObjFile {
    _tempdir: TempDir,
    path: Path,
}

impl AsRef<Path> for TempObjFile {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Deref for TempObjFile {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.path
    }
}

impl Default for TempObjFile {
    fn default() -> Self {
        let tempdir = TempDir::default();
        let path = tempdir.obj_path().join("some_file");
        Self {
            _tempdir: tempdir,
            path,
        }
    }
}
